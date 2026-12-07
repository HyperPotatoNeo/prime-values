import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Callable, Generator, cast

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributed.tensor import DTensor
from transformers import PreTrainedModel
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

from prime_rl.configs.trainer import NCCLWeightBroadcastConfig
from prime_rl.trainer.conversion_utils import get_max_layer_num
from prime_rl.trainer.models import PreTrainedModelPrimeRL
from prime_rl.trainer.rl.broadcast.base import WeightBroadcast
from prime_rl.trainer.rl.broadcast.cooperative import broadcast_from_master
from prime_rl.trainer.rl.broadcast.guard import GuardedPolicySend
from prime_rl.trainer.runs import get_multi_run_manager
from prime_rl.trainer.serving_weights import (
    canonical_state_dict,
    checkpoint_state_dict,
    hf_conversion_only_renames,
    serving_dtype,
    vlm_remap_moves_other_weights,
)
from prime_rl.trainer.utils import get_world
from prime_rl.utils.client import NCCL_READY_MARKER
from prime_rl.utils.logger import get_logger
from prime_rl.utils.nccl import (
    create_nccl_communicator,
    disable_nccl_p2p_if_unavailable,
    encode_tensor_metadata,
    iter_tensor_buckets,
)
from prime_rl.utils.pathing import sync_wait_for_path
from prime_rl.utils.policy_nccl import PolicyCommunicator
from prime_rl.utils.utils import get_broadcast_dir, get_step_path
from prime_rl.utils.vlm import get_layer_prefix

_DEFAULT_LAYER_CONVERTER = PreTrainedModelPrimeRL.convert_layer_to_hf.__func__


def _to_device(host: Tensor, communicator: Any) -> Tensor:
    """The wire's one host->device boundary for framing tensors (layer count, metadata size and bytes).

    The stock vLLM sender stages them with a plain pageable ``.cuda()``, as it always has. A communicator that sets
    ``pinned_framing = True`` (the guarded policy sender) gets a pinned copy enqueued non-blocking on the current
    stream, so host enqueueing is not held until earlier broadcasts drain; the caching host allocator keeps the
    pinned block until that copy ran. The bytes on the wire are identical either way.
    """
    if getattr(communicator, "pinned_framing", False):
        return host.pin_memory().cuda(non_blocking=True)
    return host.cuda()


def broadcast_integer(integer: int, communicator: PyNcclCommunicator) -> None:
    """Broadcast an integer to a process group using NCCL communicator."""
    integer_tensor = _to_device(torch.tensor([integer], dtype=torch.long), communicator)
    communicator.broadcast(integer_tensor, src=0)


def broadcast_state_dict(state_dict: dict[str, Tensor], communicator: PyNcclCommunicator) -> None:
    """Broadcast a state dict to NCCL process group using the PyNcclCommunicator."""
    # Group tensors by dtype
    dtype_groups: dict[torch.dtype, list[tuple[str, Tensor]]] = {}
    for key, value in state_dict.items():
        assert not isinstance(value, DTensor), (
            "DTensor is not supported for broadcast, should have been converted to tensor already"
        )
        dtype = value.dtype
        if dtype not in dtype_groups:
            dtype_groups[dtype] = []
        dtype_groups[dtype].append((key, value))

    # Build metadata: for each dtype group, store keys and shapes
    metadata = {}
    for dtype, items in dtype_groups.items():
        metadata[dtype] = [(key, value.shape, value.numel()) for key, value in items]

    # Send metadata
    state = encode_tensor_metadata(metadata)
    size_tensor = _to_device(torch.tensor([len(state)], dtype=torch.long), communicator)
    communicator.broadcast(size_tensor, src=0)
    state_tensor = _to_device(torch.frombuffer(bytearray(state), dtype=torch.uint8), communicator)
    communicator.broadcast(state_tensor, src=0)

    # Concatenate and broadcast tensors grouped by dtype
    for dtype, tensor_info in metadata.items():
        for bucket in iter_tensor_buckets(tensor_info, dtype):
            flat_tensors = [state_dict[key].flatten().to(communicator.device) for key, _, _ in bucket]
            concatenated = flat_tensors[0].contiguous() if len(flat_tensors) == 1 else torch.cat(flat_tensors)
            if concatenated.numel():
                communicator.broadcast(concatenated, src=0)
            del concatenated, flat_tensors


def filter_state_dict_by_layers(
    state_dict: dict[str, torch.Tensor], num_layers: int, layer_prefix: str
) -> Generator[tuple[int, dict[str, torch.Tensor]], None, None]:
    """Yield non-layer weights first, then each layer's weights, emitting every key exactly once.

    Yields (layer_idx, layer_state_dict) where layer_idx is -1 for the non-layer dict and the layer index for layer
    dicts. Indices parse as in `get_max_layer_num`; a key whose index is outside range(num_layers) travels with the
    non-layer weights instead of being dropped. Each layer dict is built when yielded, so values the caller replaces
    (gathered DTensors) are released layer by layer.
    """
    layer_keys: list[list[str]] = [[] for _ in range(num_layers)]
    other: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        index = key[len(layer_prefix) :].split(".")[0] if key.startswith(layer_prefix) else ""
        if index.isdigit() and int(index) < num_layers:
            layer_keys[int(index)].append(key)
        else:
            other[key] = value
    yield -1, other
    del other
    for i, keys in enumerate(layer_keys):
        yield i, {key: state_dict[key] for key in keys}


def preprocess_layer_checkpoint(
    model: nn.Module,
    layer_state_dict: dict[str, Tensor],
    layer_idx: int,
    prime: bool | None = None,
) -> dict[str, Tensor]:
    """Convert one layer, or the non-layer weights (-1), to checkpoint format.

    ``prime`` is the model's format decided on its full key set. A prime model's layer without prime keys (a dense
    layer or the non-layer weights) still uses the custom converter to apply any global or dense renames. None decides from this layer's keys alone.
    """
    if not layer_state_dict:
        return layer_state_dict
    if prime or (
        prime is None and isinstance(model, PreTrainedModelPrimeRL) and model.is_prime_state_dict(layer_state_dict)
    ):
        converted = model.convert_layer_to_hf(layer_state_dict, layer_idx)
        return layer_state_dict if converted is None else converted

    from transformers.core_model_loading import revert_weight_conversion

    return revert_weight_conversion(model, layer_state_dict)


def preprocess_layer_quantized(
    model: nn.Module,
    layer_state_dict: dict[str, Tensor],
    layer_idx: int,
) -> dict[str, Tensor]:
    if layer_idx < 0:
        return layer_state_dict
    return model.convert_layer_to_vllm_kernel(layer_state_dict, layer_idx, quantize_fp8=True)


def resolve_dtensors(
    model: nn.Module, state_dict: dict[str, Tensor], dtype: torch.dtype, quantize_in_weight_transfer: bool = False
) -> dict[str, Tensor]:
    for key, value in list(state_dict.items()):
        if isinstance(value, DTensor):
            # Cast before gathering with the filesystem export's rule: fp32 where the model keeps the weight in
            # fp32 for transfer, else the transfer dtype; plain tensors keep theirs. The FP8 kernel path keeps
            # its single transfer dtype.
            target = dtype if quantize_in_weight_transfer else serving_dtype(model, key, dtype)
            state_dict[key] = cast(DTensor, value.to(target)).full_tensor()
    return state_dict


@torch.no_grad()
def stream_policy(
    model: nn.Module,
    communicator: PyNcclCommunicator | Any | None,
    *,
    dtype: torch.dtype,
    quantize_in_weight_transfer: bool = False,
) -> Exception | None:
    """The one canonical serving conversion and layerwise wire framing of a policy, run on every trainer rank.

    Every rank gathers each layer (the DTensor gathers are trainer collectives); only the rank holding a
    `communicator` sends. After a send fails that rank keeps gathering without sending, so its peers'
    collectives stay matched, and the first send error is returned instead of raised.
    """
    # Canonical names (no `_orig_mod.` from a compiled module) are what the layer prefix, the converters, the
    # fp32 rules and the filesystem export use. The format is decided on the full key set, as the filesystem
    # export decides it. Both checks run on every rank before anything is announced.
    state_dict = canonical_state_dict(model)
    layer_prefix = get_layer_prefix(model.config)
    num_layers = get_max_layer_num(state_dict, layer_prefix)
    if not state_dict:
        raise ValueError("Cannot publish an empty policy")
    if quantize_in_weight_transfer and (not num_layers or not isinstance(model, PreTrainedModelPrimeRL)):
        raise ValueError("Kernel-format publication requires a custom model with identifiable decoder layers")
    prime = isinstance(model, PreTrainedModelPrimeRL) and model.is_prime_state_dict(state_dict)
    preprocess_fn: Callable[[nn.Module, dict[str, Tensor], int], dict[str, Tensor]]
    if quantize_in_weight_transfer:
        preprocess_fn = preprocess_layer_quantized
    else:
        preprocess_fn = partial(preprocess_layer_checkpoint, prime=prime)
    error: Exception | None = None

    def send(function: Callable[[Any, Any], None], payload: Any) -> None:
        nonlocal error
        if communicator is None or error is not None:
            return
        try:
            function(payload, communicator)
        except Exception as exception:
            error = exception

    # An HF transform may combine tensors from different layers. Likewise a new model can have
    # a different decoder layout or implement only whole-model conversion. Run the durable converter
    # once on the sender's CPU in those cases. The payload still travels in bounded NCCL buckets.
    if not quantize_in_weight_transfer and (
        not num_layers
        or (not prime and isinstance(model, PreTrainedModel) and not hf_conversion_only_renames(model))
        or (
            prime
            and (
                getattr(type(model).convert_layer_to_hf, "__func__", None) is _DEFAULT_LAYER_CONVERTER
                or vlm_remap_moves_other_weights(state_dict)
            )
        )
    ):
        if communicator is not None:
            get_logger().info(f"Gathering {type(model).__name__} on the trainer host for whole-model NCCL conversion")
        gathered = {}
        for name, value in state_dict.items():
            tensor = resolve_dtensors(model, {name: value}, dtype)[name]
            if communicator is not None:
                gathered[name] = tensor.cpu()
            del tensor
        if communicator is not None:
            converted = checkpoint_state_dict(model, gathered, prime)
            send(broadcast_integer, 1)
            send(broadcast_state_dict, converted)
        return error

    get_logger().debug(f"Broadcasting {num_layers + 1} layer state dicts")
    send(broadcast_integer, num_layers + 1)  # every layer plus the remaining weights
    for layer_id, layer_state_dict in filter_state_dict_by_layers(state_dict, num_layers, layer_prefix):
        layer_state_dict = resolve_dtensors(model, layer_state_dict, dtype, quantize_in_weight_transfer)
        layer_state_dict = preprocess_fn(model, layer_state_dict, layer_id)
        send(broadcast_state_dict, layer_state_dict)
        del layer_state_dict
    return error


class NCCLWeightBroadcastSender:
    def __init__(
        self,
        host: str,
        port: int,
        rank: int,
        world_size: int,
        device: int | str | torch.device,
        timeout: int,
        dtype: torch.dtype = torch.bfloat16,
        quantize_in_weight_transfer: bool = False,
        receiver_backend: str = "vllm",
    ):
        self.logger = get_logger()
        self.world = get_world()
        self.dtype = dtype
        self.quantize_in_weight_transfer = quantize_in_weight_transfer

        if self.world.is_master:
            disable_nccl_p2p_if_unavailable()
            # Trainer is on rank 0 in process group with all inference GPUs
            self.communicator = create_nccl_communicator(
                host, port, rank, world_size, device, timeout, sglang_receiver=receiver_backend == "sglang"
            )
            self.logger.debug("NCCL broadcast initialized on master rank")
        else:
            self.logger.debug("NCCL broadcast initialized on non-master rank (no communicator)")

    @torch.no_grad()
    def broadcast_weights(self, model: nn.Module, step: int) -> None:
        """Broadcast the state dict of a model into the inference pool using NCCL."""
        comm = self.communicator if self.world.is_master else None
        guard = (
            GuardedPolicySend(comm, comm.payload_timeout, comm.abort_grace)
            if isinstance(comm, PolicyCommunicator)
            else None
        )
        with guard if guard is not None else nullcontext(comm) as sender:
            error = stream_policy(
                model, sender, dtype=self.dtype, quantize_in_weight_transfer=self.quantize_in_weight_transfer
            )
            if error is not None:
                raise error
            if guard is not None:
                guard.drain()
        if guard is not None and guard.aborted_at is not None:
            raise TimeoutError("Fixed policy publication did not finish before its deadline")


class NCCLWeightBroadcast(WeightBroadcast):
    """Broadcast weights into the inference engine using NCCL."""

    def __init__(
        self,
        output_dir: Path,
        config: NCCLWeightBroadcastConfig,
        device: int | str | torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__(output_dir)
        self.logger = get_logger()
        self.world = get_world()
        self.multi_run_manager = get_multi_run_manager()
        # Bounds the wait for the receiver's NCCL_READY (same knob as the NCCL group timeout).
        self.ready_timeout = config.timeout
        self.nccl_broadcast_sender = NCCLWeightBroadcastSender(
            config.host,
            config.port,
            0,
            config.inference_world_size + 1,
            device,
            config.timeout,
            dtype,
            quantize_in_weight_transfer=config.quantize_in_weight_transfer,
            receiver_backend=config.receiver_backend,
        )

    @torch.no_grad()
    def broadcast_weights(self, model: nn.Module, step: int) -> None:
        """Broadcast the state dict of a model into the inference pool using NCCL and notifies the orchestrator."""
        self.logger.debug("Starting broadcasting weights to inference engine via NCCL")
        start_time = time.perf_counter()
        # `_compute_notified_runs` is a pure function of SPMD-replicated state on
        # multi_run_manager, so every trainer rank derives the same list. Only
        # the master touches the filesystem to notify the orchestrator, but all
        # ranks must wait on NCCL_READY before entering the broadcast path:
        # the broadcast preparation (DTensor resolution, quantization) enqueues
        # collectives on non-master ranks, and if those ranks start prep before
        # the orchestrator has paused inference, the collectives sit unmatched
        # until NCCL's watchdog kills the process after 10 min.
        notified_runs = self._compute_notified_runs()
        if not notified_runs:
            # Same SPMD-derived (empty) list on every rank, so all ranks skip together. No STABLE
            # is written, so no receiver can join: starting the transfer would only hang on an
            # unmatched NCCL broadcast. The next published version carries the full policy.
            self.logger.warning(f"No run is ready to receive policy v{step}; skipping the NCCL transfer")
            return
        error = self._notify_orchestrator(notified_runs) if self.world.is_master else None
        if self.multi_run_manager.max_runs == 1 and self.world.world_size > 1:
            # Share the STABLE outcome before any trainer rank starts waiting for NCCL_READY.
            error = broadcast_from_master(error)
            if error is not None:
                # A fatal trainer error exits the process immediately. Let every rank receive it first.
                torch.distributed.barrier()
        if error is not None:
            raise RuntimeError(error)
        self._wait_for_nccl_ready(notified_runs)
        self.nccl_broadcast_sender.broadcast_weights(model, step)
        self.logger.debug(f"Weights broadcasted in {time.perf_counter() - start_time:.2f}s")

    @torch.no_grad()
    def synchronize_restored_weights(self, model: nn.Module, step: int) -> None:
        # Startup has no dispatched rollouts. The orchestrator explicitly receives
        # this checkpoint before opening its sources; all trainer ranks join the
        # sender's DTensor collectives without manufacturing a new training batch.
        self.logger.info(f"Broadcasting restored policy weights at step {step}")
        self.nccl_broadcast_sender.broadcast_weights(model, step)
        self.logger.info(f"Restored policy weights broadcast at step {step}")

    def _compute_notified_runs(self) -> list[tuple[int, Path]]:
        """Derive the list of (run_idx, save_dir) pairs that need broadcasting.

        Pure function of `multi_run_manager` state, which is replicated across
        trainer ranks (SPMD). Returns the same list on every rank so master and
        non-master ranks agree on which NCCL_READY markers to wait for.
        """
        notified_runs: list[tuple[int, Path]] = []
        for idx in self.multi_run_manager.used_idxs:
            if not self.multi_run_manager.ready_to_update[idx]:
                continue
            try:
                # pack() already advanced progress to the next step, so the model we just
                # trained — policy v(step-1) — broadcasts to broadcasts/step_{step-1}.
                save_dir = get_step_path(
                    get_broadcast_dir(self.multi_run_manager.get_run_dir(idx)),
                    self.multi_run_manager.progress[idx].step - 1,
                )
                notified_runs.append((idx, save_dir))
            except FileNotFoundError:
                self.logger.warning(f"Run {idx} is deleted, skipping")
            except Exception as e:
                self.logger.error(f"Error resolving broadcast dir for run {idx}: {e}")
        return notified_runs

    def _notify_orchestrator(self, notified_runs: list[tuple[int, Path]]) -> str | None:
        """Rank zero creates STABLE markers and returns any single-run publication error."""
        for idx, save_dir in notified_runs:
            stable_file = save_dir / "STABLE"
            try:
                save_dir.mkdir(parents=True, exist_ok=True)
                stable_file.touch()
            except Exception as e:
                if self.multi_run_manager.max_runs == 1:
                    return f"Run {idx}: failed to announce {save_dir.name} at {stable_file}: {type(e).__name__}: {e}"
                if isinstance(e, FileNotFoundError):
                    self.logger.warning(f"Run {idx} is deleted, skipping")
                else:
                    self.logger.error(f"Error broadcasting weights for run {idx}: {e}")
            self.multi_run_manager.ready_to_update[idx] = False
        return None

    def _wait_for_nccl_ready(self, notified_runs: list[tuple[int, Path]]):
        """Wait for inference workers to signal they are ready to receive NCCL broadcast.

        One ``weight_broadcast.timeout`` deadline covers all runs and is enforced on every
        rank: a receiver that died after STABLE fails each trainer rank with the run/version
        instead of stranding all of them before the collective.
        """
        deadline = time.monotonic() + self.ready_timeout
        for idx, save_dir in notified_runs:
            nccl_ready_file = save_dir / NCCL_READY_MARKER
            self.logger.debug(f"Waiting for NCCL_READY marker at {nccl_ready_file}")
            try:
                sync_wait_for_path(
                    nccl_ready_file,
                    interval=0.1,
                    log_interval=10,
                    timeout=max(0.0, deadline - time.monotonic()),
                )
            except TimeoutError:
                raise TimeoutError(
                    f"Run {idx}: inference did not signal NCCL readiness for {save_dir.name} within "
                    f"weight_broadcast.timeout={self.ready_timeout}s ({nccl_ready_file} missing). The "
                    f"orchestrator or inference receiver likely died; not starting the NCCL transfer."
                ) from None
            self.logger.debug(f"Inference workers ready for NCCL broadcast (run {idx})")
