"""NCCL weight receiver for the opt-in Proximax SGLang backend.

The launcher registers both callbacks as native custom weight loaders. The
tokenizer manager invokes the configured loader with an empty tensor list for
each tensor-parallel rank.

* ``initialize`` joins the trainer's NCCL weight group. Its only inputs are the trusted
  group file named by ``PV_SGL_GROUP_FILE`` and the raw NCCL unique id the trainer
  publishes at ``nccl_unique_id/0`` in its TCPStore.
* ``apply`` receives one full policy update in the unchanged trainer wire format and
  streams it, tensor by tensor, through the model's native checkpoint-format
  ``load_weights``. It returns only after every owned resident parameter (including tied
  heads and FP32 ``A_log``) is verified as written.

Failures are terminal for the process. After any exception the receiver refuses all
further calls, because the NCCL stream position or the resident weights can no longer
be trusted; restart the replica.
"""

from __future__ import annotations

import ctypes
import dataclasses
import json
import logging
import math
import os
import stat
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import Any

import torch
from torch.distributed import TCPStore

from prime_rl.configs.inference_backend import SGLANG_MAX_INFERENCE_RANKS
from prime_rl.inference.sglang.weight_coverage import (
    CoverageTracker,
    PolicyError,
    ReceiverError,
    check_supported_model,
)
from prime_rl.utils.nccl_compat import NCCL_VERSION_KEY, local_nccl_version, nccl_version_conflict, nccl_version_text
from prime_rl.utils.policy_nccl import PreparedPolicy, advertise, guard_receive, select_receiver
from prime_rl.utils.weight_wire import decode_tensor_metadata, iter_tensor_buckets
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.device_communicators.pynccl_wrapper import ncclUniqueId
from sglang.srt.distributed.utils import StatelessProcessGroup

logger = logging.getLogger(__name__)

GROUP_FILE_ENV = "PV_SGL_GROUP_FILE"
UNIQUE_ID_KEY = "nccl_unique_id/0"
TRAINER_RANK = 0

# Checkpoint keys outside the dense full-text BF16 policy.
REJECTED_KEY_FRAGMENTS = (".experts.", "lora_", "_scale")

MAX_STATE_DICTS = 1 << 16
MAX_METADATA_BYTES = 64 * 1024**2
MAX_GROUP_FILE_BYTES = 64 * 1024

TensorInfo = tuple[str, torch.Size, int]
Metadata = dict[torch.dtype, list[TensorInfo]]
BlockValidator = Callable[[Metadata], None]


class WireError(ReceiverError):
    """The NCCL stream is malformed or desynchronised; remaining frames cannot be drained."""


# ---------------------------------------------------------------------------
# Group file
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GroupConfig:
    host: str
    port: int
    rank_offset: int
    inference_world_size: int
    timeout: float
    tp: int

    @property
    def nccl_world_size(self) -> int:
        # The trainer master is rank 0; inference GPUs follow it.
        return self.inference_world_size + 1

    def nccl_rank(self, tp_rank: int) -> int:
        if not 0 <= tp_rank < self.tp:
            raise ReceiverError(f"TP rank {tp_rank} is outside group file tp={self.tp}")
        return TRAINER_RANK + 1 + self.rank_offset + tp_rank


_GROUP_FIELDS = frozenset({"host", "port", "rank_offset", "inference_world_size", "timeout", "tp"})


def _strict_int(data: dict, key: str, minimum: int, maximum: int | None = None) -> int:
    value = data[key]
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bound = f"in [{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ReceiverError(f"group file field {key!r} must be an integer {bound}, got {value!r}")
    return value


def parse_group_config(data: Any) -> GroupConfig:
    if not isinstance(data, dict):
        raise ReceiverError("group file must contain a JSON object")
    keys = set(data)
    if keys != _GROUP_FIELDS:
        missing = sorted(_GROUP_FIELDS - keys)
        unexpected = sorted(str(key) for key in keys - _GROUP_FIELDS)
        raise ReceiverError(f"group file fields mismatch: missing={missing} unexpected={unexpected}")
    host = data["host"]
    if not isinstance(host, str) or not host or len(host) > 253 or any(c.isspace() for c in host):
        raise ReceiverError(f"group file field 'host' is invalid: {host!r}")
    port = _strict_int(data, "port", 1, 65535)
    rank_offset = _strict_int(data, "rank_offset", 0)
    inference_world_size = _strict_int(data, "inference_world_size", 1, SGLANG_MAX_INFERENCE_RANKS)
    tp = _strict_int(data, "tp", 1)
    if rank_offset + tp > inference_world_size:
        raise ReceiverError(f"rank_offset={rank_offset} + tp={tp} exceeds inference_world_size={inference_world_size}")
    timeout = data["timeout"]
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ReceiverError(f"group file field 'timeout' must be a positive number of seconds, got {timeout!r}")
    return GroupConfig(host, port, rank_offset, inference_world_size, float(timeout), tp)


def read_group_config(path: str | None = None) -> GroupConfig:
    """Read the coordinator's private per-replica group file (``PV_SGL_GROUP_FILE``)."""
    path = os.environ.get(GROUP_FILE_ENV) if path is None else path
    if not path:
        raise ReceiverError(f"{GROUP_FILE_ENV} is not set")
    if not os.path.isabs(path):
        raise ReceiverError(f"{GROUP_FILE_ENV} must be an absolute path, got {path!r}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as error:
        raise ReceiverError(f"cannot open group file {path}: {error.strerror}") from error
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ReceiverError(f"group file {path} is not a regular file")
        if info.st_uid != os.getuid():
            raise ReceiverError(f"group file {path} is not owned by the server user")
        if info.st_mode & 0o077:
            raise ReceiverError(f"group file {path} must be private (0600), got {stat.filemode(info.st_mode)}")
        raw = file.read(MAX_GROUP_FILE_BYTES + 1)
    if len(raw) > MAX_GROUP_FILE_BYTES:
        raise ReceiverError(f"group file {path} exceeds {MAX_GROUP_FILE_BYTES} bytes")
    try:
        data = json.loads(raw)
    except ValueError as error:  # JSONDecodeError and UnicodeDecodeError
        raise ReceiverError(f"group file {path} is not valid JSON") from error
    return parse_group_config(data)


# ---------------------------------------------------------------------------
# NCCL group
# ---------------------------------------------------------------------------

_ID_ONLY = "UniqueIdReceiverGroup only receives the NCCL unique id"


def _load_nccl_library() -> Any:
    from sglang.srt.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

    return NCCLLibrary()


def check_trainer_nccl_version(store: Any) -> None:
    """Refuse a weight group whose trainer runs a different NCCL build.

    Call only after the unique id was read: the trainer publishes its version first, so an
    absent key means an older trainer, not a slow one.
    """
    check = getattr(store, "check", None)
    if check is None or not check([NCCL_VERSION_KEY]):
        raise ReceiverError("Trainer must publish its NCCL version before a SGLang receiver joins")
    trainer = nccl_version_text(store.get(NCCL_VERSION_KEY))
    if trainer is None:
        raise ReceiverError("Trainer published an empty NCCL version")
    local = local_nccl_version(_load_nccl_library)
    if local is None:
        raise ReceiverError("Cannot determine the NCCL version used by the SGLang receiver")
    conflict = nccl_version_conflict(trainer, local)
    if conflict is not None:
        raise ReceiverError(conflict)
    logger.info("NCCL %s matches the trainer", local)


@dataclasses.dataclass
class UniqueIdReceiverGroup(StatelessProcessGroup):
    """Store-backed group that only receives the trainer's raw ``ncclUniqueId`` (never unpickles)."""

    def broadcast_obj(self, obj: Any, src: int) -> ncclUniqueId:
        if src != TRAINER_RANK or self.rank == TRAINER_RANK:
            raise ReceiverError("inference ranks only receive the NCCL unique id from trainer rank 0")
        raw = self.store.get(UNIQUE_ID_KEY)
        expected = ctypes.sizeof(ncclUniqueId)
        if len(raw) != expected:
            raise WireError(f"{UNIQUE_ID_KEY} holds {len(raw)} bytes, expected {expected}")
        unique_id = ncclUniqueId.from_buffer_copy(raw)
        check_trainer_nccl_version(self.store)
        return unique_id

    def send_obj(self, obj: Any, dst: int) -> None:
        raise NotImplementedError(_ID_ONLY)

    def recv_obj(self, src: int) -> Any:
        raise NotImplementedError(_ID_ONLY)

    def all_gather_obj(self, obj: Any) -> list[Any]:
        raise NotImplementedError(_ID_ONLY)

    def barrier(self) -> None:
        raise NotImplementedError(_ID_ONLY)


class _PreparedPolicyReceiver(PreparedPolicy):
    @staticmethod
    def announce_bootstrap(store, rank):
        advertise(store, rank, _load_nccl_library())

    def __init__(self, store, rank, world_size, device, *, timeout):
        from sglang.srt.distributed.device_communicators import pynccl_wrapper

        deadline = time.monotonic() + timeout
        channels = select_receiver(store, timeout)
        if channels is None:
            raise ReceiverError("Elastic SGLang requires a trainer supporting the policy broadcast bootstrap")
        group = UniqueIdReceiverGroup(rank=rank, world_size=world_size, store=store)
        super().__init__(group, device, channels, pynccl_wrapper, timeout=deadline - time.monotonic())


def prepare_join(descriptor, unit_uid, local_rank, device, *, timeout):
    """Complete host rendezvous. Only prepared.activate(timeout) may enqueue NCCL work on the device."""
    from prime_rl.utils.elastic_execution.transfer import DEFAULTS, join_communicator

    grace = descriptor.get("abort_grace", DEFAULTS["abort_grace"])
    if type(grace) not in (int, float) or not math.isfinite(grace) or grace <= 0:
        raise ValueError("Policy-transfer abort_grace must be finite and positive")
    prepared = join_communicator(
        descriptor, unit_uid, local_rank, device, timeout=timeout, factory=_PreparedPolicyReceiver
    )
    prepared.abort_grace = grace
    return prepared


def create_receiver_communicator(
    config: GroupConfig, rank: int, device: torch.device
) -> tuple[PyNcclCommunicator, TCPStore]:
    """Join the trainer's TCPStore as a client and build the stateless NCCL communicator.

    Current trainers select a shared policy-only broadcast bootstrap. Legacy
    receivers with compatible collective settings use their native all-reduce handshake.
    """
    deadline = time.monotonic() + config.timeout
    world_size = config.nccl_world_size
    store = TCPStore(
        host_name=config.host,
        port=config.port,
        world_size=world_size,
        is_master=False,
        timeout=timedelta(seconds=config.timeout),
    )
    group = UniqueIdReceiverGroup(rank=rank, world_size=world_size, store=store)
    from sglang.srt.distributed.device_communicators import pynccl_wrapper

    advertise(store, rank, _load_nccl_library())
    channels = select_receiver(store, deadline - time.monotonic())
    if channels is not None:
        prepared = PreparedPolicy(
            group, device, channels, pynccl_wrapper, timeout=deadline - time.monotonic(), payload_timeout=config.timeout
        )
        communicator = prepared.activate(deadline - time.monotonic())
    elif config.tp > 1 and os.environ.get("NCCL_ALGO") == "allreduce:tree":
        raise ReceiverError("Deterministic SGLang TP requires a trainer supporting the policy broadcast bootstrap")
    else:
        communicator = PyNcclCommunicator(group, device=device)
    if not getattr(communicator, "available", False):
        raise ReceiverError("NCCL library is unavailable; refusing to continue without a communicator")
    if communicator.rank != rank or communicator.world_size != world_size:
        raise ReceiverError(
            f"communicator joined as {communicator.rank}/{communicator.world_size}, expected {rank}/{world_size}"
        )
    return communicator, store


# ---------------------------------------------------------------------------
# Wire (byte-identical to the existing vLLM receiver)
# ---------------------------------------------------------------------------


@contextmanager
def nccl_enabled(communicator: Any) -> Iterator[None]:
    """SGLang leaves a new communicator disabled, and ``broadcast`` silently no-ops while disabled."""
    previous = communicator.disabled
    communicator.disabled = False
    try:
        yield
    finally:
        communicator.disabled = previous


def _broadcast_into(communicator: Any, tensor: torch.Tensor) -> None:
    if getattr(communicator, "disabled", False):
        raise ReceiverError("NCCL communicator is disabled; refusing a silent no-op broadcast")
    communicator.broadcast(tensor, src=TRAINER_RANK)
    communicator.progress = time.monotonic()


def _receive_int64(communicator: Any) -> int:
    value = torch.zeros(1, dtype=torch.long, device=communicator.device)
    _broadcast_into(communicator, value)
    return int(value.item())


def _receive_metadata(communicator: Any) -> Metadata:
    size = _receive_int64(communicator)
    if not 0 <= size <= MAX_METADATA_BYTES:
        raise WireError(f"metadata size {size} outside [0, {MAX_METADATA_BYTES}]")
    encoded = torch.empty(size, dtype=torch.uint8, device=communicator.device)
    _broadcast_into(communicator, encoded)  # unconditional, as on the trainer side
    try:
        metadata = decode_tensor_metadata(bytes(encoded.cpu().numpy()))
    except Exception as error:
        raise WireError(f"undecodable weight metadata: {type(error).__name__}: {error}") from error
    for infos in metadata.values():
        for key, shape, _ in infos:
            if any(dim < 0 for dim in shape):
                raise WireError(f"negative dimension in metadata for {key!r}: {list(shape)}")
    return metadata


def receive_weight_buckets(
    communicator: Any, validate_block: BlockValidator | None = None
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """Yield one trainer NCCL bucket at a time as named views into a common allocation.

    Wire-identical to the vLLM receiver: an int64 state-dict count, then per state dict an
    int64 metadata size, the uint8 JSON metadata and, per dtype, one broadcast per
    ``iter_tensor_buckets`` bucket (skipped when the bucket is empty). Yielded views alias a
    transient bucket buffer and are only valid until the next item is requested.

    If ``validate_block`` raises ``PolicyError``, nothing more is yielded but every remaining
    frame is still received, so the trainer and peer ranks finish the collective; the error
    is raised once the stream is drained.
    """
    device = communicator.device
    num_state_dicts = _receive_int64(communicator)
    if not 0 <= num_state_dicts <= MAX_STATE_DICTS:
        raise WireError(f"state dict count {num_state_dicts} outside [0, {MAX_STATE_DICTS}]")
    rejection: PolicyError | None = None
    for _ in range(num_state_dicts):
        metadata = _receive_metadata(communicator)
        if rejection is None and validate_block is not None:
            try:
                validate_block(metadata)
            except PolicyError as error:
                rejection = error
        for dtype, infos in metadata.items():
            for bucket in iter_tensor_buckets(infos, dtype):
                total = sum(numel for _, _, numel in bucket)
                buffer = torch.empty(total, dtype=dtype, device=device)
                if total:
                    _broadcast_into(communicator, buffer)
                if rejection is None:
                    offset = 0
                    views = []
                    for key, shape, numel in bucket:
                        views.append((key, buffer[offset : offset + numel].view(shape)))
                        offset += numel
                    yield views
                    del views
                del buffer
    if rejection is not None:
        raise rejection


# ---------------------------------------------------------------------------
# Policy and coverage
# ---------------------------------------------------------------------------


def validate_update_block(metadata: Metadata, seen: set[str]) -> None:
    """Reject anything outside the BF16 dense full-text policy before any of the block is loaded."""
    for dtype, infos in metadata.items():
        for key, _, _ in infos:
            if not isinstance(key, str) or not key:
                raise PolicyError(f"invalid tensor key {key!r}")
            if key in seen:
                raise PolicyError(f"tensor {key!r} sent twice in one update")
            seen.add(key)
            fragment = next((f for f in REJECTED_KEY_FRAGMENTS if f in key), None)
            if fragment is not None:
                raise PolicyError(f"tensor {key!r} is outside the dense text policy ({fragment!r})")
            if dtype not in (torch.bfloat16, torch.float32):
                raise PolicyError(f"unsupported checkpoint dtype {dtype} for {key!r}")


# Cache only source signatures and native destination names, never checkpoint tensors.
LoadRoutes = dict[tuple[str, tuple[int, ...], torch.dtype], frozenset[str]]


def load_bucket(
    model: torch.nn.Module, bucket: list[tuple[str, torch.Tensor]], routes: LoadRoutes, tracker: CoverageTracker
) -> None:
    """Batch known writes when each native destination has exactly one source in the call."""
    pending = []
    destinations: set[str] = set()

    def flush():
        if pending:
            accepted = model.load_weights([(key, tensor) for key, tensor, _ in pending])
            if accepted is None or set(accepted) != destinations:
                raise PolicyError("native loader did not report all expected destinations in a weight bucket")
            for key, _, names in pending:
                tracker.record(key, names)
            pending.clear()
            destinations.clear()

    for key, tensor in bucket:
        if key.startswith(("mtp.", "model.mtp.")):
            continue
        signature = (key, tuple(tensor.shape), tensor.dtype)
        names = routes.get(signature)
        if names is None:
            flush()
            accepted = model.load_weights([(key, tensor)])
            tracker.record(key, accepted)
            routes[signature] = frozenset(accepted)
        else:
            # q/k/v and other fused shards can report the same resident name.
            # Keep them in separate native calls so a silently skipped shard is detectable.
            if destinations.intersection(names):
                flush()
            destinations.update(names)
            pending.append((key, tensor, names))
    flush()


@torch.no_grad()
def receive_and_load(
    model: torch.nn.Module,
    communicator: Any,
    routes: LoadRoutes,
    *,
    before_first_write: Callable[[], None] | None = None,
) -> tuple[int, int]:
    """Apply and validate full native NCCL updates with at most one wire bucket resident."""
    tracker = CoverageTracker(model)
    seen: set[str] = set()
    failure: Exception | None = None
    with nccl_enabled(communicator):
        stream = receive_weight_buckets(communicator, lambda metadata: validate_update_block(metadata, seen))
        for bucket in stream:
            try:
                if failure is None:
                    if before_first_write is not None and bucket:
                        before_first_write()
                        before_first_write = None
                    load_bucket(model, bucket, routes, tracker)
            except Exception as error:
                failure = error  # keep receiving until all peers finish the collective
            finally:
                del bucket
    if failure is not None:
        raise failure
    if communicator.device.type == "cuda":
        # Surface asynchronous copy errors before declaring success.
        torch.cuda.current_stream(communicator.device).synchronize()
    return len(seen), tracker.verify(model)


# ---------------------------------------------------------------------------
# SGLang custom weight loader callbacks
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _ReceiverState:
    communicator: Any = None
    store: Any = None
    config: GroupConfig | None = None
    model_id: int | None = None
    failure: str | None = None
    updates_applied: int = 0
    routes: LoadRoutes = dataclasses.field(default_factory=dict)


_STATE = _ReceiverState()
_LOCK = threading.Lock()


def _tp_rank_and_size() -> tuple[int, int]:
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    return parallel.tp_rank, parallel.tp_size


def _local_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _require_empty(named_tensors: Any, callback: str) -> None:
    if named_tensors is None or len(named_tensors) != 0:
        raise PolicyError(f"{callback} takes no tensors; send an empty list for every TP rank")


def _check_usable(state: _ReceiverState) -> None:
    if state.failure is not None:
        raise ReceiverError(
            f"weight receiver is unusable after an earlier failure ({state.failure}); restart the replica"
        )


def initialize(model: torch.nn.Module, named_tensors: Any) -> None:
    """SGLang custom weight loader: join the trainer's NCCL weight group (once per process)."""
    with _LOCK:
        state = _STATE
        _check_usable(state)
        if state.communicator is not None:
            raise ReceiverError("weight receiver is already initialized")
        try:
            _require_empty(named_tensors, "initialize")
            config = read_group_config()
            tp_rank, tp_size = _tp_rank_and_size()
            check_supported_model(model, tp_size, config.tp)
            rank = config.nccl_rank(tp_rank)
            device = _local_device()
            logger.info(
                "Joining weight group at %s:%d as rank %d of %d (tp_rank=%d, device=%s)",
                config.host,
                config.port,
                rank,
                config.nccl_world_size,
                tp_rank,
                device,
            )
            communicator, store = create_receiver_communicator(config, rank, device)
        except BaseException as error:
            state.failure = f"initialize failed: {type(error).__name__}: {error}"
            logger.error("Weight receiver %s", state.failure)
            raise
        state.communicator, state.store, state.config, state.model_id = communicator, store, config, id(model)
        logger.info("Weight receiver ready (rank %d of %d)", rank, config.nccl_world_size)


def apply(model: torch.nn.Module, named_tensors: Any) -> None:
    """SGLang custom weight loader: receive one full policy update and load it in place."""
    with _LOCK:
        state = _STATE
        _check_usable(state)
        if state.communicator is None:
            raise ReceiverError("weight receiver is not initialized; call the initialize loader first")
        try:
            if id(model) != state.model_id:
                raise PolicyError("apply called for a different model than initialize (draft models are unsupported)")
            _require_empty(named_tensors, "apply")
            with guard_receive(state.communicator, state.config.timeout):
                num_tensors, num_params = receive_and_load(model, state.communicator, state.routes)
        except BaseException as error:
            state.failure = (
                f"update {state.updates_applied + 1} failed and resident weights may be partially updated: "
                f"{type(error).__name__}: {error}"
            )
            logger.error("Weight receiver %s", state.failure)
            raise
        state.updates_applied += 1
        logger.info(
            "Applied weight update %d: %d tensors received, %d parameters verified",
            state.updates_applied,
            num_tensors,
            num_params,
        )


def _reset_for_tests() -> None:
    """Drop process state. Test helper only; never call inside a server."""
    global _STATE
    with _LOCK:
        _STATE = _ReceiverState()
