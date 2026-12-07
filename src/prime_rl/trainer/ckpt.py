import bisect
import gc
import json
import shutil
import time
import warnings
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.state_dict_saver import save as dcp_save
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor
from torch.nn import Module
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.optimizer import Optimizer
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.head_resume import HEAD_BACKEND_FIELD
from prime_rl.configs.trainer import CheckpointConfig, LoRAConfig, WeightCheckpointConfig
from prime_rl.trainer.checkpoint_owners import (
    OWNER_INVENTORY_PATH,
    PARALLEL_GEOMETRY_PATH,
    RESERVED_CHECKPOINT_STATES,
    read_committed_owner_inventory,
    validate_committed_owner_inventory,
)
from prime_rl.trainer.gradient_checkpoint import (
    GRADIENT_CLIPPING_PATH,
    check_checkpoint_gradient_clipping,
    encode_gradient_clipping,
)
from prime_rl.trainer.lora import has_lora_layers, save_lora_config
from prime_rl.trainer.models import PreTrainedModelPrimeRL
from prime_rl.trainer.optim import CPUOffloadOptimizer
from prime_rl.trainer.runs import Progress, get_multi_run_manager
from prime_rl.trainer.state import StateRegistry, checkpoint_snapshots
from prime_rl.trainer.weights import (
    gather_weights_on_master,
    save_state_dict,
)
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import get_logger
from prime_rl.utils.utils import get_all_ckpt_steps, get_ckpt_dir, get_step_path, get_weights_dir

if TYPE_CHECKING:
    from prime_rl.utils.elastic_execution.trainer import TrainerLifecycle


def checkpoint_optimizer_state_empty(path: Path) -> bool:
    """Inspect the existing DCP schema; never invent missing optimizer state."""
    from torch.distributed.checkpoint import FileSystemReader

    paths = [tuple(parts) for parts in FileSystemReader(path).read_metadata().planner_data.values()]
    if ("app", "optimizer_codec") in paths:
        request = {"app": {"optimizer_codec": b""}}
        # This helper is also called by rank zero while peers await a broadcast.
        # The public no_dist mode reads only the structural header locally.
        dcp_load(request, checkpoint_id=path, no_dist=True)
        schema = json.loads(request["app"]["optimizer_codec"])
        if schema.get("schema_version") != 1:
            raise ValueError("Unsupported optimizer checkpoint encoding")
        return all(not entry["tree"]["items"]["state"]["items"] for entry in schema["optimizers"])
    if not any(parts[:3] == ("app", "optimizers", "param_groups") for parts in paths):
        raise ValueError("Checkpoint lacks the normal optimizer parameter-group metadata")
    return not any(parts[:3] == ("app", "optimizers", "state") and len(parts) > 3 for parts in paths)


def _try_rmtree(path: Path, logger) -> None:
    """Remove a directory tree, logging and skipping on failure."""
    try:
        shutil.rmtree(path)
    except OSError as e:
        logger.warning(f"Failed to remove {path}: {e}, skipping cleanup")


class AppState(Stateful):
    """
    A wrapper for checkpointing the trainer with sharded weights and optimizer
    to allow resuming in any world size using torch.distributed.checkpoint
    utilities.

    https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html
    """

    def __init__(
        self,
        model: Module,
        optimizers: list[Optimizer],
        scheduler: LRScheduler | None,
        progress: Progress | None,
        additional_state: dict[str, Stateful] | None = None,
        *,
        managed_checkpoint: bool = False,
        optimizer_checkpoint=None,
        loading: bool = False,
    ):
        self.model = model
        self.optimizers = optimizers
        self.scheduler = scheduler
        self.progress = progress
        self.additional_state = additional_state if additional_state is not None else {}
        self.managed_checkpoint = managed_checkpoint
        self.optimizer_checkpoint = optimizer_checkpoint
        self.loading = loading
        self.optimizer_state_empty: list[bool] | None = None
        self._optimizer_group_params: list[list[str]] | None = None

    def _get_base_optimizers(self) -> list[Optimizer]:
        """Extract base optimizers from wrappers like CPUOffloadOptimizer."""
        return [opt.base_optimizer if isinstance(opt, CPUOffloadOptimizer) else opt for opt in self.optimizers]

    def _has_cpu_offload(self) -> bool:
        return any(isinstance(opt, CPUOffloadOptimizer) for opt in self.optimizers)

    def state_dict(self) -> dict[str, Any]:
        # get_state_dict requires optimizer states to live on param.device. For an
        # already-initialized CPU-offload optimizer that means staging back to GPU
        # before the call; the matching offload happens after the dict is built.
        if (self.managed_checkpoint or self.optimizer_checkpoint is not None) and self._has_cpu_offload():
            raise ValueError("Managed optimizer checkpoint codec requires parameter-resident optimizer state")
        for opt in self.optimizers:
            if isinstance(opt, CPUOffloadOptimizer) and opt._initialized:
                opt._move_states("cuda")
                torch.cuda.synchronize()

        # Automatically manages FSDP FQN's, as well as sets the default state dict type to FSDP.SHARDED_STATE_DICT
        base_optimizers = self._get_base_optimizers()
        self.optimizer_state_empty = [not bool(optimizer.state) for optimizer in base_optimizers]
        if self.managed_checkpoint or self.optimizer_checkpoint is not None:
            from prime_rl.trainer.optimizer_checkpoint import snapshot

            model_state_dict = get_model_state_dict(self.model)
            if self.optimizer_checkpoint is None:
                optimizer_state_dict, header = snapshot(self.model, base_optimizers)
            else:
                optimizer_state_dict, header = self.optimizer_checkpoint.state_dict(), self.optimizer_checkpoint.header
        else:
            model_state_dict, optimizer_state_dict = get_state_dict(self.model, base_optimizers)
            header = None
        state_dict = {
            "model": model_state_dict,
            "optimizers": optimizer_state_dict,
        }
        if self.optimizer_checkpoint is not None and not base_optimizers:
            state_dict.pop("optimizers")
        if header is not None:
            state_dict["optimizer_codec"] = header
        for name, state in self.additional_state.items():
            if name in RESERVED_CHECKPOINT_STATES:
                raise ValueError(f"Checkpoint state name is reserved: {name}")
            # DCP will fill this destination on restore. A remote owner need not
            # transfer the reference it is about to replace.
            template = (
                getattr(state, "checkpoint_load_template", state.state_dict) if self.loading else state.state_dict
            )
            state_dict[name] = template()
        if self.scheduler is not None:
            scheduler_state_dict = self.scheduler.state_dict()
            state_dict["scheduler"] = scheduler_state_dict
        if self.progress is not None:
            state_dict["progress"] = self.progress.checkpoint_fields()

        # Offload optimizer states to CPU for every CPUOffloadOptimizer, including
        # ones that were uninitialized on entry. dcp_load calls this method to build
        # a template, and get_state_dict's internal _init_optim_state populates an
        # empty optim.state with GPU tensors. Optimizer.state_dict() returns those
        # values via shallow copy, so optimizer_state_dict["state"][fqn] is the same
        # dict object as optim.state[param]. Replacing the entries with CPU tensors
        # in place therefore flips the template too — dcp_load reads bytes from disk
        # straight into CPU storage and optim.state is loaded by the time the load
        # returns, without GPU optimizer state ever existing for the duration of the
        # read.
        has_cpu_offload = self._has_cpu_offload()
        if has_cpu_offload:
            # Keep the template identity separate from the groups DCP overwrites.
            self._optimizer_group_params = [list(group["params"]) for group in optimizer_state_dict["param_groups"]]
        for opt in self.optimizers:
            if isinstance(opt, CPUOffloadOptimizer):
                opt._move_states("cpu")
        if has_cpu_offload:
            gc.collect()
            torch.cuda.empty_cache()

        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]):
        base_optimizers = self._get_base_optimizers()
        has_cpu_offload = self._has_cpu_offload()

        if has_cpu_offload:
            # When CPU offload is on, the optimizer is already loaded by the time we
            # get here: state_dict() handed dcp_load a template whose tensors share
            # storage with optim.state[p][k], and dcp_load wrote the checkpoint bytes
            # directly into those tensors via target_tensor.copy_(...). Running
            # set_state_dict on the optimizer would route the loaded CPU values
            # through Optimizer.load_state_dict, whose _cast hook does
            # value.to(param.dtype, param.device) and would allocate a fresh GPU
            # copy of every state tensor — undoing the in-place CPU load and
            # detaching optim.state from the tensors we just populated. Apply the
            # model and group metadata without loading optimizer tensors again.
            loaded_groups = state_dict["optimizers"]["param_groups"]
            current_groups = [group for optimizer in base_optimizers for group in optimizer.param_groups]
            if self._optimizer_group_params is None:
                raise RuntimeError("CPU-offload checkpoint loading requires an AppState state_dict template")
            if len(loaded_groups) != len(current_groups) or len(loaded_groups) != len(self._optimizer_group_params):
                raise ValueError("Checkpoint optimizer parameter-group count does not match the load template")
            if any(
                list(group["params"]) != expected
                for group, expected in zip(loaded_groups, self._optimizer_group_params, strict=True)
            ):
                raise ValueError(
                    "Checkpoint optimizer parameter-group order or membership does not match the load template"
                )

            set_model_state_dict(self.model, model_state_dict=state_dict["model"])
            # DCP fills state tensors in place, but Python group metadata (including
            # Muon's step counter) must be restored without replacing parameters.
            for group, loaded_group in zip(current_groups, loaded_groups, strict=True):
                group.update({key: value for key, value in loaded_group.items() if key != "params"})
            for opt in self.optimizers:
                if isinstance(opt, CPUOffloadOptimizer):
                    opt._initialized = True
        elif self.optimizer_checkpoint is not None:
            set_model_state_dict(self.model, model_state_dict=state_dict["model"])
            self.optimizer_checkpoint.apply(state_dict.get("optimizers", {}))
        elif self.managed_checkpoint:
            raise ValueError("Managed checkpoint loading requires an explicit optimizer template")
        else:
            set_state_dict(
                self.model,
                base_optimizers,
                model_state_dict=state_dict["model"],
                optim_state_dict=state_dict["optimizers"],
            )

        for name, state in self.additional_state.items():
            state.load_state_dict(state_dict[name])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state_dict["scheduler"])
        if self.progress is not None:
            for key, value in state_dict["progress"].items():
                setattr(self.progress, key, value)

        # state_dict is the same dict object that dcp_load held internally; clearing
        # it drops the last references to the loaded tensor wrappers so the cuda
        # allocator can release whatever blocks it cached during the read.
        if has_cpu_offload:
            state_dict.clear()
            gc.collect()
            torch.cuda.empty_cache()


class CheckpointManager:
    """Utility class to save and load trainer checkpoints to resume SFT and RL training."""

    def __init__(self, output_dir: Path, config: CheckpointConfig, *, ckpt_steps: list[int] | None = None):
        self.config = config
        self._state_registry = None
        self._additional_state: dict[str, Stateful] = {}
        self.elastic_lifecycle: "TrainerLifecycle | None" = None
        self.portable_registry: StateRegistry | None = None
        self.owner_pin_aware_gc: bool = False
        self.rl_head_backend: str | None = None
        self.rl_parallel_geometry: dict | None = None
        self.gradient_clipping: tuple[str, float | None] | None = None
        self.skip_optimizer = config.skip_optimizer
        self.ckpt_dir = get_ckpt_dir(output_dir)
        self.logger = get_logger()
        self.world = get_world()

        all_steps = get_all_ckpt_steps(self.ckpt_dir) if ckpt_steps is None else ckpt_steps
        if config.resume_step is not None and config.resume_step >= 0:
            self.ckpt_steps = [s for s in all_steps if s <= config.resume_step]
        else:
            self.ckpt_steps = all_steps

    @property
    def additional_state(self):
        return self._additional_state

    @additional_state.setter
    def additional_state(self, states):
        if self._state_registry is None:
            self._additional_state = states
            return
        if not set(self._state_registry).issubset(states):
            raise ValueError("Bound checkpoint state inventory cannot be replaced or discarded")
        for name, state in states.items():
            if name in self._state_registry and self._state_registry[name] is not state:
                raise ValueError("Bound checkpoint state owner cannot be replaced")
        for name, state in states.items():
            self._state_registry[name] = state

    def bind_state_registry(self, registry):
        if self._state_registry is not None and self._state_registry is not registry:
            raise ValueError("Checkpoint manager is already bound to another state registry")
        for name, state in self.additional_state.items():
            registry[name] = state
        self._state_registry = registry
        self._additional_state = registry.states

    def get_ckpt_path(self, step: int) -> Path:
        """Get the path to write the trainer checkpoint for a given step."""
        return get_step_path(self.ckpt_dir, step) / "trainer"

    def mark_stable(self, step: int) -> None:
        """Write STABLE file to indicate checkpoint is complete (for eval to safely read)."""
        if self.world.is_master:
            step_path = get_step_path(self.ckpt_dir, step)
            (step_path / "STABLE").touch()

    def save_to_path(
        self,
        path: Path,
        model: nn.Module,
        optimizers: list[Optimizer],
        scheduler: LRScheduler,
        progress: Progress,
        dataloader: StatefulDataLoader | None = None,
        *,
        prepare_local_write: Callable[[], Callable[[], None]] | None = None,
    ):
        """Save the trainer checkpoint to a given path."""
        if prepare_local_write is not None and self.elastic_lifecycle is None:
            raise ValueError("A concurrent checkpoint payload requires elastic DCP certification")
        self.logger.debug(f"Saving training checkpoint to {path}")
        start_time = time.perf_counter()

        use_codec = self.elastic_lifecycle is not None or (
            self.portable_registry is not None
            and not any(isinstance(optimizer, CPUOffloadOptimizer) for optimizer in optimizers)
        )
        # Create checkpoint state
        state_dict = {
            "app": AppState(
                model,
                optimizers,
                scheduler,
                progress,
                self.additional_state,
                managed_checkpoint=use_codec,
            )
        }

        if self.rl_head_backend is not None:
            state_dict["training_config"] = {HEAD_BACKEND_FIELD: self.rl_head_backend}
        if self.rl_parallel_geometry is not None:
            namespace, key = PARALLEL_GEOMETRY_PATH
            state_dict.setdefault(namespace, {})[key] = json.dumps(self.rl_parallel_geometry).encode()
        if self.gradient_clipping is not None:
            namespace, key = GRADIENT_CLIPPING_PATH
            state_dict.setdefault(namespace, {})[key] = encode_gradient_clipping(*self.gradient_clipping)
        if self.portable_registry is not None:
            # The final sidecar is required even when optimizer CPU offload
            # uses the plain PyTorch encoding.
            namespace, key = OWNER_INVENTORY_PATH
            state_dict.setdefault(namespace, {})[key] = json.dumps(self.portable_registry.inventory()).encode()

        # Checkpoint the local dataloader
        if dataloader is not None:
            dataloader_dir = path / "dataloader"
            # Only the master creates the dir; the rest wait at a barrier. On a
            # parallel FS (beegfs), concurrent mkdir from every rank can re-raise
            # FileExistsError (EEXIST + stale is_dir() metadata).
            if self.world.is_master:
                dataloader_dir.mkdir(parents=True, exist_ok=True)
            torch.distributed.barrier()
            torch.save(dataloader.state_dict(), dataloader_dir / f"rank_{self.world.rank}.pt")

        # Save sharded state
        group = self.elastic_lifecycle.checkpoint_process_group if self.elastic_lifecycle is not None else None
        dcp_save(state_dict, checkpoint_id=path, process_group=group)
        if self.portable_registry is not None:
            from prime_rl.trainer.checkpoint_owners import save_checkpoint_owners

            # DCP has committed. Every rank needs the outcome of the sidecar write
            # before it can report success or unwind the same checkpoint.
            failure = [None]
            if self.world.is_master:
                try:
                    save_checkpoint_owners(path, self.portable_registry)
                except Exception as error:
                    failure[0] = f"{type(error).__name__}: {str(error)[:1000]}"
            torch.distributed.broadcast_object_list(failure, src=0)
            if failure[0] is not None:
                raise RuntimeError(f"Checkpoint owner sidecar write failed: {failure[0]}")
        if self.elastic_lifecycle is not None:
            self.elastic_lifecycle.certify_ordinary_checkpoint(
                path,
                progress,
                optimizer_state_empty=state_dict["app"].optimizer_state_empty,
                prepare_local_write=prepare_local_write,
            )

        self.logger.debug(f"Training checkpoint saved in {time.perf_counter() - start_time:.2f} seconds")

    def load_from_path(
        self,
        path: Path,
        model: nn.Module,
        optimizers: list[Optimizer],
        scheduler: LRScheduler | None,
        progress: Progress | None,
        dataloader: StatefulDataLoader | None = None,
        *,
        storage_reader=None,
    ):
        """Load the trainer checkpoint from a given path (in-place)."""
        self.logger.debug(f"Loading training checkpoint from {path}")
        start_time = time.perf_counter()

        optimizer_checkpoint = None
        from torch.distributed.checkpoint import FileSystemReader

        reader = storage_reader if storage_reader is not None else FileSystemReader(path)
        metadata = reader.read_metadata()
        if self.gradient_clipping is not None:
            backend, max_norm = self.gradient_clipping
            check_checkpoint_gradient_clipping(path, backend, max_norm, reader=reader, metadata=metadata)
        committed_inventory = read_committed_owner_inventory(reader, metadata)
        if committed_inventory is not None:
            if self.portable_registry is None:
                raise ValueError("Portable checkpoint requires its committed checkpoint-owner sidecar")
            validate_committed_owner_inventory(committed_inventory, self.portable_registry.inventory())
        if progress is not None:
            progress.bind_checkpoint_fields(metadata)
        # The native DCP loader can use the destination template when a foreign
        # planner omits its optional mappings. The reserved codec header itself
        # is a flat metadata key, so missing mappings cannot disguise its schema.
        encoded = "app.optimizer_codec" in metadata.state_dict_metadata
        if encoded:
            if not isinstance(metadata.planner_data, dict):
                raise ValueError("Encoded checkpoint requires its complete owner mappings")
            owners = {
                parts[1]
                for parts in metadata.planner_data.values()
                if len(parts) > 1 and parts[0] == "app" and parts[1] not in RESERVED_CHECKPOINT_STATES
            }
            if owners != set(self.additional_state):
                raise ValueError("Checkpoint extras differ from the complete normal trainer owners")
        restore_optimizers = [] if self.skip_optimizer else optimizers
        offloads = {opt.base_optimizer: opt for opt in restore_optimizers if isinstance(opt, CPUOffloadOptimizer)}
        if offloads and (encoded or self.elastic_lifecycle is not None):
            raise ValueError("Managed optimizer checkpoint codec requires parameter-resident optimizer state")
        from prime_rl.trainer.optimizer_checkpoint import OptimizerCheckpoint, has_lazy_adam_state

        base = [opt.base_optimizer if isinstance(opt, CPUOffloadOptimizer) else opt for opt in restore_optimizers]
        needs_codec = encoded or self.elastic_lifecycle is not None or self.portable_registry is not None
        group = self.elastic_lifecycle.checkpoint_process_group if self.elastic_lifecycle is not None else None
        if (needs_codec and not offloads) or has_lazy_adam_state(path, metadata, base):
            # The normal PyTorch template takes a synthetic step on a fresh
            # optimizer. A sparse checkpoint must supply its own slot inventory.
            optimizer_checkpoint = OptimizerCheckpoint.read(
                path,
                model,
                base,
                metadata=metadata,
                offloads=offloads,
                process_group=group,
                storage_reader=storage_reader,
            )

        # A metadata-built template owns final optimizer placement. Native CPU
        # offload stages its own tensors only on the original loader path.
        app_state = AppState(
            model,
            base if optimizer_checkpoint is not None else restore_optimizers,
            scheduler,
            progress,
            self.additional_state,
            optimizer_checkpoint=optimizer_checkpoint,
            loading=True,
        )
        state_dict = {"app": app_state}
        source = {"storage_reader": storage_reader} if storage_reader is not None else {"checkpoint_id": path}
        dcp_load(state_dict=state_dict, process_group=group, **source)
        if self.skip_optimizer and scheduler is not None:
            # PyTorch restores the scheduler cursor but leaves the new optimizer at
            # its construction-time LR. Its very next update must use the saved LR.
            for group, lr in zip(scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True):
                group["lr"] = lr

        # Load the dataloader
        if dataloader is not None:
            dataloader_path = path / "dataloader" / f"rank_{self.world.rank}.pt"
            if not dataloader_path.exists():
                self.logger.warning(
                    f"Did not find local dataloader checkpoint at path {dataloader_path}. This might be because you tried restarting the trainer with a different world size. Falling back to using the master rank's dataloader checkpoint. Note, that this may cause training inconsistencies."
                )
                dataloader_path = path / "dataloader" / "rank_0.pt"
                if not dataloader_path.exists():
                    raise RuntimeError(
                        f"Couldn't fallback to using the master rank's dataloader checkpoint, because dataloder checkpoint was not found at path {dataloader_path}. Cannot resume training."
                    )
            dataloader.load_state_dict(torch.load(dataloader_path, weights_only=False))

        self.logger.debug(f"Training checkpoint loaded in {time.perf_counter() - start_time:.2f} seconds")
        if storage_reader is not None:
            return app_state

    def load(
        self,
        step: int,
        model: nn.Module,
        optimizers: list[Optimizer],
        scheduler: LRScheduler | None,
        progress: Progress | None,
        dataloader: StatefulDataLoader | None = None,
    ) -> None:
        """Load the trainer checkpoint for a given step (in-place)."""
        ckpt_path = self.get_ckpt_path(step)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
        self.load_from_path(ckpt_path, model, optimizers, scheduler, progress, dataloader)

    def save(
        self,
        step: int,
        model: nn.Module,
        optimizers: list[Optimizer],
        scheduler: LRScheduler,
        progress: Progress,
        dataloader: StatefulDataLoader | None = None,
        *,
        portable_weights: tuple["WeightCheckpointManager", PreTrainedTokenizer] | None = None,
    ) -> None:
        """Save DCP and, if paired, publish this step's portable weights after its DCP proof."""
        ckpt_path = self.get_ckpt_path(step)
        # Master-only mkdir + barrier: concurrent mkdir from every rank can
        # re-raise FileExistsError on a parallel FS (see save_to_path).
        if self.world.is_master:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.distributed.barrier()

        paired = nullcontext()
        if portable_weights is not None:
            weights, tokenizer = portable_weights
            if self.elastic_lifecycle is None or weights.elastic_lifecycle is not self.elastic_lifecycle:
                raise ValueError("Paired checkpoints must belong to the same elastic trainer")
            weight_path = weights.get_step_path(step).resolve()
            dcp_path = ckpt_path.resolve()
            if weight_path.is_relative_to(dcp_path) or dcp_path.is_relative_to(weight_path):
                raise ValueError("Paired checkpoint output directories must be disjoint")
            paired = weights.paired_save(step, model, tokenizer)
        with paired as prepare_write, checkpoint_snapshots(self.additional_state):
            self.save_to_path(
                ckpt_path, model, optimizers, scheduler, progress, dataloader, prepare_local_write=prepare_write
            )
            bisect.insort(self.ckpt_steps, step)

    def maybe_clean(self, *, stable_only: bool = False, retire: Callable[[Path], None] | None = None) -> None:
        """Delete ordinary checkpoints; enabled ownership/reader pins are managed separately."""
        if self.elastic_lifecycle is not None or self.owner_pin_aware_gc:
            # Enabled retention is governed by owner manifests and reader/fallback pins.
            return
        if self.config.keep_last is None and self.config.keep_interval is None:
            return

        # Get all the checkpoint steps to delete
        assert list(self.ckpt_steps) == sorted(self.ckpt_steps)

        steps = self.ckpt_steps
        if stable_only:
            steps = [s for s in steps if (get_step_path(self.ckpt_dir, s) / "STABLE").is_file()]
        # Determine which steps to keep
        steps_to_keep = set()

        # Keep the most recent keep_last steps
        if self.config.keep_last is not None:
            steps_to_keep.update(steps[-self.config.keep_last :])

        # Keep steps at keep_interval intervals
        if self.config.keep_interval is not None:
            for step in steps:
                if step % self.config.keep_interval == 0:
                    steps_to_keep.add(step)

        # Delete steps not in steps_to_keep (only master rank deletes to avoid race condition)
        ckpt_steps_to_delete = set(steps) - steps_to_keep
        if self.world.is_master:
            for ckpt_step in ckpt_steps_to_delete:
                trainer_ckpt_path = self.get_ckpt_path(ckpt_step)
                ckpt_path = trainer_ckpt_path.parent
                if ckpt_path.exists():
                    self.logger.debug(f"Removing past checkpoint for step {ckpt_step} ({ckpt_path})")
                    if retire is None:
                        _try_rmtree(ckpt_path, self.logger)
                    else:
                        retire(ckpt_path)

        # Update checkpoint steps
        self.ckpt_steps = [step for step in self.ckpt_steps if step not in ckpt_steps_to_delete]


class WeightCheckpointManager:
    """Utility class to save HF-compatible weight checkpoints."""

    def __init__(
        self,
        output_dir: Path,
        config: WeightCheckpointConfig,
        lora_config: LoRAConfig | None = None,
        save_async: bool = False,
        keep_last: int | None = None,
        keep_interval: int | None = None,
        resume_step: int | None = None,
    ):
        self.weights_dir = get_weights_dir(output_dir)
        self.config = config
        self.elastic_lifecycle: "TrainerLifecycle | None" = None
        self.lora_config = lora_config
        self.logger = get_logger()
        self.world = get_world()
        if self.world.is_master:
            all_steps = get_all_ckpt_steps(self.weights_dir)
            if resume_step is not None and resume_step >= 0:
                self.ckpt_steps = [s for s in all_steps if s <= resume_step]
            else:
                self.ckpt_steps = all_steps
        else:
            self.ckpt_steps = []
        self.keep_last = keep_last
        self.keep_interval = keep_interval

    def get_step_path(self, step: int) -> Path:
        """Get the path to write the weight checkpoint for a given step."""
        return get_step_path(self.weights_dir, step)

    def mark_stable(self, step: int) -> None:
        """Write STABLE file to indicate weight checkpoint is complete."""
        if self.world.is_master:
            step_path = self.get_step_path(step)
            (step_path / "STABLE").touch()

    def get_run_adapter_state_dict(self) -> dict[str, Tensor]:
        lora_state_dict = {
            f"base_model.model.{key}": (value.full_tensor() if isinstance(value, DTensor) else value).to(
                "cpu", non_blocking=False
            )
            for key, value in get_multi_run_manager().get_state_dict_for_run(0).items()
        }

        if not lora_state_dict:
            raise ValueError("The LoRA state dict is empty. Something went wrong.")

        return lora_state_dict

    def save_to_path(
        self,
        path: Path,
        state_dict: dict[str, Tensor],
        lora_state_dict: dict[str, Tensor] | None,
        model,
        tokenizer: PreTrainedTokenizer,
    ):
        """Save HF-compatible weight checkpoint to a given path."""
        if self.world.is_master:
            path.mkdir(parents=True, exist_ok=True)
            start_time = time.perf_counter()

            self.logger.debug(f"Saving weight checkpoint to {path}")
            # Suppress torch.distributed warnings during checkpoint saving
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning, module="torch.distributed")
                warnings.filterwarnings("ignore", category=UserWarning, module="torch.distributed.*")

                # Save weights
                save_state_dict(state_dict, path, self.config.save_format, self.config.save_sharded)

                # Save model config, generation arguments and tokenizer
                model.config.save_pretrained(path)
                if model.generation_config:
                    # training sets use_cache=False which can conflict with
                    # cache_implementation — save with use_cache=True without
                    # mutating the model's config
                    from copy import deepcopy

                    gen_config = deepcopy(model.generation_config)
                    gen_config.use_cache = True
                    gen_config.save_pretrained(path)
                tokenizer.save_pretrained(path)

            if lora_state_dict is not None:
                adapter_path = path / "lora_adapters"
                adapter_path.mkdir(parents=True, exist_ok=True)
                save_state_dict(
                    lora_state_dict, adapter_path, self.config.save_format, save_sharded=False, adapter=True
                )
                if self.lora_config:
                    save_lora_config(
                        model,
                        adapter_path,
                        rank=self.lora_config.rank,
                        alpha=self.lora_config.alpha,
                        dropout=self.lora_config.dropout,
                    )
            self.logger.debug(f"Saved weight checkpoint to {path} in {time.perf_counter() - start_time:.2f} seconds")

    def save(
        self,
        step: int,
        model: nn.Module,
        tokenizer: PreTrainedTokenizer,
    ):
        """Save a HF-compatible weight-only checkpoint for a given step."""
        if self.world.is_master:
            self.get_step_path(step).mkdir(parents=True, exist_ok=True)
        torch.distributed.barrier()
        write = self._prepare_write(step, model, tokenizer)
        write()
        self._finish_save(step)

    @contextmanager
    def paired_save(self, step: int, model: nn.Module, tokenizer: PreTrainedTokenizer):
        """Own a fresh HF destination until the companion DCP proof commits."""
        path = self.get_step_path(step)
        self.elastic_lifecycle._master_action(lambda: path.mkdir(parents=True, exist_ok=False))
        try:
            yield partial(self._prepare_write, step, model, tokenizer)
        except Exception:
            if self.world.is_master:
                _try_rmtree(path, self.logger)
            raise
        self._finish_save(step)

    def _prepare_write(self, step: int, model: nn.Module, tokenizer: PreTrainedTokenizer) -> Callable[[], None]:
        """Gather all distributed state and return the purely local HF write."""
        step_path = self.get_step_path(step)
        # Gather all weights on master rank
        self.logger.debug("Gathering weights on master rank for weight checkpoint")
        start_time = time.perf_counter()
        state_dict = gather_weights_on_master(model, self.world.is_master, dtype=torch.bfloat16)
        self.logger.debug(f"Gathered weights on master rank in {time.perf_counter() - start_time:.2f} seconds")

        # Remove tied weight keys to match original model format
        if getattr(model.config, "tie_word_embeddings", False):
            for key in getattr(model, "_tied_weights_keys", []):
                state_dict.pop(key, None)

        if has_lora_layers(model) and self.config.save_adapter_separately:
            self.logger.debug("Getting run adapter state dict for weight checkpoint")
            start_time = time.perf_counter()
            lora_state_dict = self.get_run_adapter_state_dict()
            self.logger.debug(f"Got run adapter state dict in {time.perf_counter() - start_time:.2f} seconds")
        else:
            lora_state_dict = None

        # Convert to HF hub format if needed
        if isinstance(model, PreTrainedModelPrimeRL) and model.is_prime_state_dict(state_dict):
            self.logger.debug("Converting PrimeRL format to HF format for weight checkpoint")
            start_time = time.perf_counter()
            model.convert_to_hf(state_dict)
            self.logger.debug(
                f"Converted PrimeRL format to HF format in {time.perf_counter() - start_time:.2f} seconds"
            )
        else:
            from transformers.core_model_loading import revert_weight_conversion

            self.logger.debug("Reverting transformers internal format to HF hub format for weight checkpoint")
            start_time = time.perf_counter()
            state_dict = revert_weight_conversion(model, state_dict)
            self.logger.debug(f"Reverted to HF hub format in {time.perf_counter() - start_time:.2f} seconds")

        # Save weight checkpoint on master rank
        return partial(self.save_to_path, step_path, state_dict, lora_state_dict, model, tokenizer)

    def _finish_save(self, step: int) -> None:
        if self.elastic_lifecycle is not None:
            self.elastic_lifecycle.certify_weight_checkpoint(
                self.get_step_path(step), step, mark_stable=partial(self.mark_stable, step)
            )
        else:
            self.mark_stable(step)
        bisect.insort(self.ckpt_steps, step)

    def maybe_clean(self) -> None:
        """Delete ordinary weight checkpoints; never bypass enabled reader/fallback pins."""
        if self.elastic_lifecycle is not None:
            return
        if self.keep_last is None and self.keep_interval is None:
            return

        # Get all the checkpoint steps to delete
        assert list(self.ckpt_steps) == sorted(self.ckpt_steps)

        # Determine which steps to keep
        steps_to_keep = set()

        # Keep the most recent keep_last steps
        if self.keep_last is not None:
            steps_to_keep.update(self.ckpt_steps[-self.keep_last :])

        # Keep steps at keep_interval intervals
        if self.keep_interval is not None:
            for step in self.ckpt_steps:
                if step % self.keep_interval == 0:
                    steps_to_keep.add(step)

        # Delete steps not in steps_to_keep (only master rank deletes to avoid race condition)
        ckpt_steps_to_delete = [step for step in self.ckpt_steps if step not in steps_to_keep]
        if self.world.is_master:
            for ckpt_step in ckpt_steps_to_delete:
                ckpt_path = self.get_step_path(ckpt_step)
                if ckpt_path.exists():
                    self.logger.debug(f"Removing past checkpoint for step {ckpt_step} ({ckpt_path})")
                    _try_rmtree(ckpt_path, self.logger)

        # Update checkpoint steps
        self.ckpt_steps = [step for step in self.ckpt_steps if step in steps_to_keep]


def setup_ckpt_managers(
    output_dir: Path, ckpt_config: CheckpointConfig | None, lora_config: LoRAConfig | None = None
) -> tuple[CheckpointManager | None, WeightCheckpointManager | None]:
    if ckpt_config is None:
        return None, None
    ckpt_output_dir = ckpt_config.output_dir or output_dir
    ckpt_manager = CheckpointManager(ckpt_output_dir, ckpt_config)
    if ckpt_config.weights and not ckpt_config.skip_gather_master_weights:
        weight_ckpt_manager = WeightCheckpointManager(
            ckpt_output_dir,
            ckpt_config.weights,
            lora_config=lora_config,
            keep_last=ckpt_config.keep_last,
            keep_interval=ckpt_config.keep_interval,
            resume_step=ckpt_config.resume_step,
        )
    else:
        weight_ckpt_manager = None
    return ckpt_manager, weight_ckpt_manager
