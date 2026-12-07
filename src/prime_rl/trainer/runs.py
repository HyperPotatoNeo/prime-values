import os
import pickle
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import tomli
import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d

from prime_rl.configs.trainer import LoRAConfig
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import (
    adapter_checkpoint_lock,
    discovery_error_header,
    get_all_ckpt_steps,
    get_committed_adapter_steps,
    write_shared_checkpoint_file,
)

if TYPE_CHECKING:
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.trainer.models.layers.lora import MultiLoRALinear


@dataclass(frozen=True)
class AdapterAdmission:
    steps: tuple[int, ...]
    staging_id: str
    control_revision: tuple[int, int, int] | None


def control_revision(path: Path):
    stat = path.stat()
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


@dataclass
class Progress:
    step: int = 1
    total_tokens: int = 0
    total_samples: int = 0
    binary_prefix_policy: str | None = None
    judge_prefix_sharing: bool | None = None

    def resolve_judge_prefix_sharing(self, request, *, restored: bool) -> bool:
        if type(request) is bool:
            enabled = request
        elif restored:
            enabled = self.judge_prefix_sharing is True
        else:
            enabled = request == "auto"
        # Omission is the historical dense policy. Persist only enrollment,
        # independently of whether this allocation has qualifying hardware.
        self.judge_prefix_sharing = True if enabled else None
        return enabled

    def checkpoint_fields(self):
        fields = asdict(self)
        if self.binary_prefix_policy is None:
            fields.pop("binary_prefix_policy")
        if self.judge_prefix_sharing is None:
            fields.pop("judge_prefix_sharing")
        return fields

    def bind_checkpoint_fields(self, metadata):
        # DCP loads only fields in its destination template. Historical progress contains three counters.
        self.binary_prefix_policy = (
            "qualified" if "app.progress.binary_prefix_policy" in metadata.state_dict_metadata else None
        )
        self.judge_prefix_sharing = (
            True if "app.progress.judge_prefix_sharing" in metadata.state_dict_metadata else None
        )


class MultiRunManager:
    """This class stores information about the runs in the system."""

    # =========================================================================
    # Initialization
    # =========================================================================

    def __init__(self, output_dir: Path, max_runs: int, device: torch.device = torch.device("cpu")):
        self.output_dir = output_dir
        self.max_runs = max_runs
        self.logger = get_logger()

        self.idx_2_id: dict[int, str] = {}
        self.id_2_idx: dict[str, int] = {}
        self.unused_idxs = {i for i in range(self.max_runs)}

        self.progress: dict[int, Progress] = {}
        self.config: dict[int, "OrchestratorConfig"] = {}
        self.ready_to_update = [False] * max_runs

        self._creation_hooks: list[Callable[[int, str], None]] = []
        self._deletion_hooks: list[Callable[[int, str], None]] = []
        self._discovered_hooks: list[Callable[[int, str, "OrchestratorConfig"], None]] = []
        self._forgotten_hooks: list[Callable[[int, str], None]] = []
        self._config_validation_hooks: list[Callable[["OrchestratorConfig"], tuple[bool, str]]] = []

        # We use the store to keep other ranks in sync with master
        self.store = c10d._get_default_store()
        self.world = get_world()
        # Track id_2_idx state at last synchronize_state to calculate diffs
        self._last_synced_id_2_idx: dict[str, int] = {}
        self.adapter_admissions: dict[int, AdapterAdmission] = {}
        self._checkpoint_leases = {}  # master-only advisory leases for admitted checkpointed adapters

        # Store modules with their FQN prefixes for parameter management
        self._modules: list[tuple[str, "MultiLoRALinear"]] = []

        # Optional conversion applied to adapter state dicts (e.g. PrimeRL -> HF key rename)
        self._adapter_state_dict_converter: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None
        self.elastic_lifecycle = None

        # Initialize lora globals on device so runs.* ARE the global tensors
        from prime_rl.trainer.models.layers.lora import (
            get_lora_num_tokens,
            get_multilora_scaling,
            set_lora_num_tokens,
            set_multilora_scaling,
        )

        # We first set to None so we dont check the shape
        # Might be better to not have the check at all but this will do for now
        set_lora_num_tokens(None, reset_reference=True)
        set_multilora_scaling(None, reset_reference=True)

        set_lora_num_tokens(torch.zeros(max_runs, dtype=torch.int32, device=device), reset_reference=True)
        self.lora_num_tokens = get_lora_num_tokens()

        set_multilora_scaling(
            torch.ones(max_runs, dtype=torch.bfloat16, device=device) * 1000_000.0, reset_reference=True
        )
        self.scaling_factors = get_multilora_scaling()

    # =========================================================================
    # Hook Registration
    # =========================================================================

    def register_creation_hook(self, hook: Callable[[int, str], None]) -> None:
        """Register a hook to be called when a new run is created.

        Args:
            hook: A callable that takes (idx: int, run_id: str) as arguments.
                  Called on all ranks when a new run is added to the system.
        """
        self._creation_hooks.append(hook)

    def register_deletion_hook(self, hook: Callable[[int, str], None]) -> None:
        """Register a hook to be called when a run is deleted.

        Args:
            hook: A callable that takes (idx: int, run_id: str) as arguments.
                  Called on all ranks when a run is removed from the system.
        """
        self._deletion_hooks.append(hook)

    def register_discovered_hook(self, hook: Callable[[int, str, "OrchestratorConfig"], None]) -> None:
        """Register a hook to be called when a new run is discovered (master only).

        Args:
            hook: A callable that takes (idx: int, run_id: str, config: OrchestratorConfig).
                  Called only on master rank in discover_runs() when a new run is found.
        """
        if not self.world.is_master:
            raise RuntimeError("register_discovered_hook() must only be called on the master rank")
        self._discovered_hooks.append(hook)

    def register_forgotten_hook(self, hook: Callable[[int, str], None]) -> None:
        """Register a hook to be called when a run is forgotten/removed (master only).

        Args:
            hook: A callable that takes (idx: int, run_id: str).
                  Called only on master rank in discover_runs() when a run is removed.
        """
        if not self.world.is_master:
            raise RuntimeError("register_forgotten_hook() must only be called on the master rank")
        self._forgotten_hooks.append(hook)

    def register_config_validation_hook(self, hook: Callable[["OrchestratorConfig"], tuple[bool, str]]) -> None:
        """Register a hook to validate orchestrator config when a run is created.

        Args:
            hook: A callable that takes (config: OrchestratorConfig) and returns
                  (is_valid: bool, error_message: str). Error message is used when invalid.
        """
        if not self.world.is_master:
            raise RuntimeError("register_config_validation_hook() must only be called on the master rank")
        self._config_validation_hooks.append(hook)

    # =========================================================================
    # Module Registration and Parameter Management
    # =========================================================================

    def register_adapter_state_dict_converter(
        self, converter: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]
    ) -> None:
        """Register a converter applied in-place to adapter state dicts (e.g. model.convert_adapter_to_hf)."""
        self._adapter_state_dict_converter = converter

    def register_module(self, prefix: str, module: "MultiLoRALinear") -> None:
        """Register a MultiLoRALinear module with its FQN prefix.

        This allows MultiRunManager to manage parameter access, reset, and state dict slicing
        for multi-adapter LoRA modules.

        Args:
            prefix: The module's fully qualified name in the model
                   (e.g., "model.layers.0.self_attn.q_proj")
            module: The MultiLoRALinear module to register
        """
        self._modules.append((prefix, module))

    def get_named_parameters_for_run(self, idx: int) -> list[tuple[str, torch.nn.Parameter]]:
        """Get named parameters for a specific run index.

        Args:
            idx: The run index to get parameters for

        Returns:
            List of (name, parameter) tuples for the specified run index
        """
        params = []
        for prefix, module in self._modules:
            for name, param in module.named_parameters_for_adapter(idx):
                params.append((f"{prefix}.{name}.weight", param))
        return params

    def get_state_dict_for_run(self, idx: int) -> dict[str, torch.Tensor]:
        """Get state dict for a specific run index.

        Args:
            idx: The run index to get state dict for

        Returns:
            State dict for the specified run index
        """
        state_dict = {}
        for prefix, module in self._modules:
            # Check if module has a custom state_dict_for_adapter method (e.g., MoE modules)
            # which returns vLLM-compatible per-expert format
            if hasattr(module, "state_dict_for_adapter"):
                for name, tensor in module.state_dict_for_adapter(idx).items():
                    state_dict[f"{prefix}.{name}"] = tensor.detach()
            else:
                # Default: use named_parameters_for_adapter
                for name, param in module.named_parameters_for_adapter(idx):
                    state_dict[f"{prefix}.{name}.weight"] = param.detach()

        if self._adapter_state_dict_converter is not None:
            state_dict = self._adapter_state_dict_converter(state_dict)
        return state_dict

    def reset_run_parameters(self, idx: int) -> None:
        """Reset parameters for a specific run index.

        Called when a new run is created to initialize fresh adapter weights.

        Args:
            idx: The run index to reset parameters for
        """
        for _, module in self._modules:
            module.reset_parameters(idx)

    # =========================================================================
    # Config Loading
    # =========================================================================

    def get_orchestrator_config(self, run_id: str) -> Optional["OrchestratorConfig"]:
        """Load and validate orchestrator config for a run.

        Returns None if config doesn't exist, fails to parse, or fails validation.
        Writes error to config dir for orchestrator to consume.
        """
        if self.elastic_lifecycle is not None:
            idx = self.id_2_idx.get(run_id)
            return self.config.get(idx)
        config_path = self.output_dir / run_id / "control" / "orch.toml"
        config_dir = config_path.parent
        error_path = config_dir / "config_validation_error.txt"

        if not config_path.exists():
            self.logger.error(f"Run {run_id}: No orchestrator config found at {config_path}")
            return None

        discovery = None

        def reject(reason: str) -> None:
            if discovery is None:
                self.logger.error(f"Run {run_id}: {reason}")
                return
            try:
                if config_path.read_bytes() != discovery:
                    return
                diagnostic = f"{discovery_error_header(discovery)}\n{reason}".encode()
                if error_path.is_file() and error_path.read_bytes() == diagnostic:
                    return
                write_shared_checkpoint_file(error_path, diagnostic)
            except FileNotFoundError:
                return  # The tenant was removed during validation.
            self.logger.error(f"Run {run_id}: {reason}")

        try:
            with open(config_path, "rb") as f:
                source = os.fstat(f.fileno())
                discovery = f.read()
            config_dict = tomli.loads(discovery.decode())

            from prime_rl.configs.orchestrator import OrchestratorConfig

            config = OrchestratorConfig(**config_dict)
        except Exception as e:
            reject(f"Error parsing orchestrator config:\n{e}\n")
            return None

        if config.ckpt is not None and (self.max_runs > 1) != (config.ckpt.attempt_id is not None):
            reason = (
                "Shared adapter checkpoints require a matching orchestrator with ckpt.shared_adapter = true. "
                "Restart this producer with the current runtime."
                if self.max_runs > 1
                else "This single-run trainer requires ordinary checkpoints. Set ckpt.shared_adapter = false "
                "and use a run directory with ordinary checkpoint history."
            )
            reject(reason)
            return None

        # Run registered validation hooks
        for hook in self._config_validation_hooks:
            try:
                is_valid, error_message = hook(config)
            except Exception as e:
                hook_name = getattr(hook, "__name__", type(hook).__name__)
                is_valid = False
                error_message = f"Validation hook {hook_name} crashed: {e}"
            if not is_valid:
                reject(f"{error_message}\n")
                return None

        # Config is valid, remove any stale error file
        if error_path.exists() and os.path.samestat(source, config_path.stat()):
            error_path.unlink(missing_ok=True)

        return config

    def bind_elastic_run(self, lifecycle) -> None:
        """Bind one retained orchestrator before checkpoint load; never rediscover/reset it."""
        if self.max_runs != 1 or self.id_2_idx:
            raise ValueError("Elastic binding requires one previously unbound run")
        import json

        from prime_rl.configs.orchestrator import OrchestratorConfig

        path = lifecycle.context.path("orchestrator_config")
        if path.suffix == ".json":
            with path.open() as handle:
                config = OrchestratorConfig(**json.load(handle))
        else:
            with path.open("rb") as handle:
                config = OrchestratorConfig(**tomli.load(handle))
        for hook in self._config_validation_hooks:
            valid, reason = hook(config)
            if not valid:
                raise ValueError(f"Elastic orchestrator binding rejected: {reason}")
        self.elastic_lifecycle = lifecycle
        self._create_run_data("run_default", 0, config)
        self.progress[0].step = lifecycle.completed_step + 1
        self._create_run_hooks(0, "run_default")
        for hook in self._discovered_hooks:
            hook(0, "run_default", config)
        self._last_synced_id_2_idx = dict(self.id_2_idx)

    # =========================================================================
    # Internal Run Data Helpers
    # =========================================================================

    def _create_run_data(self, new_run: str, new_id: int, config: "OrchestratorConfig") -> None:
        """Update data structures for a new run (no hooks or param reset)."""
        self.id_2_idx[new_run] = new_id
        self.unused_idxs.remove(new_id)
        self.idx_2_id[new_id] = new_run

        # Set progress based on resume_step config (match orchestrator behavior)
        self.progress[new_id] = Progress()
        # ``step_S`` means step S finished; resume continues at S+1.
        if config.ckpt is None or config.ckpt.resume_step is None:
            self.progress[new_id].step = 1
        elif config.ckpt.resume_step == -1:
            ckpt_dir = self.get_run_dir(new_id) / "checkpoints"
            # Shared adapter checkpoints also require the matching orchestrator cursor.
            # In single-run, only the orchestrator writes checkpoints here (trainer has its own dir), so no STABLE exists.
            steps = get_committed_adapter_steps(ckpt_dir) if self.max_runs > 1 else get_all_ckpt_steps(ckpt_dir)
            self.progress[new_id].step = max(steps) + 1 if steps else 1
        else:
            self.progress[new_id].step = config.ckpt.resume_step + 1

        # Store the parsed config
        self.config[new_id] = config

    def _delete_run_data(self, deleted_run: str, deleted_idx: int) -> None:
        """Update data structures for a deleted run (internal cleanup only, no hooks)."""
        self.adapter_admissions.pop(deleted_idx, None)
        lease = self._checkpoint_leases.pop(deleted_run, None)
        if lease is not None:
            lease.close()
        self.ready_to_update[deleted_idx] = False
        del self.progress[deleted_idx]
        if deleted_idx in self.config:
            del self.config[deleted_idx]

        # A big value might help make it error loudly
        self.scaling_factors[deleted_idx] = 1000_000.0

        # Process mappings
        self.unused_idxs.add(deleted_idx)
        del self.idx_2_id[deleted_idx]
        del self.id_2_idx[deleted_run]

    def _create_run_hooks(self, new_id: int, new_run: str, *, reset_parameters=True) -> None:
        """Reset parameters and call creation hooks for a run."""
        if reset_parameters:
            self.reset_run_parameters(new_id)
        for hook in self._creation_hooks:
            hook(new_id, new_run)

    def _delete_run_hooks(self, deleted_idx: int, deleted_run: str) -> None:
        """Call deletion hooks for a run."""
        for hook in self._deletion_hooks:
            hook(deleted_idx, deleted_run)

    # =========================================================================
    # Run Discovery, Synchronization, and Eviction
    # =========================================================================

    def evict_run(self, idx: int, reason: str) -> None:
        """Evict a run by writing the reason to a file for the orchestrator to read.

        The orchestrator will error and surface this reason. The run will be
        ignored by future discover_runs() calls.
        Note that the run is not deleted on master until the next discover_runs() call.
        And not deleted on other ranks until the next synchronize_state() call.

        Args:
            idx: The run index to evict
            reason: The reason for eviction (will be shown to user)
        """
        if not self.world.is_master:
            raise RuntimeError("evict_run() must only be called on the master rank")

        if idx not in self.idx_2_id:
            self.logger.warning(f"Run index {idx} not found, cannot evict")
            return

        self._evict_run_id(self.idx_2_id[idx], reason)

    def _evict_run_id(self, run_id: str, reason: str) -> None:
        run_dir = self.output_dir / run_id
        config_dir = run_dir / "control"
        config_dir.mkdir(parents=True, exist_ok=True)

        write_shared_checkpoint_file(config_dir / "evicted.txt", reason.encode())

        self.logger.warning(f"Evicted run {run_id}: {reason}")

    def discover_runs(self) -> None:
        """Detect run changes and update data structures (master only). Must be followed by synchronize_state().

        Scans for new/deleted runs, calls forgotten/discovered hooks (master only),
        and updates internal data structures. Hooks and parameter resets for all ranks
        are deferred to synchronize_state().
        """
        if self.elastic_lifecycle is not None:
            return
        if not self.world.is_master:
            raise RuntimeError("discover_runs() must only be called on the master rank")
        try:
            run_ids = {p.name for p in self.output_dir.iterdir() if p.name.startswith("run_") and p.is_dir()}
            evicted_runs = {
                run_id for run_id in run_ids if (self.output_dir / run_id / "control" / "evicted.txt").exists()
            }
        except OSError as error:
            self.logger.warning(f"Retrying run discovery: {error}")
            return
        # Older or incompatible producers do not participate in the lease protocol.
        # Detect replacement of their discovery file before receiving another batch.
        for run_id in self._checkpoint_leases.keys() & (run_ids - evicted_runs):
            binding = self.adapter_admissions[self.id_2_idx[run_id]].control_revision
            if binding is None:
                continue
            try:
                current = control_revision(self.output_dir / run_id / "control/orch.toml")
            except OSError as error:
                self.logger.warning(f"Cannot verify adapter discovery for {run_id}: {error}")
                continue
            if binding != current:
                try:
                    self._evict_run_id(
                        run_id,
                        "An active adapter's orchestrator configuration was replaced. Stop this tenant and resume its last joint STABLE checkpoint in a fresh run_<id>.",
                    )
                except OSError as error:
                    self.logger.error(f"Could not persist the eviction for {run_id}: {error}")
                evicted_runs.add(run_id)
        run_ids = run_ids - evicted_runs

        deleted_runs = self.id_2_idx.keys() - run_ids
        new_runs = run_ids - self.id_2_idx.keys()

        for deleted_run in deleted_runs:
            deleted_idx = self.id_2_idx[deleted_run]
            # Call forgotten hooks (master only) before cleanup
            for hook in self._forgotten_hooks:
                hook(deleted_idx, deleted_run)
            self._delete_run_data(deleted_run, deleted_idx)

        for new_run in new_runs:
            try:
                new_id = next(iter(self.unused_idxs))

                path = self.output_dir / new_run / "control/orch.toml"
                revision = control_revision(path) if self.max_runs > 1 and path.is_file() else None
                config = self.get_orchestrator_config(new_run)
                if config is None:
                    continue

                if self.max_runs > 1 and config.ckpt is not None:
                    from prime_rl.trainer.multi_ckpt import admit_adapter_checkpoint

                    try:
                        lease, admission = admit_adapter_checkpoint(
                            self.output_dir / new_run,
                            config.ckpt,
                            self.world.world_size,
                            dict(self.get_named_parameters_for_run(new_id)),
                            revision,
                        )
                        self._checkpoint_leases[new_run] = lease
                        self.adapter_admissions[new_id] = admission
                    except OSError as error:
                        self.logger.warning(f"Retrying checkpoint discovery for {new_run}: {error}")
                        continue
                    except ValueError as error:
                        # Record this tenant's rejection before the packer sees its slot.
                        with adapter_checkpoint_lock(self.output_dir / new_run, read_only=True):
                            if revision is None or control_revision(path) == revision:
                                self._evict_run_id(new_run, str(error))
                        continue
                self._create_run_data(new_run, new_id, config)
                # Call discovered hooks (master only) after data setup
                for hook in self._discovered_hooks:
                    hook(new_id, new_run, config)
            except OSError as error:
                self.logger.warning(f"Retrying discovery for {new_run}: {error}")
            except StopIteration:
                continue

    def synchronize_state(self) -> None:
        """Sync run state across ranks and execute hooks.

        Master calculates what changed since last sync using _last_synced_id_2_idx.
        This matches what non-master ranks will calculate as new/deleted runs.
        All ranks then execute hooks and parameter resets together.
        """

        if self.world.is_master:
            # Include configs for new runs so non-master ranks have them
            new_runs = self.id_2_idx.keys() - self._last_synced_id_2_idx.keys()
            new_configs = {new_run: self.config[self.id_2_idx[new_run]] for new_run in new_runs}

            sync_data = {
                "id_2_idx": self.id_2_idx,
                "ready_to_update": self.ready_to_update,
                "scaling_factors": self.scaling_factors.cpu(),
                "new_configs": new_configs,
                "new_admissions": {
                    self.id_2_idx[run]: self.adapter_admissions[self.id_2_idx[run]]
                    for run in new_runs
                    if self.id_2_idx[run] in self.adapter_admissions
                },
                "progress": self.progress,
            }
            self.store.set("runs", pickle.dumps(sync_data))
        dist.barrier()

        if self.world.is_master:
            # Calculate changes since last sync (this is what other ranks will see)
            new_runs = self.id_2_idx.keys() - self._last_synced_id_2_idx.keys()
            deleted_runs = self._last_synced_id_2_idx.keys() - self.id_2_idx.keys()
            # Capture deleted indices from last synced state (already removed from id_2_idx)
            deleted_run_idxs = {run: self._last_synced_id_2_idx[run] for run in deleted_runs}
        else:
            sync_data: dict = pickle.loads(self.store.get("runs"))
            new_id_2_idx: dict[str, int] = sync_data["id_2_idx"]
            new_configs: dict[str, "OrchestratorConfig"] = sync_data["new_configs"]
            master_progress: dict[int, Progress] = sync_data["progress"]

            new_runs = new_id_2_idx.keys() - self.id_2_idx.keys()
            deleted_runs = self.id_2_idx.keys() - new_id_2_idx.keys()
            # Capture deleted indices before removing from id_2_idx
            deleted_run_idxs = {run: self.id_2_idx[run] for run in deleted_runs}

            # Other ranks catch up with master's data state
            for deleted_run in deleted_runs:
                deleted_idx = deleted_run_idxs[deleted_run]
                self._delete_run_data(deleted_run, deleted_idx)

            self.adapter_admissions.update(sync_data["new_admissions"])
            for new_run in new_runs:
                new_id = new_id_2_idx[new_run]
                self._create_run_data(new_run, new_id, new_configs[new_run])

            # A deleted slot may already have been reused and packed on master.
            self.ready_to_update = sync_data["ready_to_update"]
            self.scaling_factors.copy_(sync_data["scaling_factors"])
            self.progress = master_progress

        # Call deletion hooks on all ranks
        for deleted_run in deleted_runs:
            deleted_idx = deleted_run_idxs[deleted_run]
            self._delete_run_hooks(deleted_idx, deleted_run)

        for new_run in sorted(new_runs):
            new_id = self.id_2_idx[new_run]
            self._create_run_hooks(new_id, new_run)

        # Update last synced state for master
        if self.world.is_master:
            self._last_synced_id_2_idx = self.id_2_idx.copy()

    # =========================================================================
    # Properties and Accessors
    # =========================================================================

    @property
    def used_idxs(self):
        return sorted(self.idx_2_id.keys())

    @property
    def ready_to_update_idxs(self):
        return [idx for idx, ready in enumerate(self.ready_to_update) if ready]

    def run_dirs(self) -> list[Path]:
        return [self.output_dir / run_id for run_id in self.id_2_idx.keys()]

    def get_run_dir(self, idx: int) -> Path:
        return self.output_dir / self.idx_2_id[idx]

    def __repr__(self):
        return f"MultiRunManager(max={self.max_runs})[{self.idx_2_id.keys()}]"


# Singleton instance of MultiRunManager
_MULTI_RUN_MANAGER: MultiRunManager | None = None


@contextmanager
def isolated_multi_run_manager():
    """Release temporary validation models and restore the caller's run manager on exit."""
    global _MULTI_RUN_MANAGER
    previous = _MULTI_RUN_MANAGER
    try:
        yield
    finally:
        _MULTI_RUN_MANAGER = previous


def get_multi_run_manager() -> MultiRunManager:
    """Returns the MultiRunManager singleton. Must be initialized first via setup_multi_run_manager()."""
    global _MULTI_RUN_MANAGER
    if _MULTI_RUN_MANAGER is None:
        raise RuntimeError("MultiRunManager not initialized. Please call `setup_multi_run_manager` first.")
    return _MULTI_RUN_MANAGER


def setup_multi_run_manager(
    output_dir: Path, max_runs: int, device: torch.device, lora_config: LoRAConfig | None = None
) -> MultiRunManager:
    """Initialize the MultiRunManager singleton.

    Args:
        output_dir: Directory containing run outputs
        max_runs: Maximum number of concurrent runs
        device: Device for LoRA tensors
        lora_config: Optional trainer LoRA config. If provided, registers validation
            and scaling hooks for LoRA rank and alpha.

    Returns:
        The initialized MultiRunManager instance.
    """
    global _MULTI_RUN_MANAGER
    _MULTI_RUN_MANAGER = MultiRunManager(output_dir, max_runs, device)

    # Register validation and scaling hooks for LoRA
    if lora_config is not None and _MULTI_RUN_MANAGER.world.is_master:
        trainer_lora = lora_config

        def validate_lora_rank(orch_config: "OrchestratorConfig") -> tuple[bool, str]:
            if orch_config.model.lora is None:
                return False, "orchestrator.model.lora is required when trainer is configured with LoRA"
            # Default to trainer's rank/alpha if not specified
            if orch_config.model.lora.rank is None:
                orch_config.model.lora.rank = trainer_lora.rank
            if orch_config.model.lora.alpha is None:
                orch_config.model.lora.alpha = trainer_lora.alpha
            if orch_config.model.lora.rank > trainer_lora.rank:
                return (
                    False,
                    f"orchestrator.model.lora.rank ({orch_config.model.lora.rank}) exceeds trainer max rank ({trainer_lora.rank})",
                )
            return True, ""

        def on_run_discovered(idx: int, run_id: str, orch_config: "OrchestratorConfig") -> None:
            _MULTI_RUN_MANAGER.scaling_factors[idx] = orch_config.model.lora.alpha / orch_config.model.lora.rank

        _MULTI_RUN_MANAGER.register_config_validation_hook(validate_lora_rank)
        _MULTI_RUN_MANAGER.register_discovered_hook(on_run_discovered)

    return _MULTI_RUN_MANAGER
