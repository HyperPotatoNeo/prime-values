"""Multi-run checkpointing for RL training.

MultiCheckpointManager owns per-run CheckpointManagers and AppStates,
each saving to its own run directory.
"""

import os
import shutil
import zipfile
from pathlib import Path
from pickle import UnpicklingError
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.stateful import Stateful

from prime_rl.configs.trainer import CheckpointConfig
from prime_rl.trainer.ckpt import CheckpointManager
from prime_rl.trainer.gradient_checkpoint import (
    UNRECORDED_CLIPPING,
    check_gradient_clipping_record,
    encode_gradient_clipping,
)
from prime_rl.trainer.runs import AdapterAdmission, Progress, control_revision, get_multi_run_manager
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import (
    adapter_checkpoint_lock,
    adapter_resume_step,
    archive_adapter_trainer_files,
    archive_pending_adapter_writes,
    check_checkpoint_attempt,
    get_committed_adapter_steps,
    guard_unmanaged_paths,
    open_adapter_lease,
    require_live_adapter_orchestrator,
    write_shared_checkpoint_file,
)

if TYPE_CHECKING:
    from prime_rl.trainer.optim import MultiLoRAOptimizer
    from prime_rl.trainer.scheduler import MultiLoRAScheduler


def validate_adapter_parameters(saved, current):
    if not isinstance(saved, dict) or saved.keys() != current.keys():
        raise ValueError("Saved adapter parameters differ from this run's parameters")
    for name, value in saved.items():
        if not isinstance(value, torch.Tensor) or value.shape != current[name].shape:
            raise ValueError(f"Saved adapter parameter {name} has an incompatible shape")


def validate_adapter_checkpoint(rank_file, current):
    """Check rank zero's tensor metadata before a tenant can enter a mixed batch."""
    try:
        state = torch.load(rank_file, weights_only=False, map_location="meta", mmap=zipfile.is_zipfile(rank_file))
        if not isinstance(state, dict) or not {"model", "optimizer", "scheduler"} <= state.keys():
            raise ValueError("Saved adapter lacks its model, optimizer or scheduler state")
        validate_adapter_parameters(state["model"], current)
    except (RuntimeError, EOFError, UnpicklingError, TypeError, AttributeError, KeyError, IndexError) as error:
        raise ValueError(f"Unreadable adapter checkpoint at {rank_file}: {error}") from error


def admit_adapter_checkpoint(run_dir: Path, config, world_size: int, parameters, revision=None):
    """Rank zero claims a tenant before any of its rows can enter the shared packer."""
    if config.attempt_id is None:
        raise ValueError(
            "Shared adapter checkpoints require a matching orchestrator and trainer. "
            "Restart the orchestrator with the current runtime and shared adapter checkpointing enabled."
        )
    guard_unmanaged_paths(run_dir)
    with adapter_checkpoint_lock(run_dir) as lock:
        if lock is None:
            raise BlockingIOError(f"Waiting for the shared orchestrator registration at {run_dir}")
        check_checkpoint_attempt(lock, config.attempt_id)
        if (run_dir / "control/evicted.txt").is_file():
            raise ValueError(f"Adapter tenant was evicted at {run_dir}")
        if revision is not None and control_revision(run_dir / "control/orch.toml") != revision:
            raise BlockingIOError(f"Orchestrator changed during admission at {run_dir}")
        require_live_adapter_orchestrator(run_dir)
        lease = open_adapter_lease(run_dir)
        try:
            lease.seek(0)
            if lease.read(33) == config.attempt_id.encode():
                raise ValueError(
                    "The previous shared trainer already admitted this live orchestrator. "
                    "Stop the producer and resume its last joint STABLE cut in a fresh run_<id>, "
                    "or stop both roles and clean the exchange for coordinated in-place recovery."
                )
            root = run_dir / "checkpoints"
            root.mkdir(exist_ok=True)
            steps = get_committed_adapter_steps(root)
            selector = config.resume_step
            step = adapter_resume_step(root, steps, -1 if selector is None else selector, world_size)
            if step is not None:
                if selector is None:
                    raise ValueError(
                        "Fresh adapter would reuse a committed checkpoint. Stop both roles and request "
                        "ckpt.resume_step = -1 for coordinated recovery, or use a fresh run_<id>."
                    )
                validate_adapter_checkpoint(root / f"step_{step}/trainer/rank_0.pt", parameters)
            archive_pending_adapter_writes(root, step)
            config.resume_step = step
            admission = AdapterAdmission(tuple(steps), uuid4().hex, revision)
            lease.seek(0)
            lease.truncate()
            lease.write(config.attempt_id.encode())
            lease.flush()
            os.fsync(lease.fileno())
        except BaseException:
            lease.close()
            raise
        return lease, admission


class RunState(Stateful):
    """Per-run state wrapper - just like AppState but for adapter weights."""

    def __init__(
        self,
        model_state_dict: dict[str, Any],
        optimizer,
        scheduler,
        progress: Progress,
    ):
        self.model_state_dict = model_state_dict
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.progress = progress

    def state_dict(self) -> dict[str, Any]:
        state = {
            "model": self.model_state_dict,
            "progress": self.progress.checkpoint_fields(),
        }
        if self.optimizer is not None:
            state["optimizer"] = self.optimizer.state_dict()
        if self.scheduler is not None:
            state["scheduler"] = self.scheduler.state_dict()
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # Load adapter weights
        validate_adapter_parameters(state_dict["model"], self.model_state_dict)
        for key, value in state_dict["model"].items():
            self.model_state_dict[key].copy_(value)
        # Load optimizer
        if self.optimizer is not None:
            self.optimizer.load_state_dict(state_dict["optimizer"])
        # Load scheduler
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state_dict["scheduler"])
        # Don't load progress because it resets packers count
        # There will be a step issue if we load progress


class MultiCheckpointManager:
    """Owns per-run CheckpointManagers and AppStates."""

    gradient_clipping: tuple[str, float | None] | None = None

    def __init__(self, output_dir: Path, *, gradient_clipping: tuple[str, float | None] | None = None):
        self.output_dir = output_dir
        self.gradient_clipping = gradient_clipping
        self.multi_run_manager = get_multi_run_manager()
        self.world = get_world()
        self.logger = get_logger()
        self.managers: list[CheckpointManager | None] = [None] * self.multi_run_manager.max_runs
        self.multi_run_manager.register_deletion_hook(self._run_deletion_hook)
        self.multi_run_manager.register_creation_hook(self._run_creation_hook)

    def _run_deletion_hook(self, idx: int, run_id: str) -> None:
        self.managers[idx] = None

    def _run_creation_hook(self, idx: int, run_id: str) -> None:
        self.managers[idx] = self._maybe_create_manager(idx)

    def _maybe_create_manager(self, idx: int) -> CheckpointManager | None:
        ckpt_config = self.multi_run_manager.config[idx].ckpt
        if ckpt_config is None:
            return None

        config = CheckpointConfig(
            interval=ckpt_config.interval,
            keep_last=ckpt_config.keep_last,
            keep_interval=ckpt_config.keep_interval,
        )
        run_dir = self.multi_run_manager.get_run_dir(idx)
        # Admission already owns the lease and validated this history on master.
        admission = self.multi_run_manager.adapter_admissions[idx]
        manager = CheckpointManager(run_dir, config, ckpt_steps=list(admission.steps))
        manager.adapter_staging_id = admission.staging_id
        manager.last_adapter_step = max(admission.steps, default=0)
        return manager

    def _should_save(self, idx: int, step: int) -> bool:
        """Determine if a checkpoint should be saved for a given run and step."""
        ckpt_config = self.multi_run_manager.config[idx].ckpt
        if ckpt_config is None or ckpt_config.interval is None:
            return False
        if step <= 0 or step % ckpt_config.interval != 0:
            return False
        # An idle tenant must take the same collective path on every rank even
        # when rank zero already retired its most recent checkpoint from disk.
        return step > self.managers[idx].last_adapter_step

    def save(
        self,
        optimizer: "MultiLoRAOptimizer",
        scheduler: "MultiLoRAScheduler",
    ) -> None:
        for idx in self.multi_run_manager.used_idxs:
            # pack() already advanced progress to the next step, so the step just finished
            # (and its broadcasts/step_{step} weights) is progress - 1.
            step = self.multi_run_manager.progress[idx].step - 1
            if not self._should_save(idx, step):
                continue

            manager = self.managers[idx]

            # One writer directory per trainer admission. Incomplete shards and
            # copied weights never replace active payloads during the collective.
            directory = manager.get_ckpt_path(step).parent
            run_dir = self.multi_run_manager.get_run_dir(idx)
            staging = directory.parent / f".trainer-{manager.adapter_staging_id}-{step}"
            failure = None
            try:
                model_state_dict = {
                    k: v.data.detach().clone() for k, v in self.multi_run_manager.get_named_parameters_for_run(idx)
                }
                run_state = RunState(
                    model_state_dict,
                    optimizer.optimizers[idx],
                    scheduler.schedulers[idx],
                    self.multi_run_manager.progress[idx],
                )
                state = run_state.state_dict()
                if self.gradient_clipping is not None:
                    state["gradient_clipping"] = encode_gradient_clipping(*self.gradient_clipping)
                staging.mkdir(exist_ok=True)
                shards = staging / "trainer"
                shards.mkdir(exist_ok=True)
                with (shards / f"rank_{self.world.rank}.pt").open("wb") as stream:
                    torch.save(state, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                if self.world.is_master:
                    shutil.copytree(run_dir / "broadcasts" / f"step_{step}", staging / "weight")
            except Exception as error:
                failure = f"rank {self.world.rank}: {type(error).__name__}: {error}"
            failures = [failure]
            if self.world.world_size > 1:
                failures = [None] * self.world.world_size
                dist.all_gather_object(failures, failure)

            result = [next((error for error in failures if error), None)]
            if self.world.is_master:
                try:
                    if result[0] is None:
                        from prime_rl.orchestrator.ckpt import publish_adapter_if_complete

                        attempt_id = self.multi_run_manager.config[idx].ckpt.attempt_id
                        with adapter_checkpoint_lock(run_dir, read_only=True, timeout=2) as lock:
                            check_checkpoint_attempt(lock, attempt_id)
                            if (run_dir / "control/evicted.txt").is_file():
                                raise RuntimeError(f"Adapter tenant is no longer active at {run_dir}")
                            revision = self.multi_run_manager.adapter_admissions[idx].control_revision
                            if revision is not None and revision != control_revision(run_dir / "control/orch.toml"):
                                raise RuntimeError(
                                    f"Adapter discovery changed before checkpoint publication at {run_dir}"
                                )
                            ready = directory / "trainer/READY"
                            if not ready.is_file() or ready.read_text() != attempt_id:
                                if (directory / "STABLE").is_file():
                                    raise RuntimeError(f"Another checkpoint was already published at {directory}")
                                directory.mkdir(exist_ok=True)
                                archive_adapter_trainer_files(directory, uuid4().hex)
                                (staging / "trainer").rename(directory / "trainer")
                                (staging / "weight").rename(directory / "weight")
                                write_shared_checkpoint_file(ready, attempt_id.encode())
                            publish_adapter_if_complete(directory, step, attempt_id)
                except TimeoutError as error:
                    result[0] = f"{error}. Stop this tenant and resume its last joint STABLE cut in a fresh run_<id>."
                    try:
                        self.multi_run_manager.evict_run(idx, result[0])
                    except OSError as eviction_error:
                        self.logger.error(f"Could not persist checkpoint failure for {run_dir}: {eviction_error}")
                except Exception as error:
                    result[0] = f"{type(error).__name__}: {error}"
                finally:
                    shutil.rmtree(staging, ignore_errors=True)
            if self.world.world_size > 1:
                dist.broadcast_object_list(result, src=0)
            if result[0] is None:
                manager.last_adapter_step = step
                if self.world.is_master:
                    manager.ckpt_steps.append(step)
                if self.world.is_master and (manager.config.keep_last or manager.config.keep_interval):
                    retired = []

                    def retire(path):
                        destination = path.with_name(f".retired-{uuid4().hex}")
                        path.rename(destination)
                        retired.append(destination)

                    try:
                        with adapter_checkpoint_lock(run_dir) as lock:
                            if lock is not None:
                                check_checkpoint_attempt(lock, self.multi_run_manager.config[idx].ckpt.attempt_id)
                                manager.maybe_clean(stable_only=True, retire=retire)
                    except Exception as error:
                        self.logger.warning(f"Could not retain adapter checkpoints for {run_dir}: {error}")
                    finally:
                        for path in retired:
                            shutil.rmtree(path, ignore_errors=True)
            else:
                self.logger.error(f"Could not save adapter checkpoint {run_dir} at step {step}: {result[0]}")

    def load_run(
        self,
        idx: int,
        optimizer: "MultiLoRAOptimizer",
        scheduler: "MultiLoRAScheduler",
    ) -> bool:
        if (
            self.multi_run_manager.config[idx].ckpt is None
            or self.multi_run_manager.config[idx].ckpt.resume_step is None
        ):
            return False

        manager = self.managers[idx]
        if manager is None:
            raise RuntimeError("A requested adapter restore has no checkpoint manager")

        step = self.multi_run_manager.config[idx].ckpt.resume_step
        failure = None
        try:
            model_state_dict = dict(self.multi_run_manager.get_named_parameters_for_run(idx))
            run_state = RunState(
                model_state_dict,
                optimizer.optimizers[idx],
                scheduler.schedulers[idx],
                self.multi_run_manager.progress[idx],
            )
            ckpt_path = manager.get_ckpt_path(step)
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
            self.logger.info(f"Loading checkpoint from {ckpt_path}")
            rank_path = ckpt_path / f"rank_{self.world.rank}.pt"
            state_dict = torch.load(rank_path, weights_only=False)
            if self.gradient_clipping is not None:
                backend, max_norm = self.gradient_clipping
                check_gradient_clipping_record(
                    state_dict.get("gradient_clipping", UNRECORDED_CLIPPING), backend, max_norm, rank_path
                )
            run_state.load_state_dict(state_dict)

        except Exception as e:
            failure = f"rank {self.world.rank}: {type(e).__name__}: {e}"
        failures = [failure]
        if self.world.world_size > 1:
            failures = [None] * self.world.world_size
            dist.all_gather_object(failures, failure)
        if any(failures):
            # This synchronized hook runs after the packer has emitted the first
            # mixed batch. It cannot safely substitute a fresh or partial adapter.
            raise RuntimeError(
                f"Failed to restore run {self.multi_run_manager.idx_2_id[idx]} at step {step}: {next(message for message in failures if message)}"
            )
        self.logger.info(f"Resumed run {self.multi_run_manager.idx_2_id[idx]} from step {step}")
        return True


def setup_multi_checkpoint_manager(
    output_dir: Path, *, gradient_clipping: tuple[str, float | None] | None = None
) -> tuple[MultiCheckpointManager, None]:
    return MultiCheckpointManager(output_dir, gradient_clipping=gradient_clipping), None
