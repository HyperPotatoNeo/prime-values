import shutil
import time
import uuid
from pathlib import Path
from typing import Literal, NamedTuple

import torch.nn as nn
from torch.distributed.tensor import DTensor

from prime_rl.configs.trainer import FileSystemWeightBroadcastConfig, LoRAConfig
from prime_rl.trainer.lora import save_lora_config
from prime_rl.trainer.models import PreTrainedModelPrimeRL
from prime_rl.trainer.rl.broadcast import cooperative
from prime_rl.trainer.rl.broadcast.base import WeightBroadcast
from prime_rl.trainer.runs import get_multi_run_manager
from prime_rl.trainer.serving_weights import checkpoint_state_dict
from prime_rl.trainer.utils import maybe_clean
from prime_rl.trainer.weights import (
    gather_weights_on_master,
    save_state_dict,
)
from prime_rl.trainer.world import get_world
from prime_rl.utils.utils import get_broadcast_dir, get_step_path


class _Snapshot(NamedTuple):
    """Rank zero's decision for one run's publication, shared with every rank."""

    idx: int
    save_dir: Path | None
    staging: Path | None  # None: nothing to write (a failure, or the snapshot is already advertised)
    error: str | None
    removed: bool = False  # Fixed mode: the run directory is gone, so the run is skipped as before
    conflict: bool = False  # Fixed mode: STABLE without a checkpoint at the target; every rank raises


class FileSystemWeightBroadcast(WeightBroadcast):
    """Broadcast weights into the inference engine via shared filesystem."""

    def __init__(
        self, output_dir: Path, config: FileSystemWeightBroadcastConfig, lora_config: LoRAConfig | None = None
    ):
        super().__init__(output_dir, lora_config)
        self.save_format: Literal["safetensors", "torch"] = config.save_format
        self.save_sharded = config.save_sharded if lora_config is None else False
        self.world = get_world()
        self.multi_run_manager = get_multi_run_manager()
        self.elastic_lifecycle = self.multi_run_manager.elastic_lifecycle
        self.logger.debug(
            f"Filesystem broadcast initialized (save_format={config.save_format}, save_sharded={self.save_sharded})"
        )

    def broadcast_weights(self, model: nn.Module, step: int) -> None:
        """Broadcast weights by saving a HF-compatible checkpoint to shared filesystem and notifies the orchestrator."""
        self.logger.debug("Starting broadcasting weights to inference engine via shared filesystem")
        start_time = time.perf_counter()
        adapter_only = self.lora_config is not None
        publication_error = None

        if not adapter_only:
            export = cooperative.plan_cooperative_export(model, self.world, self.save_format, self.save_sharded)
            if export is not None:
                publication_error = self._broadcast_cooperatively(model, step, export)
                self._finish_broadcast(publication_error, start_time)
                return
            state_dict = gather_weights_on_master(model, is_master=self.world.is_master, for_serving=True)
            prime = isinstance(model, PreTrainedModelPrimeRL) and model.is_prime_state_dict(state_dict)
            state_dict = checkpoint_state_dict(model, state_dict, prime)

        for idx in self.multi_run_manager.ready_to_update_idxs:
            self.logger.debug(
                f"Broadcasting weights for run {idx} (ready_to_update={self.multi_run_manager.ready_to_update[idx]})"
            )

            if adapter_only:
                # For adapter-only, MultiRunManager creates state dict directly for each run
                # All ranks must participate in DTensor gathering, but only master saves
                state_dict = self.multi_run_manager.get_state_dict_for_run(idx)
                for key, value in state_dict.items():
                    if isinstance(value, DTensor):
                        value = value.full_tensor()
                    if self.world.is_master:
                        state_dict[key] = value.to("cpu", non_blocking=False)

            # TODO: Broadcast ready to update in sync, then we dont need to gather on not ready
            if self.world.is_master:
                try:
                    # pack() already advanced progress to the next step, so the model we just
                    # trained — policy v(step-1) — broadcasts to broadcasts/step_{step-1}.
                    save_dir = get_step_path(
                        get_broadcast_dir(self.multi_run_manager.get_run_dir(idx)),
                        self.multi_run_manager.progress[idx].step - 1,
                    )
                    save_dir.mkdir(parents=True, exist_ok=self.elastic_lifecycle is None)

                    self.logger.debug(f"Saving weights for run {idx} to {save_dir}")
                    written_shards = None
                    if self.elastic_lifecycle is not None and self.save_sharded and self.save_format == "safetensors":
                        from prime_rl.trainer.rl.broadcast.shards import save_serving_weights

                        written_shards = save_serving_weights(state_dict, save_dir)
                    else:
                        save_state_dict(state_dict, save_dir, self.save_format, self.save_sharded, adapter=adapter_only)
                    if adapter_only:
                        orch_lora = self.multi_run_manager.config[idx].model.lora
                        save_lora_config(
                            model,
                            save_dir,
                            rank=orch_lora.rank,
                            alpha=orch_lora.alpha,
                            dropout=self.lora_config.dropout,
                        )

                    self._advertise(idx, save_dir, step, adapter_only, written_shards)

                    # If the run is deleted, remove the run directory
                    # This is avoid the creation of zombie runs when the directory is deleted while we are broadcasting which recreates the directory
                    if (
                        self.elastic_lifecycle is None
                        and not (
                            self.multi_run_manager.max_runs > 1 and self.multi_run_manager.config[idx].ckpt is not None
                        )
                        and self.multi_run_manager.get_orchestrator_config(self.multi_run_manager.idx_2_id[idx]) is None
                    ):
                        shutil.rmtree(self.multi_run_manager.get_run_dir(idx))

                except FileNotFoundError:
                    if self.elastic_lifecycle is not None:
                        publication_error = f"Missing export path for elastic policy step {step}"
                    self.logger.warning(f"Run {idx} is deleted, skipping")
                except Exception as e:
                    if self.elastic_lifecycle is not None:
                        publication_error = f"{type(e).__name__}: {e}"
                    self.logger.error(f"Error broadcasting weights for run {idx}: {e}")
                finally:
                    self.multi_run_manager.ready_to_update[idx] = False

        self._finish_broadcast(publication_error, start_time)

    def _finish_broadcast(self, publication_error: str | None, start_time: float) -> None:
        if self.elastic_lifecycle is not None:
            publication_error = self.elastic_lifecycle.broadcast(publication_error)
            if publication_error is not None:
                raise RuntimeError(f"Elastic weight publication failed: {publication_error}")

        if self.world.is_master:
            self.logger.debug(f"Weights broadcasted in {time.perf_counter() - start_time:.2f}s")

    def _broadcast_cooperatively(self, model: nn.Module, step: int, plan: cooperative.ExportPlan) -> str | None:
        """Collective: every rank writes the layers it owns; rank zero installs and advertises each snapshot.

        Each rank finishes its local work, failed or not, before the next collective, so one rank's
        failure is agreed by all instead of stranding its peers. Returns rank zero's error, if any.
        """
        rank, runs = self.world.rank, self.multi_run_manager
        # Rank zero's synchronized run state decides what is published and where, before any gather.
        snapshots = None
        if self.world.is_master:
            snapshots = [self._stage_snapshot(idx, step) for idx in runs.ready_to_update_idxs]
        snapshots = cooperative.broadcast_from_master(snapshots)
        if all(snapshot.staging is None for snapshot in snapshots):
            # No ready run, or each one is already advertised or refused: nothing is gathered or copied.
            return self._install_snapshots(snapshots, [], 0, step)
        state, error = cooperative.gather_owned_weights(model, plan)
        shards: list[list[str]] = []
        if error is None:
            try:
                state = cooperative.convert_owned_weights(model, state, plan.prime)
                shards = cooperative.split_owned_shards(state)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
        prepared = cooperative.all_gather((error, len(shards)))
        # Gather, copy, convert and split failures are global: no rank writes, and every rank holds them all.
        prepare_errors = [f"rank {r}: {problem}" for r, (problem, _) in enumerate(prepared) if problem is not None]
        failed = bool(prepare_errors)
        failure = None if error is None else f"rank {rank}: {error}"
        counts = [count for _, count in prepared]
        first, total = 1 + sum(counts[:rank]), sum(counts)

        reports = []
        for snapshot in snapshots:
            written, error = {}, failure
            if snapshot.staging is not None and not failed:
                try:
                    written = cooperative.write_owned_shards(
                        state, shards, snapshot.staging, first, total, receipts=self.elastic_lifecycle is not None
                    )
                except Exception as e:
                    error = f"rank {rank}: {type(e).__name__}: {e}"
            reports.append((error, written))
        reports = cooperative.all_gather(reports)

        return self._install_snapshots(snapshots, reports, total, step, prepare_errors)

    def _install_snapshots(
        self,
        snapshots: list[_Snapshot],
        reports: list[list[tuple]],
        total: int,
        step: int,
        prepare_errors: list[str] | None = None,
    ) -> str | None:
        """Rank zero commits every snapshot from the ranks' reports, then every rank agrees on the outcome.

        Elastic mode returns rank zero's last failure: the lifecycle's own collective shares and raises it.
        Fixed mode has no such collective, and an orchestrator waiting for STABLE learns of a failure from
        nobody, so every rank raises here once rank zero has cleaned this call's staging and served the
        healthy runs, unless a live sibling's policy for this step is published or already advertised:
        then rank zero logs the failed runs and training goes on, as the master-only publisher did. A
        marker conflict always raises. A run whose directory is gone is skipped and is never a published
        sibling. Fixed mode adds one collective, and only after fresh writes, because rank zero alone
        knows how its install and marker went.
        """
        outcomes = None
        if self.world.is_master:
            outcomes = []
            for position, snapshot in enumerate(snapshots):
                if snapshot.conflict:
                    # Raised on every rank below; the run stays ready and nothing is touched.
                    outcomes.append((snapshot.error, False))
                    continue
                rank_reports = [rank_report[position] for rank_report in reports]
                outcomes.append(self._install_snapshot(snapshot, rank_reports, total, step))
        if self.elastic_lifecycle is not None:
            errors = [error for error, _ in (outcomes or []) if error is not None]
            return errors[-1] if errors else None
        if prepare_errors:
            # Every rank already holds every rank's error and none wrote a shard. This is the failure
            # the master-only export raised from its gather and conversion, whatever the number of runs.
            raise RuntimeError(
                "Filesystem weight broadcast failed before any shard was written: " + "; ".join(prepare_errors)
            )
        if reports:
            outcomes = cooperative.broadcast_from_master(outcomes)
        else:
            # Nothing was written, so rank zero's staging decision is already the outcome on every rank.
            outcomes = [(snapshot.error, snapshot.removed) for snapshot in snapshots]
        failures = [
            f"run {snapshot.idx}: {error}"
            for snapshot, (error, removed) in zip(snapshots, outcomes)
            if error is not None and not removed
        ]
        published = [
            snapshot.idx for snapshot, (error, removed) in zip(snapshots, outcomes) if error is None and not removed
        ]
        if failures and published and not any(snapshot.conflict for snapshot in snapshots):
            # A live sibling's policy for this step is published or already advertised, so the trainer goes
            # on, as the master-only publisher did. Rank zero logged each failed run; every rank decides alike.
            if self.world.is_master:
                self.logger.error(
                    f"Filesystem weight broadcast published no policy for {'; '.join(failures)}; "
                    f"continuing with published run(s) {published}"
                )
            return None
        if failures:
            # Every rank holds the same outcomes and has finished its collectives, so all raise together.
            raise RuntimeError(
                "Filesystem weight broadcast failed and published no policy for: "
                + "; ".join(failures)
                + ". Fix the cause (free space, permissions, or move an unadvertised step directory aside), "
                "then restart the trainer"
            )
        return None

    def _run_removed(self, idx: int) -> bool:
        """Rank zero, fixed mode: whether the run's directory is gone, so the run is skipped as before.

        Only a missing directory counts. A path that cannot be examined is a failure, not a removal.
        """
        if self.elastic_lifecycle is not None:
            return False  # Elastic publication fails closed on a missing export path.
        try:
            self.multi_run_manager.get_run_dir(idx).stat()
        except FileNotFoundError:
            return True
        except Exception:
            return False
        return False

    def _stage_snapshot(self, idx: int, step: int) -> _Snapshot:
        """Rank zero: resolve one run's snapshot path and create its fresh private staging directory."""
        save_dir = staging = error = None
        conflict = False
        try:
            run_dir = self.multi_run_manager.get_run_dir(idx)
            save_dir = get_step_path(get_broadcast_dir(run_dir), self._publication_label(idx, step))
            # An advertised snapshot is immutable: the ranks then write nothing.
            if not (save_dir / "STABLE").exists():
                if save_dir.is_symlink() or save_dir.exists():
                    # Another attempt's files (a crashed install, a racing publisher, or a certifier
                    # still at work): never moved, replaced or written into.
                    raise FileExistsError(f"{save_dir} exists without STABLE and is left untouched")
                if self.elastic_lifecycle is not None:
                    # A fresh elastic branch has its generation's output directory but no run directory
                    # yet. Only that one level is made: a missing output directory still fails closed.
                    run_dir.mkdir(exist_ok=True)
                # Fixed mode makes only the broadcast directory, so a deleted run directory is never recreated.
                save_dir.parent.mkdir(exist_ok=True)
                staging = save_dir.parent / f".{save_dir.name}.{uuid.uuid4().hex}.staging"
                staging.mkdir()
            elif self.elastic_lifecycle is None and not any(save_dir.glob("*.safetensors")):
                # STABLE with no weights beside it is another transport's marker, not a filesystem
                # publication. Seen again after the listing, so a run deleted meanwhile stays a deleted run.
                if (save_dir / "STABLE").exists():
                    conflict = True
                    error = (
                        f"{save_dir} is marked STABLE but holds no safetensors checkpoint (a marker from "
                        "another weight transport or an earlier run). It is left untouched: move that directory "
                        "aside or use a fresh output directory, then restart the trainer"
                    )
                else:
                    # STABLE vanished since the check above: never mistaken for an advertised snapshot.
                    raise FileNotFoundError(save_dir / "STABLE")
        except FileNotFoundError:
            # No staging directory was created, so the ranks gather and write nothing for this run.
            staging, error = None, f"Missing export path for run {idx}"
        except Exception as e:
            staging, error = None, f"{type(e).__name__}: {e}"
        removed = error is not None and not conflict and self._run_removed(idx)
        return _Snapshot(idx, save_dir, staging, error, removed=removed, conflict=conflict)

    def _install_snapshot(
        self, snapshot: _Snapshot, reports: list[tuple], total: int, step: int
    ) -> tuple[str | None, bool]:
        """Rank zero: install one run's verified snapshot, then advertise it.

        Returns the failure, if any, and whether the run is removed in fixed mode: a removed run is neither
        a failure nor a published sibling.
        """
        idx, staging = snapshot.idx, snapshot.staging
        try:
            errors = [error for error in (snapshot.error, *(error for error, _ in reports)) if error is not None]
            if errors:
                raise RuntimeError("; ".join(errors))
            if staging is not None:
                written = [rank_written for _, rank_written in reports]
                receipts = cooperative.install_export(written, staging, snapshot.save_dir, total)
                staging = None  # Installed: nothing is removed after the commit.
                self._advertise(idx, snapshot.save_dir, step, written_shards=receipts or None)
            elif self.elastic_lifecycle is not None:
                # Already advertised: the certifier re-attests the same identity or fails closed.
                self._advertise(idx, snapshot.save_dir, step)
            return None, self._run_removed(idx)
        except Exception as e:
            # A staging refusal was classified when it happened; a later failure is classified now.
            removed = snapshot.removed or (snapshot.error is None and self._run_removed(idx))
            if removed:
                self.logger.warning(f"Run {idx} is deleted, skipping")
            else:
                self.logger.error(f"Error broadcasting weights for run {idx}: {e}")
            return f"{type(e).__name__}: {e}", removed
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)  # This call's own staging directory.
            self.multi_run_manager.ready_to_update[idx] = False

    def _publication_label(self, idx: int, step: int) -> int:
        # pack() already advanced progress to the next step, so the model we just
        # trained — policy v(step-1) — broadcasts to broadcasts/step_{step-1}.
        label = self.multi_run_manager.progress[idx].step - 1
        if self.elastic_lifecycle is not None and label != step:
            raise ValueError("Weight publication label differs from completed optimizer step")
        return label

    def _advertise(self, idx: int, save_dir: Path, step: int, adapter_only: bool = False, written_shards=None):
        """Rank zero: advertise a complete snapshot, through the elastic certifier when there is one.

        Without the writer's receipts the certifier hashes the files itself, off the training thread.
        """
        if self.elastic_lifecycle is None:
            self._notify_orchestrator(save_dir)
            return
        self._publication_label(idx, step)
        self.elastic_lifecycle.publish_artifact_async(
            save_dir,
            step=step,
            kind="lora" if adapter_only else "full",
            base_model=self.multi_run_manager.config[idx].model.name,
            written_shards=written_shards,
        )

    def _notify_orchestrator(self, save_dir: Path):
        """Notify the orchestrator that the weights have been broadcast by writing a 'STABLE' file to a shared filesystem."""
        stable_file = save_dir / "STABLE"
        stable_file.touch()

    def maybe_clean(self, interval_to_keep: int | None):
        if self.elastic_lifecycle is not None:
            return
        for idx in self.multi_run_manager.used_idxs:
            maybe_clean(
                get_broadcast_dir(self.multi_run_manager.get_run_dir(idx)),
                self.multi_run_manager.progress[idx].step - 1,
                interval_to_keep,
            )
