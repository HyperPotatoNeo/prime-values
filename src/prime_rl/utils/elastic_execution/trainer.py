"""Enabled-only policy trainer lifecycle; ordinary training never imports this module.

The owner writes addressed commands. Only rank zero reads them; every rank follows
the same typed decision before entering training collectives. DCP owns tensor
serialization. These hooks do not claim support for unvalidated meshes/backends.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import json
import math
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from prime_rl.trainer.state import StateRegistry, checkpoint_snapshots
from prime_rl.utils.elastic_execution.context import (
    ONE_TIME_RESTORE_FLAGS,
    PROCESS_IDENTITY,
    is_identity_token,
    load_context,
)
from prime_rl.utils.elastic_execution.storage import (
    WrittenShard,
    artifact_manifest,
    atomic_json,
    distributed_artifact_inventory,
    read_json,
    read_verified_json,
    sha256_file,
    verify_artifact_manifest,
    weight_manifest,
)


@dataclass(frozen=True)
class TrainerContext:
    record: dict[str, Any]

    @classmethod
    def from_environment(cls) -> TrainerContext | None:
        record = load_context()
        if record is None:
            return None
        if record["role"] not in {"trainer", "policy_trainer"}:
            raise ValueError("Unsupported elastic trainer role")
        for name in ("orchestrator_config", "authority_path"):
            if not isinstance(record.get(name), str) or not Path(record[name]).is_absolute():
                raise ValueError(f"Elastic {name} must be an absolute path")
        if record["deadline"] <= time.time():
            raise ValueError("Elastic deadline must be an unexpired epoch timestamp")
        if record.get("resume_checkpoint") is not None:
            if not isinstance(record["resume_checkpoint"], str) or not Path(record["resume_checkpoint"]).is_absolute():
                raise ValueError("resume_checkpoint must be absolute")
        elif record["restored_step"] != 0:
            raise ValueError("A nonzero restored_step requires a complete checkpoint")
        hard_park = record.get("hard_park_seconds", 600.0)
        if type(hard_park) not in (int, float) or not math.isfinite(hard_park) or hard_park <= 0:
            raise ValueError("Invalid hard_park_seconds")
        if "activation_required" in record and type(record["activation_required"]) is not bool:
            raise ValueError("activation_required must be boolean")
        scratch = Path(record["scratch_dir"]).resolve()
        canonical = Path(record["canonical_dir"]).resolve()
        if scratch == canonical or scratch in canonical.parents or canonical in scratch.parents:
            raise ValueError("Canonical inputs and trainer scratch must be disjoint")
        context = cls(record)
        context.authority_term()
        return context

    @property
    def identity(self) -> dict[str, Any]:
        return {key: self.record[key] for key in PROCESS_IDENTITY}

    @property
    def control(self) -> Path:
        return Path(self.record["control_dir"]) / "trainer" / f"generation_{self.record['generation']}"

    def path(self, key: str) -> Path:
        return Path(self.record[key])

    def authority_term(self) -> int:
        authority = read_json(self.path("authority_path"))
        if (
            type(authority.get("schema_version")) is not int
            or authority["schema_version"] != 1
            or authority.get("run_uid") != self.record["run_uid"]
            or authority.get("attempt_uid") != self.record["attempt_uid"]
            or type(authority.get("term")) is not int
            or authority["term"] < self.record["term"]
        ):
            raise ValueError("Invalid supervisor-owned trainer authority")
        return authority["term"]


class TrainerLifecycle:
    def __init__(self, context: TrainerContext, *, rank: int, world_size: int):
        self.context = context
        self.rank = rank
        self.world_size = world_size
        self.registry = StateRegistry()
        self.completed_step = context.record["restored_step"]
        self.completed_batch: dict[str, Any] | None = None
        self.current_batch: dict[str, Any] | None = None
        self.credit_journal = None
        self.pending_stop: dict[str, Any] | None = None
        self._resumed_operation: str | None = None
        # Rank zero's single in-flight policy publication (inventory hash + records). Every
        # reader of a publication joins it first, so only the training critical path changes.
        self._publication: concurrent.futures.Future | None = None
        self._publisher: concurrent.futures.ThreadPoolExecutor | None = None
        # Live (NCCL) policy delivery. A step delivered only live has no file publication until the
        # existing exporter materializes it; certification refuses it meanwhile (publication_ref).
        self.live_steps: set[int] = set()
        self.live_artifacts: dict[int, dict[str, Any]] = {}
        self.materializes: dict[int, dict[str, Any]] = {}
        self._weight_broadcast: Any = None
        self._multi_run_manager: Any = None

    @cached_property
    def checkpoint_process_group(self):
        """Exchange DCP plans on CPU. Sharded model and optimizer payloads retain their placement."""
        import torch.distributed as dist

        if dist.get_backend() == "gloo":
            return dist.group.WORLD
        # Every trainer rank enters checkpointing in the same order. The group
        # lives with this trainer generation and is released at distributed teardown.
        return dist.new_group(backend="gloo")

    @classmethod
    def for_trainer(cls, config: Any, *, rank: int, world_size: int) -> TrainerLifecycle:
        """Bind the supervisor context to a native RL trainer config it supports."""
        context = TrainerContext.from_environment()
        if config.max_concurrent_runs != 1 or config.data.fake:
            raise ValueError("Elastic policy training requires one real canonical-data run")
        if config.rollout_transport.type != "filesystem" or config.weight_broadcast.type != "filesystem":
            raise ValueError("Elastic policy training requires filesystem rollout/weight transport")
        if config.output_dir.resolve() != context.path("scratch_dir").resolve():
            raise ValueError("Elastic trainer output must be its generation-owned scratch directory")
        if config.max_steps is not None and context.record["restored_step"] > config.max_steps:
            raise ValueError("Elastic trainer checkpoint exceeds its frozen target")
        return cls(context, rank=rank, world_size=world_size)

    def bind_metric_scope(self, monitor: Any, parallel_dims: Any, definitions: dict[str, str]) -> None:
        """Every rank rejects an unsupported metric population; the writer rank declares it."""
        if parallel_dims.pp != 1:
            raise ValueError("Elastic training metrics require the data/context-parallel group to span the world")
        if self.rank == 0:
            monitor.set_metric_scope(
                {
                    "population": "mixed_native",
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "dp_replicate": parallel_dims.dp_replicate,
                    "dp_shard": parallel_dims.dp_shard,
                    "cp": parallel_dims.cp,
                    **definitions,
                }
            )

    def start(
        self,
        model: Any,
        optimizer: Any,
        scheduler: Any,
        progress: Any,
        *,
        weight_broadcast: Any,
        multi_run_manager: Any,
        model_config: Any,
        resource_requirements: Any,
    ) -> bool:
        """Restore, publish any startup policy serving needs, ack READY and await activation.

        Returns False when the trainer is released before its first update.
        """
        self._weight_broadcast, self._multi_run_manager = weight_broadcast, multi_run_manager
        self.restore(model, optimizer, scheduler, progress)
        if progress.step != self.completed_step + 1:
            raise ValueError("Elastic trainer next-update cursor disagrees with context")
        if self.context.record["generation"] > 0:
            import random

            import numpy as np
            import torch

            seed = generation_seed(self.context.record["seed"], self.context.record["generation"], self.rank)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            random.seed(seed)
            np.random.seed(seed % (2**32))
        ordinary_import = self.context.record.get("ordinary_import", False)
        if ordinary_import or model_config.lora is not None and self.context.record.get("resume_checkpoint") is None:
            # Serving must load this actual initialized adapter, not synthesize
            # another random adapter. This is export-only: no optimizer,
            # scheduler, EMA publication update, or completed-update advance.
            if ordinary_import and model_config.lora is not None:
                self.verify_imported_lora_base(model, model_config.name)
            multi_run_manager.ready_to_update[0] = True
            # Startup and import always serve a file publication; no live epoch exists yet.
            getattr(weight_broadcast, "file_broadcast", weight_broadcast).broadcast_weights(
                model, step=self.completed_step
            )
            self.settle_publication()  # startup is a transition; serving needs it committed
            if ordinary_import:
                self.certify_import(model, optimizer, scheduler, progress)
        self.ack(
            "READY",
            "startup",
            step=self.completed_step,
            next_step=progress.step,
            inventory=self.registry.inventory(),
            resource_requirements=resource_requirements,
        )
        while not self.await_activation():
            if not self.park(model, optimizer, scheduler, progress):
                return False
        return True

    def complete_update(self, monitor: Any, step: int, batch: dict[str, Any], comparable: dict[str, Any]) -> None:
        """Flush the update with its producer's comparable mapping, then record the completed cursor."""
        if hasattr(monitor, "complete_update"):
            monitor.complete_update(step, comparable=comparable)
        self.mark_completed(step, batch)
        if self.credit_journal is not None and self.rank == 0:
            self.credit_journal.completed(step, self.completed_batch)

    def wrap_weight_broadcast(
        self, weight_broadcast: Any, *, model_config: Any, file_step: Any, collective_timeout: float
    ) -> Any:
        """Every rank: the live (NCCL) producer around the filesystem exporter, or the exporter itself.

        The gate reads only the supervisor context and the replicated model config, so every rank
        decides alike. An adapter or a quantized transfer keeps the file path, unchanged.
        """
        from prime_rl.utils.elastic_execution.transfer import transfer_binding
        from prime_rl.utils.logger import get_logger

        binding = transfer_binding(self.context.record)  # a malformed binding fails startup
        if weight_broadcast is None:
            return weight_broadcast
        reason = None
        if binding is None:
            reason = "no live weight-transfer port is bound for this generation"
        elif model_config.lora is not None:
            reason = "LoRA adapters publish through the filesystem exporter"
        elif binding.get("quantize_in_weight_transfer"):
            reason = "quantized live transfer is unsupported"
        if reason is not None:
            if self.rank == 0:
                get_logger().info(f"Elastic policy delivery uses the filesystem exporter: {reason}")
            return weight_broadcast
        from prime_rl.trainer.rl.broadcast.live import ElasticLiveWeightBroadcast

        return ElasticLiveWeightBroadcast(
            weight_broadcast, self, binding, file_step=file_step, collective_timeout=collective_timeout
        )

    def note_live_delivery(self, step: int, artifact: dict[str, Any] | None) -> None:
        """Every rank: policy v``step`` reached serving only live; rank zero also holds its identity."""
        self.live_steps = {step}
        self.live_artifacts = {step: artifact} if artifact is not None else {}

    def materialize_live_policy(self, model: Any) -> None:
        """Collective at park: a step delivered only live gets its file publication from the existing exporter.

        Every rank holds the same ``live_steps`` (each follows rank zero's agreed outcome), so all ranks
        enter the exporter's collectives together. The publication record names the live delivery it
        materializes, so serving accepts it as the same policy version.
        """
        step = self.completed_step
        exporter = getattr(self._weight_broadcast, "file_broadcast", None)
        if exporter is None or step not in self.live_steps:
            return
        live = self.live_artifacts.get(step)
        if live is not None:
            self.materializes[step] = {"transfer_id": live["transfer_id"], "sha256": live["sha256"]}
        self._multi_run_manager.ready_to_update[0] = True
        exporter.broadcast_weights(model, step=step)
        self.settle_publication()
        self.live_steps.discard(step)
        self.materializes.pop(step, None)
        self.live_artifacts.pop(step, None)

    def shutdown_transfer(self) -> None:
        close = getattr(self._weight_broadcast, "close_live_transfer", None)
        if close is not None:
            close()

    @staticmethod
    def close_released(monitor: Any, metrics_server: Any, health_server: Any) -> None:
        """Released (not finalized): close this process's metrics and servers, no final save or ack."""
        monitor.close()
        if metrics_server is not None:
            metrics_server.stop()
        if health_server is not None:
            health_server.stop()

    def finalize(self, monitor: Any, *, next_step: int) -> None:
        """After the ordinary final saves: commit publication, close metrics, rendezvous, ack."""
        import torch.distributed as dist

        self.settle_publication()
        self.shutdown_transfer()
        monitor.close()
        dist.barrier()
        self.ack("FINALIZED", "completion", step=self.completed_step, next_step=next_step)

    def target_reached(self, target: int | None, progress: Any) -> bool:
        """Enter ordinary finalization at an already completed target, without an update."""
        if target is None or self.completed_step < target:
            return False
        if self.completed_step > target:
            raise ValueError("Elastic trainer checkpoint exceeds its frozen target")
        # Restore normally leaves the next-update cursor at s+1. Final saves encode
        # the completed update s, just as the ordinary final-update path does.
        progress.step = self.completed_step
        return True

    def validate_resources(self):
        """An extra runtime owner cannot silently reuse a colocation proof."""
        import torch.distributed as dist

        error, report = None, None
        try:
            from prime_rl.trainer.checkpoint_owners import checkpoint_owner_plan

            checkpoint_owner_plan(self.registry)
            expected = self.context.record.get("trainer_resources", {})
            models = expected.get("resident_models", []) + expected.get("dedicated_models", [])
            declared = {item["owner"] for item in models}
            declared.update(item["owner"] for item in expected.get("component_declarations", []))
            required = {item["owner"] for item in models if item.get("requires_checkpoint_state") is True}
            if required - set(self.registry):
                raise ValueError(
                    f"Required resident checkpoint owner is unregistered: {sorted(required - set(self.registry))}"
                )
            report = self.registry.resource_requirements()
            unpreflighted = set(self.registry) - declared
            # A component owner was admitted on its descriptor's values, not its name.
            admitted = {item["owner"]: item["requirements"] for item in expected.get("component_declarations", [])}
            runtime = {item["owner"]: item["requirements"] for item in report["component_declarations"]}
            changed = {owner for owner in admitted.keys() & set(self.registry) if runtime.get(owner) != admitted[owner]}
            report["unverified_stateful_owners"] = sorted(
                (set(report["unverified_stateful_owners"]) - declared) | unpreflighted | changed
            )
        except Exception as exception:
            error = f"{type(exception).__name__}: {str(exception)[:1000]}"
        reports = [None] * self.world_size
        observation = {"error": error, "requirements": report}
        dist.all_gather_object(reports, observation)
        if error is not None or any(other != observation or other["error"] is not None for other in reports):
            raise ValueError(f"Trainer ranks cannot verify registered resident state requirements: {reports}")
        if self.context.record.get("colocation_validated", False) and report["unverified_stateful_owners"]:
            raise ValueError("Runtime trainer state owner was absent from the validated colocation footprint")
        return report

    def command(self) -> dict[str, Any] | None:
        path = self.context.control / "command.json"
        try:
            record = read_json(path)
        except FileNotFoundError:
            return None
        if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
            raise ValueError("Unsupported trainer command schema")
        for name, value in self.context.identity.items():
            if type(record.get(name)) is not type(value) or record.get(name) != value:
                raise ValueError(f"Trainer command does not match {name}")
        if not is_identity_token(record.get("operation_id")):
            raise ValueError("Invalid elastic operation_id")
        if record.get("kind") not in {"STOP", "RELEASE", "RESUME"}:
            raise ValueError("Unsupported trainer command")
        if "save" in record and type(record["save"]) is not bool:
            raise ValueError("STOP save must be boolean")
        if not self.authorized_command(record):
            return None
        return record

    def authorized_command(self, record: dict[str, Any]) -> bool:
        current = self.context.authority_term()
        supplied = record.get("controller_term")
        if type(supplied) is not int or supplied > current or supplied < 0:
            raise ValueError("Trainer command has an unknown controller term")
        if supplied < current:
            return False
        return True

    def stop_requested(self) -> bool:
        if time.time() >= self.context.record["deadline"]:
            self.pending_stop = {
                "schema_version": 1,
                **self.context.identity,
                "kind": "STOP",
                "save": False,
                "operation_id": f"deadline-g{self.context.record['generation']}",
                "controller_term": self.context.record["term"],
                "local_bound": "DEADLINE_EXPIRED",
            }
            return True
        command = self.command()
        if command is not None and command["kind"] == "STOP":
            if command["operation_id"] != self._resumed_operation:
                self.pending_stop = command
                return True
        return False

    def broadcast(self, decision: Any) -> Any:
        import torch.distributed as dist

        payload = [decision if self.rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        return payload[0]

    def _master_action(self, action):
        decision = None
        if self.rank == 0:
            try:
                action()
                decision = {"kind": "OK"}
            except Exception as error:
                decision = {"kind": "ERROR", "error": f"{type(error).__name__}: {str(error)[:1000]}"}
        decision = self.broadcast(decision)
        if decision["kind"] != "OK":
            raise RuntimeError(f"Trainer checkpoint publication failed: {decision['error']}")

    def _state_cut(self, *, step, batch, optimizer_state_empty=None):
        import torch.distributed as dist

        try:
            from prime_rl.trainer.checkpoint_owners import checkpoint_owner_plan

            # Every checkpoint writer must see a durable shard receipt before publishing
            # the cut. This existing all-rank comparison also propagates any fsync failure.
            if self.credit_journal is not None:
                self.credit_journal.sync_checkpoint(step, batch)
            checkpoint_owner_plan(self.registry)
            observation = {
                "step": step,
                "batch": batch,
                "optimizer_state_empty": optimizer_state_empty,
                "inventory": self.registry.inventory(),
                "layouts": self.registry.layouts(),
                "replicated": self.registry.replicated_signatures(),
            }
        except Exception as error:
            observation = {"error": f"{type(error).__name__}: {str(error)[:1000]}"}
        observations = [None] * self.world_size
        dist.all_gather_object(observations, observation)
        if "error" in observation or any(other != observation for other in observations):
            detail = next((f": {report['error']}" for report in observations if "error" in report), "")
            raise ValueError(
                f"Trainer ranks have incompatible cut/inventory or unsupported rank-local extra state{detail}"
            )
        return observation["layouts"]

    def batch_identity(self, step: int, verified: dict[str, Any] | None) -> dict[str, Any]:
        """Bind the durable intent to the digest the receiver computed from the decoded bytes.

        The payload is immutable and was hashed once on receipt; re-reading it here would
        add a full payload read and hash to every optimizer update without new evidence.
        """
        path = self.context.path("canonical_dir") / f"step_{step}" / "train_rollouts.bin"
        intent = read_json(self.context.path("scratch_dir") / "consumption-intent.json")
        for name in ("run_uid", "attempt_uid", "term", "generation"):
            if intent.get(name) != self.context.record[name]:
                raise ValueError("Canonical consumption intent belongs to another trainer generation")
        if intent.get("step") != step or intent.get("path") != str(path) or intent != verified:
            raise ValueError("Canonical consumption intent differs from the prepared payload")
        return intent

    def training_decision(
        self, prepare, pending: dict[str, Any] | None
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """STOP wins over an unconsumed payload; preserve preparation for safe abort."""
        try:
            if self.stop_requested():
                return {"kind": "STOP"}, pending
            if pending is None:
                pending = prepare()
            if self.stop_requested():
                return {"kind": "STOP"}, pending
            if pending is None:
                return {"kind": "WAIT"}, None
            if pending.get("step") != self.completed_step + 1:
                raise ValueError("Prepared batch is not the next completed-update cursor")
            return {"kind": "TRAIN", "batch": pending}, pending
        except Exception as error:
            return {"kind": "ERROR", "error": f"{type(error).__name__}: {str(error)[:1000]}"}, pending

    def mark_completed(self, step: int, batch: dict[str, Any]) -> None:
        """Record a completed update; the caller has already passed a post-update world rendezvous.

        train.py's per-update ``Tensors.compute_stats`` starts with a world-group
        ``all_gather_object`` after ``optimizer.step`` on every rank, so rank zero cannot get
        here before every rank has applied this update. No second barrier per update.
        """
        if step != self.completed_step + 1 or batch.get("step") != step:
            raise ValueError("Nonsequential completed optimizer update")
        self.completed_step = step
        self.completed_batch = batch
        if self.rank == 0:
            record = {
                "schema_version": 1,
                **self.context.identity,
                "step": step,
                "next_step": step + 1,
                "batch": batch,
                "world_size": self.world_size,
            }
            atomic_json(self.context.control / "progress.json", record)

    def ack(self, stage: str, operation_id: str, **fields: Any) -> Path:
        record = {
            "schema_version": 1,
            **self.context.identity,
            "rank": self.rank,
            "operation_id": operation_id,
            "stage": stage,
            **fields,
        }
        if self.pending_stop is not None:
            record.setdefault("controller_term", self.pending_stop["controller_term"])
        path = (
            self.context.control
            / "acks"
            / self.context.record["incarnation"]
            / f"rank_{self.rank}_{operation_id}_{stage}.json"
        )
        atomic_json(path, record, immutable=True)
        return path

    def restore(self, model: Any, optimizer: Any, scheduler: Any, progress: Any) -> None:
        root = self.context.record.get("resume_checkpoint")
        if root is None:
            return
        import torch.distributed as dist

        path = Path(root)
        ordinary = self.context.record.get("ordinary_import", False)
        # No rank waits for rank zero to hash the full policy and optimizer under NCCL's
        # timeout. The saved shard IDs are mapped onto the *restoring* world size.
        validation = None
        if self.rank == 0:
            try:
                if ordinary and (ordinary is not True or restore_intent(self.context.record) != "ATTEMPT_START"):
                    raise ValueError("Ordinary checkpoint import is valid only for the attempt's own start")
                if ordinary:
                    reference = self.context.record["ordinary_import_manifest"]
                    manifest = read_verified_json(reference["path"], reference["sha256"])
                else:
                    manifest = read_json(path / "elastic_manifest.json")
                if (
                    type(manifest.get("schema_version")) is not int
                    or manifest["schema_version"] != 1
                    or type(manifest.get("step")) is not int
                    or type(manifest.get("next_step")) is not int
                    or manifest["next_step"] != manifest["step"] + 1
                    or manifest.get("dcp_subdir", "dcp") not in (".", "dcp")
                    or not ordinary
                    and not isinstance(manifest.get("state_layouts"), dict)
                ):
                    raise ValueError("Invalid complete elastic checkpoint/cursor/layout")
                validation = {"path": str(path), "manifest": manifest, "ordinary": ordinary}
            except Exception as error:
                validation = {"error": f"{type(error).__name__}: {str(error)[:1000]}"}
        validation = self.broadcast(validation)
        if "error" in validation:
            raise ValueError(validation["error"])
        manifest = validation["manifest"]
        dcp_subdir = manifest.get("dcp_subdir", "dcp")
        dcp_path = Path(validation["path"]) / dcp_subdir
        files, digests = self._checkpoint_inventory(dcp_path, dcp_subdir)
        # Only interpret DCP metadata after all shards and the metadata itself matched.
        validation_error = None
        if self.rank == 0:
            try:
                artifacts = manifest["artifacts"]
                current = {
                    file.relative_to(dcp_path).as_posix()
                    for file in dcp_path.rglob("*")
                    if file.is_file() and (dcp_subdir != "." or file.name != "elastic_manifest.json")
                }
                if (
                    current != set(files)
                    or current != {entry["path"] for entry in artifacts["files"]}
                    or ".metadata" not in current
                ):
                    raise ValueError("Elastic checkpoint artifact inventory is incomplete")
                verify_artifact_manifest(dcp_path, artifacts, digests=digests)
                if ordinary:
                    from torch.distributed.checkpoint import FileSystemReader

                    from prime_rl.trainer.checkpoint_owners import checkpoint_owner_names

                    imported = manifest.get("ordinary_import", {})
                    names = checkpoint_owner_names(FileSystemReader(dcp_path).read_metadata().planner_data.values())
                    if (
                        imported.get("schema_version") != 1
                        or imported.get("encoding") != "prime_rl.AppState/v1"
                        or imported.get("step") != self.completed_step
                        or imported.get("owner_names") != names
                    ):
                        raise ValueError("Unsupported ordinary import encoding/owner inventory")
                empty = (
                    manifest["ordinary_import"]["optimizer_state_empty"]
                    if ordinary
                    else manifest.get("optimizer_state_empty")
                )
                if empty is not None:
                    if not isinstance(empty, list) or len(empty) != 1 or type(empty[0]) is not bool:
                        raise ValueError("Unsupported saved optimizer-empty inventory")
                    from prime_rl.trainer.ckpt import checkpoint_optimizer_state_empty

                    if checkpoint_optimizer_state_empty(dcp_path) != empty[0]:
                        raise ValueError("Saved optimizer-empty inventory disagrees with DCP metadata")
            except Exception as error:
                validation_error = f"{type(error).__name__}: {str(error)[:1000]}"
        validation_error = self.broadcast(validation_error)
        if validation_error is not None:
            raise ValueError(validation_error)
        if validation["ordinary"]:
            manifest["optimizer_state_empty"] = manifest["ordinary_import"]["optimizer_state_empty"]
        empty_optimizer = manifest.get("optimizer_state_empty") == [True]
        local_error = None
        try:
            intent = restore_intent(self.context.record)
            if ordinary is not validation["ordinary"] or (ordinary and intent != "ATTEMPT_START"):
                raise ValueError("Trainer ranks disagree on whether this restore imports an ordinary checkpoint")
            from prime_rl.trainer.optim import CPUOffloadOptimizer

            if isinstance(optimizer, CPUOffloadOptimizer):
                raise ValueError("Managed optimizer checkpoint codec requires parameter-resident optimizer state")
            if (
                validation["path"] != str(path)
                or manifest["step"] != self.completed_step
                or manifest.get("identity", {}).get("run_uid") != self.context.record["run_uid"]
            ):
                raise ValueError("Checkpoint differs from this rank's addressed run/cursor/source")
            if ordinary:
                from prime_rl.trainer.checkpoint_owners import validate_ordinary_owner_metadata

                ordinary_layouts = validate_ordinary_owner_metadata(dcp_path, self.registry)
            else:
                self.registry.validate(manifest.get("inventory"), manifest["state_layouts"])
            if empty_optimizer and optimizer.state:
                raise ValueError("An empty optimizer checkpoint requires an empty ordinary optimizer template")
            cold = self.context.record.get("cold_resume_restore")
            if cold is not None and not cold_restore_allowed(self.context.record, cold):
                raise ValueError("Ordinary cold-restore options are valid only where an execution starts")
        except Exception as error:
            local_error = f"{type(error).__name__}: {str(error)[:1000]}"
        contract = json.dumps(
            {
                "path": str(path),
                "step": self.completed_step,
                "generation": self.context.record["generation"],
                "cold": self.context.record.get("cold_resume_restore"),
                "ordinary_import_manifest": self.context.record.get("ordinary_import_manifest"),
                "restore_intent": self.context.record.get("restore_intent"),
            },
            sort_keys=True,
            allow_nan=False,
        )
        reports = [None] * self.world_size
        dist.all_gather_object(reports, {"error": local_error, "contract": contract})
        if any(report is None or report["error"] is not None or report["contract"] != contract for report in reports):
            raise ValueError(f"Trainer ranks cannot restore one compatible complete state: {reports}")
        dcp_path = path / manifest.get("dcp_subdir", "dcp")
        cold = self.context.record.get("cold_resume_restore")
        if cold is not None:
            from prime_rl.configs.trainer import CheckpointConfig
            from prime_rl.trainer.ckpt import CheckpointManager

            configuration = cold.get("checkpoint_config")
            configuration = (
                CheckpointConfig() if configuration is None else CheckpointConfig.model_validate(configuration)
            )
            check_restore_flags(configuration, intent)
            manager = CheckpointManager(self.context.path("scratch_dir"), configuration)
            manager.bind_state_registry(self.registry)
            # An imported fixed cut can retain its portable owner declaration on subsequent cold restores.
            manager.portable_registry = self.registry
            manager.elastic_lifecycle = self
            # The ordinary RL caller passes scheduler/progress and no dataloader.
            # Its shared loader applies skip_optimizer; no SFT-only interpretation
            # of other configured skip flags is introduced here.
            manager.load_from_path(dcp_path, model, [optimizer], scheduler, progress)
        else:
            from torch.distributed.checkpoint import FileSystemReader
            from torch.distributed.checkpoint.state_dict_loader import load

            from prime_rl.trainer.checkpoint_owners import (
                read_committed_owner_inventory,
                validate_committed_owner_inventory,
            )
            from prime_rl.trainer.ckpt import AppState
            from prime_rl.trainer.optimizer_checkpoint import OptimizerCheckpoint

            reader = FileSystemReader(dcp_path)
            metadata = reader.read_metadata()
            validate_committed_owner_inventory(
                read_committed_owner_inventory(reader, metadata), self.registry.inventory()
            )
            progress.bind_checkpoint_fields(metadata)
            state = AppState(
                model,
                [optimizer],
                scheduler,
                progress,
                self.registry.states,
                optimizer_checkpoint=OptimizerCheckpoint.read(
                    dcp_path, model, [optimizer], metadata=metadata, process_group=self.checkpoint_process_group
                ),
                loading=True,
            )
            load({"app": state}, checkpoint_id=dcp_path, process_group=self.checkpoint_process_group)
        error = None
        try:
            if progress.step != self.completed_step:
                raise ValueError("Restored progress does not match completed-update cursor")
            if ordinary and self.registry.layouts() != ordinary_layouts:
                raise ValueError("Ordinary checkpoint changed the normal extra-owner state schema")
        except Exception as exception:
            error = f"{type(exception).__name__}: {str(exception)[:1000]}"
        errors = [None] * self.world_size
        dist.all_gather_object(errors, error)
        if any(item is not None for item in errors):
            raise ValueError(f"Trainer ranks cannot confirm complete restored state: {errors}")
        self.completed_batch = manifest.get("consumed_batch")
        progress.step = self.completed_step + 1

    def certify_import(self, model, optimizer, scheduler, progress):
        """Certify the effective import state after export, including any requested optimizer reset."""
        import torch.distributed as dist

        # The ordinary RL loader discards Adam moments when skip_optimizer is set.
        # A continuation clears the one-time flag, so its certified DCP must contain
        # the live optimizer and parameter groups, not those in the source snapshot.
        config = (self.context.record.get("cold_resume_restore") or {}).get("checkpoint_config") or {}
        if config.get("skip_optimizer"):
            self.save_full(model, optimizer, scheduler, progress, f"import_{self.completed_step}")
            return
        path = Path(self.context.record["resume_checkpoint"])
        reference = self.context.record["ordinary_import_manifest"]
        manifest = read_verified_json(reference["path"], reference["sha256"])
        empty = manifest["ordinary_import"]["optimizer_state_empty"]
        layouts = self._state_cut(step=self.completed_step, batch=None, optimizer_state_empty=empty)
        dist.barrier()
        inventory = self._checkpoint_inventory(path / "dcp", "dcp")
        self._master_action(
            lambda: self._publish_checkpoint(
                path,
                f"import_{self.completed_step}",
                step=self.completed_step,
                batch=None,
                layouts=layouts,
                optimizer_state_empty=empty,
                inventory=inventory,
            )
        )
        dist.barrier()

    def verify_imported_lora_base(self, model, base_path):
        """An imported adapter cannot silently use different frozen base bytes."""
        from prime_rl.trainer.models import PreTrainedModelPrimeRL
        from prime_rl.trainer.weights import gather_weights_on_master, load_state_dict

        # The normal broadcast gather excludes adapters and retains base tensors.
        # No model construction, forward, update, or in-place model load occurs.
        actual = gather_weights_on_master(model, is_master=self.rank == 0, dtype=None)

        def compare():
            import torch
            from torch.distributed.checkpoint.state_dict import _get_fqns

            path = Path(base_path)
            dtype = self.context.record["import_serving_dtype"]
            if dtype not in {"float16", "bfloat16", "float32"}:
                raise ValueError("Unsupported imported adapter serving precision")
            dtype = getattr(torch, dtype)
            asset = read_json(path / ".asset.json")
            expected_identity = self.context.record.get("conversion_source_ids", {}).get(str(path))
            digest = hashlib.sha256(
                json.dumps(asset["files"], sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if not expected_identity or digest != expected_identity or digest != asset.get("content_sha256"):
                raise ValueError("Imported adapter has no exact pinned serving-base byte identity")
            verify_artifact_manifest(
                path,
                {"schema_version": 1, "identity": self.context.identity, "files": asset["files"]},
            )
            expected = load_state_dict(path)
            if isinstance(model, PreTrainedModelPrimeRL) and model.is_hf_state_dict(expected):
                model.convert_to_prime(expected)
            frozen = set()
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    frozen.update(key.replace(".base_layer.", ".") for key in _get_fqns(model, name))
            if not frozen:
                raise ValueError("Imported LoRA has no frozen base parameter inventory")
            for name in sorted(frozen):
                if name not in actual or name not in expected:
                    raise ValueError(f"Imported LoRA frozen-base parameter is not supported: {name}")
                value = actual[name]
                if value.shape != expected[name].shape or not torch.equal(
                    value.to(dtype=dtype), expected[name].to(dtype=dtype)
                ):
                    raise ValueError(f"Imported LoRA checkpoint differs from the pinned serving base: {name}")

        self._master_action(compare)

    def await_activation(self) -> bool:
        required = self.context.record.get("activation_required", self.context.record["generation"] > 0)
        if not required:
            return True
        while True:
            decision = None
            if self.rank == 0:
                try:
                    if self.stop_requested():
                        decision = {"kind": "STOP"}
                        record = None
                    else:
                        try:
                            record = read_json(self.context.control / "activation.json")
                        except FileNotFoundError:
                            record = None
                    if record is not None:
                        if record.get("schema_version") != 1 or any(
                            type(record.get(key)) is not type(value) or record.get(key) != value
                            for key, value in self.context.identity.items()
                        ):
                            raise ValueError("Activation is not addressed to this trainer")
                        if not is_identity_token(record.get("operation_id")):
                            raise ValueError("Invalid elastic operation_id")
                        if self.authorized_command(record):
                            decision = {"kind": "ACTIVATE"}
                except Exception as error:
                    decision = {"kind": "ERROR", "error": f"{type(error).__name__}: {str(error)[:1000]}"}
            decision = self.broadcast(decision)
            if decision is not None and decision["kind"] == "ERROR":
                raise ValueError(decision["error"])
            if decision is not None and decision["kind"] == "STOP":
                return False
            if decision is not None and decision["kind"] == "ACTIVATE":
                return True
            time.sleep(0.1)

    def save_full(self, model: Any, optimizer: Any, scheduler: Any, progress: Any, operation_id: str) -> Path:
        import torch.distributed as dist
        from torch.distributed.checkpoint.state_dict_saver import save

        from prime_rl.trainer.ckpt import AppState

        cut_progress = dataclasses.replace(progress, step=self.completed_step)
        state = AppState(model, [optimizer], scheduler, cut_progress, self.registry.states, managed_checkpoint=True)
        optimizer_empty = [not bool(opt.state) for opt in state._get_base_optimizers()]
        path = self.context.path("checkpoint_dir") / f"generation_{self.context.record['generation']}" / operation_id
        with checkpoint_snapshots(self.registry):
            layouts = self._state_cut(
                step=self.completed_step, batch=self.completed_batch, optimizer_state_empty=optimizer_empty
            )
            self._master_action(lambda: path.mkdir(parents=True, exist_ok=False))
            dist.barrier()
            save({"app": state}, checkpoint_id=path / "dcp", process_group=self.checkpoint_process_group)
        dist.barrier()
        inventory = self._checkpoint_inventory(path / "dcp", "dcp")
        self._master_action(
            lambda: self._publish_checkpoint(
                path,
                operation_id,
                step=self.completed_step,
                batch=self.completed_batch,
                layouts=layouts,
                optimizer_state_empty=optimizer_empty,
                inventory=inventory,
            )
        )
        dist.barrier()
        return path

    def certify_ordinary_checkpoint(
        self, path: Path, progress: Any, *, optimizer_state_empty=None, prepare_local_write=None
    ) -> None:
        """Certify full ordinary DCP output without changing cadence or adding a save."""
        import torch.distributed as dist

        step = progress.step
        batch = self.current_batch if self.current_batch is not None else self.completed_batch
        if batch is None or batch.get("step") != step:
            raise ValueError("Ordinary elastic checkpoint has no matching consumed batch")
        layouts = self._state_cut(step=step, batch=batch, optimizer_state_empty=optimizer_state_empty)
        dist.barrier()
        inventory = self._checkpoint_inventory(path, ".", prepare_local_write=prepare_local_write)
        self._master_action(
            lambda: self._publish_checkpoint(
                path,
                f"periodic_{step}",
                step=step,
                batch=batch,
                layouts=layouts,
                optimizer_state_empty=optimizer_state_empty,
                inventory=inventory,
                dcp_subdir=".",
            )
        )
        dist.barrier()

    def _checkpoint_inventory(
        self, dcp_path: Path, dcp_subdir: str, *, prepare_local_write=None
    ) -> tuple[list[str], dict[str, Any]]:
        """Hash shards collectively, assigning saved writer IDs modulo the current world size."""
        return distributed_artifact_inventory(
            dcp_path,
            rank=self.rank,
            world_size=self.world_size,
            keep=lambda file: dcp_subdir != "." or file.name != "elastic_manifest.json",
            prepare_local_write=prepare_local_write,
        )

    def _publish_checkpoint(
        self, path, operation_id, *, step, batch, layouts, optimizer_state_empty, inventory, dcp_subdir="dcp"
    ):
        """One immutable manifest/ref contract for both existing DCP save paths."""
        dcp_path = path / dcp_subdir
        files, digests = inventory
        manifest = {
            "schema_version": 1,
            "identity": self.context.identity,
            "step": step,
            "next_step": step + 1,
            "consumed_batch": batch,
            "inventory": self.registry.inventory(),
            "state_layouts": layouts,
            "optimizer_state_empty": optimizer_state_empty,
            "publication": self.publication_ref(step),
            "artifacts": artifact_manifest(
                dcp_path, files, identity={**self.context.identity, "step": step}, digests=digests
            ),
        }
        if dcp_subdir == ".":
            manifest["dcp_subdir"] = "."
        manifest_path = path / "elastic_manifest.json"
        atomic_json(manifest_path, manifest, immutable=True)
        atomic_json(
            self.context.control / f"checkpoint_{operation_id}.json",
            {
                "schema_version": 1,
                **self.context.identity,
                "operation_id": operation_id,
                "step": step,
                "next_step": step + 1,
                "path": str(path),
                "manifest_path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            },
            immutable=True,
        )

    def certify_weight_checkpoint(self, path: Path, step: int, *, mark_stable=None) -> None:
        """Attest an ordinary HF save for GC without publishing it for serving."""
        import torch.distributed as dist

        dist.barrier()

        def publish():
            if mark_stable is not None:
                mark_stable()
            if not (path / "STABLE").is_file():
                raise ValueError("Ordinary weight checkpoint has not completed its stable save")
            manifest = weight_manifest(
                path,
                sorted(file.relative_to(path).as_posix() for file in path.rglob("*") if file.is_file()),
                identity={**self.context.identity, "step": step, "kind": "weight_checkpoint"},
            )
            manifest_path = self.context.path("scratch_dir") / "weight-checkpoint-manifests" / f"step_{step}.json"
            atomic_json(manifest_path, manifest, immutable=True)
            atomic_json(
                self.context.path("control_dir")
                / "weight-checkpoints"
                / f"generation_{self.context.record['generation']}"
                / f"step_{step}.json",
                {
                    "schema_version": 1,
                    **self.context.identity,
                    "step": step,
                    "path": str(path),
                    "manifest_path": str(manifest_path),
                    "sha256": sha256_file(manifest_path),
                },
                immutable=True,
            )

        self._master_action(publish)
        dist.barrier()

    def publication_ref(self, step: int) -> dict[str, Any] | None:
        self.join_publication()
        try:
            publication = read_json(self.context.path("canonical_dir") / "policy-publications" / f"step_{step}.json")
        except FileNotFoundError:
            if step in self.live_steps:
                # This cut's policy reached serving only live. Certifying it without its file
                # publication would silently downgrade recovery: fail closed.
                raise ValueError(
                    f"Policy step {step} was delivered live and has no file publication to certify"
                ) from None
            return None
        if publication.get("step") != step or publication.get("run_uid") != self.context.record["run_uid"]:
            raise ValueError("Checkpoint publication identity/cut mismatch")
        if sha256_file(publication["manifest_path"]) != publication.get("sha256"):
            raise ValueError("Checkpoint publication manifest changed")
        return publication

    def park(self, model: Any, optimizer: Any, scheduler: Any, progress: Any) -> bool:
        """Return True only for an explicit safe precommit RESUME; False means release."""
        import torch.distributed as dist

        self.settle_publication()
        stop = self.broadcast(self.pending_stop)
        if stop is None or stop.get("kind") != "STOP":
            raise RuntimeError("No synchronized STOP command")
        self.pending_stop = stop
        operation = stop["operation_id"]
        # A live-only completed step is exported now, at exactly this step, before any save binds it.
        self.materialize_live_policy(model)
        checkpoint = None
        if stop.get("save", True) and self.completed_step > 0:
            checkpoint = self.save_full(model, optimizer, scheduler, progress, operation)
        self.ack(
            "PARKED",
            operation,
            step=self.completed_step,
            next_step=self.completed_step + 1,
            checkpoint=str(checkpoint) if checkpoint is not None else None,
        )
        dist.barrier()
        if self.rank == 0:
            atomic_json(
                self.context.control / f"parked_{operation}.json",
                {
                    "schema_version": 1,
                    **self.context.identity,
                    "operation_id": operation,
                    "controller_term": stop["controller_term"],
                    "step": self.completed_step,
                    "next_step": self.completed_step + 1,
                    "checkpoint": str(checkpoint) if checkpoint is not None else None,
                    "world_size": self.world_size,
                },
                immutable=True,
            )
        started = time.monotonic()
        while True:
            decision = None
            if self.rank == 0:
                try:
                    reason = (
                        "DEADLINE_EXPIRED"
                        if time.time() >= self.context.record["deadline"]
                        else "HARD_PARK_EXPIRED"
                        if time.monotonic() - started >= self.context.record.get("hard_park_seconds", 600.0)
                        else None
                    )
                    if reason is not None:
                        decision = {"kind": "EXPIRED", "reason": reason, "controller_term": stop["controller_term"]}
                    else:
                        command = self.command()
                        if command is not None and command["operation_id"] == operation:
                            if command["kind"] == "RELEASE":
                                decision = {"kind": "RELEASE", "controller_term": command["controller_term"]}
                            elif command["kind"] == "RESUME":
                                if command.get("checkpoint_committed") is not False:
                                    raise ValueError("RESUME requires explicit precommit proof")
                                decision = {"kind": "RESUME", "controller_term": command["controller_term"]}
                except Exception as error:
                    decision = {"kind": "ERROR", "error": f"{type(error).__name__}: {str(error)[:1000]}"}
            decision = self.broadcast(decision)
            if decision is not None and decision["kind"] == "ERROR":
                raise ValueError(decision["error"])
            if decision is not None and decision["kind"] in {"RELEASE", "RESUME", "EXPIRED"}:
                self.ack(
                    decision["kind"],
                    operation,
                    step=self.completed_step,
                    controller_term=decision["controller_term"],
                    **({"reason": decision["reason"]} if decision["kind"] == "EXPIRED" else {}),
                )
                dist.barrier()
                self._resumed_operation = operation
                self.pending_stop = None
                if decision["kind"] != "RESUME":
                    self.shutdown_transfer()
                return decision["kind"] == "RESUME"
            time.sleep(0.1)

    def publish_artifact_async(
        self,
        path: Path,
        *,
        step: int,
        kind: str,
        base_model: str,
        written_shards: dict[str, WrittenShard] | None = None,
    ) -> None:
        """Rank zero: start this step's publication after the previous one has fully committed.

        The remaining export readback overlaps the next update. A failure surfaces at the
        next join, which every publication reader and lifecycle boundary performs.
        """
        self.join_publication()
        if self._publisher is None:
            self._publisher = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="publication")
        # The materialization binding is taken here, on the caller's thread, so the producer may
        # prune it once the exporter returned without racing this background publication.
        self._publication = self._publisher.submit(
            self.publish_artifact,
            path,
            step=step,
            kind=kind,
            base_model=base_model,
            written_shards=written_shards,
            materializes=self.materializes.get(step),
        )

    def join_publication(self) -> None:
        """Rank zero: wait for the in-flight publication and re-raise its failure."""
        future, self._publication = self._publication, None
        if future is not None:
            future.result()

    def settle_publication(self) -> None:
        """Collective: no rank passes a lifecycle boundary with an uncommitted publication."""
        self._master_action(self.join_publication)

    def publish_artifact(
        self,
        path: Path,
        *,
        step: int,
        kind: str,
        base_model: str,
        written_shards: dict[str, WrittenShard] | None = None,
        materializes: dict[str, Any] | None = None,
    ) -> None:
        """Called by the existing filesystem publisher after all export bytes exist."""
        binding = materializes if materializes is not None else self.materializes.get(step)
        identity = {key: self.context.record[key] for key in ("run_uid", "attempt_uid", "term", "generation")}
        branch = self.context.record.get("branch_id", identity["attempt_uid"])
        if branch != identity["attempt_uid"]:
            identity["branch_id"] = branch  # in-attempt branch n >= 1; branch 0 bytes unchanged
        identity.update(step=step, kind=kind, base_model=base_model)
        manifest = weight_manifest(
            path,
            sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() and p.name != "STABLE"),
            identity=identity,
            written_shards=written_shards,
        )
        manifest_path = self.context.path("scratch_dir") / "publication-manifests" / f"step_{step}.json"
        atomic_json(manifest_path, manifest, immutable=True)
        atomic_json(path / "STABLE", {"schema_version": 1, **identity}, immutable=True)
        atomic_json(
            self.context.path("canonical_dir") / "policy-publications" / f"step_{step}.json",
            {
                "schema_version": 1,
                **identity,
                "path": str(path),
                "manifest_path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
                **({"materializes": binding} if binding is not None else {}),
            },
            immutable=True,
        )


def restore_intent(record: dict[str, Any]) -> str:
    """ATTEMPT_START repeats the attempt's own start recipe; CONTINUATION restores full state.

    Absent (today's contexts), generation 0 is the attempt start and later generations continue.
    """
    intent = record.get("restore_intent", "ATTEMPT_START" if record["generation"] == 0 else "CONTINUATION")
    if intent not in ("ATTEMPT_START", "CONTINUATION"):
        raise ValueError("Unknown trainer restore intent")
    return intent


def cold_restore_allowed(record: dict[str, Any], cold: dict[str, Any]) -> bool:
    """A cold (ordinary-layout) restore starts an execution: generation 0 today, or a branch start,
    which always carries an explicit restore intent. Reshape generations never do."""
    return cold.get("schema_version") == 1 and (record["generation"] == 0 or "restore_intent" in record)


def check_restore_flags(configuration: Any, intent: str) -> None:
    """One-time manual resume flags belong to the attempt's start only.

    An automatic continuation restores the complete certified state or does not start.
    """
    if intent == "CONTINUATION" and any(getattr(configuration, flag) for flag in ONE_TIME_RESTORE_FLAGS):
        raise ValueError("A continuation restore cannot apply one-time manual checkpoint flags")


def generation_seed(seed: int, generation: int, rank: int) -> int:
    """Recorded rank streams, never a claim of sample-level stochastic replay."""
    payload = json.dumps([seed, generation, rank], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)
