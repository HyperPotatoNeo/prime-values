"""Enabled-only independent-value checkpoint and shutdown evidence.

Policy trainer generations never construct or reset this retained owner. The
existing value runtime owns updates, publication, replay and checkpoint cadence.
"""

from pathlib import Path

from prime_rl.utils.elastic_execution.context import identity, load_context
from prime_rl.utils.elastic_execution.storage import (
    artifact_manifest,
    atomic_json,
    distributed_artifact_inventory,
    read_json,
    sha256_file,
    verify_artifact_manifest,
)


def plan_value_checkpoints(ckpt, context):
    """Elastic critic checkpoint owner and frozen restore selection (ordinary runs never call this).

    Returns ``{"manager": "configured" | "final_snapshot" | None, "resume_step", "resume_path"}``.

    - ``configured``: the user's value checkpoint config, unchanged.
    - ``final_snapshot``: periodic value checkpoints are off, so the same CheckpointManager owner
      exists only to publish one final learned-critic snapshot when the trainer finishes (stop,
      pause or recovery quiesce). It never saves periodically.
    - None: no pin-aware retention contract, so no snapshot can be published; recovery then
      falls back to an older verified critic checkpoint or a labelled reset.

    The restore version comes from the frozen selection in the role context: the user's explicit
    ``resume_step`` when value checkpoints are configured, else the context's ``restored_step``.
    """
    pin_aware = context.get("owner_pin_aware_gc") is True
    if ckpt is not None and not pin_aware:
        raise ValueError("Enabled value checkpoints require an installed owner pin-aware GC contract")
    manager = "configured" if ckpt is not None else "final_snapshot" if pin_aware else None
    raw = context.get("resume_checkpoint")
    resume_step = None if ckpt is None else ckpt.resume_step
    if raw is not None:
        if ckpt is None:
            resume_step = context.get("restored_step")
            if manager is None or type(resume_step) is not int or resume_step < 1:
                raise ValueError("Elastic critic restore requires its frozen explicit version")
        elif type(resume_step) is not int or resume_step < 1:
            raise ValueError("Elastic critic restore requires its independently resolved explicit version")
        if not Path(raw).is_absolute():
            raise ValueError("Value resume_checkpoint must be an absolute selected checkpoint")
    if context["restored_step"] != (resume_step if resume_step is not None else 0):
        raise ValueError("Value context disagrees with its independently selected resume version")
    return {"manager": manager, "resume_step": resume_step, "resume_path": None if raw is None else Path(raw)}


def qualified_policy_lower_bound(manifest, branch):
    """A group-start witness is comparable only on its explicitly recorded policy branch."""
    lower = manifest.get("source_policy_lower_bound")
    if lower is not None and (type(lower) is not int or lower < 0):
        raise ValueError("Invalid critic group-start policy lower bound")
    witness = manifest.get("source_policy_lower_bound_branch")
    if witness is None:
        return None  # Older writers could relabel an inherited maximum with the new critic branch.
    if not isinstance(witness, str) or not witness or witness != manifest.get("branch_id") or lower is None:
        raise ValueError("Invalid critic group-start policy branch")
    return lower if witness == branch else None


class ValueExecution:
    def __init__(self, context, *, rank, barrier, world_size=1):
        self.context, self.rank, self.barrier, self.world_size = context, rank, barrier, world_size
        self.last_checkpoint = None
        self.lower_bound = None
        self.branch_id = context.get("branch_id", context["attempt_uid"])
        self.state_finalized = False

    @classmethod
    def from_environment(cls, *, rank, barrier, world_size=1):
        context = load_context(expected_role="value_trainer")
        return None if context is None else cls(context, rank=rank, barrier=barrier, world_size=world_size)

    def restore_metadata(self, path, *, version):
        """Validate the selected critic once, on rank zero; every rank then fails or succeeds together.

        One restore-time ``all_gather_object`` carries each rank's own selection and rank zero's
        result or error, so every rank applies the same decision (no rank waits on a peer that
        raised). The normal sharded DCP load that follows reads only each rank's own shards.
        """
        path = Path(path)
        observation = {"request": {"path": str(path), "version": version}, "result": None, "error": None}
        if self.rank == 0:
            try:
                manifest = self._validate_restore(path, version)
                observation["result"] = {
                    "manifest": manifest,
                    "lower_bound": self.lower_bound,
                    "checkpoint": self.last_checkpoint,
                }
            except Exception as error:
                observation["error"] = f"{type(error).__name__}: {str(error)[:1000]}"
        if self.world_size == 1:
            observations = [observation]
        else:
            import torch.distributed as dist

            observations = [None] * self.world_size
            dist.all_gather_object(observations, observation)
        leader = observations[0]
        if any(other["request"] != leader["request"] for other in observations):
            raise ValueError("Value trainer ranks selected different critic checkpoints")
        if leader["error"] is not None:
            raise ValueError(f"Critic restore validation failed on rank 0: {leader['error']}")
        self.lower_bound = leader["result"]["lower_bound"]
        self.last_checkpoint = leader["result"]["checkpoint"]
        return leader["result"]["manifest"]

    def _validate_restore(self, path, version):
        manifest = read_json(path / "value_manifest.json")
        expected_hash = self.context.get("value_manifest_sha256")
        if expected_hash is None:
            raise ValueError("Critic restore requires its explicit pinned manifest digest")
        if sha256_file(path / "value_manifest.json") != expected_hash:
            raise ValueError("Selected value checkpoint manifest changed")
        if (
            type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1
            or manifest.get("owner") != "value_trainer"
            or type(manifest.get("version")) is not int
            or manifest["version"] != version
            or manifest.get("dcp_subdir") != "."
        ):
            raise ValueError("Unsupported/mismatched independent value checkpoint")
        verify_artifact_manifest(path, manifest["artifacts"])
        if (
            any(
                manifest["artifacts"]["identity"].get(key) != manifest.get("identity", {}).get(key)
                for key in ("run_uid", "attempt_uid", "term", "generation")
            )
            or manifest["artifacts"]["identity"].get("version") != version
        ):
            raise ValueError("Value shard inventory belongs to another owner/version")
        expected = {entry["path"] for entry in manifest["artifacts"]["files"]}
        actual = {
            file.relative_to(path).as_posix()
            for file in path.rglob("*")
            if file.is_file() and file.name != "value_manifest.json"
        }
        if ".metadata" not in expected or expected != actual:
            raise ValueError("Incomplete independent value checkpoint")
        self.lower_bound = qualified_policy_lower_bound(manifest, self.branch_id)
        self.last_checkpoint = {
            "path": str(path),
            "manifest_path": str(path / "value_manifest.json"),
            "sha256": sha256_file(path / "value_manifest.json"),
            "version": version,
        }
        return manifest

    def restored(self, version, *, restored):
        if self.rank == 0:
            atomic_json(
                Path(self.context["control_dir"]) / "value-restore.json",
                {
                    "schema_version": 1,
                    **identity(self.context, process=True),
                    "version": version,
                    "model_state": "restored" if restored else "fresh",
                    "replay": "fresh/reset",
                    "checkpoint": self.last_checkpoint,
                    "source_policy_lower_bound": self.lower_bound,
                    "source_policy_lower_bound_branch": self.branch_id if self.lower_bound is not None else None,
                    "source_policy_bounds": "unknown",
                    "privileged_context": "unchanged configured owner contract",
                },
                immutable=True,
            )

    def observed_update(self, group_start_max):
        if type(group_start_max) is not int or group_start_max < 0:
            raise ValueError("Invalid recorded critic group-start policy version")
        self.lower_bound = group_start_max if self.lower_bound is None else max(self.lower_bound, group_start_max)

    def checkpoint(self, path, version):
        if type(version) is not int or version < 1:
            raise ValueError("Value checkpoint must identify a completed independent update")
        self.barrier()
        path = Path(path)
        files, digests = distributed_artifact_inventory(
            path, rank=self.rank, world_size=self.world_size, keep=lambda file: file.name != "value_manifest.json"
        )
        if self.rank == 0:
            manifest = {
                "schema_version": 1,
                "owner": "value_trainer",
                "identity": identity(self.context, process=True),
                "version": version,
                "dcp_subdir": ".",
                "branch_id": self.branch_id,
                "source_policy_lower_bound": self.lower_bound,
                "source_policy_lower_bound_branch": self.branch_id if self.lower_bound is not None else None,
                "source_policy_bounds": "unknown",
                "replay": "not serialized; fresh/reset on ordinary cold resume",
                "artifacts": artifact_manifest(
                    path, files, identity={**identity(self.context), "version": version}, digests=digests
                ),
            }
            if ".metadata" not in files:
                raise ValueError("Value checkpoint has no DCP metadata")
            atomic_json(path / "value_manifest.json", manifest, immutable=True)
            self.last_checkpoint = {
                "schema_version": 1,
                **identity(self.context),
                "path": str(path),
                "manifest_path": str(path / "value_manifest.json"),
                "sha256": sha256_file(path / "value_manifest.json"),
                "version": version,
                "branch_id": manifest["branch_id"],
                "source_policy_lower_bound": self.lower_bound,
                "source_policy_lower_bound_branch": self.branch_id if self.lower_bound is not None else None,
                "source_policy_bounds": "unknown",
            }
            atomic_json(
                Path(self.context["control_dir"]) / "value-checkpoints" / f"version_{version}.json",
                self.last_checkpoint,
                immutable=True,
            )
        self.barrier()

    def finalized(self, version, *, stage):
        if stage not in ("STATE_FINALIZED", "CLOSED"):
            raise ValueError("Unknown value finalization stage")
        if stage == "CLOSED" and not self.state_finalized:
            raise ValueError("Value state/save/metrics finalization must precede CLOSED")
        self.barrier()
        if self.rank == 0:
            atomic_json(
                Path(self.context["control_dir"]) / f"value-{stage.lower()}.json",
                {
                    "schema_version": 1,
                    **identity(self.context, process=True),
                    "stage": stage,
                    "version": version,
                    "checkpoint": self.last_checkpoint,
                    "source_policy_lower_bound": self.lower_bound,
                    "source_policy_lower_bound_branch": self.branch_id if self.lower_bound is not None else None,
                    "source_policy_bounds": "unknown",
                    "replay": "not serialized; fresh/reset on cold resume",
                },
                immutable=True,
            )
        self.barrier()
        if stage == "STATE_FINALIZED":
            self.state_finalized = True
