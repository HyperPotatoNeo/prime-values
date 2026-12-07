"""Value lifecycle evidence preserves independent counters and explicit reset semantics."""

from pathlib import Path

import pytest

from prime_rl.utils.elastic_execution.storage import read_json, sha256_file
from prime_rl.utils.elastic_execution.value import ValueExecution


@pytest.fixture
def execution(tmp_path):
    context = {
        "schema_version": 1,
        "run_uid": "run",
        "attempt_uid": "attempt",
        "term": 1,
        "generation": 0,
        "slot_uid": "value-slot",
        "pod_uid": "value-pod",
        "incarnation": "value-process",
        "role": "value_trainer",
        "control_dir": str(tmp_path / "control"),
        "branch_id": "branch",
    }
    return ValueExecution(context, rank=0, barrier=lambda: None)


def checkpoint(execution, tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / ".metadata").write_bytes(b"metadata")
    (root / "rank_0.distcp").write_bytes(b"model optimizer scheduler")
    execution.checkpoint(root, 17)
    return root


def test_group_start_lower_bound_is_cumulative_and_token_provenance_stays_unknown(execution, tmp_path):
    execution.observed_update(84)
    execution.observed_update(12)
    root = checkpoint(execution, tmp_path)
    saved = read_json(root / "value_manifest.json")
    assert (saved["version"], saved["source_policy_lower_bound"], saved["source_policy_bounds"]) == (17, 84, "unknown")
    assert len(saved["artifacts"]["files"]) == 2


def test_restore_reports_replay_reset_and_keeps_unknown_inherited_provenance(execution, tmp_path):
    execution.observed_update(84)
    root = checkpoint(execution, tmp_path)
    restored = ValueExecution(
        {
            **execution.context,
            "attempt_uid": "successor",
            "incarnation": "new-process",
            "control_dir": str(tmp_path / "new-control"),
            "value_manifest_sha256": sha256_file(root / "value_manifest.json"),
        },
        rank=0,
        barrier=lambda: None,
    )
    restored.restore_metadata(root, version=17)
    restored.restored(17, restored=True)
    report = read_json(Path(restored.context["control_dir"]) / "value-restore.json")
    assert (report["model_state"], report["version"], report["replay"], report["source_policy_bounds"]) == (
        "restored",
        17,
        "fresh/reset",
        "unknown",
    )
    restored.observed_update(20)
    assert restored.lower_bound == 84


def test_unqualified_legacy_bound_remains_readable_but_cannot_be_relabelled(execution, tmp_path):
    import json

    execution.observed_update(84)
    root = checkpoint(execution, tmp_path)
    path = root / "value_manifest.json"
    manifest = read_json(path)
    del manifest["source_policy_lower_bound_branch"]
    path.write_text(json.dumps(manifest))
    execution.context["value_manifest_sha256"] = sha256_file(path)
    execution.restore_metadata(root, version=17)
    assert execution.lower_bound is None
    execution.observed_update(20)
    assert execution.lower_bound == 20


def test_corrupt_or_unpinned_value_checkpoint_never_claims_restored(execution, tmp_path):
    root = checkpoint(execution, tmp_path)
    with pytest.raises(ValueError, match="pinned manifest"):
        execution.restore_metadata(root, version=17)
    execution.context["value_manifest_sha256"] = sha256_file(root / "value_manifest.json")
    (root / "rank_0.distcp").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        execution.restore_metadata(root, version=17)
    assert not (Path(execution.context["control_dir"]) / "value-restore.json").exists()


def test_finalized_and_closed_are_separate_evidence_not_extra_updates(execution, tmp_path):
    execution.observed_update(84)
    checkpoint(execution, tmp_path)
    execution.finalized(17, stage="STATE_FINALIZED")
    control = Path(execution.context["control_dir"])
    assert (control / "value-state_finalized.json").exists()
    assert not (control / "value-closed.json").exists()
    execution.finalized(17, stage="CLOSED")
    record = read_json(control / "value-closed.json")
    assert (record["version"], record["source_policy_lower_bound"], record["stage"]) == (17, 84, "CLOSED")


def test_elastic_critic_snapshot_owner_and_frozen_restore_selection(tmp_path):
    from types import SimpleNamespace

    from prime_rl.utils.elastic_execution.value import plan_value_checkpoints

    pinned = {"owner_pin_aware_gc": True, "restored_step": 0}
    # Fresh launch with periodic value checkpoints off: one final learned-critic snapshot owner.
    assert plan_value_checkpoints(None, pinned) == {
        "manager": "final_snapshot",
        "resume_step": None,
        "resume_path": None,
    }
    # Recovery restores that snapshot at its frozen version; no user checkpoint config needed.
    snapshot = str(tmp_path / "value/checkpoints/step_7")
    restored = plan_value_checkpoints(None, {**pinned, "restored_step": 7, "resume_checkpoint": snapshot})
    assert (restored["manager"], restored["resume_step"], str(restored["resume_path"])) == (
        "final_snapshot",
        7,
        snapshot,
    )
    # Configured value checkpoints keep the user's owner and explicit selector (manual cold semantics).
    configured = SimpleNamespace(resume_step=7)
    assert (
        plan_value_checkpoints(configured, {**pinned, "restored_step": 7, "resume_checkpoint": snapshot})["manager"]
        == "configured"
    )
    for bad in (None, -1):
        with pytest.raises(ValueError, match="independently resolved explicit version"):
            plan_value_checkpoints(
                SimpleNamespace(resume_step=bad), {**pinned, "restored_step": 7, "resume_checkpoint": snapshot}
            )
    # Without the pin-aware contract nothing can be published: recovery must use an older
    # verified checkpoint or a labelled reset, never a silent fresh critic restore.
    assert plan_value_checkpoints(None, {"restored_step": 0})["manager"] is None
    with pytest.raises(ValueError, match="frozen explicit version"):
        plan_value_checkpoints(None, {"restored_step": 7, "resume_checkpoint": snapshot})
    with pytest.raises(ValueError, match="frozen explicit version"):
        plan_value_checkpoints(None, {**pinned, "restored_step": 0, "resume_checkpoint": snapshot})
    with pytest.raises(ValueError, match="disagrees"):
        plan_value_checkpoints(configured, {**pinned, "restored_step": 3, "resume_checkpoint": snapshot})
    with pytest.raises(ValueError, match="pin-aware"):
        plan_value_checkpoints(configured, {"restored_step": 7})


SHARD_BYTES = 1 << 20


def _restore_rank(rank, world_size, init_file, root, digest, versions, results):
    """One real Gloo value-trainer rank: count shard bytes it reads during restore_metadata."""
    import collections
    import datetime
    import os

    import torch.distributed as dist

    reads = collections.Counter()
    shards = {os.stat(path).st_ino: path for path in Path(root).glob("*.distcp")}
    original = os.fdopen

    class Counting:
        def __init__(self, stream, inode):
            self._stream, self._inode = stream, inode

        def readinto(self, buffer):
            count = self._stream.readinto(buffer)
            reads[self._inode] += count or 0
            return count

        def read(self, *args):
            data = self._stream.read(*args)
            reads[self._inode] += len(data)
            return data

        def __getattr__(self, name):
            return getattr(self._stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._stream.__exit__(*args)

    os.fdopen = lambda fd, *a, **k: Counting(original(fd, *a, **k), os.fstat(fd).st_ino)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    context = {
        "schema_version": 1,
        "run_uid": "run",
        "attempt_uid": "successor",
        "term": 1,
        "generation": 0,
        "slot_uid": "value-slot",
        "pod_uid": "value-pod",
        "incarnation": f"rank-{rank}",
        "role": "value_trainer",
        "control_dir": str(Path(root).parent / "control"),
        "branch_id": "branch",
        "value_manifest_sha256": digest,
    }
    execution = ValueExecution(context, rank=rank, barrier=dist.barrier, world_size=world_size)
    try:
        manifest = execution.restore_metadata(root, version=versions[rank])
        outcome = ("ok", manifest["version"], execution.lower_bound, execution.last_checkpoint["sha256"])
    except ValueError as error:
        outcome = ("error", str(error))
    dist.destroy_process_group()
    results.put((rank, outcome, sum(reads[inode] for inode in shards)))


def _distributed_restore(tmp_path, execution, *, world_size=4, versions=None, corrupt=False, pin=True):
    torch = pytest.importorskip("torch")
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / ".metadata").write_bytes(b"metadata")
    for rank in range(world_size):
        (root / f"__{rank}_0.distcp").write_bytes(bytes([rank]) * SHARD_BYTES)
    execution.observed_update(84)
    execution.checkpoint(root, 17)
    digest = sha256_file(root / "value_manifest.json") if pin else None
    if corrupt:
        (root / "__3_0.distcp").write_bytes(b"\xff" * SHARD_BYTES)
    context = torch.multiprocessing.get_context("spawn")
    results = context.Queue()
    processes = [
        context.Process(
            target=_restore_rank,
            args=(rank, world_size, tmp_path / "gloo-init", str(root), digest, versions or [17] * world_size, results),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
    hung = [process.pid for process in processes if process.is_alive()]
    for process in processes:
        if process.is_alive():
            process.kill()
    assert not hung, f"value-trainer ranks hung in restore: {hung}"
    gathered = sorted(results.get(timeout=5) for _ in processes)
    return gathered, world_size * SHARD_BYTES


def test_distributed_critic_restore_reads_the_checkpoint_once_with_gloo(execution, tmp_path):
    gathered, total = _distributed_restore(tmp_path, execution)
    assert [outcome[0] for _, outcome, _ in gathered] == ["ok"] * 4
    # Selected independent version and provenance reach every rank from the one validation.
    assert {outcome[1:] for _, outcome, _ in gathered} == {(17, 84, gathered[0][1][3])}
    assert [read for _, _, read in gathered] == [total, 0, 0, 0]


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("corrupt", "failed on rank 0: ValueError: Artifact size/hash mismatch"),
        ("unpinned", "failed on rank 0: ValueError: Critic restore requires its explicit pinned manifest digest"),
        ("rank_disagrees", "ranks selected different critic checkpoints"),
    ],
)
def test_invalid_distributed_critic_restore_fails_on_every_rank_without_hanging(execution, tmp_path, case, match):
    gathered, _ = _distributed_restore(
        tmp_path,
        execution,
        corrupt=case == "corrupt",
        pin=case != "unpinned",
        versions=[17, 17, 16, 17] if case == "rank_disagrees" else None,
    )
    assert [outcome[0] for _, outcome, _ in gathered] == ["error"] * 4
    assert all(match in outcome[1] for _, outcome, _ in gathered)
    assert not (Path(execution.context["control_dir"]).parent / "control" / "value-restore.json").exists()
