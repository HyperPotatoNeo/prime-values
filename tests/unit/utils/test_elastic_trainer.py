"""Control/state tests; owner planning uses real CPU Torch, not a mocked serializer."""

import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from prime_rl.utils.elastic_execution.storage import atomic_json, read_json
from prime_rl.utils.elastic_execution.trainer import StateRegistry, TrainerContext, TrainerLifecycle, generation_seed


@pytest.fixture
def lifecycle(tmp_path, monkeypatch):
    record = {
        "schema_version": 1,
        "run_uid": "run",
        "attempt_uid": "attempt",
        "term": 1,
        "generation": 0,
        "slot_uid": "head",
        "pod_uid": "pod",
        "incarnation": "process",
        "role": "trainer",
        "control_dir": str(tmp_path / "control"),
        "canonical_dir": str(tmp_path / "canonical"),
        "scratch_dir": str(tmp_path / "scratch"),
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "orchestrator_config": str(tmp_path / "orch.json"),
        "authority_path": str(tmp_path / "authority.json"),
        "restored_step": 0,
        "seed": 42,
        "deadline": time.time() + 60,
        "hard_park_seconds": 1,
    }
    path = tmp_path / "context.json"
    atomic_json(
        tmp_path / "authority.json", {"schema_version": 1, "run_uid": "run", "attempt_uid": "attempt", "term": 1}
    )
    atomic_json(path, record)
    monkeypatch.setenv("PRIME_ELASTIC_CONTEXT", str(path))
    return TrainerLifecycle(TrainerContext.from_environment(), rank=0, world_size=1)


def command(lifecycle, kind="STOP", **kwargs):
    record = {
        "schema_version": 1,
        **lifecycle.context.identity,
        "controller_term": 1,
        "kind": kind,
        "operation_id": "resize",
        **kwargs,
    }
    atomic_json(lifecycle.context.control / "command.json", record)
    return record


@pytest.fixture
def single_rank_dist(monkeypatch):
    torch = ModuleType("torch")
    dist = ModuleType("torch.distributed")
    dist.barrier = lambda: None
    dist.broadcast_object_list = lambda payload, src: None
    dist.all_gather_object = lambda reports, value: reports.__setitem__(slice(None), [value] * len(reports))
    torch.distributed = dist
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)


def test_idle_stop_does_not_need_a_batch(lifecycle):
    command(lifecycle)

    def unexpected_prepare():
        raise AssertionError("STOP must not wait for canonical data")

    assert lifecycle.training_decision(unexpected_prepare, None) == ({"kind": "STOP"}, None)


def test_activated_final_restore_uses_completed_save_cursor_without_an_update(lifecycle):
    lifecycle.completed_step = 4
    progress = SimpleNamespace(step=5)
    updates = []
    while not lifecycle.target_reached(4, progress):
        updates.append(progress.step)
    assert updates == []
    assert (progress.step, lifecycle.completed_step) == (4, 4)
    with pytest.raises(ValueError, match="exceeds"):
        lifecycle.target_reached(3, progress)
    assert lifecycle.target_reached(None, progress) is False
    assert lifecycle.target_reached(5, progress) is False


def test_stop_after_preparation_keeps_original_batch_for_abort(lifecycle):
    prepared = {"step": 1, "sha256": "original"}

    def prepare():
        command(lifecycle)
        return prepared

    decision, pending = lifecycle.training_decision(prepare, None)
    assert (decision, pending) == ({"kind": "STOP"}, {"step": 1, "sha256": "original"})
    command(lifecycle, "RESUME", checkpoint_committed=False)

    def no_repacking():
        raise AssertionError("Safe abort must preserve the already prepared batch")

    assert lifecycle.training_decision(no_repacking, pending) == ({"kind": "TRAIN", "batch": prepared}, prepared)


@pytest.mark.parametrize("override", [{"generation": 8}, {"term": True}, {"pod_uid": "replaced"}])
def test_wrong_generation_or_process_cannot_stop_trainer(lifecycle, override):
    command(lifecycle, **override)
    with pytest.raises(ValueError, match="does not match"):
        lifecycle.stop_requested()


def test_controller_term_is_checked_against_supervisor_authority(lifecycle):
    command(lifecycle, controller_term=2)
    with pytest.raises(ValueError, match="unknown controller term"):
        lifecycle.stop_requested()
    atomic_json(
        lifecycle.context.path("authority_path"),
        {"schema_version": 1, "run_uid": "run", "attempt_uid": "attempt", "term": 2},
    )
    assert lifecycle.stop_requested() is True
    command(lifecycle, controller_term=1)
    assert lifecycle.command() is None


def test_inventory_rejects_missing_extra_and_changed_schema():
    class Controller:
        def state_dict(self):
            return {"coefficient": 0.7, "updates": 13}

        def load_state_dict(self, state):
            self.loaded = state

    registry = StateRegistry()
    controller = Controller()
    registry.register_callable("adaptive", controller)
    saved = registry.inventory()
    registry.validate(saved)
    for wrong in (
        [],
        saved + [{"name": "lost"}],
        [{**saved[0], "schema_version": 2}],
        [{**saved[0], "schema_version": True}],
        [{**saved[0], "schema_version": 1.0}],
        [{**saved[0], "implementation": "other.Controller"}],
    ):
        with pytest.raises(ValueError, match="inventory/schema"):
            registry.validate(wrong)
    assert registry.states == {"adaptive": controller}
    with pytest.raises(ValueError, match="Duplicate/reserved"):
        registry.register("adaptive", controller)


def test_partial_state_interface_rejects_instead_of_resetting():
    registry = StateRegistry()
    with pytest.raises(ValueError, match="Incomplete state interface"):
        registry.register_callable("custom_loss", SimpleNamespace(state_dict=lambda: {"window": [1, 2]}))


def test_legacy_state_mapping_writes_cannot_escape_inventory_or_discard_an_owner():
    registry = StateRegistry()
    owner = SimpleNamespace(state_dict=lambda: {"count": 17}, load_state_dict=lambda value: None)
    legacy_alias = registry.states
    legacy_alias["adaptive"] = owner
    assert [entry["name"] for entry in registry.inventory()] == ["adaptive"]
    assert registry.layouts()["adaptive"] == {
        "kind": "dict",
        "items": {"count": {"kind": "int"}},
    }
    with pytest.raises(ValueError, match="Duplicate/reserved"):
        legacy_alias["adaptive"] = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda value: None)
    with pytest.raises(ValueError, match="cannot be discarded"):
        legacy_alias.clear()
    assert registry.states["adaptive"] is owner


def test_runtime_owner_missing_from_preflight_cannot_reuse_colocation_proof(lifecycle, monkeypatch):
    # The public checkpoint planner needs real Tensor/type metadata. Only the
    # single-rank collective is isolated; the owner capability gate runs normally.
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setattr(dist, "all_gather_object", lambda reports, value: reports.__setitem__(0, value))
    lifecycle.context.record["colocation_validated"] = True
    lifecycle.registry.states["future_state"] = SimpleNamespace(
        state_dict=lambda: {"count": 1},
        load_state_dict=lambda value: None,
        resource_requirements={"per_rank_host_bytes": 4096},
    )
    with pytest.raises(ValueError, match="colocation footprint"):
        lifecycle.validate_resources()
    lifecycle.context.record["colocation_validated"] = False
    assert lifecycle.validate_resources()["unverified_stateful_owners"] == ["future_state"]


@pytest.mark.parametrize("runtime", [{"per_rank_gpu_bytes": 1 << 36}, None])
def test_runtime_descriptor_differing_from_admission_cannot_reuse_colocation_proof(lifecycle, monkeypatch, runtime):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setattr(dist, "all_gather_object", lambda reports, value: reports.__setitem__(0, value))
    admitted = {"per_rank_gpu_bytes": 4096}
    lifecycle.context.record.update(
        colocation_validated=True,
        trainer_resources={"component_declarations": [{"owner": "loss", "requirements": admitted, "kwargs": {"n": 1}}]},
    )
    loss = SimpleNamespace(
        state_dict=lambda: {"count": 1}, load_state_dict=lambda value: None, resource_requirements=dict(admitted)
    )
    lifecycle.registry.register_callable("loss", loss)
    assert lifecycle.validate_resources()["unverified_stateful_owners"] == []
    loss.resource_requirements = runtime  # every rank agrees with the others, not with what was admitted
    with pytest.raises(ValueError, match="colocation footprint"):
        lifecycle.validate_resources()
    lifecycle.context.record["colocation_validated"] = False
    assert lifecycle.validate_resources()["unverified_stateful_owners"] == ["loss"]


@pytest.mark.parametrize("placement", ["resident_models", "dedicated_models"])
def test_declared_required_resident_owner_cannot_disappear_from_checkpoint_inventory(
    lifecycle, single_rank_dist, placement
):
    lifecycle.context.record["trainer_resources"] = {
        placement: [{"owner": "future_reference", "requires_checkpoint_state": True}]
    }
    with pytest.raises(ValueError, match="Required resident checkpoint owner is unregistered"):
        lifecycle.validate_resources()


def test_dcp_template_cannot_silently_omit_saved_dynamic_window():
    class Controller:
        def __init__(self, window):
            self.window = window

        def state_dict(self):
            return {"window": self.window, "updates": 4}

        def load_state_dict(self, state):
            self.window = state["window"]

    saved = StateRegistry()
    saved.register("adaptive", Controller([0.3, 0.7]))
    resumed = StateRegistry()
    resumed.register("adaptive", Controller([]))
    with pytest.raises(ValueError, match="complete saved DCP template"):
        resumed.validate(saved.inventory(), saved.layouts())


def test_unconsumed_intent_is_not_completed_and_corruption_rejects(lifecycle):
    root = lifecycle.context.path("canonical_dir") / "step_1"
    root.mkdir(parents=True)
    payload = root / "train_rollouts.bin"
    payload.write_bytes(b"canonical")
    from prime_rl.utils.elastic_execution.storage import sha256_file

    intent = {
        "schema_version": 1,
        **lifecycle.context.identity,
        "step": 1,
        "path": str(payload),
        "sha256": sha256_file(payload),
        "size_bytes": 9,
    }
    atomic_json(lifecycle.context.path("scratch_dir") / "consumption-intent.json", intent)
    import prime_rl.utils.elastic_execution.trainer as trainer_module

    def no_payload_reread(path):
        raise AssertionError(f"hot path re-read {path}")

    original = trainer_module.sha256_file
    trainer_module.sha256_file = no_payload_reread
    try:
        # The receiver's digest of the decoded bytes is the identity; no second payload pass.
        assert lifecycle.batch_identity(1, dict(intent)) == intent
        assert lifecycle.completed_step == 0
        for verified in (None, {**intent, "sha256": "0" * 64}, {**intent, "step": 2}):
            with pytest.raises(ValueError, match="differs"):
                lifecycle.batch_identity(1, verified)
        atomic_json(lifecycle.context.path("scratch_dir") / "consumption-intent.json", {**intent, "sha256": "f" * 64})
        with pytest.raises(ValueError, match="differs"):
            lifecycle.batch_identity(1, dict(intent))  # durable record must equal what was verified
    finally:
        trainer_module.sha256_file = original


def test_release_only_never_saves_or_advances_scientific_state(lifecycle, single_rank_dist):
    stop = command(lifecycle, save=False)
    lifecycle.pending_stop = stop
    lifecycle.completed_step = 40

    def no_save(*args):
        raise AssertionError("Release-only must not start a checkpoint or update")

    lifecycle.save_full = no_save
    command(lifecycle, "RELEASE")
    assert lifecycle.park(None, None, None, SimpleNamespace(step=41)) is False
    parked = read_json(lifecycle.context.control / "parked_resize.json")
    assert (parked["step"], parked["next_step"], parked["checkpoint"]) == (40, 41, None)
    assert lifecycle.completed_step == 40


def test_stop_preempts_an_already_written_activation(lifecycle, single_rank_dist):
    lifecycle.context.record["activation_required"] = True
    atomic_json(
        lifecycle.context.control / "activation.json",
        {"schema_version": 1, **lifecycle.context.identity, "operation_id": "activate", "controller_term": 1},
    )
    command(lifecycle)
    assert lifecycle.await_activation() is False


def test_expired_idle_group_broadcasts_stop_and_exits_without_save(lifecycle, single_rank_dist, monkeypatch):
    lifecycle.completed_step = 40
    monkeypatch.setattr(time, "time", lambda: lifecycle.context.record["deadline"] + 1)
    lifecycle.context.path("authority_path").unlink()
    decision, pending = lifecycle.training_decision(lambda: pytest.fail("Expired trainer must not prepare data"), None)
    assert decision == {"kind": "STOP"}
    assert pending is None
    assert lifecycle.pending_stop["save"] is False
    lifecycle.save_full = lambda *args: pytest.fail("Expired boundary must preserve the last valid save")
    broadcasts = []
    lifecycle.broadcast = lambda value: broadcasts.append(value) or value
    assert lifecycle.park(None, None, None, SimpleNamespace(step=41)) is False
    assert broadcasts[-1]["kind"] == "EXPIRED"
    peer = TrainerLifecycle(lifecycle.context, rank=1, world_size=2)
    replies = iter(broadcasts)
    peer.broadcast = lambda _: next(replies)
    peer.completed_step = 40
    peer.save_full = lifecycle.save_full
    assert peer.park(None, None, None, SimpleNamespace(step=41)) is False
    assert (peer.completed_step, lifecycle.completed_step) == (40, 40)
    for rank in (0, 1):
        ack = read_json(lifecycle.context.control / "acks/process" / f"rank_{rank}_deadline-g0_EXPIRED.json")
        assert (ack["reason"], ack["step"]) == ("DEADLINE_EXPIRED", 40)


def test_hard_park_bound_is_a_synchronized_expiry(lifecycle, single_rank_dist, monkeypatch):
    lifecycle.pending_stop = command(lifecycle, save=False)
    observations = iter((0, 2))
    monkeypatch.setattr(time, "monotonic", lambda: next(observations))
    assert lifecycle.park(None, None, None, SimpleNamespace(step=1)) is False
    ack = read_json(lifecycle.context.control / "acks/process/rank_0_resize_EXPIRED.json")
    assert ack["reason"] == "HARD_PARK_EXPIRED"


def test_bad_control_decision_is_available_for_rank_wide_error_broadcast(lifecycle):
    command(lifecycle, controller_term=500)
    decision, pending = lifecycle.training_decision(lambda: pytest.fail("Invalid control cannot prepare data"), None)
    assert decision["kind"] == "ERROR"
    assert "unknown controller term" in decision["error"]
    assert pending is None


def test_checkpoint_must_inventory_every_dcp_file_before_model_load(lifecycle, single_rank_dist):
    from prime_rl.utils.elastic_execution.storage import artifact_manifest

    path = lifecycle.context.path("checkpoint_dir") / "source"
    (path / "dcp").mkdir(parents=True)
    (path / "dcp" / ".metadata").write_bytes(b"metadata")
    (path / "dcp" / "unlisted.distcp").write_bytes(b"not certified")
    artifacts = artifact_manifest(path / "dcp", [".metadata"], identity=lifecycle.context.identity)
    atomic_json(
        path / "elastic_manifest.json",
        {
            "schema_version": 1,
            "identity": lifecycle.context.identity,
            "step": 40,
            "next_step": 41,
            "inventory": [],
            "state_layouts": {},
            "artifacts": artifacts,
        },
    )
    lifecycle.context.record["resume_checkpoint"] = str(path)
    lifecycle.completed_step = 40
    with pytest.raises(ValueError, match="artifact inventory is incomplete"):
        lifecycle.restore(None, None, None, None)


def test_publication_is_immutable_and_inventory_detects_changed_bytes(lifecycle):
    from prime_rl.utils.elastic_execution.storage import sha256_file, verify_artifact_manifest

    artifact = lifecycle.context.path("scratch_dir") / "run_default" / "broadcasts" / "step_1"
    artifact.mkdir(parents=True)
    weights = artifact / "model.safetensors"
    weights.write_bytes(b"weights")
    lifecycle.publish_artifact(artifact, step=1, kind="full", base_model="pinned/model")
    publication = read_json(lifecycle.context.path("canonical_dir") / "policy-publications" / "step_1.json")
    assert publication["sha256"] == sha256_file(publication["manifest_path"])
    manifest = read_json(publication["manifest_path"])
    verify_artifact_manifest(artifact, manifest)
    weights.write_bytes(b"different")
    with pytest.raises(ValueError, match="mismatch"):
        verify_artifact_manifest(artifact, manifest)
    with pytest.raises((FileExistsError, ValueError)):
        lifecycle.publish_artifact(artifact, step=1, kind="full", base_model="pinned/model")


def test_recorded_rank_streams_are_stable_and_distinct():
    assert len({generation_seed(42, 1, 0), generation_seed(42, 1, 1), generation_seed(42, 2, 0)}) == 3


def test_ordinary_weight_attestation_never_publishes_or_advances_state(lifecycle, single_rank_dist):
    path = lifecycle.context.path("scratch_dir") / "weights" / "step_4"
    path.mkdir(parents=True)
    (path / "adapter_model.safetensors").write_bytes(b"adapter")
    (path / "adapter_config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="stable save"):
        lifecycle.certify_weight_checkpoint(path, 4)
    (path / "STABLE").touch()
    lifecycle.certify_weight_checkpoint(path, 4)
    reference = read_json(lifecycle.context.path("control_dir") / "weight-checkpoints/generation_0/step_4.json")
    manifest = read_json(reference["manifest_path"])
    assert {entry["path"] for entry in manifest["files"]} == {
        "adapter_model.safetensors",
        "adapter_config.json",
        "STABLE",
    }
    assert lifecycle.completed_step == 0
    assert not (lifecycle.context.path("canonical_dir") / "policy-publications/step_4.json").exists()


def test_master_filesystem_failure_is_broadcast_before_peer_checkpoint_barrier(lifecycle, monkeypatch):
    decisions = []
    monkeypatch.setattr(lifecycle, "broadcast", lambda decision: decisions.append(decision) or decision)

    def failed_manifest():
        raise OSError("shared volume write failed")

    with pytest.raises(RuntimeError, match="shared volume write failed"):
        lifecycle._master_action(failed_manifest)
    peer = TrainerLifecycle(lifecycle.context, rank=1, world_size=2)
    monkeypatch.setattr(peer, "broadcast", lambda decision: decisions[0])
    with pytest.raises(RuntimeError, match="shared volume write failed"):
        peer._master_action(lambda: pytest.fail("Only master may publish"))
    assert decisions == [{"kind": "ERROR", "error": "OSError: shared volume write failed"}]


def test_receiver_publishes_the_verified_intent_of_exactly_the_decoded_bytes(lifecycle, monkeypatch):
    from prime_rl.transport import filesystem
    from prime_rl.transport.types import TrainingBatch

    record = lifecycle.context.record
    contexts = {
        "orchestrator": {**record, "role": "orchestrator", "incarnation": "orchestrator-process"},
        "trainer": record,
    }
    monkeypatch.setattr(filesystem, "_elastic_context", lambda role: contexts[role])
    manager = SimpleNamespace(used_idxs=[0], ready_to_update=[False], progress=[SimpleNamespace(step=1)])
    monkeypatch.setattr(filesystem, "get_multi_run_manager", lambda: manager)
    sender = filesystem.FileSystemTrainingBatchSender(lifecycle.context.path("scratch_dir"))
    step_path = filesystem.get_step_path(sender.rollout_dir, 1)
    step_path.mkdir(parents=True)
    sender._encode_and_write(TrainingBatch(examples=[], step=1), step_path)
    receiver = filesystem.FileSystemTrainingBatchReceiver()
    assert receiver.verified_intent is None
    (batch,) = receiver.receive()
    durable = read_json(lifecycle.context.path("scratch_dir") / "consumption-intent.json")
    assert batch.step == 1 and receiver.verified_intent == durable
    assert durable["sha256"] == read_json(step_path / "batch.json")["sha256"]
    assert lifecycle.batch_identity(1, receiver.verified_intent) == durable


def test_publication_inventory_overlaps_training_but_every_reader_joins_it(lifecycle, monkeypatch):
    import threading

    import prime_rl.utils.elastic_execution.trainer as trainer_module

    release, started = threading.Event(), threading.Event()
    inventory = trainer_module.weight_manifest

    def slow_inventory(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return inventory(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "weight_manifest", slow_inventory)
    record_path = lifecycle.context.path("canonical_dir") / "policy-publications"
    for step in (1, 2):
        artifact = lifecycle.context.path("scratch_dir") / "run_default" / "broadcasts" / f"step_{step}"
        artifact.mkdir(parents=True)
        (artifact / "model.safetensors").write_bytes(b"weights %d" % step)
    first = lifecycle.context.path("scratch_dir") / "run_default" / "broadcasts" / "step_1"
    lifecycle.publish_artifact_async(first, step=1, kind="full", base_model="pinned/model")
    assert started.wait(10)
    # The caller returned while the inventory is still hashing: nothing is published yet.
    assert not (record_path / "step_1.json").exists() and not (first / "STABLE").exists()
    release.set()
    publication = lifecycle.publication_ref(1)  # a reader joins the in-flight publication
    assert publication["step"] == 1 and (first / "STABLE").exists()
    second = lifecycle.context.path("scratch_dir") / "run_default" / "broadcasts" / "step_2"
    lifecycle.publish_artifact_async(second, step=2, kind="full", base_model="pinned/model")
    lifecycle.join_publication()
    assert read_json(record_path / "step_2.json")["step"] == 2


def test_failed_background_publication_fails_the_next_boundary(lifecycle, single_rank_dist, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("export bytes vanished")

    monkeypatch.setattr(lifecycle, "publish_artifact", broken)
    artifact = lifecycle.context.path("scratch_dir") / "run_default" / "broadcasts" / "step_1"
    lifecycle.publish_artifact_async(artifact, step=1, kind="full", base_model="pinned/model")
    with pytest.raises(RuntimeError, match="export bytes vanished"):
        lifecycle.settle_publication()
    lifecycle.settle_publication()  # the failure is reported once; nothing remains in flight
    lifecycle.publish_artifact_async(artifact, step=1, kind="full", base_model="pinned/model")
    with pytest.raises(OSError, match="vanished"):
        lifecycle.publish_artifact_async(artifact, step=2, kind="full", base_model="pinned/model")


def test_completed_update_needs_no_second_barrier_after_the_post_update_rendezvous(lifecycle, single_rank_dist):
    sys.modules["torch.distributed"].barrier = lambda: (_ for _ in ()).throw(AssertionError("per-update barrier"))
    batch = {"step": 1, "sha256": "a" * 64}
    lifecycle.mark_completed(1, batch)
    progress = read_json(lifecycle.context.control / "progress.json")
    assert (progress["step"], progress["next_step"], progress["batch"]) == (1, 2, batch)
    with pytest.raises(ValueError, match="Nonsequential"):
        lifecycle.mark_completed(3, {"step": 3})


@pytest.mark.parametrize(
    "mode",
    [
        "publish",
        "restore-corrupt-shard",
        "restore-raced-unlink",
        "restore-mixed-intent",
        "restore-added-sidecar",
        "restore-mixed-recipe",
        "restore-mixed-pin",
    ],
)
def test_checkpoint_inventory_is_hashed_by_distributed_ranks(tmp_path, monkeypatch, lifecycle, mode):
    import threading

    from prime_rl.utils.elastic_execution.storage import artifact_manifest

    restore = mode != "publish"
    dcp = tmp_path / "dcp"
    dcp.mkdir()
    for name, payload in {
        "__0_0.distcp": b"rank zero shard",
        "__1_0.distcp": b"rank one shard",
        ".metadata": b"m",
    }.items():
        (dcp / name).write_bytes(payload)
    local, barrier, slots, hashed = threading.local(), threading.Barrier(2), {}, []

    def broadcast_object_list(payload, src):
        if local.rank == src:
            slots["broadcast"] = list(payload)
        barrier.wait()
        payload[:] = slots["broadcast"]
        barrier.wait()

    def all_gather_object(output, value):
        slots[local.rank] = value
        barrier.wait()
        output[:] = [slots[0], slots[1]]
        barrier.wait()

    torch = ModuleType("torch")
    dist = ModuleType("torch.distributed")
    dist.broadcast_object_list, dist.all_gather_object = broadcast_object_list, all_gather_object
    torch.distributed = dist
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setitem(
        sys.modules, "prime_rl.trainer.optim", SimpleNamespace(CPUOffloadOptimizer=type("Offloaded", (), {}))
    )
    from prime_rl.utils.elastic_execution import storage

    digest = storage.artifact_digest

    def recorded(root, name):
        hashed.append((local.rank, name))
        if mode == "restore-raced-unlink" and name == shard_name:
            (root / name).unlink()
        if mode == "restore-added-sidecar" and name == shard_name:
            (root / "state-owners.json").write_text("{}")
        return digest(root, name)

    monkeypatch.setattr(storage, "artifact_digest", recorded)
    identity = lifecycle.context.identity
    shard_name = "__3_0.distcp" if restore else "__1_0.distcp"
    if restore:
        (dcp / "__1_0.distcp").rename(dcp / shard_name)
        manifest = artifact_manifest(dcp, sorted(p.name for p in dcp.iterdir()), identity=identity)
        atomic_json(
            tmp_path / "elastic_manifest.json",
            {
                "schema_version": 1,
                "identity": identity,
                "inventory": lifecycle.registry.inventory(),
                "step": 1,
                "next_step": 2,
                "state_layouts": {},
                "artifacts": manifest,
            },
        )
        # Preserve the length and corrupt a former writer's payload before reshaping to two ranks.
        if mode == "restore-corrupt-shard":
            (dcp / shard_name).write_bytes(b"BAD one shard!")
        lifecycle.context.record["resume_checkpoint"] = str(tmp_path)
    results = {}

    def run(rank):
        local.rank = rank
        record = {**lifecycle.context.record, "restored_step": 1}
        if mode == "restore-mixed-recipe" and rank == 1:
            record["restore_intent"] = "CONTINUATION"
        if mode == "restore-mixed-pin":
            record["ordinary_import_manifest"] = {"path": "/owned/trainer.json", "sha256": str(rank) * 64}
        if mode == "restore-mixed-intent" and rank == 1:
            record["ordinary_import"] = True
        role = TrainerLifecycle(TrainerContext(record), rank=rank, world_size=2)
        if restore:
            error = RuntimeError if mode == "restore-raced-unlink" else ValueError
            with pytest.raises(error) as rejected:
                role.restore(None, None, None, None)
            results[rank] = str(rejected.value)
        else:
            results[rank] = role._checkpoint_inventory(dcp, "dcp")

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert results[0] == results[1]
    assert sorted(hashed) == [(0, ".metadata"), (0, "__0_0.distcp"), (1, shard_name)]
    if mode in ("restore-mixed-recipe", "restore-mixed-pin"):
        assert "cannot restore one compatible complete state" in results[0]
        assert results[0].count("'error': None") == 2
        return
    if mode == "restore-added-sidecar":
        assert "inventory is incomplete" in results[0]
        return
    if mode == "restore-mixed-intent":
        assert "ranks disagree" in results[0]
        return
    if restore:
        assert shard_name in results[0]
        return
    files, digests = results[0]
    assert artifact_manifest(dcp, files, identity=identity, digests=digests) == artifact_manifest(
        dcp, files, identity=identity
    )


def test_restore_intent_defaults_to_todays_generation_rule_and_is_explicit_otherwise():
    from prime_rl.utils.elastic_execution.trainer import restore_intent

    assert restore_intent({"generation": 0}) == "ATTEMPT_START"
    assert restore_intent({"generation": 3}) == "CONTINUATION"
    assert restore_intent({"generation": 3, "restore_intent": "ATTEMPT_START"}) == "ATTEMPT_START"
    assert restore_intent({"generation": 0, "restore_intent": "CONTINUATION"}) == "CONTINUATION"
    with pytest.raises(ValueError, match="Unknown trainer restore intent"):
        restore_intent({"generation": 0, "restore_intent": "LATEST"})


def test_continuation_never_reapplies_manual_skip_flags_but_attempt_start_does():
    from prime_rl.configs.trainer import CheckpointConfig
    from prime_rl.utils.elastic_execution.trainer import ONE_TIME_RESTORE_FLAGS, check_restore_flags

    check_restore_flags(CheckpointConfig(), "CONTINUATION")
    for flag in ONE_TIME_RESTORE_FLAGS:
        manual = CheckpointConfig(**{flag: True})
        check_restore_flags(manual, "ATTEMPT_START")  # the attempt's own start keeps the user's recipe
        with pytest.raises(ValueError, match="one-time manual checkpoint flags"):
            check_restore_flags(manual, "CONTINUATION")


def test_role_compiler_restore_configs_parse_and_pass_the_runtime_check():
    """The exact checkpoint_config dicts roles.py emits (test_roles later-branch cases), read as the runtime reads them."""
    from prime_rl.configs.trainer import CheckpointConfig
    from prime_rl.utils.elastic_execution.trainer import ONE_TIME_RESTORE_FLAGS, check_restore_flags

    continuation = {"resume_step": 7, **dict.fromkeys(ONE_TIME_RESTORE_FLAGS, False)}
    check_restore_flags(CheckpointConfig.model_validate(continuation), "CONTINUATION")
    check_restore_flags(CheckpointConfig.model_validate(dict.fromkeys(ONE_TIME_RESTORE_FLAGS, False)), "CONTINUATION")
    attempt_start = {"resume_step": 7, "skip_optimizer": True}  # the user's own start recipe, repeated
    check_restore_flags(CheckpointConfig.model_validate(attempt_start), "ATTEMPT_START")
    with pytest.raises(ValueError, match="one-time manual checkpoint flags"):
        check_restore_flags(CheckpointConfig.model_validate(attempt_start), "CONTINUATION")


@pytest.mark.parametrize("intent,allowed", [(None, False), ("ATTEMPT_START", True), ("CONTINUATION", False)])
def test_ordinary_import_restore_follows_attempt_start_intent_not_generation(
    lifecycle, single_rank_dist, intent, allowed
):
    record = lifecycle.context.record
    record.update(generation=2, resume_checkpoint=str(lifecycle.context.path("checkpoint_dir") / "missing"))
    record.update(ordinary_import=True, ordinary_import_manifest={"path": "/missing", "sha256": "0" * 64})
    if intent is not None:
        record["restore_intent"] = intent
    with pytest.raises(Exception) as raised:
        lifecycle.restore(None, None, None, SimpleNamespace(step=0))
    gated = "valid only for the attempt's own start" in str(raised.value)
    assert gated is not allowed  # allowed starts proceed past the gate to the (missing) manifest


def test_publication_identity_names_its_branch_only_after_branch_zero(lifecycle):
    for branch, expected in ((None, None), ("attempt", None), ("attempt.b1", "attempt.b1")):
        record = lifecycle.context.record
        record.pop("branch_id", None)
        if branch is not None:
            record["branch_id"] = branch
        step = {None: 1, "attempt": 2, "attempt.b1": 3}[branch]
        artifact = lifecycle.context.path("scratch_dir") / "run_default" / "broadcasts" / f"step_{step}"
        artifact.mkdir(parents=True)
        (artifact / "model.safetensors").write_bytes(b"weights")
        lifecycle.publish_artifact(artifact, step=step, kind="full", base_model="pinned/model")
        publication = read_json(lifecycle.context.path("canonical_dir") / "policy-publications" / f"step_{step}.json")
        assert publication.get("branch_id") == expected  # branch 0 records keep today's bytes


def test_cold_restore_is_valid_where_an_execution_starts_not_at_a_reshape():
    from prime_rl.utils.elastic_execution.trainer import cold_restore_allowed

    cold = {"schema_version": 1}
    assert cold_restore_allowed({"generation": 0}, cold)  # today's initial start
    assert not cold_restore_allowed({"generation": 3}, cold)  # a reshape generation
    for intent in ("ATTEMPT_START", "CONTINUATION"):  # a branch start at a later generation
        assert cold_restore_allowed({"generation": 3, "restore_intent": intent}, cold)
    assert not cold_restore_allowed({"generation": 0}, {"schema_version": 2})


def test_elastic_roles_refuse_a_fixed_nccl_session_id(lifecycle, monkeypatch):
    from prime_rl.utils.elastic_execution.context import load_context

    assert load_context() is not None
    monkeypatch.setenv("NCCL_COMM_ID", "10.0.0.1:29600")
    with pytest.raises(ValueError, match="NCCL_COMM_ID"):
        load_context()
    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT")
    assert load_context() is None  # ordinary runs are untouched


def _record_lifecycle(lifecycle, events, *, activations=(True,), parks=()):
    """Replace the collective lifecycle steps with recorders; keep start()'s own sequencing real."""
    activations, parks = iter(activations), iter(parks)

    def restore(model, optimizer, scheduler, progress):
        events.append("restore")
        progress.step = lifecycle.completed_step + 1

    lifecycle.restore = restore
    lifecycle.verify_imported_lora_base = lambda model, name: events.append(("verify_base", name))
    lifecycle.settle_publication = lambda: events.append("settle")
    lifecycle.certify_import = lambda *args: events.append("certify_import")
    lifecycle.ack = lambda stage, operation, **fields: events.append(("ack", stage, operation, fields))
    lifecycle.await_activation = lambda: events.append("await") or next(activations)
    lifecycle.park = lambda *args: events.append("park") or next(parks)


def _start(lifecycle, events, *, lora=None):
    manager = SimpleNamespace(ready_to_update=[False])
    broadcast = SimpleNamespace(
        broadcast_weights=lambda model, step: events.append(("broadcast", step, manager.ready_to_update[0]))
    )
    progress = SimpleNamespace(step=1)
    started = lifecycle.start(
        "model",
        "optimizer",
        "scheduler",
        progress,
        weight_broadcast=broadcast,
        multi_run_manager=manager,
        model_config=SimpleNamespace(lora=lora, name="base"),
        resource_requirements={"resident_models": []},
    )
    return started, progress


def test_start_full_parameter_attempt_acks_ready_without_a_startup_publication(lifecycle):
    events = []
    _record_lifecycle(lifecycle, events)
    assert _start(lifecycle, events) == (True, SimpleNamespace(step=1))
    assert events == [
        "restore",
        (
            "ack",
            "READY",
            "startup",
            {"step": 0, "next_step": 1, "inventory": [], "resource_requirements": {"resident_models": []}},
        ),
        "await",
    ]


def test_start_publishes_fresh_lora_and_commits_it_before_ready(lifecycle):
    events = []
    _record_lifecycle(lifecycle, events)
    started, _ = _start(lifecycle, events, lora=object())
    assert started is True
    assert [event if isinstance(event, str) else event[:2] for event in events] == [
        "restore",
        ("broadcast", 0),
        "settle",
        ("ack", "READY"),
        "await",
    ]
    assert events[1] == ("broadcast", 0, True)  # serving marks the run ready before exporting


def test_start_ordinary_lora_import_verifies_base_then_certifies_after_publication(lifecycle):
    events = []
    _record_lifecycle(lifecycle, events)
    lifecycle.context.record.update(ordinary_import=True, resume_checkpoint="/checkpoint")
    _start(lifecycle, events, lora=object())
    assert [event if isinstance(event, str) else event[0] for event in events] == [
        "restore",
        "verify_base",
        "broadcast",
        "settle",
        "certify_import",
        "ack",
        "await",
    ]


def test_start_reseeds_later_generations_from_the_recorded_rank_stream(lifecycle, monkeypatch):
    import random

    import numpy as np
    import torch

    events = []
    _record_lifecycle(lifecycle, events)
    lifecycle.context.record.update(generation=2, resume_checkpoint="/checkpoint")
    seeds = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: seeds.append(("torch", seed)))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: seeds.append(("cuda", seed)))
    monkeypatch.setattr(random, "seed", lambda seed: seeds.append(("random", seed)))
    monkeypatch.setattr(np.random, "seed", lambda seed: seeds.append(("numpy", seed)))
    _start(lifecycle, events)
    seed = generation_seed(42, 2, 0)
    assert seeds == [("torch", seed), ("cuda", seed), ("random", seed), ("numpy", seed % (2**32))]
    assert events[0] == "restore" and events[1][:2] == ("ack", "READY")


def test_start_parks_until_activation_and_reports_release_before_any_update(lifecycle):
    events = []
    _record_lifecycle(lifecycle, events, activations=(False, True), parks=(True,))
    assert _start(lifecycle, events)[0] is True  # a precommit RESUME returns to waiting
    assert [event if isinstance(event, str) else event[1] for event in events] == [
        "restore",
        "READY",
        "await",
        "park",
        "await",
    ]
    events.clear()
    _record_lifecycle(lifecycle, events, activations=(False,), parks=(False,))
    assert _start(lifecycle, events)[0] is False
    assert [event if isinstance(event, str) else event[1] for event in events] == ["restore", "READY", "await", "park"]


def test_start_rejects_a_restored_cursor_that_is_not_the_next_update(lifecycle):
    events = []
    _record_lifecycle(lifecycle, events)
    lifecycle.restore = lambda model, optimizer, scheduler, progress: setattr(progress, "step", 5)
    with pytest.raises(ValueError, match="next-update cursor"):
        _start(lifecycle, events)
    assert events == []  # no READY for a mismatched cursor


def test_complete_update_flushes_comparable_metrics_before_recording_the_cursor(lifecycle, single_rank_dist):
    events = []

    class Monitor:
        def complete_update(self, step, comparable):
            assert not (lifecycle.context.control / "progress.json").exists()
            events.append((step, comparable))

    batch = {"step": 1, "sha256": "a" * 64}
    produced = {"loss/update_objective": 0.5, "loss/rl_denominator": 3}
    lifecycle.complete_update(Monitor(), 1, batch, produced)
    # The producer's own mapping is forwarded unchanged: the lifecycle names and defines nothing.
    assert events == [(1, {"loss/update_objective": 0.5, "loss/rl_denominator": 3})] and events[0][1] is produced
    assert read_json(lifecycle.context.control / "progress.json")["step"] == 1
    # A non-writer rank's monitor has no complete_update; the cursor is still recorded.
    lifecycle.complete_update(object(), 2, {"step": 2}, {"loss/update_objective": 0.0})
    assert lifecycle.completed_step == 2


def test_released_and_finalized_exits_close_in_their_own_order(lifecycle, single_rank_dist, monkeypatch):
    events = []
    monitor = SimpleNamespace(close=lambda: events.append("monitor.close"))
    server = SimpleNamespace(stop=lambda: events.append("metrics.stop"))
    health = SimpleNamespace(stop=lambda: events.append("health.stop"))
    TrainerLifecycle.close_released(monitor, server, health)
    assert events == ["monitor.close", "metrics.stop", "health.stop"]
    events.clear()
    TrainerLifecycle.close_released(monitor, None, None)
    assert events == ["monitor.close"]

    events.clear()
    lifecycle.completed_step = 7
    lifecycle.settle_publication = lambda: events.append("settle")
    monkeypatch.setattr(sys.modules["torch.distributed"], "barrier", lambda: events.append("barrier"))
    lifecycle.finalize(monitor, next_step=8)
    assert events == ["settle", "monitor.close", "barrier"]
    ack = read_json(lifecycle.context.control / "acks/process/rank_0_completion_FINALIZED.json")
    assert (ack["step"], ack["next_step"]) == (7, 8)


def test_metric_scope_is_validated_everywhere_and_declared_by_the_writer(lifecycle):
    scopes = []
    monitor = SimpleNamespace(set_metric_scope=scopes.append)
    dims = SimpleNamespace(pp=1, dp_replicate=2, dp_shard=4, cp=1)
    lifecycle.world_size = 8
    definitions = {"example/metric": "producer-defined population"}
    lifecycle.bind_metric_scope(monitor, dims, definitions)
    (scope,) = scopes
    assert list(scope)[:6] == ["population", "rank", "world_size", "dp_replicate", "dp_shard", "cp"]
    assert (scope["population"], scope["rank"], scope["world_size"], scope["dp_replicate"]) == ("mixed_native", 0, 8, 2)
    assert scope["example/metric"] == definitions["example/metric"]
    peer = TrainerLifecycle(lifecycle.context, rank=3, world_size=8)
    peer.bind_metric_scope(monitor, dims, definitions)
    assert len(scopes) == 1  # only the writer declares
    with pytest.raises(ValueError, match="span the world"):
        peer.bind_metric_scope(monitor, SimpleNamespace(pp=2), definitions)


def test_for_trainer_binds_only_a_supported_native_config(lifecycle, tmp_path):
    def config(**overrides):
        values = dict(
            max_concurrent_runs=1,
            data=SimpleNamespace(fake=None),
            rollout_transport=SimpleNamespace(type="filesystem"),
            weight_broadcast=SimpleNamespace(type="filesystem"),
            output_dir=tmp_path / "scratch",
            max_steps=None,
        )
        return SimpleNamespace(**{**values, **overrides})

    bound = TrainerLifecycle.for_trainer(config(), rank=1, world_size=2)
    assert (bound.rank, bound.world_size, bound.context.record["run_uid"]) == (1, 2, "run")
    for overrides, message in (
        ({"max_concurrent_runs": 2}, "one real"),
        ({"data": SimpleNamespace(fake=object())}, "one real"),
        ({"rollout_transport": SimpleNamespace(type="zmq")}, "filesystem"),
        ({"weight_broadcast": SimpleNamespace(type="nccl")}, "filesystem"),
        ({"output_dir": tmp_path / "elsewhere"}, "scratch"),
    ):
        with pytest.raises(ValueError, match=message):
            TrainerLifecycle.for_trainer(config(**overrides), rank=0, world_size=1)


@pytest.mark.parametrize("checkpoint", [False, True], ids=["serving", "hf-checkpoint"])
@pytest.mark.parametrize("broken", [False, True])
def test_weight_shard_reads_finish_together_before_commit(
    lifecycle, single_rank_dist, tmp_path, monkeypatch, broken, checkpoint
):
    import threading

    from prime_rl.utils.elastic_execution import storage
    from prime_rl.utils.elastic_execution.storage import artifact_digest, artifact_manifest

    root = tmp_path / "export"
    root.mkdir()
    files = {"a.json": b"{}", "p0.bin": b"first shard", "p1.bin": b"second shard"}
    for name, content in files.items():
        (root / name).write_bytes(content)

    together = threading.Barrier(2)
    monkeypatch.setattr(storage, "_MIN_PARALLEL_SHARD", 10)
    monkeypatch.setattr(storage.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)

    def read(path, name):
        if name in {"p0.bin", "p1.bin"}:
            together.wait(timeout=5)
            if broken and name == "p1.bin":
                raise OSError("export read failed")
        return artifact_digest(path, name)

    monkeypatch.setattr(storage, "artifact_digest", read)
    stable = root / "STABLE"
    if checkpoint:
        stable.touch()  # HF marks the ordinary save stable before invoking its GC attestation.
        files["STABLE"] = b""
        record = lifecycle.context.path("control_dir") / "weight-checkpoints/generation_0/step_2.json"
        error = RuntimeError  # rank-zero failure is broadcast to every checkpoint participant
    else:
        record = lifecycle.context.path("canonical_dir") / "policy-publications/step_2.json"
        error = OSError

    def publish():
        if checkpoint:
            lifecycle.certify_weight_checkpoint(root, step=2)
        else:
            lifecycle.publish_artifact(root, step=2, kind="full", base_model="pinned/model")

    if broken:
        with pytest.raises(error, match="export read failed"):
            publish()
        assert not record.exists() and stable.exists() == checkpoint
    else:
        publish()
        manifest = read_json(read_json(record)["manifest_path"])
        assert manifest == artifact_manifest(root, sorted(files), identity=manifest["identity"])
