"""Ordinary import isolation and byte preservation; DCP consumers run on Linux."""

import hashlib
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pydantic
import pytest

from internal.elastic_run import fixed_import
from internal.elastic_run.fixed_import import managed_destination, retry_source, snapshot_source
from prime_rl.trainer.checkpoint_owners import checkpoint_owner_names
from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, read_json, sha256_file


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "ordinary"
    trainer = root / "checkpoints/step_4/trainer"
    orch = root / "run_default/checkpoints/step_4/orchestrator"
    trainer.mkdir(parents=True)
    orch.mkdir(parents=True)
    (trainer / ".metadata").write_bytes(b"opaque normal DCP metadata")
    (trainer / "rank_0.distcp").write_bytes(b"opaque model optimizer scheduler EMA")
    (orch / "progress.pt").write_bytes(b"opaque normal progress and algorithm state")
    (root / "configs").mkdir()
    atomic_json(root / "configs/rl.json", {"batch_size": 64, "rollouts_per_group": 8})
    identity = {"run_uid": "ordinary-source", "attempt_uid": "fixed", "step": 4}
    return {
        "schema_version": 1,
        "encoding": "prime_rl.AppState/v1",
        "source_root": str(root),
        "checkpoint_root": str(root),
        "step": 4,
        "next_step": 5,
        "geometry": {"island_gpus": 4, "dp_shard": 4, "cp": 1, "ep": 1},
        "metadata": {"step": 4, "owner_names": ["ema_reference"], "optimizer_state_empty": [False]},
        "configs": {str(root / "configs/rl.json"): sha256_file(root / "configs/rl.json")},
        "trainer": {
            "path": str(trainer),
            "manifest": artifact_manifest(trainer, [".metadata", "rank_0.distcp"], identity=identity),
        },
        "orchestrator": {
            "path": str(orch),
            "manifest": artifact_manifest(orch, ["progress.pt"], identity=identity),
        },
        "value": None,
        "historical_source": "UNKNOWN",
        "historical_runtime": "UNKNOWN",
    }


def test_low_space_refuses_import_before_payload_copy_on_shared_filesystem(source, tmp_path, monkeypatch):
    attempt = tmp_path / "logical/attempts/new"
    checkpoints = tmp_path / "storage/attempts/new/checkpoints"
    source["value"] = {**source["orchestrator"], "version": 3}
    trainer = sum(item["size_bytes"] for item in source["trainer"]["manifest"]["files"])
    progress = sum(item["size_bytes"] for item in source["orchestrator"]["manifest"]["files"])
    configs = sum(Path(path).stat().st_size for path in source["configs"])
    headroom = 1024
    required = trainer + 3 * progress + configs
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=required + headroom - 1))
    with pytest.raises(ValueError, match=f"{required} payload bytes plus {headroom} bytes"):
        snapshot_source(
            source,
            attempt,
            identity={"run_uid": "run", "attempt_uid": "new"},
            branch_id="new",
            checkpoint_dir=checkpoints,
            skip_orchestrator_progress=True,
            minimum_free_bytes=headroom,
        )
    assert not attempt.exists() and not checkpoints.exists()


def test_snapshot_isolated_from_source_mutation_and_never_claims_runtime_restore(source, tmp_path):
    root = Path(source["source_root"])
    destination, binding = managed_destination(root, root)
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    assert managed_destination(alias, alias) == (destination, binding)
    assert not destination.is_relative_to(root)
    attempt = destination / "attempts/new"
    result = snapshot_source(
        source, attempt, identity={"run_uid": "run", "attempt_uid": "new", "term": 1, "generation": 0}, branch_id="new"
    )
    copied = Path(result["bundle"]["trainer"]["path"]) / "dcp/rank_0.distcp"
    original = Path(source["trainer"]["path"]) / "rank_0.distcp"
    assert copied.read_bytes() == original.read_bytes()
    assert copied.stat().st_ino != original.stat().st_ino
    original.write_bytes(b"ordinary retention/restart may change its own source")
    assert copied.read_bytes() == b"opaque model optimizer scheduler EMA"
    receipt = read_json(result["bundle_ref"]["path"])
    assert receipt["restore_confirmation"] == "PENDING_NORMAL_TRAINER_READY"
    assert receipt["historical_runtime"] == "UNKNOWN"
    assert result["bundle"]["policy"] is None
    assert (attempt / "imported-fixed/configs/rl.json").is_file()
    with pytest.raises(FileExistsError):
        snapshot_source(source, attempt, identity={"run_uid": "run", "attempt_uid": "new"}, branch_id="new")


def test_receipt_names_only_fsynced_config_and_payload_copies(source, tmp_path, monkeypatch):
    destination, _ = managed_destination(Path(source["source_root"]), Path(source["source_root"]))
    attempt = destination / "attempts/new"
    synced, fsync = [], os.fsync

    def observe(descriptor):
        info = os.fstat(descriptor)
        synced.append((info.st_dev, info.st_ino))
        fsync(descriptor)

    # Native launch creates the attempt's canonical tree before the import copy.
    (attempt / "canonical/orchestrator-cuts").mkdir(parents=True)
    (attempt / "checkpoints").mkdir()
    monkeypatch.setattr(os, "fsync", observe)
    result = snapshot_source(
        source, attempt, identity={"run_uid": "run", "attempt_uid": "new", "term": 1, "generation": 0}, branch_id="new"
    )
    receipt = Path(result["bundle_ref"]["path"])
    copies = [
        attempt,  # the imported-fixed directory entry itself
        attempt / "imported-fixed/configs/rl.json",
        attempt / "imported-fixed/configs",
        Path(result["bundle"]["trainer"]["path"]) / "dcp/rank_0.distcp",
        Path(result["bundle"]["orchestrator"]["path"]) / "progress.pt",
    ]
    position = synced.index((receipt.stat().st_dev, receipt.stat().st_ino))
    for path in copies:
        assert (path.stat().st_dev, path.stat().st_ino) in synced[:position], path


def test_nested_checkpoint_destination_stays_outside_ordinary_source(tmp_path):
    source = tmp_path / "ordinary"
    checkpoints = source / "storage/checkpoints"
    destination, binding = managed_destination(source, checkpoints)
    managed_checkpoints = Path(binding["managed_checkpoint_root"])
    assert managed_checkpoints == destination / "storage/checkpoints"
    assert not destination.is_relative_to(source)
    assert not managed_checkpoints.is_relative_to(source)
    assert not managed_checkpoints.is_relative_to(checkpoints)
    assert not source.exists()  # Resolving the binding cannot write either source.


@pytest.mark.parametrize("changed", ["checkpoint", "config"])
def test_changed_source_never_publishes_import_receipt(source, tmp_path, changed):
    if changed == "checkpoint":
        path = Path(source["trainer"]["path"]) / "rank_0.distcp"
    else:
        path = Path(next(iter(source["configs"])))
    before = path.stat()
    path.write_bytes(b"changed source bytes")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    attempt = tmp_path / "managed/attempts/new"
    with pytest.raises(ValueError, match="changed|mismatch"):
        snapshot_source(source, attempt, identity={"run_uid": "run", "attempt_uid": "new"}, branch_id="new")
    assert not (attempt / "imported-fixed/receipt.json").exists()


def test_independent_value_version_is_not_the_policy_step(source, tmp_path):
    path = tmp_path / "ordinary/value/checkpoints/step_19/trainer"
    path.mkdir(parents=True)
    (path / ".metadata").write_bytes(b"value metadata")
    (path / "rank_0.distcp").write_bytes(b"independent critic state")
    source["value"] = {
        "version": 19,
        "path": str(path),
        "manifest": artifact_manifest(
            path, [".metadata", "rank_0.distcp"], identity={"run_uid": "ordinary-source", "attempt_uid": "fixed"}
        ),
    }
    result = snapshot_source(
        source,
        tmp_path / "managed/attempts/new",
        identity={"run_uid": "run", "attempt_uid": "new", "term": 1, "generation": 0},
        branch_id="new",
    )
    assert result["bundle"]["step"] == 4
    assert result["value_selection"]["version"] == 19
    assert result["value_selection"]["source_policy_lower_bound"] is None
    assert read_json(result["value_selection"]["ref"]["manifest_path"])["artifacts"]["identity"]["version"] == 19


def test_checkpoint_encoding_preserves_every_extra_owner_and_rejects_partial_state():
    paths = [
        ("app", name, "state")
        for name in ("model", "optimizers", "scheduler", "progress", "ema_reference", "future_owner")
    ]
    assert checkpoint_owner_names(paths) == ["ema_reference", "future_owner"]
    with pytest.raises(ValueError, match="complete"):
        checkpoint_owner_names([parts for parts in paths if parts[1] != "optimizers"])
    with pytest.raises(ValueError, match="encoding"):
        checkpoint_owner_names(paths + [("another_app", "model")])


def test_destination_escapes_ordinary_checkpoint_ancestor(tmp_path):
    checkpoint = tmp_path / "ordinary"
    output = checkpoint / "runs/run"
    destination, _ = managed_destination(output, checkpoint)
    assert destination.parent == tmp_path
    assert not destination.is_relative_to(checkpoint)


def test_import_preserves_isolated_separate_checkpoint_placement(source, tmp_path):
    output = Path(source["source_root"])
    external = tmp_path / "checkpoint-volume/run"
    destination, binding = managed_destination(output, external)
    checkpoints = Path(binding["managed_checkpoint_root"]) / "attempts/B/checkpoints"
    assert checkpoints.is_relative_to(external.parent) and not checkpoints.is_relative_to(external)
    selected = snapshot_source(
        source,
        destination / "attempts/B",
        identity={"run_uid": "run", "attempt_uid": "B", "term": 1, "generation": 0},
        branch_id="B",
        checkpoint_dir=checkpoints,
    )
    assert Path(selected["bundle"]["trainer"]["path"]) == checkpoints / "imported-fixed/trainer"
    assert (
        checkpoints / "imported-fixed/trainer/dcp/rank_0.distcp"
    ).read_bytes() == b"opaque model optimizer scheduler EMA"
    with pytest.raises(ValueError, match="overlaps"):
        snapshot_source(
            source,
            tmp_path / "managed/attempts/B",
            identity={"run_uid": "run", "attempt_uid": "B"},
            branch_id="B",
            checkpoint_dir=output / "attempts/B/checkpoints",
        )


@pytest.mark.parametrize("failure", [None, "not_closed", "progress", "publication", "receipt", "reset_retry"])
def test_bootstrap_retry_uses_only_the_closed_pinned_copy_after_source_gc(source, tmp_path, monkeypatch, failure):
    attempt = tmp_path / "managed/attempts/A"
    reset = failure == "reset_retry"
    if reset:
        monkeypatch.setitem(sys.modules, "prime_rl.orchestrator.types", SimpleNamespace(Progress=SimpleNamespace))
        monkeypatch.setitem(
            sys.modules,
            "prime_rl.orchestrator.ckpt",
            SimpleNamespace(
                load_progress=lambda *args, **kwargs: {"state": "retained"},
                save_progress=lambda path, *args, **kwargs: (path / "progress.pt").write_bytes(b"reset counters"),
            ),
        )
    selected = snapshot_source(
        source,
        attempt,
        identity={"run_uid": "run", "attempt_uid": "A", "term": 1, "generation": 0},
        branch_id="A",
        skip_orchestrator_progress=reset,
    )
    proof = {
        key: True
        for key in (
            "all_creators_fenced",
            "all_intents_settled",
            "no_live_processes",
            "no_reservations",
            "no_unresolved_resources",
        )
    }
    prior = {
        "schema_version": 1,
        "run_uid": "run",
        "attempt_uid": "A",
        "generation": 0,
        "restored_step": 4,
        "outcome": {"status": "RUN_FAILED"},
        "cleanup": {"status": "RELEASED", "proof": proof},
        "resume_selection": {key: value for key, value in selected.items() if key != "bundle"},
        "paths": {"control": str(attempt / "control"), "canonical": str(attempt / "canonical")},
    }
    # These are opaque byte/control tests; the real DCP/config owners have
    # separate Linux tests. Do not substitute a runtime validation-success flag.
    monkeypatch.setattr(fixed_import, "_source_request", lambda *args: ({}, [], 4, False))
    monkeypatch.setattr(fixed_import, "_compare", lambda *args, **kwargs: None)
    monkeypatch.setattr(fixed_import, "trainer_geometry", lambda *args: source["geometry"])
    monkeypatch.setattr(fixed_import, "checkpoint_metadata", lambda *args: source["metadata"])
    shutil.rmtree(source["source_root"])
    if failure == "not_closed":
        prior["cleanup"]["proof"]["all_creators_fenced"] = False
    elif failure == "progress":
        atomic_json(
            attempt / "control/trainer/generation_0/progress.json",
            {"schema_version": 1, "run_uid": "run", "attempt_uid": "A", "step": 5},
        )
    elif failure == "publication":
        atomic_json(attempt / "canonical/policy-publications/step_5.json", {"schema_version": 1, "step": 5})
    elif failure == "receipt":
        Path(selected["bundle_ref"]["path"]).write_text("{}")
    if failure is not None and not reset:
        with pytest.raises(ValueError):
            retry_source(prior, attempt, {"value_function": None}, -1, value_intent={"mode": "absent"})
        return
    retried = retry_source(prior, attempt, {"value_function": None}, -1, value_intent={"mode": "absent"})
    assert retried["step"] == 4 and retried["retry"]["completed_new_generation"] is False
    if reset:
        assert Path(retried["orchestrator"]["path"]) == attempt / "imported-fixed/orchestrator"
    result = snapshot_source(
        retried,
        tmp_path / "managed/attempts/B",
        identity={"run_uid": "run", "attempt_uid": "B", "term": 1, "generation": 0},
        branch_id="B",
        skip_orchestrator_progress=reset,
    )
    if reset:
        assert (Path(result["bundle"]["orchestrator"]["path"]) / "progress.pt").read_bytes() == b"reset counters"
    assert (
        Path(result["bundle"]["trainer"]["path"]) / "dcp/rank_0.distcp"
    ).read_bytes() == b"opaque model optimizer scheduler EMA"
    assert result["retry"]["receipt_sha256"] == selected["bundle_ref"]["sha256"]
    with pytest.raises(ValueError, match="originally pinned cut"):
        retry_source(prior, attempt, {"value_function": None}, 5, value_intent={"mode": "absent"})


class _Config(pydantic.BaseModel):
    batch_size: int


def _inspect_with_real_config_read(source, monkeypatch, *, during_inspection=None, model=None):
    """Real single-read config parse/digest; DCP and science comparison are opaque here."""
    root = Path(source["source_root"])
    path = root / "configs/rl.json"
    atomic_json(path, {"batch_size": 64})

    def request(root, candidate):
        config, digest = fixed_import._typed_source(_Config, path)
        data = {
            "trainer": {"model": {"ep": 1, **(model or {})}, "ckpt": {"output_dir": str(root)}, "max_steps": 20},
            "orchestrator": {"output_dir": str(root / "run_default")},
            "value_function": None,
            "parsed": config.model_dump(),
        }
        return data, {str(path): digest}, 4, False

    def metadata(_):
        if during_inspection is not None:
            during_inspection(path)
        return source["metadata"]

    monkeypatch.setattr(fixed_import, "_source_request", request)
    monkeypatch.setattr(fixed_import, "trainer_geometry", lambda *args: source["geometry"])
    monkeypatch.setattr(fixed_import, "_compare", lambda *args, **kwargs: None)
    monkeypatch.setattr(fixed_import, "checkpoint_metadata", metadata)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(load=lambda *a, **kw: {"progress": SimpleNamespace(step=4), "algorithm_states": {}}),
    )
    candidate = {"trainer": {"max_steps": 20}, "value_function": None}
    return path, lambda: fixed_import.inspect_source(root, root, candidate, 4, value_intent={"mode": "fresh"})


@pytest.mark.parametrize(
    "model, refused",
    [
        ({"lora": {"rank": 8, "modules_to_save": ["lm_head"]}}, "modules_to_save"),
        ({"lora": {"rank": 8}, "debug": {"random_init": True}}, "random_init"),
        ({"debug": {"num_layers": 2}}, "truncated"),
        # The imported full checkpoint replaces the trainer's random base before serving.
        ({"lora": None, "debug": {"random_init": True}}, None),
        ({"lora": {"rank": 8, "modules_to_save": []}}, None),
    ],
)
def test_import_reuses_native_served_policy_predicate(source, monkeypatch, model, refused):
    _, inspect = _inspect_with_real_config_read(source, monkeypatch, model=model)
    if refused is None:
        inspect()
    else:
        with pytest.raises(ValueError, match=refused):
            inspect()


def test_inspection_pins_the_exact_config_bytes_it_parsed(source, monkeypatch):
    path, inspect = _inspect_with_real_config_read(source, monkeypatch)
    original = sha256_file(path)
    selected = inspect()
    assert selected["configs"] == {str(path): original}


@pytest.mark.parametrize("restore", [False, True])
def test_config_replaced_during_inspection_is_not_authorized(source, monkeypatch, restore):
    def replace(path):
        if replace.done:
            return
        replace.done = True
        original = path.read_bytes()
        atomic_json(path, {"batch_size": 128})
        if restore:
            path.write_bytes(original)  # Same bytes back: the parsed digest still holds.

    replace.done = False
    path, inspect = _inspect_with_real_config_read(source, monkeypatch, during_inspection=replace)
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    if restore:
        assert inspect()["configs"] == {str(path): original}
    else:
        with pytest.raises(ValueError, match="changed after it was compared"):
            inspect()


def test_staged_config_copy_changed_before_receipt_never_publishes(source, tmp_path, monkeypatch):
    from internal.elastic_run import recovery

    copy_inventory = recovery._copy_inventory
    attempt = tmp_path / "managed/attempts/A"

    def tamper(*args, **kwargs):
        copy_inventory(*args, **kwargs)
        atomic_json(attempt / "imported-fixed/configs/rl.json", {"batch_size": 128})

    monkeypatch.setattr(recovery, "_copy_inventory", tamper)
    with pytest.raises(ValueError, match="Staged ordinary source configuration changed"):
        snapshot_source(source, attempt, identity={"run_uid": "run", "attempt_uid": "A"}, branch_id="A")
    assert not (attempt / "imported-fixed/receipt.json").exists()


def test_retry_rejects_staged_config_changed_while_it_was_compared(source, tmp_path, monkeypatch):
    attempt = tmp_path / "managed/attempts/A"
    selected = snapshot_source(
        source, attempt, identity={"run_uid": "run", "attempt_uid": "A", "term": 1, "generation": 0}, branch_id="A"
    )
    proof = dict.fromkeys(
        (
            "all_creators_fenced",
            "all_intents_settled",
            "no_live_processes",
            "no_reservations",
            "no_unresolved_resources",
        ),
        True,
    )
    prior = {
        "schema_version": 1,
        "run_uid": "run",
        "attempt_uid": "A",
        "generation": 0,
        "restored_step": 4,
        "outcome": {"status": "RUN_FAILED"},
        "cleanup": {"status": "RELEASED", "proof": proof},
        "resume_selection": {key: value for key, value in selected.items() if key != "bundle"},
        "paths": {"control": str(attempt / "control"), "canonical": str(attempt / "canonical")},
    }

    def request(root, candidate):
        atomic_json(root / "configs/rl.json", {"batch_size": 128})
        return {}, {}, 4, False

    monkeypatch.setattr(fixed_import, "_source_request", request)
    monkeypatch.setattr(fixed_import, "_compare", lambda *args, **kwargs: None)
    monkeypatch.setattr(fixed_import, "trainer_geometry", lambda *args: source["geometry"])
    monkeypatch.setattr(fixed_import, "checkpoint_metadata", lambda *args: source["metadata"])
    with pytest.raises(ValueError, match="Pinned ordinary import configuration changed"):
        retry_source(prior, attempt, {"value_function": None}, -1, value_intent={"mode": "absent"})
