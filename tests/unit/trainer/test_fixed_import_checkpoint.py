"""Real ordinary DCP restore and imported-cut certification on CPU, without a model constructor."""

import copy
import json
import os
import pickle
import shutil
import time
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.checkpoint import save

from internal.elastic_run.fixed_import import checkpoint_metadata, inspect_source, snapshot_source
from prime_rl.trainer.checkpoint_owners import save_checkpoint_owners
from prime_rl.trainer.ckpt import AppState
from prime_rl.trainer.rl.ema import EMAReference
from prime_rl.trainer.runs import Progress
from prime_rl.trainer.state import StateRegistry
from prime_rl.utils.elastic_execution.storage import artifact_manifest, read_json
from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle
from prime_rl.utils.logger import setup_logger


class NoRestoreStepAdamW(torch.optim.AdamW):
    def step(self, *args, **kwargs):
        raise AssertionError("Import/export cannot execute an optimizer step")


class FutureEMA(EMAReference):
    def state_dict(self):
        return {**super().state_dict(), "future_counter": 17}


class HistoryOwner:
    def __init__(self, history=()):
        self.history = list(history)

    def state_dict(self):
        return {"history": self.history}

    def prepare_load(self, layout):
        self.history = [0] * len(layout["items"]["history"]["items"])

    def load_state_dict(self, state):
        self.history = state["history"]


@pytest.mark.parametrize("cursor, interrupted_resave", [(7, False), (8, False), (7, True)])
def test_inspect_real_ordinary_writer_without_stable_marker(
    tmp_path, cpu_group, monkeypatch, cursor, interrupted_resave
):
    from internal.elastic_run import fixed_import
    from prime_rl.configs.rl import RLConfig
    from prime_rl.orchestrator.ckpt import CheckpointManager as OrchestratorCheckpoints
    from prime_rl.orchestrator.types import Progress as OrchestratorProgress
    from prime_rl.trainer.ckpt import CheckpointManager
    from prime_rl.utils.elastic_execution.storage import atomic_json, sha256_file

    root = tmp_path / "ordinary"
    raw = tomllib.loads(Path("configs/native/reverse_text_policy.toml").read_text())
    raw.update(output_dir=str(root), max_steps=10)
    raw["trainer"]["model"].update(ep=1, dp_replicate=1)
    config = RLConfig.model_validate(raw)
    atomic_json(root / "configs/rl.json", config.model_dump(mode="json"))
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    CheckpointManager(config.trainer.output_dir, config.trainer.ckpt).save(
        7, model, [optimizer], scheduler, Progress(step=7)
    )
    OrchestratorCheckpoints(config.orchestrator.output_dir, config.orchestrator.ckpt).save(
        OrchestratorProgress(step=cursor, total_samples=64), 7, algorithm_states={"counter": {"updates": 7}}
    )
    assert (root / "checkpoints/step_7/trainer/.metadata").is_file()
    assert not (root / "checkpoints/step_7/STABLE").exists()
    before = {path: sha256_file(path) for path in root.rglob("*") if path.is_file()}
    candidate = config.model_dump(mode="json")
    candidate["elastic_execution"] = True
    if interrupted_resave:
        original_manifest = fixed_import.artifact_manifest

        def resave_while_hashing(path, *args, **kwargs):
            if Path(path).name == "trainer":
                shard = next(Path(path).glob("*.distcp"))
                data = bytearray(shard.read_bytes())
                data[0] ^= 1
                shard.write_bytes(data)
                stamp = (Path(path) / ".metadata").stat().st_mtime_ns + 1
                os.utime(shard, ns=(stamp, stamp))
            return original_manifest(path, *args, **kwargs)

        monkeypatch.setattr(fixed_import, "artifact_manifest", resave_while_hashing)
        with pytest.raises(ValueError, match="checkpoint shard.*modified"):
            inspect_source(root, root, candidate, -1, value_intent={"mode": "absent"})
        return
    selected = inspect_source(root, root, candidate, -1, value_intent={"mode": "absent"})
    assert selected["step"] == 7 and selected["next_step"] == 8 and selected["stable"] == {}
    assert before == {path: sha256_file(path) for path in root.rglob("*") if path.is_file()}
    # Native launch reports this as an allocation-free ALREADY_AT_TARGET result.
    same_target = config.model_copy(deep=True)
    same_target.max_steps = same_target.trainer.max_steps = same_target.orchestrator.max_steps = 7
    atomic_json(root / "configs/rl.json", same_target.model_dump(mode="json"))
    selected = inspect_source(root, root, same_target.model_dump(mode="json"), -1, value_intent={"mode": "absent"})
    assert selected["step"] == same_target.trainer.max_steps


def test_checkpoint_copy_is_committed_when_filesystem_cannot_preserve_mtimes(tmp_path, cpu_group, monkeypatch):
    from internal.elastic_run import recovery

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    source, destination = tmp_path / "source", tmp_path / "copy"
    save({"app": AppState(model, [optimizer], scheduler, Progress(step=4))}, checkpoint_id=source)
    manifest = artifact_manifest(
        source, [path.name for path in source.iterdir()], identity={"run_uid": "run", "attempt_uid": "copy"}
    )
    monkeypatch.setattr(recovery.shutil, "copy2", shutil.copyfile)
    recovery._copy_inventory(source, manifest, destination)
    assert checkpoint_metadata(destination) == checkpoint_metadata(source)


@pytest.fixture
def cpu_group(tmp_path, monkeypatch):
    for key, value in {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1"}.items():
        monkeypatch.setenv(key, value)
    setup_logger("warning")
    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.mark.parametrize("damage", ["missing", "truncated", "rewritten", "trailing"])
def test_metadata_checks_tensor_only_shards_not_loaded_by_progress(tmp_path, cpu_group, damage):
    from torch.distributed.checkpoint import FileSystemReader

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    source = tmp_path / "checkpoint"
    save({"app": AppState(model, [optimizer], scheduler, Progress(step=4))}, checkpoint_id=source)
    metadata = FileSystemReader(source).read_metadata()
    index = next(key for key in metadata.storage_data if key.fqn == "app.model.weight")
    item = metadata.storage_data[index]
    shard = source / "tensor-only.distcp"
    data = (source / item.relative_path).read_bytes()[item.offset : item.offset + item.length]
    shard.write_bytes(data)
    metadata.storage_data[index] = replace(item, relative_path=shard.name, offset=0)
    with (source / ".metadata").open("wb") as handle:
        pickle.dump(metadata, handle)
    assert checkpoint_metadata(source)["step"] == 4
    if damage == "missing":
        shard.unlink()
    elif damage == "truncated":
        with shard.open("r+b") as handle:
            handle.truncate(item.length - 1)
    elif damage == "rewritten":
        shard.write_bytes(data)
        stamp = (source / ".metadata").stat().st_mtime_ns + 1
        os.utime(shard, ns=(stamp, stamp))
    else:
        before = shard.stat()
        with shard.open("ab") as handle:
            handle.write(b"uncommitted")
        os.utime(shard, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="checkpoint shard"):
        checkpoint_metadata(source)


@pytest.mark.parametrize(
    "skip_optimizer, skip_progress, missing_owner, encoding, nested, dynamic",
    [
        (False, False, False, "ordinary", False, False),
        (True, False, False, "ordinary", False, False),
        (False, True, False, "ordinary", False, False),
        (False, False, True, "ordinary", False, False),
        (False, False, False, "ordinary", True, False),
        (False, False, False, "codec", False, False),
        (True, True, False, "codec", False, False),
        (False, False, False, "ordinary", False, True),
        (False, False, False, "portable", False, False),
        (False, False, True, "portable", False, False),
    ],
)
def test_real_ordinary_import_certifies_the_effective_resume_state(
    tmp_path, cpu_group, skip_optimizer, skip_progress, missing_owner, encoding, nested, dynamic
):
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.fill_(0.25)
        model.bias.fill_(0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    ema = (FutureEMA if nested else EMAReference)(copy.deepcopy(model), model, 0.9)
    model(torch.ones(1, 2)).square().sum().backward()
    optimizer.step()
    scheduler.step()
    ema.update(model, publication=4)
    progress = Progress(step=4, total_samples=64, total_tokens=128)
    expected_model = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    expected_ema = copy.deepcopy(ema.state_dict())
    source = tmp_path / "ordinary/trainer"
    owners = StateRegistry()
    owners.register("ema_reference", ema)
    if dynamic:
        owners.register("future_owner", HistoryOwner([17, 23]))
    if encoding == "portable":
        from torch.distributed.checkpoint import FileSystemReader

        from prime_rl.configs.trainer import CheckpointConfig
        from prime_rl.trainer.checkpoint_owners import read_committed_owner_inventory
        from prime_rl.trainer.ckpt import CheckpointManager

        # Ordinary training resumed from a portable export writes its validated owners into DCP and a sidecar.
        writer = CheckpointManager(source.parent, CheckpointConfig())
        writer.bind_state_registry(owners)
        writer.portable_registry = owners
        writer.save_to_path(source, model, [optimizer], scheduler, progress)
        reader = FileSystemReader(source)
        assert read_committed_owner_inventory(reader, reader.read_metadata()) == owners.inventory()
        assert (source / "state-owners.json").is_file()
    else:
        save(
            {"app": AppState(model, [optimizer], scheduler, progress, owners, managed_checkpoint=encoding == "codec")},
            checkpoint_id=source,
        )
    if dynamic:
        save_checkpoint_owners(source, owners)
    metadata = checkpoint_metadata(source)
    assert metadata == {"step": 4, "owner_names": sorted(owners), "optimizer_state_empty": [False]}
    orch = tmp_path / "ordinary/orchestrator"
    orch.mkdir()
    from prime_rl.orchestrator.ckpt import load_progress, save_progress
    from prime_rl.orchestrator.types import Progress as OrchestratorProgress

    algorithm_states = {"env": {"updates": 3}}
    save_progress(orch, OrchestratorProgress(step=4, total_samples=123), algorithm_states=algorithm_states)
    identity = {"run_uid": "run", "attempt_uid": "attempt", "term": 1, "generation": 0}
    source_identity = {"run_uid": "ordinary-source", "attempt_uid": "fixed"}
    specification = {
        "schema_version": 1,
        "step": 4,
        "next_step": 5,
        "configs": {},
        "metadata": metadata,
        "trainer": {
            "path": str(source),
            "manifest": artifact_manifest(source, [path.name for path in source.iterdir()], identity=source_identity),
        },
        "orchestrator": {
            "path": str(orch),
            "manifest": artifact_manifest(orch, ["progress.pt"], identity=source_identity),
        },
        "value": None,
    }
    attempt = tmp_path / "managed/attempts/attempt"
    selected = snapshot_source(
        specification, attempt, identity=identity, branch_id="attempt", skip_orchestrator_progress=skip_progress
    )
    resumed_orch = OrchestratorProgress()
    loaded_states = load_progress(Path(selected["bundle"]["orchestrator"]["path"]), resumed_orch, skip_progress=False)
    assert loaded_states == algorithm_states
    assert resumed_orch.total_samples == (0 if skip_progress else 123)
    if skip_progress:
        assert resumed_orch.step == 5
        original = OrchestratorProgress()
        load_progress(attempt / "imported-fixed/orchestrator", original, skip_progress=False)
        assert original.total_samples == 123
    context = {
        **identity,
        "role": "trainer",
        "slot_uid": "head",
        "pod_uid": "pod",
        "incarnation": "process",
        "control_dir": str(attempt / "control"),
        "canonical_dir": str(attempt / "canonical"),
        "scratch_dir": str(attempt / "scratch"),
        "checkpoint_dir": str(attempt / "checkpoints"),
        "restored_step": 4,
        "ordinary_import": True,
        "resume_checkpoint": selected["bundle"]["trainer"]["path"],
        "ordinary_import_manifest": selected["import_manifest"],
        "cold_resume_restore": {"schema_version": 1, "checkpoint_config": {"skip_optimizer": skip_optimizer}},
        "deadline": time.time() + 60,
    }
    lifecycle = TrainerLifecycle(TrainerContext(context), rank=0, world_size=1)
    restored = torch.nn.Linear(2, 2)
    restored_ema = EMAReference(copy.deepcopy(restored), restored, 0.9)
    if not missing_owner:
        lifecycle.registry.register("ema_reference", restored_ema)
    if dynamic:
        restored_history = HistoryOwner()
        lifecycle.registry.register("future_owner", restored_history)
    restored_optimizer = NoRestoreStepAdamW(restored.parameters(), lr=0.1)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=1, gamma=0.5)
    restored_progress = Progress(step=0)
    if missing_owner or nested:
        with pytest.raises(ValueError, match="normal trainer owners|nested owner inventory"):
            lifecycle.restore(restored, restored_optimizer, restored_scheduler, restored_progress)
        assert restored_progress.step == 0 and restored_optimizer.state == {}
        return
    lifecycle.restore(restored, restored_optimizer, restored_scheduler, restored_progress)
    if dynamic:
        assert restored_history.history == [17, 23]
    assert (restored_progress.step, restored_progress.total_samples, restored_progress.total_tokens) == (5, 64, 128)
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected_model[name], atol=0, rtol=0)
    for name, value in restored_ema.state_dict()["model"].items():
        torch.testing.assert_close(value, expected_ema["model"][name], atol=0, rtol=0)
    assert (restored_ema.updates, restored_ema.last_publication) == (1, 4)
    if skip_optimizer:
        assert restored_optimizer.state == {}
    else:
        for actual, expected in zip(
            restored_optimizer.state_dict()["state"].values(), expected_optimizer["state"].values(), strict=True
        ):
            for name, value in actual.items():
                torch.testing.assert_close(value, expected[name], atol=0, rtol=0)
    artifact = attempt / "scratch/publication"
    artifact.mkdir(parents=True)
    save_file(
        {name: value.detach().clone() for name, value in restored.state_dict().items()}, artifact / "model.safetensors"
    )
    lifecycle.publish_artifact(artifact, step=4, kind="full", base_model="pinned/base")
    lifecycle.certify_import(restored, restored_optimizer, restored_scheduler, restored_progress)
    checkpoint = read_json(lifecycle.context.control / "checkpoint_import_4.json")
    certified = read_json(checkpoint["manifest_path"])
    if skip_optimizer:
        assert Path(checkpoint["path"]) != Path(context["resume_checkpoint"])
        assert certified["optimizer_state_empty"] == [True]
        assert checkpoint_metadata(Path(checkpoint["path"]) / "dcp")["optimizer_state_empty"] == [True]
    if skip_optimizer or encoding == "portable":
        continuation = {
            **context,
            "generation": 1,
            "restore_intent": "CONTINUATION",
            "resume_checkpoint": checkpoint["path"],
        }
        for key in ("ordinary_import", "ordinary_import_manifest"):
            continuation.pop(key)
        if skip_optimizer:
            continuation.pop("cold_resume_restore")
        retry = TrainerLifecycle(TrainerContext(continuation), rank=0, world_size=1)
        resumed = torch.nn.Linear(2, 2)
        retry.registry.register("ema_reference", EMAReference(copy.deepcopy(resumed), resumed, 0.9))
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.01)
        resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=1, gamma=0.5)
        retry.restore(resumed, resumed_optimizer, resumed_scheduler, Progress(step=0))
        for policy, opt in ((restored, restored_optimizer), (resumed, resumed_optimizer)):
            policy(torch.full((1, 2), -1.0)).sum().backward()
            torch.optim.AdamW.step(opt)
        for left, right in zip(restored.parameters(), resumed.parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert certified["inventory"] == lifecycle.registry.inventory()
    assert certified["step"] == 4 and certified["next_step"] == 5
    assert (restored_ema.updates, restored_ema.last_publication, restored_progress.step) == (1, 4, 5)
    if encoding == "portable":
        # A reshape must also honor the owner's declaration inside the original fixed DCP.
        continuation.pop("cold_resume_restore")
        direct = TrainerLifecycle(TrainerContext(continuation), rank=0, world_size=1)
        direct.registry.register("ema_reference", restored_ema, schema_version=2)
        certified["inventory"] = direct.registry.inventory()
        Path(checkpoint["manifest_path"]).write_text(json.dumps(certified))
        before = copy.deepcopy(resumed.state_dict())
        progress = Progress(step=0)
        with pytest.raises(ValueError, match="differs from the committed inventory"):
            direct.restore(resumed, resumed_optimizer, resumed_scheduler, progress)
        assert progress.step == 0
        for name, value in resumed.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    assert not torch.cuda.is_initialized()
