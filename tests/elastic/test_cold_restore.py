"""Cold ordinary-loader delegation remains separate from complete planned restore."""

import sys
from types import ModuleType, SimpleNamespace

from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json
from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle


def test_initial_cold_restore_uses_ordinary_loader_and_planned_restore_uses_full_state(tmp_path, monkeypatch):
    root = tmp_path / "source"
    dcp = root / "dcp"
    dcp.mkdir(parents=True)
    (dcp / ".metadata").write_bytes(b"fixture metadata")
    identity = {"run_uid": "run", "attempt_uid": "old", "term": 1, "generation": 0}
    atomic_json(
        root / "elastic_manifest.json",
        {
            "schema_version": 1,
            "identity": identity,
            "step": 40,
            "next_step": 41,
            "inventory": [],
            "state_layouts": {},
            "artifacts": artifact_manifest(dcp, [".metadata"], identity=identity),
        },
    )
    calls = []
    configs = ModuleType("prime_rl.configs.trainer")
    configs.CheckpointConfig = SimpleNamespace(model_validate=lambda record: record)
    checkpoint = ModuleType("prime_rl.trainer.ckpt")

    class Manager:
        def __init__(self, output_dir, config):
            calls.append(("ordinary_config", config))

        def bind_state_registry(self, registry):
            self.additional_state = registry.states

        def load_from_path(self, path, model, optimizers, scheduler, progress):
            calls.append(("ordinary_load", path, model, optimizers, scheduler, self.additional_state))
            progress.step = 40

    class State:
        def __init__(self, model, optimizers, scheduler, progress, additional, *, optimizer_checkpoint, loading):
            assert loading is True
            assert optimizer_checkpoint == "no-update template"
            self.progress = progress
            calls.append(("complete_state", model, optimizers, scheduler, additional))

    checkpoint.CheckpointManager, checkpoint.AppState = Manager, State
    optim = ModuleType("prime_rl.trainer.optim")
    optim.CPUOffloadOptimizer = type("CPUOffloadOptimizer", (), {})
    monkeypatch.setitem(sys.modules, "prime_rl.trainer.optim", optim)
    codec = ModuleType("prime_rl.trainer.optimizer_checkpoint")

    checkpoint_group = object()

    saved_metadata = SimpleNamespace(state_dict_metadata={})

    def read_template(path, model, optimizers, *, metadata, process_group):
        assert metadata is saved_metadata
        assert process_group is checkpoint_group
        calls.append(("optimizer_template", path, model, optimizers))
        return "no-update template"

    codec.OptimizerCheckpoint = SimpleNamespace(read=read_template)
    monkeypatch.setitem(sys.modules, "prime_rl.trainer.optimizer_checkpoint", codec)
    dcp_module = ModuleType("torch.distributed.checkpoint")
    dcp_module.FileSystemReader = lambda path: SimpleNamespace(read_metadata=lambda: saved_metadata)
    monkeypatch.setitem(sys.modules, "torch.distributed.checkpoint", dcp_module)
    loader = ModuleType("torch.distributed.checkpoint.state_dict_loader")

    def load(state, *, checkpoint_id, process_group):
        assert process_group is checkpoint_group
        calls.append(("complete_load", checkpoint_id))
        state["app"].progress.step = 40

    loader.load = load
    torch = ModuleType("torch")
    distributed = ModuleType("torch.distributed")
    distributed.get_backend = lambda: "gloo"
    distributed.group = SimpleNamespace(WORLD=checkpoint_group)
    distributed.broadcast_object_list = lambda payload, src: None
    distributed.all_gather_object = lambda reports, value: reports.__setitem__(slice(None), [value] * len(reports))
    torch.distributed = distributed
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)
    monkeypatch.setitem(sys.modules, "prime_rl.configs.trainer", configs)
    monkeypatch.setitem(sys.modules, "prime_rl.trainer.ckpt", checkpoint)
    monkeypatch.setitem(sys.modules, "torch.distributed.checkpoint.state_dict_loader", loader)
    configured = {
        "skip_optimizer": True,
        "skip_scheduler": True,
        "skip_progress": True,
        "skip_dataloader": True,
        "weights_only": True,
    }
    record = {
        "run_uid": "run",
        "attempt_uid": "new",
        "term": 2,
        "generation": 0,
        "scratch_dir": str(tmp_path / "scratch"),
        "restored_step": 40,
        "resume_checkpoint": str(root),
        "cold_resume_restore": {"schema_version": 1, "checkpoint_config": configured},
    }
    cold = TrainerLifecycle(TrainerContext(record), rank=0, world_size=1)
    progress = SimpleNamespace(
        step=1, bind_checkpoint_fields=lambda metadata: calls.append(("progress_template", metadata))
    )
    cold.restore("model", "optimizer", "scheduler", progress)
    assert calls == [("ordinary_config", configured), ("ordinary_load", dcp, "model", ["optimizer"], "scheduler", {})]
    assert progress.step == 41
    calls.clear()
    record = {**record, "generation": 1}
    record.pop("cold_resume_restore")
    planned = TrainerLifecycle(TrainerContext(record), rank=0, world_size=1)
    planned.restore("model", "optimizer", "scheduler", progress)
    assert calls == [
        ("progress_template", saved_metadata),
        ("optimizer_template", dcp, "model", ["optimizer"]),
        ("complete_state", "model", ["optimizer"], "scheduler", {}),
        ("complete_load", dcp),
    ]
    assert progress.step == 41
