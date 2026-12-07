"""Ordinary RL pins one completed policy update before cleanup and child process startup."""

import json
import os
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.checkpoint import FileSystemReader, load, save
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import CustomLossConfig, TrainerConfig
from prime_rl.entrypoints import rl as launcher
from prime_rl.orchestrator.ckpt import load_progress, save_progress
from prime_rl.orchestrator.types import Progress
from prime_rl.trainer.rl.fixed_checkpoint import bind_fixed_resume
from prime_rl.trainer.rl.head_checkpoint import bind_fixed_head
from prime_rl.trainer.weights import save_state_dict


def config_for(root, selector=-1, *, value=False, policy_transport="nccl", max_steps=9):
    recipe = "reverse_text_value.toml" if value else "reverse_text_policy.toml"
    raw = tomllib.loads((Path(__file__).resolve().parents[4] / "configs/native" / recipe).read_text())
    raw.update(output_dir=str(root), max_steps=max_steps)
    raw["ckpt"].update(resume_step=selector, output_dir=str(root / "policy-storage"))
    raw["weight_broadcast"] = {"type": policy_transport}
    return RLConfig.model_validate(raw)


def update(model, optimizer, scheduler):
    optimizer.zero_grad()
    model(torch.tensor([[1.0, -2.0]])).square().sum().backward()
    optimizer.step()
    scheduler.step()


def learner():
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.03)
    return model, opt, torch.optim.lr_scheduler.StepLR(opt, 2, gamma=0.9)


def snapshot(root, step, *, cursor=None, tagged=True, portable_owners=None):
    model, opt, scheduler = learner()
    for _ in range(step):
        update(model, opt, scheduler)
    model_state, opt_state = get_state_dict(model, [opt])
    app = dict(
        model=model_state,
        optimizers=opt_state,
        scheduler=scheduler.state_dict(),
        progress={"step": step if cursor is None else cursor, "total_tokens": 11, "total_samples": 3},
    )
    path = root / "checkpoints" / f"step_{step}" / "trainer"
    state = {"app": app}
    if tagged:
        state["training_config"] = {"lm_head_stats_backend": "torch"}
    if portable_owners is not None:
        from prime_rl.trainer.checkpoint_owners import OWNER_INVENTORY_PATH

        namespace, key = OWNER_INVENTORY_PATH
        state.setdefault(namespace, {})[key] = json.dumps(portable_owners).encode()
    save(state, checkpoint_id=path, no_dist=True)
    return path, (model, opt, scheduler)


def orchestrator_at(orch, step, cursor=None):
    path = orch.output_dir / "checkpoints" / f"step_{step}" / "orchestrator"
    save_progress(
        path,
        Progress(step=step if cursor is None else cursor, total_samples=7),
        algorithm_states={"env": {"ema": step}},
    )
    return path


def test_launch_freezes_roles_before_cleanup_and_next_update(tmp_path, monkeypatch):
    config = config_for(tmp_path, value=True)
    config.value_function.ckpt.resume_step = -1
    policy_root = config.trainer.ckpt.output_dir
    path, source = snapshot(policy_root, 4)
    orch = config.orchestrator
    orchestrator_at(orch, 4, 5)  # periodic checkpoint contains the next shipment cursor
    orchestrator_at(orch, 5)
    partial = policy_root / "checkpoints/step_5/trainer"
    partial.mkdir(parents=True)
    (partial / "__0_0.distcp").write_bytes(b"interrupted")
    for step in (8, 9):
        critic, _ = snapshot(config.value_function.output_dir, step)
        if step == 8:
            (critic.parent / "STABLE").touch()

    for step in (4, 5):
        for kind in ("broadcasts", "rollouts"):
            (orch.output_dir / kind / f"step_{step}").mkdir(parents=True)

    # The child files are produced through the real top-level launcher. A new
    # complete step appears between parent validation and worker deserialization.
    def launch(config):
        snapshot(policy_root, 5)
        launcher.write_subconfigs(config, tmp_path / "configs")

    monkeypatch.setattr(launcher, "rl_local", launch)
    monkeypatch.setitem(sys.modules, "prime_rl.trainer.model", SimpleNamespace(pre_download_model=lambda _: None))
    monkeypatch.setattr(launcher, "validate_value_tokenizer_compatibility", lambda _: None)
    launcher.rl_fixed(config)
    trainer = TrainerConfig.model_validate_json((tmp_path / "configs/trainer.json").read_bytes())
    orch = OrchestratorConfig.model_validate_json((tmp_path / "configs/orchestrator.json").read_bytes())
    assert bind_fixed_head({"trainer": trainer}, trainer) == trainer.ckpt.resume_step == orch.ckpt.resume_step == 4
    assert config.ckpt.resume_step == 4 and trainer.model.lm_head_stats_backend == "torch"
    assert json.loads((tmp_path / "configs/value.json").read_text())["ckpt"]["resume_step"] == 8
    assert orch.value_function.ckpt.resume_step == 8
    for kind in ("broadcasts", "rollouts"):
        assert (orch.output_dir / kind / "step_4").exists()
        assert not (orch.output_dir / kind / "step_5").exists()

    progress = Progress()
    state = load_progress(orch.output_dir / "checkpoints/step_4/orchestrator", progress, skip_progress=False)
    assert progress.step == 5 and progress.total_samples == 7 and state == {"env": {"ema": 4}}
    restored = learner()
    model, opt, scheduler = restored
    model_state, opt_state = get_state_dict(model, [opt])
    target = {
        "app": {
            "model": model_state,
            "optimizers": opt_state,
            "scheduler": scheduler.state_dict(),
            "progress": {"step": -1, "total_tokens": -1, "total_samples": -1},
        }
    }
    load(target, storage_reader=FileSystemReader(path), no_dist=True)
    app = target["app"]
    set_state_dict(model, [opt], model_state_dict=app["model"], optim_state_dict=app["optimizers"])
    scheduler.load_state_dict(app["scheduler"])
    assert app["progress"] == {"step": 4, "total_tokens": 11, "total_samples": 3}
    for models in (source, restored):
        update(*models)
    for a, b in zip(source[0].parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for key in opt.state[b]:
            torch.testing.assert_close(source[1].state[a][key], opt.state[b][key], rtol=0, atol=0)
    assert scheduler.state_dict() == source[2].state_dict()


@pytest.mark.parametrize(
    "defect",
    [
        "missing-shard",
        "truncated-shard",
        "overwritten-shard",
        "bad-metadata",
        "trainer-cursor",
        "temporary-progress",
        "invalid-progress",
        "orchestrator-cursor",
        "missing-weights",
        "nccl-marker",
        "missing-serving-shard",
        "truncated-serving-shard",
    ],
)
def test_latest_skips_incomplete_cut_but_explicit_rejects_it(tmp_path, defect):
    cfg = config_for(tmp_path, policy_transport="filesystem")
    root, orch = cfg.trainer.ckpt.output_dir, cfg.orchestrator
    snapshot(root, 0, tagged=False)
    orchestrator_at(orch, 0)
    damaged, _ = snapshot(root, 1, cursor=2 if defect == "trainer-cursor" else 1)
    progress_path = orchestrator_at(orch, 1, 17 if defect == "orchestrator-cursor" else 1) / "progress.pt"
    shard = next(damaged.glob("*.distcp"))
    if defect == "missing-shard":
        shard.unlink()
    elif defect == "truncated-shard":
        with shard.open("r+b") as f:
            f.truncate(3)
    elif defect == "overwritten-shard":
        mtime = (damaged / ".metadata").stat().st_mtime_ns + 5_000_000
        os.utime(shard, ns=(mtime, mtime))
    elif defect == "bad-metadata":
        (damaged / ".metadata").write_bytes(b"garbage")
    elif defect == "temporary-progress":
        progress_path.rename(progress_path.with_suffix(".tmp"))
    elif defect == "invalid-progress":
        progress_path.write_bytes(b"")
    for step in (0,) if defect == "missing-weights" else (0, 1):
        directory = orch.output_dir / "broadcasts" / f"step_{step}"
        directory.mkdir(parents=True)
        if step == 0 or defect != "nccl-marker":
            save_state_dict({"model.layers.0.weight": torch.ones(2, 2)}, directory)
            if step == 1 and defect == "truncated-serving-shard":
                (directory / "model.safetensors").write_bytes(b"truncated")
            if step == 1 and defect == "missing-serving-shard":
                (directory / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"model.layers.0.weight": "missing-part.safetensors"}})
                )
        (directory / "STABLE").touch()
    assert bind_fixed_resume(cfg) == 0
    assert cfg.trainer.model.lm_head_stats_backend is None  # untagged historical backend
    explicit = config_for(tmp_path, selector=1, policy_transport="filesystem")
    with pytest.raises(ValueError, match="Cannot resume fixed checkpoint"):
        bind_fixed_resume(explicit)
    assert explicit.trainer.ckpt.resume_step == 1


@pytest.mark.parametrize("max_steps", [0, -1])
def test_fixed_training_requires_a_positive_finite_target(tmp_path, max_steps):
    with pytest.raises(ValueError, match="max_steps"):
        config_for(tmp_path, max_steps=max_steps)
    with pytest.raises(ValueError, match="max_steps"):
        TrainerConfig(max_steps=max_steps)


@pytest.mark.parametrize("latest", [False, True])
@pytest.mark.parametrize("cut", [3, 4], ids=["at-target", "beyond-target"])
def test_fixed_resume_requires_an_update_after_the_checkpoint(tmp_path, monkeypatch, latest, cut):
    config = config_for(tmp_path, selector=-1 if latest else cut, max_steps=3)
    snapshot(config.trainer.ckpt.output_dir, cut)
    orchestrator_at(config.orchestrator, cut)
    future = config.orchestrator.output_dir / "rollouts" / f"step_{cut + 1}"
    future.mkdir(parents=True)
    monkeypatch.setattr(launcher, "rl_local", lambda _: pytest.fail("terminal cut reached child launch"))
    with pytest.raises(ValueError, match=f"Checkpoint step {cut} already reaches max_steps=3"):
        launcher.rl_fixed(config)
    assert future.is_dir()

    # The standalone trainer binds its checkpoint before allocating a process group.
    trainer = config_for(tmp_path, selector=-1 if latest else cut, max_steps=3).trainer
    with pytest.raises(ValueError, match=f"Checkpoint step {cut} already reaches max_steps=3"):
        bind_fixed_head({"trainer": trainer}, trainer)
    trainer.max_steps = cut + 1
    assert bind_fixed_head({"trainer": trainer}, trainer) == cut


@pytest.mark.parametrize("partial", ["missing-shard", "wrong-cursor"])
def test_standalone_latest_rejects_unverified_terminal_trainer_cut(tmp_path, partial):
    config = config_for(tmp_path, max_steps=3)
    root = config.trainer.ckpt.output_dir
    snapshot(root, 2)
    orchestrator_at(config.orchestrator, 2)
    terminal, _ = snapshot(root, 3, cursor=2 if partial == "wrong-cursor" else 3)
    if partial == "missing-shard":
        next(terminal.glob("*.distcp")).unlink()
    with pytest.raises(ValueError, match="Cannot verify terminal checkpoint step 3"):
        bind_fixed_head({"trainer": config.trainer}, config.trainer)
    assert terminal.exists()
    assert bind_fixed_resume(config) == 2


def test_empty_latest_starts_fresh_except_for_partial_history(tmp_path):
    cfg = config_for(tmp_path, value=True)
    assert bind_fixed_resume(cfg) is None
    assert cfg.ckpt.resume_step is cfg.trainer.ckpt.resume_step is cfg.orchestrator.ckpt.resume_step is None
    assert cfg.trainer.model.lm_head_stats_backend == "auto"
    assert cfg.value_function.ckpt.resume_step is None
    orchestrator_at(cfg.orchestrator, 0)
    with pytest.raises(ValueError, match="No complete fixed checkpoint"):
        bind_fixed_resume(config_for(tmp_path))


def test_value_selector_is_independent_of_explicit_policy(tmp_path):
    cfg = config_for(tmp_path, selector=0, value=True)
    snapshot(cfg.trainer.ckpt.output_dir, 0)
    orchestrator_at(cfg.orchestrator, 0)
    critic_path, _ = snapshot(cfg.value_function.output_dir, 3)
    (critic_path.parent / "STABLE").touch()
    assert bind_fixed_resume(cfg) == 0
    assert cfg.value_function.ckpt.resume_step is None  # fresh as requested
    cfg.value_function.ckpt.resume_step = 3
    assert bind_fixed_resume(cfg) == 0
    assert cfg.value_function.ckpt.resume_step == cfg.orchestrator.value_function.ckpt.resume_step == 3
    cfg.value_function.ckpt.resume_step = 2
    with pytest.raises(ValueError, match="Cannot resume fixed checkpoint"):
        bind_fixed_resume(cfg)


@pytest.mark.parametrize("interruption", [False, True])
def test_explicit_rewind_cannot_resurrect_abandoned_future(tmp_path, interruption, monkeypatch):
    from prime_rl.trainer.rl.fixed_checkpoint import archive_superseded_checkpoints

    root, orch = config_for(tmp_path).trainer.ckpt.output_dir, config_for(tmp_path).orchestrator
    for step in (3, 4, 5):
        snapshot(root, step)
        orchestrator_at(orch, step)
    portable = root / "weights/step_5"
    save_state_dict({"model.weight": torch.ones(2)}, portable)
    (portable / "STABLE").touch()
    unrelated = root / "checkpoints/step_4/unrelated"
    unrelated.write_text("retain in place")
    cfg = config_for(tmp_path, selector=3)
    assert bind_fixed_resume(cfg) == 3
    if interruption:
        original = Path.rename
        calls = 0

        def interrupt(self, target):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise InterruptedError("preemption during archive")
            return original(self, target)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "rename", interrupt)
            with pytest.raises(InterruptedError, match="preemption"):
                archive_superseded_checkpoints(cfg)
        assert bind_fixed_resume(config_for(tmp_path)) == 3
    archive_superseded_checkpoints(cfg)
    assert bind_fixed_resume(config_for(tmp_path)) == 3
    assert unrelated.read_text() == "retain in place"
    assert not portable.exists()
    assert len(list((root / "weights/fixed-history").glob("*/step_5/model.safetensors"))) == 1
    assert len(list((root / "checkpoints/fixed-history").glob("*/step_*/trainer/.metadata"))) == 2
    assert len(list((orch.output_dir / "checkpoints/fixed-history").glob("*/step_*/orchestrator/progress.pt"))) == 2
    # A new trainer at 4 alone cannot pair with the abandoned orchestrator.
    snapshot(root, 4)
    assert bind_fixed_resume(config_for(tmp_path)) == 3
    orchestrator_at(orch, 4)
    assert bind_fixed_resume(config_for(tmp_path)) == 4


def test_preview_and_component_only_selectors(tmp_path):
    cfg = config_for(tmp_path, selector=0)
    cfg.ckpt = None  # a legal request with selectors set on both components instead
    snapshot(cfg.trainer.ckpt.output_dir, 0)
    orchestrator_at(cfg.orchestrator, 0)
    future, _ = snapshot(cfg.trainer.ckpt.output_dir, 1)
    orchestrator_at(cfg.orchestrator, 1)
    cfg.dry_run = True
    launcher.rl_fixed(cfg)
    assert (future / ".metadata").exists()
    assert not (cfg.trainer.ckpt.output_dir / "checkpoints/fixed-history").exists()


@pytest.mark.parametrize("adapter", [False, True])
@pytest.mark.parametrize("fmt", ["safetensors", "torch"])
@pytest.mark.parametrize("sharded", [False, True])
def test_serving_publication_matches_actual_file_writer(tmp_path, monkeypatch, adapter, fmt, sharded):
    from huggingface_hub import split_torch_state_dict_into_shards

    from prime_rl.orchestrator.utils import get_weight_dir
    from prime_rl.trainer import weights

    directory = tmp_path / "broadcasts/step_7"
    # Exercise real HF sharding with small tensors so the two parts land in distinct files.
    monkeypatch.setattr(
        weights,
        "split_torch_state_dict_into_shards",
        lambda state, **kwargs: split_torch_state_dict_into_shards(state, max_shard_size=16, **kwargs),
    )
    names = ("model.language_model.layers.1.weight", "model.visual.blocks.0.weight")
    save_state_dict({name: torch.ones(4) for name in names}, directory, fmt, sharded, adapter)
    if adapter:
        (directory / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4}))
    (directory / "STABLE").touch()
    # The preferred old checkpoint path has the NCCL readiness marker alone.
    incomplete = tmp_path / "checkpoints/step_7"
    (incomplete / "weight").mkdir(parents=True)
    (incomplete / "STABLE").touch()
    assert get_weight_dir(tmp_path, 7, adapter=adapter) == directory
    if sharded:
        index = next(directory.glob("*.index.json"))
        inventory = json.loads(index.read_text())
        inventory["weight_map"]["invented"] = inventory["weight_map"].pop(names[0])
        index.write_text(json.dumps(inventory))
        with pytest.raises(ValueError, match="inventory"):
            get_weight_dir(tmp_path, 7, adapter=adapter)


def test_legacy_torch_bin_and_missing_adapter_config(tmp_path):
    from prime_rl.orchestrator.ckpt import validate_serving_weights

    torch.save({"w": torch.ones(3)}, tmp_path / "pytorch_model.bin", _use_new_zipfile_serialization=False)
    validate_serving_weights(tmp_path, adapter=False)
    with pytest.raises(FileNotFoundError, match="adapter_config"):
        validate_serving_weights(tmp_path, adapter=True)


@pytest.mark.parametrize("owner", ["trainer", "orchestrator"])
def test_value_and_policy_checkpoint_roots_must_be_disjoint(tmp_path, owner):
    cfg = config_for(tmp_path, value=True)
    root = cfg.trainer.ckpt.output_dir if owner == "trainer" else cfg.orchestrator.output_dir
    (root / "checkpoints").mkdir(parents=True)
    cfg.value_function.output_dir.mkdir(parents=True)
    (cfg.value_function.output_dir / "checkpoints").symlink_to(root / "checkpoints", target_is_directory=True)
    with pytest.raises(ValueError, match="storage separate"):
        bind_fixed_resume(cfg)


class AdaptiveLoss:
    def __call__(self, _):
        raise AssertionError("Checkpoint selection must never execute the loss")

    def state_dict(self):
        return {"sums": torch.tensor([5.0, 2.0]), "epochs": [1, 2], "last": {"a.b": 3}}

    def load_state_dict(self, state):
        pass


adaptive_loss = AdaptiveLoss()


@pytest.mark.parametrize(
    "defect",
    [
        "none",
        "missing",
        "invalid-json",
        "unknown-owner",
        "wrong-layout",
        "empty-encoded",
        "wrong-implementation",
        "wrong-version",
        "different-config",
        "empty-with-sidecar",
    ],
)
def test_portable_policy_requires_committed_matching_owners(tmp_path, defect):
    from prime_rl.trainer.checkpoint_owners import OWNER_FILE, load_checkpoint_owners, save_checkpoint_owners
    from prime_rl.trainer.optimizer_checkpoint import snapshot as optimizer_snapshot
    from prime_rl.trainer.state import StateRegistry

    cfg = config_for(tmp_path)
    root, orch = cfg.trainer.ckpt.output_dir, cfg.orchestrator
    snapshot(root, 0, tagged=False)
    orchestrator_at(orch, 0)
    orchestrator_at(orch, 1)
    model, optimizer, scheduler = learner()
    update(model, optimizer, scheduler)
    registry = StateRegistry()
    loss_config = CustomLossConfig(import_path=f"{__name__}.adaptive_loss")
    if defect not in ("empty-encoded", "empty-with-sidecar"):
        registry.register("loss", adaptive_loss)
        if defect != "different-config":
            cfg.trainer.loss = loss_config
    path = root / "checkpoints/step_1/trainer"
    opt_state, header = optimizer_snapshot(model, [optimizer])
    save(
        {
            "app": {
                "model": model.state_dict(),
                "optimizers": opt_state,
                "optimizer_codec": header,
                "progress": {"step": 1},
                "scheduler": scheduler.state_dict(),
                **{name: state.state_dict() for name, state in registry.items()},
            }
        },
        checkpoint_id=path,
        no_dist=True,
    )
    # The real portable writer commits DCP before invoking this separate, atomic final write.
    if defect not in ("missing", "empty-encoded"):
        save_checkpoint_owners(path, registry)
    sidecar = path / OWNER_FILE
    if defect == "invalid-json":
        sidecar.write_text("{")
    if defect in ("unknown-owner", "wrong-layout", "wrong-implementation", "wrong-version"):
        saved = json.loads(sidecar.read_text())
        if defect == "unknown-owner":
            saved["inventory"][0]["name"] = "unknown"
        elif defect == "wrong-layout":
            saved["state_layouts"]["loss"]["items"]["sums"]["shape"] = [1]
        elif defect == "wrong-implementation":
            saved["inventory"][0]["implementation"] = "wrong.Implementation"
        elif defect == "wrong-version":
            saved["inventory"][0]["schema_version"] = 2
        sidecar.write_text(json.dumps(saved))
    assert bind_fixed_resume(cfg) == (1 if defect in ("none", "empty-with-sidecar") else 0)
    if defect in ("none", "empty-with-sidecar"):
        _, restored = load_checkpoint_owners(path, cfg.trainer.loss, {})
        assert restored.inventory() == registry.inventory()
    else:
        explicit = config_for(tmp_path, selector=1)
        explicit.trainer.loss = cfg.trainer.loss
        with pytest.raises(ValueError, match="Cannot resume fixed checkpoint"):
            bind_fixed_resume(explicit)


@pytest.mark.parametrize("defect", ["none", "missing", "different-commit"])
def test_plain_portable_commit_requires_owner_sidecar(tmp_path, defect):
    from prime_rl.trainer.checkpoint_owners import read_committed_owner_inventory, save_checkpoint_owners
    from prime_rl.trainer.state import StateRegistry

    cfg = config_for(tmp_path)
    cfg.trainer.model.optim_cpu_offload = True
    root, orch = cfg.trainer.ckpt.output_dir, cfg.orchestrator
    snapshot(root, 0)
    orchestrator_at(orch, 0)
    orchestrator_at(orch, 1)
    registry = StateRegistry()
    committed = [{"name": "extra", "implementation": "X", "schema_version": 1}] if defect == "different-commit" else []
    path, _ = snapshot(root, 1, portable_owners=committed)
    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    assert "app.optimizer_codec" not in metadata.state_dict_metadata
    assert read_committed_owner_inventory(reader, metadata) == committed
    if defect != "missing":
        save_checkpoint_owners(path, registry)
    assert bind_fixed_resume(cfg) == (1 if defect == "none" else 0)
