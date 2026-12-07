"""Checkpoint requests and execution must agree about the policy head used before and after resume."""

import copy
import json
import tomllib
from pathlib import Path

import pytest
import torch

from internal.elastic_run import fixed_import
from internal.elastic_run.planner import ScienceMismatch, assert_same_science, semantic_fingerprint
from internal.elastic_run.profile import EXECUTION_LEAVES
from internal.elastic_run.roles import validate_child_config
from prime_rl.configs.head_resume import HEAD_BACKEND_FIELD, bind_checkpoint_heads, saved_head_backends
from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.entrypoints.rl import write_config, write_subconfigs
from prime_rl.trainer.ckpt import CheckpointManager
from prime_rl.trainer.rl.head_checkpoint import bind_fixed_head, checkpoint_head, fixed_checkpoint_heads
from prime_rl.trainer.runs import Progress


def request(root, *, critic=False, backend=None, resume=False, elastic=False):
    name = "reverse_text_value.toml" if critic else "reverse_text_policy.toml"
    raw = tomllib.loads((Path(__file__).resolve().parents[4] / "configs/native" / name).read_text())
    raw.update(output_dir=str(root), elastic_execution=elastic, max_steps=9)
    raw["trainer"]["model"]["ep"] = 1
    if backend is not None:
        raw["trainer"]["model"][HEAD_BACKEND_FIELD] = backend
    if resume:
        raw["ckpt"]["resume_step"] = 4
    return RLConfig.model_validate(raw)


@pytest.mark.parametrize("saved", [None, "auto", "torch"])
@pytest.mark.parametrize("split", [True, False])
def test_ordinary_checkpoint_import_and_role_request(tmp_path, saved, split):
    root = tmp_path / "ordinary"
    config_dir = root / "configs"
    fresh = request(root, backend=saved)
    (write_subconfigs if split else write_config)(fresh, config_dir)
    path = config_dir / ("trainer.json" if split else "rl.json")
    if saved is None:
        # The old schema emitted every model leaf except the newly introduced choice.
        old = json.loads(path.read_text())
        (old if split else old["trainer"])["model"].pop(HEAD_BACKEND_FIELD)
        path.write_text(json.dumps(old))
    original = path.read_bytes()
    backends = fixed_checkpoint_heads(root, root.resolve())
    assert backends == ({} if saved is None else {"trainer": saved})

    # A real ordinary DCP cut: aged optimizer, corresponding policy parameter and progress.
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    step = root / "checkpoints/step_4"
    progress = Progress(step=4, total_tokens=100, total_samples=10)
    manager = CheckpointManager(root, fresh.trainer.ckpt)
    manager.rl_head_backend = saved
    manager.save_to_path(step / "trainer", model, [opt], torch.optim.lr_scheduler.ConstantLR(opt), progress)
    orch = fresh.orchestrator.output_dir / "checkpoints/step_4/orchestrator"
    orch.mkdir(parents=True)
    torch.save({"progress": progress, "algorithm_states": {}}, orch / "progress.pt")
    resume = request(root, resume=True)
    candidate = RLConfig.model_validate(resume.model_dump(mode="json"))
    assert not saved_head_backends(candidate.model_dump(mode="json"))
    cut = fixed_import.inspect_source(root, root, candidate.model_dump(mode="json"), 4, value_intent={})
    assert cut["metadata"] == {
        "step": 4,
        "owner_names": [],
        "optimizer_state_empty": [False],
        **({"head_backends": backends} if saved else {}),
    }
    assert cut.get("head_backends", {}) == backends
    assert ("head_backends" in cut) == (saved is not None)
    if saved is not None:
        changed = json.loads(original)
        (changed if split else changed["trainer"])["model"][HEAD_BACKEND_FIELD] = "torch" if saved == "auto" else "auto"
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="disagree"):
            fixed_import.inspect_source(root, root, candidate.model_dump(mode="json"), 4, value_intent={})
        with pytest.raises(ValueError, match="disagree"):
            bind_fixed_head(candidate, candidate.trainer)
        path.write_bytes(original)
    attempt = tmp_path / "new"
    fixed_import.snapshot_source(
        cut, attempt, identity={"run_uid": "r", "attempt_uid": "new", "term": 1, "generation": 0}, branch_id="new"
    )
    assert original == (attempt / "imported-fixed/configs" / path.name).read_bytes()
    restored = torch.nn.Linear(2, 2)
    restored_opt = torch.optim.AdamW(restored.parameters())
    restored_progress = Progress()
    manager.load_from_path(
        attempt / "checkpoints/imported-fixed/trainer/dcp",
        restored,
        [restored_opt],
        torch.optim.lr_scheduler.ConstantLR(restored_opt),
        restored_progress,
    )
    assert restored_progress == progress
    torch.testing.assert_close(restored.weight, model.weight)
    torch.testing.assert_close(restored_opt.state[restored.weight]["exp_avg"], opt.state[model.weight]["exp_avg"])

    bind_fixed_head(candidate, candidate.trainer)
    bind_checkpoint_heads(candidate, cut.get("head_backends", {}))
    # Bare checkpoint step restored to a different ordinary output; no launcher config survives.
    relocated = request(tmp_path / "bare", resume=True)
    relocated.trainer.ckpt.output_dir = root
    bind_fixed_head(relocated, relocated.trainer)
    assert relocated.trainer.model.lm_head_stats_backend == saved
    assigned_late = request(root)  # Library callers can set their selector after schema construction.
    assigned_late.trainer.ckpt.resume_step = 4
    bind_fixed_head(assigned_late, assigned_late.trainer)
    assert assigned_late.trainer.model.lm_head_stats_backend == saved
    other = request(tmp_path / "bare", resume=True, backend="torch" if saved == "auto" else "auto")
    other.trainer.ckpt.output_dir = root
    with pytest.raises(ValueError, match=HEAD_BACKEND_FIELD):
        bind_fixed_head(other, other.trainer)
    # The ordinary fixed launcher reads the cut before emitting updated output configs.
    from unittest.mock import patch

    from prime_rl.entrypoints import rl as entrypoint

    fresh_candidate = request(root, resume=True)
    fresh_candidate.dry_run = True
    with patch.object(entrypoint, "rl_local", side_effect=lambda config: config.trainer.model.lm_head_stats_backend):
        assert entrypoint.rl_fixed(fresh_candidate) == saved
    selected = candidate.model_dump(mode="json")
    assert saved_head_backends(selected) == backends
    role = selected["trainer"]
    role["ckpt"]["resume_step"] = None  # Managed roles select a cut through their lifecycle.
    validate_child_config("trainer", role)
    worker = TrainerConfig.model_validate(role, context={"resolved_checkpoint_request": True})
    assert (worker.model.lm_head_stats_backend or "torch") == (saved or "torch")
    assert worker.model.model_dump(mode="json") == role["model"]
    # No value or precision escape: retain exactly the protected source shape.
    source, *_ = fixed_import._source_request(root, selected)
    assert semantic_fingerprint({"model": role["model"]}, ()) == semantic_fingerprint(
        {"model": source["trainer"]["model"]}, ()
    )
    mismatched = request(root, resume=True, backend="torch" if saved == "auto" else "auto")
    with pytest.raises(ValueError, match=HEAD_BACKEND_FIELD):
        fixed_import._compare(source, mismatched.model_dump(mode="json"), components_only=split)
    selected["trainer"]["model"]["lm_head_fp32_logits"] = not source["trainer"]["model"]["lm_head_fp32_logits"]
    with pytest.raises(ScienceMismatch, match="lm_head_fp32_logits"):
        fixed_import._compare(source, selected, components_only=split)
    # Continue ordinary launcher's save => child reload cycle without upgrading historical rows.
    (write_subconfigs if split else write_config)(candidate, config_dir)
    assert fixed_checkpoint_heads(root, root.resolve()) == backends


def test_critic_modes_authorship_and_strict_malformed_source(tmp_path):
    config = request(tmp_path, critic=True)
    original = config.model_dump(mode="json")
    assert saved_head_backends(original) == {
        "trainer": "auto",
        "value_function": "auto",
        "orchestrator.value_function": "auto",
    }
    legacy = copy.deepcopy(original)
    for owner in (legacy["trainer"], legacy["value_function"], legacy["orchestrator"]["value_function"]):
        owner["model"].pop(HEAD_BACKEND_FIELD)
    path = tmp_path / "rl.json"
    path.write_text(json.dumps(legacy))
    typed, _ = fixed_import._typed_source(RLConfig, path)
    assert typed.model_dump(mode="json") == legacy
    assert semantic_fingerprint(legacy, EXECUTION_LEAVES) == semantic_fingerprint(
        typed.model_dump(mode="json"), EXECUTION_LEAVES
    )
    assert semantic_fingerprint(legacy, EXECUTION_LEAVES) != semantic_fingerprint(original, EXECUTION_LEAVES)
    matching = request(tmp_path, critic=True, resume=True, backend="torch")
    bind_checkpoint_heads(matching, {})
    assert not saved_head_backends(matching.model_dump(mode="json"))
    conflicting = request(tmp_path, critic=True, resume=True)
    conflicting.value_function.model.lm_head_stats_backend = "auto"
    with pytest.raises(ValueError, match="value_function.model"):
        bind_checkpoint_heads(conflicting, {})
    legacy["trainer"]["model"].pop("lm_head_fp32_logits")
    path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="lossless"):
        fixed_import._typed_source(RLConfig, path)


def test_failed_dcp_save_leaves_no_eligible_backend_or_ordinary_cut(tmp_path, monkeypatch):
    from torch.distributed.checkpoint import CheckpointException, FileSystemWriter

    root = tmp_path / "stopped"
    fresh = request(root)
    write_config(fresh, root / "configs")
    manager = CheckpointManager(root, fresh.trainer.ckpt)
    manager.rl_head_backend = "auto"
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    path = manager.get_ckpt_path(4)

    def fail_before_commit(*args, **kwargs):
        raise OSError("interrupted before metadata commit")

    monkeypatch.setattr(FileSystemWriter, "finish", fail_before_commit)
    with pytest.raises(CheckpointException, match="interrupted before metadata commit"):
        manager.save_to_path(path, model, [optimizer], torch.optim.lr_scheduler.ConstantLR(optimizer), Progress(step=4))
    assert list(path.glob("*.distcp")) and not (path / ".metadata").exists()
    orch = fresh.orchestrator.output_dir / "checkpoints/step_4/orchestrator"
    orch.mkdir(parents=True)
    torch.save({"progress": Progress(step=4)}, orch / "progress.pt")
    resume = request(root, resume=True)
    with pytest.raises(ValueError, match="No paired committed"):
        fixed_import.inspect_source(root, root, resume.model_dump(mode="json"), 4, value_intent={})


@pytest.mark.parametrize("backend", [None, "torch"])
def test_latest_without_a_checkpoint_keeps_fresh_default_or_explicit_choice(tmp_path, backend):
    config = request(tmp_path, backend=backend, resume=True)
    config.trainer.ckpt.resume_step = -1
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/trainer.json").write_text("{invalid")
    assert bind_fixed_head(config, config.trainer) is None
    assert config.trainer.model.lm_head_stats_backend == (backend or "auto")


@pytest.mark.parametrize("saved", [None, "auto", "torch"])
def test_managed_resume_reconstructs_frozen_science_through_native_cli(tmp_path, saved):
    from internal.elastic_run.native import _checkpoint_defaults, normalize_checkpoint_request, parse_native
    from prime_rl.configs.head_resume import omitted_on_resume

    source_config = request(tmp_path, backend=saved, elastic=True)
    source = source_config.model_dump(mode="json")
    if saved is None:
        source["trainer"]["model"].pop(HEAD_BACKEND_FIELD)
    request_file = tmp_path / "sparse.json"
    original = tomllib.loads(
        (Path(__file__).resolve().parents[4] / "configs/native/reverse_text_policy.toml").read_text()
    )
    original.update(output_dir=str(tmp_path), elastic_execution=True, max_steps=9)
    original["trainer"]["model"]["ep"] = 1
    original["ckpt"]["resume_step"] = 4
    request_file.write_text(json.dumps(original))
    config = parse_native(["@", str(request_file)], private_root=tmp_path)
    # This is the submission's full wire representation, reparsed inside the native job.
    request_file.write_text(config.model_dump_json())
    config = parse_native(["@", str(request_file)], private_root=tmp_path)
    bind_checkpoint_heads(config, saved_head_backends(source))
    data = config.model_dump(mode="json")
    protected = normalize_checkpoint_request(source, data, _checkpoint_defaults(), selector=4, value_version=None)
    assert_same_science(source, protected, EXECUTION_LEAVES)
    assert semantic_fingerprint(protected, EXECUTION_LEAVES) == semantic_fingerprint(source, EXECUTION_LEAVES)
    role = data["trainer"]
    role["ckpt"]["resume_step"] = None
    validate_child_config("trainer", role)
    worker = TrainerConfig.model_validate(role)
    omitted_on_resume(worker.model)
    assert (worker.model.lm_head_stats_backend or "torch") == (saved or "torch")


def test_old_foreign_dcp_planner_does_not_need_optional_owner_mappings():
    from types import SimpleNamespace

    assert checkpoint_head(None, SimpleNamespace(state_dict_metadata={}, planner_data=None)) is None


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("stored", [None, "auto", "torch"])
def test_untagged_cut_uses_its_own_launcher_configs_across_relocation(tmp_path, split, stored):
    from torch.distributed.checkpoint import save

    source, destination = tmp_path / "source", tmp_path / "destination"
    path = source / "checkpoints/step_4/trainer"
    save({"app": {"model": {"weight": torch.ones(1)}}}, checkpoint_id=path, no_dist=True)
    writer = write_subconfigs if split else write_config

    def write_record(run, storage, mode):
        config = request(run, backend=mode)
        config.trainer.ckpt.output_dir = storage
        writer(config, run / "configs")
        metadata = run / "configs" / ("trainer.json" if split else "rl.json")
        if mode is None:
            data = json.loads(metadata.read_bytes())
            (data if split else data["trainer"])["model"].pop(HEAD_BACKEND_FIELD)
            metadata.write_text(json.dumps(data))
        return metadata

    source_record = write_record(source, source, stored)
    other = "torch" if stored == "auto" else "auto"
    write_record(destination, destination, other)
    restored = request(destination, resume=True)
    restored.trainer.ckpt.output_dir = source
    assert bind_fixed_head(restored, restored.trainer) == 4
    assert restored.trainer.model.lm_head_stats_backend == stored
    # A source can genuinely put its configs and its DCP cuts in different roots.
    source_record.unlink()
    write_record(destination, source, stored)
    restored = request(destination, resume=True)
    restored.trainer.ckpt.output_dir = source
    assert bind_fixed_head(restored, restored.trainer) == 4
    assert restored.trainer.model.lm_head_stats_backend == stored
    # An unrelated populated output supplies no evidence when the checkpoint has no run config.
    write_record(destination, destination, other)
    restored = request(destination, resume=True)
    restored.trainer.ckpt.output_dir = source
    bind_fixed_head(restored, restored.trainer)
    assert restored.trainer.model.lm_head_stats_backend is None


def test_dynamic_adapter_service_keeps_one_torch_head_for_untracked_run_checkpoints():
    service_model = {"optim_cpu_offload": False, "lora": {"rank": 8}}
    config = TrainerConfig.model_validate({"max_concurrent_runs": 2, "model": service_model})
    assert config.model.lm_head_stats_backend == "torch"
    assert TrainerConfig.model_validate_json(config.model_dump_json()).model.lm_head_stats_backend == "torch"
    explicit = TrainerConfig.model_validate(
        {"max_concurrent_runs": 2, "model": {**service_model, HEAD_BACKEND_FIELD: "torch"}}
    )
    assert explicit.model.lm_head_stats_backend == "torch"
    with pytest.raises(ValueError, match="Dynamic adapters share"):
        TrainerConfig.model_validate({"max_concurrent_runs": 2, "model": {**service_model, HEAD_BACKEND_FIELD: "auto"}})
    old = config.model_dump(mode="json")
    del old["model"][HEAD_BACKEND_FIELD]
    archived = TrainerConfig.model_validate(old, context={"resolved_checkpoint_request": True})
    assert archived.model_dump(mode="json") == old
    assert (archived.model.lm_head_stats_backend or "torch") == "torch"
    assert TrainerConfig().model.lm_head_stats_backend == "auto"
