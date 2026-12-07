"""Checkpoint isolation must survive cleanup of either attempt."""

import json
import shutil

import pytest
from nemotron_rl.resume import completed_inference_export, link_tree


def test_linked_checkpoint_survives_original_cleanup_without_reusing_logs(tmp_path):
    old = tmp_path / "old" / "trainer"
    old.mkdir(parents=True)
    (old / "weights.distcp").write_bytes(b"complete optimizer and model state")
    new = tmp_path / "new" / "trainer"
    link_tree(old, new)
    shutil.rmtree(old.parent)
    assert (new / "weights.distcp").read_bytes() == b"complete optimizer and model state"
    with pytest.raises(FileExistsError):
        link_tree(new, new)
    assert (new / "weights.distcp").read_bytes() == b"complete optimizer and model state"


def test_checkpoint_link_rejects_external_symlinks(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    external = tmp_path / "mutable-log"
    external.write_text("preserve")
    (old / "bad-link").symlink_to(external)
    with pytest.raises(ValueError, match="symlink"):
        link_tree(old, tmp_path / "new")
    assert external.read_text() == "preserve"


@pytest.mark.parametrize("missing", ["STABLE", "model.safetensors", None])
def test_resume_requires_completed_inference_weights(tmp_path, missing):
    export = tmp_path / "broadcasts" / "step_20"
    export.mkdir(parents=True)
    for name in ["STABLE", "model.safetensors"]:
        if name != missing:
            (export / name).write_bytes(b"saved")
    if missing:
        with pytest.raises(ValueError, match="Missing completed inference export"):
            completed_inference_export(tmp_path, 20)
    else:
        assert completed_inference_export(tmp_path, 20) == export


def test_resume_rejects_missing_indexed_inference_shard(tmp_path):
    export = tmp_path / "broadcasts" / "step_20"
    export.mkdir(parents=True)
    (export / "STABLE").touch()
    (export / "part1.safetensors").write_bytes(b"saved")
    (export / "model.safetensors.index.json").write_text(
        '{"weight_map": {"layer1": "part1.safetensors", "layer2": "part2.safetensors"}}'
    )
    with pytest.raises(ValueError, match="Incomplete inference export shards"):
        completed_inference_export(tmp_path, 20)


@pytest.mark.parametrize(
    "fresh,saved,inherits",
    [("auto", "flash_attention_2", True), ("flash_attention_4", "flash_attention_2", False)],
)
def test_resume_reuses_the_saved_attention_kernel_for_an_automatic_child(tmp_path, fresh, saved, inherits):
    from nemotron_rl.resume import prepare_resume

    source, target = tmp_path / "old/production", tmp_path / "new/production"
    source.mkdir(parents=True)
    target.mkdir(parents=True)
    old_run = source / "run"
    old_trainer = {"model": {"attn": saved}, "optim": {}, "output_dir": str(old_run)}
    (source / "trainer.json").write_text(json.dumps(old_trainer))
    (source / "orchestrator.json").write_text(
        json.dumps({"output_dir": str(old_run / "run_default"), "train": {"env": [{"env": {"taskset": {}}}]}})
    )
    (source / "trainer-metrics.jsonl").write_text(json.dumps({"step": 51, "metrics": {"time/step": 1}}) + "\n")
    configs = {
        "trainer": {"model": {"attn": fresh}, "optim": {}, "ckpt": {}, "max_steps": 500, "output_dir": str(target)},
        "orchestrator": {"ckpt": {}, "output_dir": str(target), "train": {"env": [{"env": {"taskset": {}}}]}},
    }
    configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"] = {"sol_model": "fixture-judge"}
    spec = {"resume_from": str(source), "resume_step": 50, "resume_bucket_seed": 7}
    # Past the model check, the absent inference export stops preparation.
    match = "Missing completed inference export" if inherits else "preserve model"
    with pytest.raises(ValueError, match=match):
        prepare_resume(spec, configs, target)
    assert configs["trainer"]["model"]["attn"] == (saved if inherits else fresh)


@pytest.mark.parametrize(
    "adapter_owns_export,reuse_ancestor,old_standard",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
)
def test_full_state_preparation_preserves_export_ownership(tmp_path, adapter_owns_export, reuse_ancestor, old_standard):
    from types import SimpleNamespace

    import torch
    import torch.distributed.checkpoint as dcp
    from nemotron_rl.resume import prepare_resume

    source = tmp_path / "old/production"
    target = tmp_path / "new/production"
    source.mkdir(parents=True)
    target.mkdir(parents=True)
    old_run, new_run = source / "run", target / "run"
    trainer = {"model": {}, "optim": {}, "output_dir": str(old_run)}
    orch = {"output_dir": str(old_run / "run_default"), "train": {"env": [{"env": {"taskset": {"seed": 42}}}]}}
    (source / "trainer.json").write_text(json.dumps(trainer))
    (source / "orchestrator.json").write_text(json.dumps(orch))
    (source / "trainer-metrics.jsonl").write_text(json.dumps({"step": 51, "metrics": {"time/step": 1}}) + "\n")
    dcp.save(
        {
            "app": {
                "model": {"weight": torch.ones(1)},
                "optimizers": {"state": {"weight": {"step": torch.tensor(50)}}},
                "scheduler": {"step": 50},
                "progress": {"step": 50, "total_tokens": 5, "total_samples": 1},
            }
        },
        checkpoint_id=old_run / "checkpoints/step_50/trainer",
    )
    progress = old_run / "run_default/checkpoints/step_50/orchestrator"
    progress.mkdir(parents=True)
    torch.save({"progress": SimpleNamespace(step=51)}, progress / "progress.pt")
    export = old_run / "run_default/broadcasts/step_50"
    if not adapter_owns_export:
        export.mkdir(parents=True)
        (export / "STABLE").touch()
        torch.save({"weight": torch.ones(1)}, export / "model.pt")
    configs = {
        "trainer": {**trainer, "output_dir": str(new_run), "max_steps": 500, "ckpt": {}},
        "orchestrator": {**orch, "output_dir": str(new_run / "run_default"), "ckpt": {}},
    }
    configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"] = {"sol_model": "fixture-judge"}
    kwargs = {"copy_inference_export": False} if adapter_owns_export else {}
    if reuse_ancestor:
        orch["train"]["env"][0]["env"]["taskset"]["seed"] = 42025
        (source / "orchestrator.json").write_text(json.dumps(orch))
        (source / "resume-receipt.json").write_text(json.dumps({"bucket_seed_lineage": [42, 42025]}))
        with pytest.raises(ValueError, match="distinct deterministic"):
            prepare_resume(
                {"resume_from": str(source), "resume_step": 50, "resume_bucket_seed": 42}, configs, target, **kwargs
            )
        assert not (new_run / "checkpoints").exists()
        return
    spec = {"resume_from": str(source), "resume_step": 50, "resume_bucket_seed": 42050}
    if not adapter_owns_export:
        # A saved task without judge_profile predates profiles. Its resume stays legacy, so
        # a child rendered with the fresh proof_review default cannot silently regrade it.
        configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"] = {"judge_profile": "proof_review"}
        with pytest.raises(ValueError, match="preserve the Nemotron judge profile"):
            prepare_resume(spec, configs, target, **kwargs)
        saved = json.loads((source / "orchestrator.json").read_text())
        saved["train"]["env"][0]["env"]["taskset"]["task"] = {
            "judge_profile": "proof_validity_v2",
            "qwen_context": 98304,
            "sol_reasoning_effort": "medium",
        }
        (source / "orchestrator.json").write_text(json.dumps(saved))
        configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"] = {}
        task = configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]
        task["sol_reasoning_effort"] = "high"
        with pytest.raises(ValueError, match="preserve the Sol reasoning effort"):
            prepare_resume(spec, configs, target, **kwargs)
        del task["sol_reasoning_effort"]
        with pytest.raises(ValueError, match="preserve the Sol reasoning effort"):
            prepare_resume({**spec, "sol_reasoning_effort": "low"}, configs, target, **kwargs)
        with pytest.raises(ValueError, match="preserve the Nemotron judge profile"):
            prepare_resume({**spec, "judge_profile": "legacy"}, configs, target, **kwargs)
        with pytest.raises(ValueError, match="preserve the frozen Qwen judge context"):
            prepare_resume({**spec, "qwen_context": 131072}, configs, target, **kwargs)
        saved["algo"] = {"type": "grpo", "require_resolved_reward": True}
        (source / "orchestrator.json").write_text(json.dumps(saved))
        with pytest.raises(ValueError, match="how ungraded proofs"):
            prepare_resume(spec, configs, target, **kwargs)
        configs["orchestrator"]["algo"] = saved["algo"].copy()
        if old_standard:
            saved["algo"].pop("require_resolved_reward")
            saved["train"]["env"][0]["env"]["taskset"]["task"] = {"model_snapshot": "model", "journal_dir": "journal"}
            (source / "orchestrator.json").write_text(json.dumps(saved))
            configs["orchestrator"]["train"]["env"][0]["algo"] = configs["orchestrator"]["algo"].copy()
            configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"] = {
                "qwen_verdict_followup": True,
                "sol_reasoning_effort": "medium",
                "sol_model": "fixture-judge",
            }
            kwargs["inherit_standard_edition"] = True
            with pytest.raises(ValueError, match="preserve the Sol reasoning effort"):
                prepare_resume({**spec, "sol_reasoning_effort": "medium"}, configs, target, **kwargs)
    prepare_resume(spec, configs, target, **kwargs)
    if old_standard:
        assert configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["sol_reasoning_effort"] == "high"
        assert configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["qwen_verdict_followup"] is False
        assert configs["orchestrator"]["algo"]["require_resolved_reward"] is False
        assert configs["orchestrator"]["train"]["env"][0]["algo"]["require_resolved_reward"] is False
    elif not adapter_owns_export:
        assert configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["sol_reasoning_effort"] == "medium"
        assert configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["qwen_verdict_followup"] is True
        assert (
            configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["judge_profile"] == "proof_validity_v2"
        )
        assert configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["qwen_context"] == 98304
    assert (new_run / "checkpoints/step_50/trainer/.metadata").is_file()
    assert (new_run / "run_default/checkpoints/step_50/orchestrator/progress.pt").is_file()
    assert (new_run / "run_default/broadcasts/step_50/STABLE").exists() is not adapter_owns_export
    assert configs["trainer"]["ckpt"]["resume_step"] == configs["orchestrator"]["ckpt"]["resume_step"] == 50


def test_bucket_seed_history_preserves_chained_substreams_after_parent_cleanup(tmp_path):
    from nemotron_rl.resume import bucket_seed_history

    old, new = tmp_path / "old", tmp_path / "new"
    for root, seed in [(old, 42), (new, 42050)]:
        root.mkdir()
        (root / "orchestrator.json").write_text(json.dumps({"train": {"env": [{"env": {"taskset": {"seed": seed}}}]}}))
    (new / "resume-receipt.json").write_text(json.dumps({"source": str(old)}))
    seeds, complete = bucket_seed_history(new)
    assert seeds == [42, 42050] and complete
    (new / "resume-receipt.json").write_text(
        json.dumps({"source": str(old), "bucket_seed_lineage": seeds, "bucket_seed_lineage_complete": complete})
    )
    shutil.rmtree(old)
    assert bucket_seed_history(new) == ([42, 42050], True)


def test_missing_legacy_parent_is_explicit_in_seed_history(tmp_path):
    from nemotron_rl.resume import bucket_seed_history

    (tmp_path / "orchestrator.json").write_text(json.dumps({"train": {"env": [{"env": {"taskset": {"seed": 42050}}}]}}))
    (tmp_path / "resume-receipt.json").write_text(json.dumps({"source": str(tmp_path / "removed")}))
    assert bucket_seed_history(tmp_path) == ([42050], False)
