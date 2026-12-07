"""Prepare an isolated full-state resume without rewriting the original attempt."""

import json
import os
from pathlib import Path

from .dataset import SHA256
from .judges import SOL_DEFAULT_EFFORT, saved_sol_task
from .rubrics import JudgeProfile, recorded_profile


def saved_judge_profile(source):
    """The profile a full-state resume of this attempt inherits; omitted means legacy."""
    config = json.loads((Path(source) / "orchestrator.json").read_text())
    return recorded_profile(config["train"]["env"][0]["env"]["taskset"].get("task", {}))


def bucket_seed_history(source, seen=None):
    """Recover known substreams, retaining uncertainty for missing legacy parents."""
    source = Path(source).resolve()
    seen = set() if seen is None else seen
    if source in seen:
        raise ValueError("Cyclic bucket seed recovery history")
    seen.add(source)
    config = json.loads((source / "orchestrator.json").read_text())
    current = config["train"]["env"][0]["env"]["taskset"]["seed"]
    receipt_path = source / "resume-receipt.json"
    if not receipt_path.exists():
        return [current], True
    receipt = json.loads(receipt_path.read_text())
    if "bucket_seed_lineage" in receipt:
        seeds = receipt["bucket_seed_lineage"]
        if (
            not isinstance(seeds, list)
            or not seeds
            or any(type(seed) is not int for seed in seeds)
            or seeds[-1] != current
            or len(set(seeds)) != len(seeds)
        ):
            raise ValueError("Invalid bucket seed recovery history")
        return seeds, receipt.get("bucket_seed_lineage_complete", True)
    parent = Path(receipt["source"])
    if not (parent / "orchestrator.json").exists():
        return [current], False
    seeds, complete = bucket_seed_history(parent, seen)
    return list(dict.fromkeys([*seeds, current])), complete


def link_tree(source: Path, target: Path):
    """Checkpoints are immutable; independent directory entries avoid a large copy.

    Future checkpoint cleanup only unlinks the new attempt's entries. Never link
    mutable logs, progress files outside the completed checkpoint, or directories.
    """
    target.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.is_symlink():
            raise ValueError(f"Unexpected checkpoint symlink: {item}")
        if item.is_dir():
            link_tree(item, target / item.name)
        elif item.is_file():
            os.link(item, target / item.name)
        else:
            raise ValueError(f"Unexpected checkpoint entry: {item}")


def completed_inference_export(output_dir: Path, step: int) -> Path:
    """Filesystem resume requires the exact saved inference export as well as DCP."""
    source = output_dir / "broadcasts" / f"step_{step}"
    if not (source / "STABLE").is_file() or not any(
        p.is_file() and p.suffix in {".bin", ".safetensors", ".pt"} for p in source.glob("*")
    ):
        raise ValueError(f"Missing completed inference export for checkpoint {step}: {source}")
    index = source / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(
            not (source / shard).is_file() or (source / shard).stat().st_size == 0 for shard in shards
        ):
            raise ValueError(f"Incomplete inference export shards for checkpoint {step}: {source}")
    return source


def prepare_resume(spec, configs, phase_root, *, copy_inference_export=True, inherit_standard_edition=False):
    import torch
    import torch.distributed.checkpoint as dcp

    source = Path(spec["resume_from"]).resolve()
    step = spec["resume_step"]
    if type(step) is not int or step < 1 or not step < configs["trainer"]["max_steps"]:
        raise ValueError("Resume step must precede the overall training target")
    if source == phase_root.resolve() or source in phase_root.resolve().parents:
        raise ValueError("Resume requires a separate attempt root")
    if phase_root.name != "production" or spec.get("tune_layout"):
        raise ValueError("Checkpoint resume is production-only")
    # A completed subsequent update proves the prior synchronous save returned.
    timings = [json.loads(line) for line in (source / "trainer-metrics.jsonl").read_text().splitlines()]
    if not any(r.get("step", 0) >= step + 1 and "time/step" in r["metrics"] for r in timings):
        raise ValueError("Wait for checkpoint plus one completed optimizer step")
    old = json.loads((source / "trainer.json").read_text())
    trainer, orch = configs["trainer"], configs["orchestrator"]
    if trainer["model"].get("attn") == "auto" and "attn" in old["model"]:
        # A fresh child selects automatically; the saved run's kernel is authoritative.
        # Attempts saved before automatic selection recorded it explicitly (FA2).
        trainer["model"]["attn"] = old["model"]["attn"]
    if old["model"] != trainer["model"] or old["optim"] != trainer["optim"]:
        raise ValueError("Resume must preserve model, parallelism, precision and optimizer settings")
    if any(trainer["ckpt"].get(k) for k in ("weights_only", "skip_optimizer", "skip_progress", "skip_scheduler")):
        raise ValueError("Full optimizer/scheduler/progress restoration required")
    old_trainer = Path(old["output_dir"]) / "checkpoints" / f"step_{step}" / "trainer"
    from prime_rl.orchestrator.wire_compat import canonical_duel_fields

    old_orch_config = json.loads((source / "orchestrator.json").read_text())
    # Duel tasks saved before the rename spell their settings dual_rl; read, never rewrite, them.
    saved_task = canonical_duel_fields(old_orch_config["train"]["env"][0]["env"]["taskset"].get("task", {}))
    saved_profile = recorded_profile(saved_task)
    taskset = orch["train"]["env"][0]["env"]["taskset"]
    saved_pin = old_orch_config["train"]["env"][0]["env"]["taskset"].get("dataset_sha256", SHA256)
    if taskset.get("dataset_sha256", saved_pin) != saved_pin:
        raise ValueError("Recovery must preserve the proof dataset SHA-256")
    taskset["dataset_sha256"] = saved_pin
    saved_required = old_orch_config.get("algo", {}).get("require_resolved_reward", False)
    standard_qwen = "duel_rl" not in saved_task and saved_task.get("reward_judge", "qwen") == "qwen"
    inherit = inherit_standard_edition and standard_qwen
    if not inherit and orch.get("algo", {}).get("require_resolved_reward", False) != saved_required:
        raise ValueError("Recovery must preserve how ungraded proofs enter the group reward")
    if (
        spec.get("judge_profile", saved_profile) != saved_profile
        or taskset.get("task", {}).get("judge_profile", saved_profile) != saved_profile
    ):
        raise ValueError("Recovery must preserve the Nemotron judge profile")
    if saved_profile != JudgeProfile.LEGACY:
        taskset["task"]["judge_profile"] = saved_profile.value
    effort = saved_sol_task(saved_task).get("sol_reasoning_effort")
    child_task = taskset.setdefault("task", {})
    if saved_task.get("sol_mode") != "off":
        saved_model = saved_task.get("sol_model")
        requested_model = child_task.get("sol_model")
        if saved_model is None and requested_model is None:
            raise ValueError("Set sol_model to restore a checkpoint without a recorded API judge model")
        if saved_model is not None and requested_model is not None and requested_model != saved_model:
            raise ValueError("Recovery must preserve the API judge model")
        child_task["sol_model"] = saved_model or requested_model
    child_effort = child_task.get("sol_reasoning_effort", effort)
    # The standard campaign renders a fresh template before restoring the donor.
    template_default = inherit_standard_edition and "duel_rl" not in saved_task and child_effort == SOL_DEFAULT_EFFORT
    if spec.get("sol_reasoning_effort", effort) != effort or (child_effort != effort and not template_default):
        raise ValueError("Recovery must preserve the Sol reasoning effort")
    if effort is not None:
        child_task["sol_reasoning_effort"] = effort
    if "duel_rl" not in saved_task:
        from .qwen_verdict import DEFAULT_CONTEXT

        context = saved_task.get("qwen_context", DEFAULT_CONTEXT)
        if spec.get("qwen_context", context) != context:
            raise ValueError("Recovery must preserve the frozen Qwen judge context")
        if context != DEFAULT_CONTEXT:
            taskset["task"]["qwen_context"] = context
    if standard_qwen:
        # The saved effective algorithm disambiguates native children that recorded
        # resolved-only Qwen scoring before the task edition was serialized.
        saved_env = old_orch_config["train"]["env"][0]
        effective = (saved_env.get("algo") or old_orch_config.get("algo", {})).get("require_resolved_reward", False)
        followup = saved_task.get("qwen_verdict_followup", effective)
        requested = taskset.get("task", {}).get("qwen_verdict_followup", followup)
        if (
            followup != effective
            or spec.get("qwen_verdict_followup", followup) != followup
            or (requested != followup and not (inherit and requested is True))
        ):
            raise ValueError("Recovery must preserve the Qwen judge and ungraded reward edition")
        env = orch["train"]["env"][0]
        if inherit:
            # prepare_phase starts from the fresh standard template.
            orch["algo"]["require_resolved_reward"] = saved_required
            if env.get("algo") is not None:
                env["algo"]["require_resolved_reward"] = effective
        if (env.get("algo") or orch.get("algo", {})).get("require_resolved_reward", False) != effective:
            raise ValueError("Recovery must preserve how ungraded proofs enter the group reward")
        taskset.setdefault("task", {})["qwen_verdict_followup"] = followup
    old_orch = Path(old_orch_config["output_dir"]) / "checkpoints" / f"step_{step}" / "orchestrator"
    # Duel RL stages and validates its retained HF checkpoint separately. Keep
    # the standard-RL export path unchanged unless that adapter takes ownership.
    old_export = (
        completed_inference_export(Path(old_orch_config["output_dir"]), step) if copy_inference_export else None
    )
    metadata = dcp.FileSystemReader(old_trainer).read_metadata()
    keys = metadata.state_dict_metadata
    for prefix in ("app.model.", "app.optimizers.state.", "app.scheduler.", "app.progress."):
        if not any(k.startswith(prefix) for k in keys):
            raise ValueError(f"Incomplete checkpoint: missing {prefix}")
    for item in metadata.storage_data.values():
        path = old_trainer / item.relative_path
        if not path.is_file() or path.stat().st_size < item.offset + item.length:
            raise ValueError("Missing or truncated checkpoint shard")
    state = {"app": {"progress": {"step": 0, "total_tokens": 0, "total_samples": 0}}}
    dcp.load(state, checkpoint_id=old_trainer)
    if state["app"]["progress"]["step"] != step:
        raise ValueError("Trainer checkpoint step mismatch")
    saved = torch.load(old_orch / "progress.pt", weights_only=False)
    if saved["progress"].step != step + 1:
        raise ValueError("Orchestrator checkpoint step mismatch")
    # Native source RNG/cursor is not checkpointed. A recorded deterministic
    # substream preserves IID bucket sampling without replaying the old prefix.
    bucket_seed = spec["resume_bucket_seed"]
    prior_seeds, seed_history_complete = bucket_seed_history(source)
    if type(bucket_seed) is not int or bucket_seed in prior_seeds:
        raise ValueError("Specify a distinct deterministic bucket-sampling substream")
    orch["train"]["env"][0]["env"]["taskset"]["seed"] = bucket_seed
    trainer["ckpt"]["resume_step"] = orch["ckpt"]["resume_step"] = step
    orch["ckpt"]["wait_for_weights_timeout"] = 1800
    new_trainer = Path(trainer["output_dir"]) / "checkpoints" / f"step_{step}" / "trainer"
    new_orch = Path(orch["output_dir"]) / "checkpoints" / f"step_{step}" / "orchestrator"
    link_tree(old_trainer, new_trainer)
    link_tree(old_orch, new_orch)
    new_export = Path(orch["output_dir"]) / "broadcasts" / f"step_{step}"
    if old_export is not None:
        link_tree(old_export, new_export)
    receipt = dict(
        source=str(source),
        checkpoint_step=step,
        inference_export=(
            {"source": str(old_export), "target": str(new_export), "policy_version": step}
            if old_export is not None
            else None
        ),
        next_step=step + 1,
        trainer_progress=state["app"]["progress"],
        metadata_entries=len(keys),
        checkpoint_storage="immutable file hard links; independent attempt directories",
        bucket_seed=bucket_seed,
        bucket_seed_lineage=[*prior_seeds, bucket_seed],
        bucket_seed_lineage_complete=seed_history_complete,
        sampling_resume="deterministic independent IID substream; exact source RNG trajectory is not restored",
        old_attempt_post_checkpoint_steps="retained as superseded observations; do not concatenate overlapping step IDs",
    )
    (phase_root / "resume-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
