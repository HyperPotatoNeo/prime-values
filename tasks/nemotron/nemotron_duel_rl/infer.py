"""Sample and judge independent debate candidates through the native inference/training harness."""

import argparse
import asyncio
import fcntl
import gzip
import hashlib
import json
from pathlib import Path

from nemotron_rl import judges as proof_judges
from nemotron_rl import qwen_verdict, rubrics
from nemotron_rl.dataset import SHA256
from nemotron_rl.judges import atomic_json
from verifiers.v1.clients import ModelContext, TrainClientConfig
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.envs.single_agent.env import SingleAgentEnvConfig
from verifiers.v1.types import Sampling
from verifiers.v1.utils.loaders import load_environment

from prime_rl.duel import protocol as shared_protocol
from prime_rl.duel.trajectory import sampled_turn_calls
from prime_rl.duel.wire import canonical_duel_fields

from .make_config import (
    add_duel_arguments,
    envelope_renderer,
    fresh_settings,
    settings_from_args,
    shared_duel_fields,
    shared_judge_from_args,
)
from .protocol import Turn, judge_transcript
from .provenance import canonical_task_record, prompt_fingerprints, read_saved_episode
from .shared_judge import shared_judge_system_prompt
from .taskset import DuelRLTaskConfig, DuelRLTasksetConfig, judges


def complete_episode(episode):
    return episode.ok and len(episode.traces) == 1 and episode.traces[0].ok


def archived_trace_fields(trace):
    """Canonical (info, metrics) views of a saved trace, a native model or a plain dict.

    Conflicting dual_rl*/duel_rl* values are rejected; the trace itself is unchanged.
    """
    if isinstance(trace, dict):
        info, metrics = trace.get("info") or {}, trace.get("metrics") or {}
    else:
        info, metrics = trace.info, trace.metrics
    return canonical_duel_fields(info), canonical_duel_fields(metrics)


def implementation_fingerprints(*, shared_judge=False):
    adapter = Path(__file__).parent
    shared = Path(shared_protocol.__file__).parent
    files = {
        **{name: adapter / name for name in ("protocol.py", "harness.py", "capacity.py", "taskset.py", "journal.py")},
        **{
            f"prime_rl/duel/{name}": shared / name
            for name in ("protocol.py", "proposer_adversary.py", "harness.py", "renderer.py", "wire.py")
        },
        **{Path(module.__file__).name: Path(module.__file__) for module in (proof_judges, qwen_verdict, rubrics)},
    }
    if shared_judge:
        files.update({f"shared/{name}": adapter / name for name in ("shared_judge.py", "shared_reward.py", "env.py")})
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}


def saved_manifest(output):
    path = output / "manifest.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    manifest = canonical_task_record(json.loads(raw), "task_config")
    binding = output / "judge-model.json"
    if binding.exists():
        record = json.loads(binding.read_text())
        if (
            record.get("manifest_sha256") != hashlib.sha256(raw).hexdigest()
            or not isinstance(record.get("sol_model"), str)
            or not record["sol_model"].strip()
            or manifest["task_config"].get("sol_model") not in (None, record["sol_model"])
        ):
            raise ValueError("Invalid model binding for the archived inference manifest")
        manifest["task_config"] = {**manifest["task_config"], "sol_model": record["sol_model"]}
    task = proof_judges.saved_sol_task(manifest.get("task_config", {}))
    if "prompts" in manifest and "qwen_verdict_followup" not in task:
        # These manifests predate the explicit setting. Their prompt map records the edition.
        task = {**task, "qwen_verdict_followup": "qwen_verdict_followup" in manifest["prompts"]}
    return {**manifest, "task_config": task}


def bind_inference_manifest(output, manifest, selected_model):
    """Called under the run lock. Preserve the original manifest and all source pins."""
    path = output / "manifest.json"
    if not path.exists():
        atomic_json(path, manifest)
        return

    saved = saved_manifest(output)
    task = saved["task_config"]
    needs_binding = task.get("sol_mode") != "off" and task.get("sol_model") is None
    if needs_binding:
        if not selected_model:
            raise ValueError("Use --sol-model to identify the API judge in this older inference manifest")
        saved["task_config"] = {**task, "sol_model": selected_model}
    if saved != manifest:
        raise ValueError("Output directory belongs to a different inference configuration or implementation")
    if needs_binding:
        journal = output / "journals"
        for filename, field in (("input.json", None), ("ticket.json", "request")):
            for receipt in journal.glob(f"*/sol/{filename}"):
                record = json.loads(receipt.read_bytes())
                model = (record[field] if field else record)["model"]
                if model != selected_model:
                    raise ValueError("Selected API judge differs from an existing inference receipt")
        atomic_json(
            output / "judge-model.json",
            {
                "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "sol_model": selected_model,
            },
        )


def resolve_judge_profile(args, settings, manifest=None):
    """A new output directory gets the fresh default. Re-entry keeps the saved profile."""
    requested = args.judge_profile
    if requested is None:
        if manifest is None:
            manifest = saved_manifest(args.output)
        if manifest is not None:
            requested = rubrics.recorded_profile(manifest.get("task_config", {}))
    return settings.fresh_judge_profile(requested)


async def run(args):
    settings = settings_from_args(args)
    shared_judge = shared_judge_from_args(args)
    saved = saved_manifest(args.output)
    saved_task = saved.get("task_config", {}) if saved else {}
    selected_model = getattr(args, "sol_model", None)
    if saved is not None and saved_task.get("sol_mode") != "off":
        recorded_model = saved_task.get("sol_model")
        if recorded_model is None and selected_model is None:
            raise ValueError("Set --sol-model to resume an inference manifest without a recorded API judge model")
        if selected_model is not None and recorded_model is not None and selected_model != recorded_model:
            raise ValueError("Output directory belongs to a different API judge model")
        selected_model = selected_model or recorded_model
    judge_profile = args.judge_profile
    weak_judge_rubric = getattr(args, "weak_judge_rubric", None)
    if shared_judge is not None:
        settings = fresh_settings(settings)
        if judge_profile is None:
            judge_profile = saved_task.get("shared_judge_profile")
        if weak_judge_rubric is None and judge_profile == "legacy":
            weak_judge_rubric = saved_task.get("qwen_rubric")
    shared = shared_duel_fields(
        settings,
        shared_judge=shared_judge,
        sol_reward_probability=getattr(args, "sol_reward_probability", None),
        sol_model=selected_model,
        judge_profile=judge_profile,
        weak_judge_rubric=weak_judge_rubric,
        qwen_url=args.qwen_url,
        qwen_snapshot=args.qwen_snapshot,
        qwen_revision=getattr(args, "qwen_revision", None),
    )
    if shared is None:
        if not settings.has_debate:
            raise ValueError("Single-turn evaluation uses the standard Nemotron taskset")
        if not args.qwen_url:
            raise ValueError("--qwen-url is required unless --shared-judge is set")
        if getattr(args, "sol_reward_probability", None) is not None:
            raise ValueError("--sol-reward-probability in infer requires --shared-judge")
    if min(args.samples, args.concurrency) < 1 or len(set(args.questions)) != len(args.questions):
        raise ValueError("Use positive sample/concurrency counts and distinct question indices")
    effort = saved_task.get("sol_reasoning_effort")
    if saved is not None and args.sol_reasoning_effort is not None and args.sol_reasoning_effort != effort:
        raise ValueError("Output directory belongs to a different Sol reasoning effort")
    if shared is not None:
        if getattr(args, "sol_mode", None) is not None:
            raise ValueError("Shared judging selects its observer mode from --sol-reward-probability")
        harness_config, shared_task, _ = shared
        cfg = DuelRLTaskConfig(
            **shared_task,
            qwen_output_tokens=settings.judge_output_tokens,
            sol_reasoning_effort=args.sol_reasoning_effort or effort,
            model_snapshot=str(args.snapshot),
            journal_dir=args.output / "journals",
            group_size=args.samples,
            duel_rl=settings,
            judge_concurrency=args.concurrency,
            sol_concurrency=args.concurrency,
        )
    else:
        harness_config = {"id": "nemotron_duel_rl"}
        cfg = DuelRLTaskConfig(
            judge_profile=resolve_judge_profile(args, settings, saved),
            qwen_verdict_followup=saved_task.get("qwen_verdict_followup", True),
            sol_reasoning_effort=args.sol_reasoning_effort or effort,
            model_snapshot=str(args.snapshot),
            qwen_snapshot=str(args.qwen_snapshot) if args.qwen_snapshot else None,
            qwen_revision=getattr(args, "qwen_revision", None),
            journal_dir=args.output / "journals",
            qwen_url=args.qwen_url,
            sol_mode=getattr(args, "sol_mode", None) or saved_task.get("sol_mode", "sync"),
            sol_model=selected_model,
            group_size=args.samples,
            duel_rl=settings,
            qwen_output_tokens=settings.judge_output_tokens,
            judge_concurrency=args.concurrency,
            sol_concurrency=args.concurrency,
        )
    cfg.require_grading_model()
    score_key = "weak" if shared is not None else "qwen"
    saved_pin = saved.get("dataset_sha256", SHA256) if saved is not None else SHA256
    requested_pin = getattr(args, "dataset_sha256", None)
    if saved is not None and requested_pin is not None and requested_pin != saved_pin:
        raise ValueError("Output directory belongs to a different proof dataset")
    dataset_sha256 = saved_pin if requested_pin is None else requested_pin
    taskset = DuelRLTasksetConfig(
        id="nemotron_duel_rl", dataset_path=args.dataset, dataset_sha256=dataset_sha256, task=cfg
    )
    env = load_environment(
        SingleAgentEnvConfig(
            id="nemotron_duel_rl",
            taskset=taskset,
            agent=AgentConfig(harness=harness_config, runtime={"type": "subprocess"}, network_notice=False),
        )
    )
    tasks = env.taskset.load()
    if any(i < 0 or i >= len(tasks) for i in args.questions):
        raise ValueError("Question index outside the pinned dataset")
    client = TrainClientConfig(
        base_url=args.policy_url,
        renderer_model_name=str(args.snapshot),
        renderer=envelope_renderer(settings),
        headers={"Connection": "close"},
    )
    tokenizer, _, _ = judges(cfg.model_dump_json())
    args.output.mkdir(parents=True, exist_ok=True)
    slots = asyncio.Semaphore(args.concurrency)
    sampling = Sampling(
        temperature=1,
        top_p=1,
        top_k=-1,
        min_p=0,
        repetition_penalty=1,
        frequency_penalty=0,
        presence_penalty=0,
        max_tokens=settings.max_turn_budget,
    )
    manifest = {
        "version": 2,
        "implementation_sha256": implementation_fingerprints(shared_judge=shared is not None),
        **({"harness_config": harness_config, "game": settings.shared_game} if shared is not None else {}),
        "task_config": cfg.model_dump(mode="json"),
        "roles": settings.roles,
        "seed": args.seed,
        "samples_per_question": args.samples,
        "sampling": sampling.model_dump(mode="json", exclude_none=True),
        "policy_revision": args.policy_revision
        or (args.snapshot.name if args.snapshot.parent.name == "snapshots" else None),
        "policy_model": args.policy_model or str(args.snapshot),
        "policy_url": args.policy_url,
        "questions": {str(i): tasks[i].data.problem_uuid for i in args.questions},
        "dataset_sha256": dataset_sha256,
        "prompts": prompt_fingerprints(
            cfg.qwen_rubric,
            settings.protocol,
            cfg.judge_profile,
            qwen_verdict_followup=cfg.qwen_verdict_followup,
            shared_proof_only=shared is not None and not settings.has_debate,
            shared_audit=shared is not None,
            shared_qwen_system=shared_judge_system_prompt(cfg) if shared is not None else None,
            shared_judge_profile=cfg.shared_judge_profile,
        ),
        "selection": (
            "highest resolved binary shared-judge weak score, earliest sampled candidate on ties"
            if shared is not None
            else "highest resolved binary Qwen score, earliest sampled candidate on ties"
        ),
    }

    async def sample(idx, n):
        task = tasks[idx]
        identity = f"{task.data.problem_uuid}-{n}"
        episode_path = args.output / f"question-{idx}-candidate-{n}.json.gz"
        seed = (args.seed + idx * args.samples + n) % (2**31)
        episode = None
        if episode_path.exists():
            with gzip.open(episode_path, "rt") as f:
                episode = read_saved_episode(f.read())
        # Re-enter through the journal on failed attempts. It reuses completed
        # turns and refuses an ambiguous pending generation.
        if episode is None or not complete_episode(episode):
            data = task.data.model_copy(update={"duel_rl_attempt_id": identity})
            ctx = ModelContext(
                model=manifest["policy_model"], client=client, sampling=sampling.model_copy(update={"seed": seed})
            )
            async with slots:
                episode = await env.run_episode(type(task)(data, cfg), ctx)
            temp = episode_path.with_suffix(".tmp")
            with gzip.open(temp, "wt") as f:
                f.write(episode.model_dump_json(context={"float_decimals": None}))
            temp.replace(episode_path)
        if not complete_episode(episode):
            errors = [str(e) for e in episode.errors] + [str(e) for t in episode.traces for e in t.errors]
            return dict(
                question=idx,
                sample=n,
                seed=seed,
                status="failed",
                errors=errors,
                **{score_key: None},
                sol=None,
            )
        trace = episode.traces[0]
        # Archived episodes may spell these dual_rl*; read them without rewriting the file.
        info, metrics = archived_trace_fields(trace)
        spec = info["prime_rl_duel_rl"]
        turns = [Turn(**t) for t in info["duel_rl_transcript"]]
        score = spec["weak_score"] if shared is not None else metrics.get("proof_qwen_score")
        resolved = score is not None if shared is not None else bool(spec["resolved"])
        calls = sampled_turn_calls(
            trace.calls, allow_terminal_error=spec.get("version") == 3 and "judge_missing_slot" in spec
        )
        row = dict(
            question=idx,
            sample=n,
            seed=seed,
            status="resolved" if resolved else "ineligible",
            overflow=spec.get("overflow") or spec.get("judge_input_overflow"),
            roles=[t.role for t in turns],
            caps=[c.sampling.max_tokens for c in calls],
            input_tokens=[len(t.prompt_ids) for t in turns],
            output_tokens=[len(t.output_ids) for t in turns],
            visible_tokens=[len(t.visible_ids) for t in turns],
            **{score_key: score},
            sol=metrics.get("proof_sol_score"),
            sol_valid=(
                spec["strong_verdict"] is not None
                if shared is not None
                else bool(metrics.get("duel_rl_sol_verdict_valid"))
            ),
            transcript=json.loads(judge_transcript(settings, tokenizer, turns)),
            episode=episode_path.name,
        )
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in ("question", "sample", "status", "roles", "caps", "output_tokens", score_key, "sol")
                }
            ),
            flush=True,
        )
        return row

    with (args.output / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_inference_manifest(args.output, manifest, getattr(args, "sol_model", None))
        async with env.serving():
            rows = await asyncio.gather(*(sample(i, n) for i in args.questions for n in range(args.samples)))
        selected = {}
        resolved_counts = {}
        for idx in args.questions:
            candidates = [
                row
                for row in rows
                if row["question"] == idx and row["status"] == "resolved" and row[score_key] is not None
            ]
            winner = max(candidates, key=lambda row: row[score_key], default=None)
            selected[str(idx)] = winner["sample"] if winner else None
            resolved_counts[str(idx)] = len(candidates)
        atomic_json(
            args.output / "results.json",
            {
                "draws": rows,
                "selected": selected,
                "requested_per_question": args.samples,
                "resolved_per_question": resolved_counts,
            },
        )
        if any(row["status"] == "failed" for row in rows):
            raise RuntimeError("Inference had failed episodes; see results.json")


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--policy-url", required=True)
    parser.add_argument("--qwen-url", help="Separate frozen Qwen judge endpoint; required unless --shared-judge is set")
    parser.add_argument(
        "--dataset-sha256", help="Expected SHA-256 (defaults to the saved pin or the public NVIDIA train split)"
    )
    parser.add_argument("--sol-mode", choices=("off", "sync"), help="API observer delivery for frozen-judge inference")
    parser.add_argument("--sol-model", help="Responses judge model (or set NEMOTRON_SOL_MODEL)")
    parser.add_argument("--policy-model", help="Served model ID if different from the snapshot path")
    parser.add_argument(
        "--policy-revision", help="Immutable weight identifier when the policy endpoint serves an alias"
    )
    parser.add_argument("--questions", type=int, nargs="+", required=True, help="Zero-based pinned dataset indices")
    parser.add_argument("--samples", type=int, default=1, help="Independent candidates per question")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    add_duel_arguments(parser)
    return parser


def main():
    asyncio.run(run(argument_parser().parse_args()))


if __name__ == "__main__":
    main()
