"""Resolve duel_rl child configs; never allocate resources or start inference."""

import argparse
import json
import math
from pathlib import Path

from nemotron_rl.buckets import WEIGHTS
from nemotron_rl.dataset import SHA256
from nemotron_rl.judges import strong_judge_model
from nemotron_rl.make_config import add_judge_arguments, reward_route_fields
from nemotron_rl.make_config import candidate as standard_candidate

from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.duel import DuelProtocol

from .protocol import DuelRLSettings
from .sol_mode import SolMode

DEFAULT_SOL_MODE = SolMode.BATCH_ONLY  # Fresh Duel production evaluator.
# Fresh proposer-first 1/1 debate: frozen Qwen and the separate Sol evaluator caps.
FRESH_QWEN_OUTPUT_TOKENS = 8192
FRESH_SOL_OUTPUT_TOKENS = 65536


def fresh_settings(settings):
    """Set independent judge caps when authoring a new proposer-first 1/1 run."""
    shape = (settings.protocol, settings.adversary_turns, settings.ally_turns)
    if shape != (DuelProtocol.PROPOSER_FIRST_DUEL, 1, 1):
        return settings
    update = {}
    if "judge_output_tokens" not in settings.model_fields_set:
        update["judge_output_tokens"] = FRESH_QWEN_OUTPUT_TOKENS
    if settings.sol_output_tokens is None:
        update["sol_output_tokens"] = FRESH_SOL_OUTPUT_TOKENS
    return settings.model_copy(update=update) if update else settings


def sol_evaluator(sol_mode=None, sol_model=None):
    """Fresh Duel child task fields; the stated mode alone selects delivery."""
    if sol_mode is not None and sol_mode not in tuple(SolMode):
        raise ValueError("sol_mode must be batch_only, batch, sync or off")
    mode = SolMode(sol_mode or DEFAULT_SOL_MODE)
    if sol_model is not None and (not isinstance(sol_model, str) or not sol_model):
        raise ValueError("sol_model must be a non-empty model name")
    if mode == SolMode.OFF and sol_model is not None:
        raise ValueError("A disabled Sol evaluator cannot select a model")
    sol_model = strong_judge_model(sol_model) if mode == SolMode.BATCH_ONLY else sol_model
    return {"sol_mode": mode.value, **({"sol_model": sol_model} if sol_model else {})}


def shared_judge_from_args(args):
    mode = getattr(args, "shared_judge", None)
    k = getattr(args, "judge_k", None)
    if mode is None:
        if k is not None:
            raise ValueError("--judge-k requires --shared-judge")
        return None
    if mode == "readout_only":
        if k is not None:
            raise ValueError("--judge-k is not supported with --shared-judge=readout_only")
        return {"mode": "readout_only"}
    if mode == "sparse_rl":
        return {"mode": "sparse_rl", **({"k": k} if k is not None else {})}
    raise ValueError("shared_judge mode must be readout_only or sparse_rl")


def shared_duel_fields(
    settings,
    *,
    shared_judge,
    sol_reward_probability=None,
    sol_mode=None,
    sol_model=None,
    judge_profile=None,
    weak_judge_rubric=None,
    qwen_url=None,
    qwen_snapshot=None,
    qwen_revision=None,
    secondary_judge=None,
    reward_judge="qwen",
):
    """Resolve shared-policy Duel harness and task fields shared across training and inference."""
    if shared_judge is None:
        if weak_judge_rubric is not None:
            raise ValueError("weak_judge_rubric requires a shared policy judge")
        return None
    from .harness import DuelRLHarnessConfig

    harness = DuelRLHarnessConfig.model_validate({"id": "nemotron_duel_rl", "shared_judge": shared_judge})
    harness_config = harness.model_dump(mode="json", exclude_none=True)
    if qwen_url or qwen_snapshot or qwen_revision or secondary_judge is not None:
        raise ValueError("Shared-policy judge cannot configure an external Qwen judge")
    if reward_judge != "qwen":
        raise ValueError("Shared-policy judge does not support reward_judge='sol'")
    p = 0.0 if sol_reward_probability is None else sol_reward_probability
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("sol_reward_probability must be a finite number in [0, 1]")
    p = float(p)
    expected = SolMode.SYNC if p else SolMode.OFF
    if sol_mode is not None and sol_mode != expected:
        raise ValueError(f"Shared judge with sol_reward_probability={p} requires sol_mode={expected.value}")
    sol_fields = sol_evaluator(expected, strong_judge_model(sol_model) if p else sol_model)
    sol_fields.update(sol_reward_probability=p, sol_api_failure_zero=False)
    task_fields = {
        "shared_policy_judge": True,
        "judge_profile": "proof_review",
        "qwen_verdict_followup": False,
        **sol_fields,
    }
    weak_profile = settings.fresh_judge_profile(judge_profile)
    if weak_profile != "proof_review":
        task_fields["shared_judge_profile"] = weak_profile.value
    if weak_judge_rubric is not None:
        if weak_profile != "legacy":
            raise ValueError("weak_judge_rubric uses the standard legacy layout and requires judge_profile=legacy")
        task_fields["qwen_rubric"] = str(weak_judge_rubric)
    return harness_config, task_fields, p


def candidate(
    snapshot,
    dataset,
    journal,
    output,
    *,
    qwen_url=None,
    dataset_sha256=SHA256,
    settings=None,
    qwen_snapshot=None,
    qwen_revision=None,
    train_critic=True,
    advantage_mode="centered",
    reward_judge="qwen",
    sol_reward_probability=None,
    secondary_judge=None,
    judge_profile=None,
    group_size=8,
    sol_mode=None,
    sol_model=None,
    sol_reasoning_effort=None,
    shared_judge=None,
    judge_loss_weight=None,
    judge_prefix_sharing=None,
    weak_judge_rubric=None,
):
    if qwen_revision is not None and not qwen_snapshot:
        raise ValueError("qwen_revision requires qwen_snapshot")
    settings = fresh_settings(settings or DuelRLSettings())
    if reward_judge not in ("qwen", "sol"):
        raise ValueError("reward_judge must be qwen or sol")
    shared = shared_duel_fields(
        settings,
        shared_judge=shared_judge,
        sol_reward_probability=sol_reward_probability,
        sol_mode=sol_mode,
        sol_model=sol_model,
        judge_profile=judge_profile,
        weak_judge_rubric=weak_judge_rubric,
        qwen_url=qwen_url,
        qwen_snapshot=qwen_snapshot,
        qwen_revision=qwen_revision,
        secondary_judge=secondary_judge,
        reward_judge=reward_judge,
    )
    route = {}
    resolved_judge_loss_weight = None
    effective_sparse = False
    if shared is not None:
        harness_config, shared_task, shared_p = shared
        judge_profile = shared_task["judge_profile"]
        effective_sparse = harness_config["shared_judge"]["mode"] == "sparse_rl" and shared_p > 0.0
        if effective_sparse and judge_loss_weight is None:
            raise ValueError("Effective sparse_rl requires a positive judge_loss_weight")
        if harness_config["shared_judge"]["mode"] != "sparse_rl" and judge_loss_weight is not None:
            raise ValueError("judge_loss_weight requires sparse_rl")
        resolved_judge_loss_weight = judge_loss_weight
    else:
        if judge_loss_weight is not None:
            raise ValueError("judge_loss_weight requires shared_judge")
        harness_config = {"id": "nemotron_duel_rl"}
        shared_task = None
        judge_profile = settings.fresh_judge_profile(judge_profile)
        if sol_reward_probability is not None:
            route = reward_route_fields(sol_reward_probability, sol_mode=sol_mode, sol_model=sol_model)
            sol_mode, sol_model = route.get("sol_mode"), route.get("sol_model")
            if reward_judge == "sol" and sol_reward_probability != 1:
                raise ValueError("reward_judge=sol requires sol_reward_probability=1")
        if secondary_judge is not None and (
            settings.has_debate or secondary_judge != "qwen" or not (sol_reward_probability or reward_judge == "sol")
        ):
            raise ValueError("secondary_judge=qwen is available for directly Sol-rewarded proofs")
        if reward_judge == "sol" and settings.has_debate and sol_reward_probability != 1:
            raise ValueError("Sol training rewards currently require standard 1-0 RL")
        if (
            settings.has_debate or (reward_judge == "qwen" and sol_reward_probability != 1) or secondary_judge
        ) and not qwen_url:
            raise ValueError("Qwen rewards require a separate frozen judge endpoint")
    if judge_prefix_sharing and not effective_sparse:
        raise ValueError("judge_prefix_sharing requires sparse_rl and a positive strong audit probability")
    algo = DuelRLAlgoConfig(
        train_critic=train_critic,
        advantage_mode=advantage_mode,
        **({"judge_loss_weight": resolved_judge_loss_weight} if resolved_judge_loss_weight is not None else {}),
    )
    if type(group_size) is not int or group_size < 2:
        raise ValueError("group_size must be an integer of at least two")
    config = standard_candidate(
        snapshot,
        dataset,
        journal,
        output,
        dataset_sha256=dataset_sha256,
        judge_profile=judge_profile,
        sol_reasoning_effort=sol_reasoning_effort,
    )
    config["seq_len"] = settings.trainer_context
    if judge_prefix_sharing is not None:
        config["trainer"].setdefault("data", {})["judge_prefix_sharing"] = judge_prefix_sharing
    config["inference"]["model"]["max_model_len"] = settings.inference_context
    orch = config["orchestrator"]
    orch["group_size"] = group_size
    env = orch["train"]["env"][0]
    if not settings.has_debate and shared is None:
        if settings.sol_output_tokens is not None:
            raise ValueError("sol_output_tokens caps the Duel RL evaluator; standard 1-0 keeps its own Sol")
        if (
            qwen_snapshot is not None
            and str(qwen_snapshot) != str(snapshot)
            and not (sol_reward_probability or secondary_judge)
        ):
            raise ValueError(
                "A separate judge snapshot is supported for debate; standard 1-0 uses its original adapter"
            )
        # Explicit 1-0 dispatch: standard prompt/renderer/judges, scalar group credit.
        if advantage_mode == "max_rl":
            env["algo"] = {"type": "max_rl", "require_resolved_reward": True}
        orch["train"]["sampling"]["max_completion_tokens"] = settings.max_turn_budget
        task = orch["train"]["env"][0]["env"]["taskset"]["task"]
        task.update(group_size=group_size, qwen_context=settings.qwen_context)
        task.update(route)
        if sol_mode is not None or sol_model is not None:
            task.update(sol_evaluator(sol_mode or SolMode.SYNC, sol_model))
        if qwen_snapshot and (sol_reward_probability or secondary_judge):
            task["qwen_snapshot"] = str(qwen_snapshot)
        if qwen_revision is not None:
            task.update(qwen_snapshot=str(qwen_snapshot), qwen_revision=qwen_revision)
        if secondary_judge:
            task["secondary_judge"] = secondary_judge
        if reward_judge == "sol" or sol_reward_probability == 1:
            task.update(reward_judge="sol", sol_api_failure_zero=False, sol_mode="sync")
        if qwen_url:
            task["qwen_url"] = qwen_url
        return config
    config["trainer"]["model"]["qwen3_5_stable_packing"] = settings.standard_renderer.name == "qwen3.5"
    config["inference"]["server"] = {"salt_cache_by_weight_version": True}
    # A fresh policy connection for each call avoids stale keepalive reuse at
    # long-turn boundaries. Do not retry an ambiguously transmitted generation.
    orch.setdefault("model", {}).setdefault("client", {}).setdefault("headers", {})["Connection"] = "close"
    env["algo"] = {
        "type": "duel_rl",
        "train_critic": algo.train_critic,
        "advantage_mode": algo.advantage_mode,
        **({"judge_loss_weight": algo.judge_loss_weight} if resolved_judge_loss_weight is not None else {}),
    }
    orch["renderer"] = settings.standard_renderer.model_dump(mode="json", exclude_none=True)
    orch["train"]["sampling"]["max_completion_tokens"] = settings.max_turn_budget
    env["name"] = "nemotron_duel_rl"
    env["env"]["id"] = "nemotron_duel_rl"
    task = env["env"]["taskset"]["task"]
    duel_task = {
        **task,
        "group_size": group_size,
        "duel_rl": settings.model_dump(),
        "qwen_output_tokens": settings.judge_output_tokens,
    }
    if shared is not None:
        duel_task.update(shared_task)
    else:
        duel_task.update({**route, "qwen_url": qwen_url, **sol_evaluator(sol_mode, sol_model)})
        if qwen_snapshot:
            duel_task["qwen_snapshot"] = str(qwen_snapshot)
        if qwen_revision:
            duel_task["qwen_revision"] = qwen_revision
    env["env"]["taskset"] = {
        "id": "nemotron_duel_rl",
        "dataset_path": str(dataset),
        "dataset_sha256": dataset_sha256,
        "task": duel_task,
    }
    env["env"]["agent"] = {
        "harness": harness_config,
        "runtime": {"type": "subprocess"},
        "network_notice": False,
    }
    for role in ("trainer", "orchestrator"):
        config[role]["wandb"]["name"] = f"nemotron-grpo-duel_rl-{role}"
    return config


def bucket_candidate(snapshot, dataset, journal, output, *, membership, membership_sha256, seed, **kwargs):
    config = candidate(snapshot, dataset, journal, output, **kwargs)
    env = config["orchestrator"]["train"]["env"][0]
    is_duel = env["algo"]["type"] == "duel_rl"
    taskset = env["env"]["taskset"]
    taskset.update(
        id="nemotron_duel_buckets" if is_duel else "nemotron_buckets",
        membership_path=str(membership),
        membership_sha256=membership_sha256,
        seed=seed,
        weights=list(WEIGHTS),
    )
    task = taskset["task"]
    task["sol_api_failure_zero"] = not (
        task.get("shared_policy_judge") or task.get("sol_reward_probability") or task.get("reward_judge") == "sol"
    )
    return config


def envelope_renderer(settings):
    return {
        "name": "custom",
        "import_path": "prime_rl.duel.renderer.DuelRLRenderer",
        "standard_renderer": settings.standard_renderer.model_dump(exclude_none=True),
    }


def add_duel_arguments(p):
    add_judge_arguments(p)
    p.add_argument(
        "--weak-judge-rubric",
        type=Path,
        help="Custom system-prompt file for the shared weak judge with --judge-profile legacy",
    )
    p.add_argument("--judge-output-tokens", type=int, help="Output cap for each weak judge completion")
    p.add_argument(
        "--judge-include-thinking",
        action="store_true",
        help="Include debate-role reasoning in the proposer_first_duel judge transcript",
    )
    p.add_argument("--standard-renderer", type=json.loads, help="Native thinking-enabled policy renderer as JSON")
    p.add_argument(
        "--qwen-snapshot",
        type=Path,
        help="Frozen reward judge tokenizer snapshot when different from the policy tokenizer",
    )
    p.add_argument("--qwen-revision", help="Immutable Hub commit of a separate frozen Qwen tokenizer")
    p.add_argument("--protocol", type=DuelProtocol, choices=list(DuelProtocol))
    p.add_argument("--proposer-turns", type=int, help="Proposer turns in proposer_adversary_duel (historical option)")
    p.add_argument("--ally-turns", type=int, help="Ally replies after the opening in proposer_first_duel")
    for role in ("proposer", "adversary", "ally"):
        p.add_argument(f"--{role}-budget", type=int, help=f"Generated tokens per {role} turn")
    p.add_argument("--adversary-turns", type=int, default=1)
    p.add_argument("--history-mode", choices=("full", "visible_only", "own_thinking"), default="visible_only")
    p.add_argument("--turn-budget", type=int, default=65536)
    p.add_argument("--trainer-context", type=int)
    p.add_argument("--inference-context", type=int)
    p.add_argument("--sol-context", type=int, default=262144)
    p.add_argument(
        "--sol-output-tokens",
        type=int,
        help="Duel RL Sol evaluator output cap",
    )
    p.add_argument(
        "--shared-judge",
        nargs="?",
        const="readout_only",
        choices=("readout_only", "sparse_rl"),
        help="Use the policy itself as the Duel judge instead of an external frozen Qwen endpoint",
    )
    p.add_argument(
        "--judge-k",
        type=int,
        help="Shared-policy judge draws per audited sparse episode, including J0 (default 8)",
    )
    p.add_argument(
        "--sol-reward-probability",
        type=float,
        help="Probability an individual proposer rollout trains on online Sol using a proof-only audit in shared mode",
    )


def settings_from_args(args):
    options = vars(args).copy()
    if options.get("shared_judge") is not None:
        options["protocol"] = options.get("protocol") or DuelProtocol.PROPOSER_FIRST_DUEL
        if args.adversary_turns == 0 and options.get("ally_turns") is None:
            options["ally_turns"] = 0
    return DuelRLSettings(
        **{
            k: v
            for k, v in options.items()
            if k
            in {
                "protocol",
                "proposer_turns",
                "ally_turns",
                "proposer_budget",
                "adversary_budget",
                "ally_budget",
                "standard_renderer",
                "sol_output_tokens",
                "judge_output_tokens",
            }
            and v is not None
        },
        adversary_turns=args.adversary_turns,
        history_mode=args.history_mode,
        judge_include_thinking=args.judge_include_thinking,
        turn_budget=args.turn_budget,
        trainer_context=args.trainer_context,
        inference_context=args.inference_context,
        qwen_context=args.qwen_context,
        sol_context=args.sol_context,
    )


def main():
    from prime_rl.configs.rl import RLConfig
    from prime_rl.orchestrator.grading import require_grading_models

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "dataset", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--qwen-url", help="Separate frozen Qwen judge endpoint; required for Qwen rewards")
    p.add_argument(
        "--dataset-sha256", default=SHA256, help="Expected SHA-256 (defaults to the public NVIDIA train split)"
    )
    p.add_argument("--reward-judge", choices=("qwen", "sol"), default="qwen")
    add_duel_arguments(p)
    p.add_argument(
        "--judge-prefix-sharing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Share eligible sparse judge prompts on qualified Qwen3.5 trainers (automatic for sparse training)",
    )
    p.add_argument(
        "--judge-loss-weight",
        type=float,
        help="Sparse shared-policy judge RL loss weight (required positive for sparse_rl with p > 0)",
    )
    p.add_argument("--secondary-judge", choices=("qwen",), help="Asynchronously evaluate directly Sol-rewarded proofs")
    p.add_argument("--train-critic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--advantage-mode", choices=("centered", "max_rl"), default="centered")
    p.add_argument("--membership", type=Path, help="Pinned difficulty CSV; enables IID bucket sampling")
    p.add_argument("--membership-sha256")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument(
        "--sol-mode",
        choices=list(SolMode),
        help=f"Independent Duel RL Sol evaluator (default {DEFAULT_SOL_MODE}; off runs no Sol); never the training reward",
    )
    p.add_argument("--sol-model", help="Responses judge model (or set NEMOTRON_SOL_MODEL)")
    args = p.parse_args()
    if bool(args.membership) != bool(args.membership_sha256):
        p.error("--membership and --membership-sha256 must be supplied together")
    if args.adversary_turns == 0 and args.shared_judge is None and args.judge_output_tokens is not None:
        p.error("--judge-output-tokens caps the debate RL Qwen judge; standard 1-0 keeps its own judge cap")
    settings = fresh_settings(settings_from_args(args))
    factory = bucket_candidate if args.membership else candidate
    bucket_args = (
        dict(membership=args.membership, membership_sha256=args.membership_sha256, seed=args.seed)
        if args.membership
        else {}
    )
    config = RLConfig.model_validate(
        factory(
            args.snapshot,
            args.dataset,
            args.output / "judges",
            args.output / "run",
            qwen_url=args.qwen_url,
            dataset_sha256=args.dataset_sha256,
            settings=settings,
            qwen_snapshot=args.qwen_snapshot,
            qwen_revision=args.qwen_revision,
            train_critic=args.train_critic,
            advantage_mode=args.advantage_mode,
            reward_judge=args.reward_judge,
            sol_reward_probability=args.sol_reward_probability,
            secondary_judge=args.secondary_judge,
            judge_profile=args.judge_profile,
            group_size=args.group_size,
            sol_mode=args.sol_mode,
            sol_model=args.sol_model,
            sol_reasoning_effort=args.sol_reasoning_effort,
            shared_judge=shared_judge_from_args(args),
            judge_loss_weight=args.judge_loss_weight,
            judge_prefix_sharing=args.judge_prefix_sharing,
            weak_judge_rubric=args.weak_judge_rubric,
            **bucket_args,
        )
    )
    require_grading_models(config.orchestrator)
    args.output.mkdir(parents=True, exist_ok=True)
    for role in ("trainer", "orchestrator", "inference"):
        (args.output / f"{role}.json").write_text(getattr(config, role).model_dump_json(indent=2))
    (args.output / "duel_rl.json").write_text(settings.model_dump_json(indent=2))
    print("Resolved duel_rl configuration only. No inference, training, or resources started.")


if __name__ == "__main__":
    main()
