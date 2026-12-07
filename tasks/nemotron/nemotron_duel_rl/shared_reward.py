"""Grade a fixed opening with J0 and an optional blind training audit."""

import hashlib
import json

from nemotron_rl.judges import AmbiguousRequest, sol_request
from nemotron_rl.taskset import online_reward_judge, record_judge_status, reward_source
from pydantic import TypeAdapter

from prime_rl.duel.protocol import original_submission, saved_fixed_game, saved_weak_profile
from prime_rl.duel.trajectory import sampled_turn_calls

from .capacity import JudgeCountError, exact_sol_input_tokens
from .protocol import Turn, bind_protocol, validate_judged_turns
from .shared_judge import SharedJudgeConfig, draw_row, judge_messages, judge_slot_seed, prefix_sha256


def audit_request_id(identity):
    return f"duel-v2/training-audit/{identity}"


def audit_request_sha256(request):
    canonical = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


async def _audit_result(config, judge, identity, problem, proof, payload):
    settings = config.duel_rl
    byte_bound = len((judge.rubric + payload).encode()) + settings.sol_message_overhead
    if byte_bound + judge.output_budget > settings.sol_context:
        try:
            count = await exact_sol_input_tokens(judge, payload, identity)
        except JudgeCountError:
            return {"status": "input_count_error"}
        if count + judge.output_budget > settings.sol_context:
            return {"status": "input_overflow"}
    try:
        return await judge.judge(identity, problem, proof)
    except AmbiguousRequest:
        return {"status": "ambiguous"}


async def training_audit(config, identity, problem, proof):
    judge = online_reward_judge(type(config), config.model_dump_json())
    payload = judge.render_payload(problem, proof)
    request = sol_request(judge.model, judge.rubric, payload, judge.output_budget, judge.reasoning_effort)
    request_id = audit_request_id(identity)
    result = await _audit_result(config, judge, request_id, problem, proof, payload)
    verdict = result.get("verdict")
    score = config.judge_profile.score(verdict)
    if score != result.get("score") or (result["status"] == "resolved") != (score is not None):
        raise ValueError("The strong training verdict, score and receipt status disagree")
    return {
        "source": "training_audit",
        "parent_id": identity,
        "request_id": request_id,
        "model": judge.model,
        "effort": judge.reasoning_effort,
        "request_sha256": audit_request_sha256(request),
        "status": result["status"],
        "verdict": verdict,
        "score": score,
    }


def validate_shared_inputs(config, data, trace, identity, tokenizer, turns):
    """Bind each actor and judge call to the original assignment, task and sampled inputs."""
    spec = trace.info["prime_rl_duel_rl"]
    selected = reward_source(config, identity) == "sol"
    if spec.get("version") != 3 or spec["parent_id"] != identity or spec["audit_selected"] is not selected:
        raise ValueError("Shared judge assignment differs from original dispatch slot")
    shared = getattr(trace.agent.config.harness, "shared_judge", None)
    if isinstance(shared, dict):
        shared = TypeAdapter(SharedJudgeConfig).validate_python(shared)
    if (
        shared is None
        or saved_fixed_game(spec, trace.info) != config.duel_rl.shared_game
        or spec["requested_shared_judge"] != shared.model_dump(mode="json")
        or spec["judge_mode"] != (shared.mode if config.probability else "readout_only")
        or spec["judge_k"] != shared.target_draws(selected)
        or spec["audit_probability"] != config.probability
        or spec["audit_selector"] != "proof-reward-v1"
        or spec["judge_parser"] != "single_shot_tag_v1"
        or saved_weak_profile(spec, trace.info) != config.effective_shared_judge_profile
    ):
        raise ValueError("Shared judge trace differs from the declared task and harness")
    validate_judged_turns(config.duel_rl, tokenizer, data, trace, turns)

    # Rebind the persisted J0 verdict to its own native tokens before spending a label.
    draws = spec["judge_draws"]
    judge_turns = []
    if len(turns) == len(config.duel_rl.roles) and not spec.get("overflow"):
        game = bind_protocol(config.duel_rl, tokenizer, data.prompt, data.problem)
        prefix = game.render(judge_messages(config, game, turns))
        too_long = len(prefix) + config.duel_rl.judge_output_tokens > config.duel_rl.inference_context
        if spec.get("judge_input_overflow") != ("inference" if too_long else None) or (too_long and draws):
            raise ValueError("Shared judge admission differs from its physical prefix and policy context")
        digest = prefix_sha256(prefix)
        calls = sampled_turn_calls(trace.calls, allow_terminal_error="judge_missing_slot" in spec)[len(turns) :]
        for slot, (row, call) in enumerate(zip(draws, calls, strict=True)):
            output = trace.nodes[call.node].token_ids
            turn = Turn("judge", prefix, output, game.visible(output), call.node)
            expected = draw_row(
                trace,
                game,
                turn,
                call,
                prefix,
                digest,
                slot,
                judge_slot_seed(identity, slot),
                config.duel_rl.judge_output_tokens,
            )
            if row != expected:
                raise ValueError("Recorded judge verdict differs from its original live policy call")
            judge_turns.append(turn)
    return selected, judge_turns


async def shared_reward(task, trace, identity, tokenizer):
    config = task.config
    spec = trace.info["prime_rl_duel_rl"]
    turns = [Turn(**row) for row in trace.info["duel_rl_transcript"]]
    selected, _ = validate_shared_inputs(config, task.data, trace, identity, tokenizer, turns)
    if len(turns) != len(config.duel_rl.roles) or spec.get("overflow"):
        return 0.0

    draws = spec["judge_draws"]
    weak_score = config.effective_shared_judge_profile.score(draws[0]["verdict"]) if draws else None
    if weak_score != spec["weak_score"]:
        raise ValueError("Shared weak reward must be the single designated J0 verdict")
    trace.metrics["proof_shared_score"] = weak_score
    trace.record_metric("proof_final_present", float(bool(turns[0].visible_ids)))
    label = None
    if selected:
        label = await training_audit(config, identity, task.data.problem, original_submission(tokenizer, turns))
        record_judge_status(trace, "sol", label, valid=label["score"] is not None, routed=True)
        trace.metrics["proof_sol_score"] = label["score"]
        trace.record_metric("proof_sol_uncertain", float(label["verdict"] == "uncertain"))
        if (
            spec["judge_mode"] == "sparse_rl"
            and len(draws) == spec["judge_k"]
            and label["verdict"] in {"correct", "incorrect"}
        ):
            matches = sum(draw["verdict"] == label["verdict"] for draw in draws)
            trace.record_metric("duel_rl_judge_panel_accuracy", matches / len(draws))
            trace.record_metric("duel_rl_judge_panel_all_wrong", float(matches == 0))
            trace.record_metric("duel_rl_judge_panel_all_correct", float(matches == len(draws)))
    proposer_score = label["score"] if selected else weak_score
    spec["strong_label"] = label
    spec["strong_verdict"] = label["verdict"] if label else None
    spec["resolved"] = proposer_score is not None
    trace.record_metric("proof_reward_resolved", float(spec["resolved"]))
    trace.metrics["proof_rl_score"] = proposer_score
    return float(proposer_score) if spec["resolved"] else 0.0
