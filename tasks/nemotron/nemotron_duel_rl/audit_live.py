"""Check saved native Duel episodes and their judge inputs offline."""

import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

from nemotron_rl.judges import (
    SOL_LEGACY_EFFORT,
    Judge,
    matching_judge_spec,
    qwen_tokenizer_source,
    saved_sol_task,
    sol_request,
    strong_judge_model,
    tokenizer_record,
)
from nemotron_rl.rubrics import JudgeProfile, payload_renderer, system_prompt
from nemotron_rl.sol_batch import digest, observer_result
from nemotron_rl.taskset import reward_source, sol_settings

from prime_rl.duel import DuelProtocol
from prime_rl.duel.protocol import original_submission
from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.trajectories import materialize_training_data

from .frozen_judge import FrozenDuelJudge, actor_sampling
from .protocol import PROTOCOLS, Turn, bind_protocol, judge_transcript, validate_judged_turns
from .provenance import read_saved_episode
from .shared_judge import prefix_sha256
from .shared_reward import audit_request_id, audit_request_sha256, validate_shared_inputs
from .taskset import DuelRLTaskConfig, canonical_trace_fields, rollout_identity


def _read(path):
    return json.loads(path.read_bytes())


def _physical(episode, tokenizer, settings, turns, *, judge_turns=None):
    trace = episode.traces[0]
    if judge_turns is None:
        validate_judged_turns(settings, tokenizer, episode.task.data, trace, turns)
    if settings.protocol == DuelProtocol.PROPOSER_FIRST_DUEL and len(turns) != len(settings.roles):
        raise ValueError("Incomplete proposer-first exchange has no final judge input")
    # validate_judged_turns matched every recorded turn to its successful call.
    if not trace.calls or any(not trace.nodes[t.node].weight_versions for t in turns):
        raise ValueError("Saved turns require recorded model calls and policy-version provenance")
    rollout = from_episode(episode)
    disposition = rollout.info.get("duel_rl_judge_disposition")
    retained = [*turns, *judge_turns] if judge_turns is not None and disposition == "eligible" else turns
    samples = materialize_training_data(rollout).samples
    trained = (
        (token, logprob)
        for sample in samples
        for token, logprob, keep in zip(sample.token_ids, sample.logprobs, sample.mask, strict=True)
        if keep
    )
    sampled = (
        action for turn in retained for action in zip(turn.output_ids, trace.nodes[turn.node].logprobs, strict=True)
    )
    if any(left != right for left, right in zip_longest(trained, sampled)):
        raise ValueError("Trainer actions or behavior log-probabilities differ from the physical turns")
    return disposition


@lru_cache(maxsize=4)
def _local_tokenizer(snapshot, revision):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snapshot, revision=revision, local_files_only=True)


def _sol_reply_effort(input_path, key, request):
    """Read a provider echo for this proof. A saved ticket only establishes what was requested."""
    directory = input_path.parent
    if not (directory / "result.json").exists():
        return None
    expected = request["reasoning"]["effort"]

    def reported(body):
        effort = ((body or {}).get("reasoning") or {}).get("effort")
        if effort is not None and effort != expected:
            raise ValueError("Provider-reported Sol effort differs from the bound request")
        return effort

    if input_path.name == "ticket.json":
        # An unbound historical summary cannot establish the provider's effort.
        result = _read(directory / "result.json")
        if (
            not {"request_sha256", "batch_folder", "effective_request_sha256", "effective_reasoning_effort"}
            & result.keys()
        ):
            return None
        try:
            result = observer_result(directory, {"key": key, "request_sha256": digest(request)})
        except FileNotFoundError:
            return None
        expected = result["effective_reasoning_effort"]
        attempts = directory / "batch-attempts"
        batch = result.get("batch_folder")
        if batch and digest({**request, "reasoning": {"effort": expected}}) != result["effective_request_sha256"]:
            raise ValueError("Effective Sol dispatch differs from the original proof request")
        paths = [attempts / f"{batch}.json"] if batch else sorted(attempts.glob("*.json"))
        for path in paths:
            if not path.is_file():
                continue
            row = _read(path)
            if row["custom_id"] != key:
                raise ValueError("Archived Sol Batch response belongs to another proof")
            response = row.get("response") or {}
            if response.get("status_code") == 200:
                return reported(response["body"])
        # Expired historical Batch requests could finish through the online recovery pool.
        outcomes = (directory / "fast-attempts").glob("*-outcome.json") if not batch else ()
    else:
        outcomes = directory.glob("sample-*-outcome.json")
    for path in outcomes:
        outcome = _read(path)
        raw = outcome.get("raw") or ((outcome.get("row") or {}).get("response") or {}).get("body")
        if raw and (raw.get("reasoning") or {}).get("effort") is not None:
            intent = path.with_name(path.name.replace("-outcome.json", "-intent.json"))
            if not intent.is_file():
                return None
            if _read(intent) != request:
                raise ValueError("Archived Sol response does not belong to the authored request")
            return reported(raw)
    return None


def _frozen_j0_input(trace, config, root, identity, data, tokenizer, turns):
    config = config.model_copy(update={"journal_dir": root})
    frozen = FrozenDuelJudge(config, tokenizer, client=None)
    game = bind_protocol(config.duel_rl, tokenizer, data.prompt, data.problem)
    messages, prefix = frozen.input(game, turns)
    spec = trace.info["prime_rl_duel_rl"]
    if spec.get("judge_input_overflow") == "qwen":
        if (
            len(prefix) + config.qwen_output_tokens <= config.duel_rl.qwen_context
            or (frozen._root(identity) / "input.json").exists()
            or spec["resolved"]
            or any(trace.metrics.get(name) is not None for name in ("proof_qwen_score", "proof_rl_score"))
        ):
            raise ValueError("Frozen J0 overflow disagrees with its prompt or reward evidence")
        return {"input": None, "score_in_trace": None, "status": "input_overflow"}, []
    result = frozen.verify(identity, game, messages, prefix, actor_sampling(trace))
    score = result["score"]
    if (
        spec.get("weak_score") != score
        or spec["resolved"] != (score is not None)
        or trace.metrics.get("proof_qwen_score") != score
        or trace.metrics.get("proof_rl_score") != score
    ):
        raise ValueError("Frozen J0 grade differs from the trace's actor rewards")
    return {
        "input": "input.json",
        "budget": config.qwen_output_tokens,
        "score_in_trace": score,
        "prefix_sha256": prefix_sha256(prefix),
        "input_tokens": len(prefix),
        "status": result["status"],
    }, [result]


def _judge_inputs(trace, config, root, identity, data, tokenizer, turns, rubric_path):
    key = hashlib.sha256(identity.encode()).hexdigest()
    directory = root / key
    settings = config.duel_rl
    transcript = judge_transcript(settings, tokenizer, turns)
    source = reward_source(config, identity)
    if trace.info.get("duel_rl_reward_judge", source) != source:
        raise ValueError("Recorded reward source differs from the task assignment")
    roles = ["qwen"] if config.sol_mode == "off" else ["qwen", "sol"]
    if "sol" not in roles and any((directory / "sol" / name).exists() for name in ("ticket.json", "input.json")):
        raise ValueError("Disabled Sol judge has a recorded input")
    results, judgments = {}, {}
    for role in roles:
        if role == "qwen" and config.frozen_judge_first_draw:
            results[role], judgments[role] = _frozen_j0_input(trace, config, root, identity, data, tokenizer, turns)
            continue
        proof_only = role == "sol" and (config.sol_reward_probability or config.sol_batch_proof_only)
        final = original_submission(tokenizer, turns) if proof_only else transcript
        payload = payload_renderer(config.judge_profile, debate=not proof_only)(data.problem, final)
        instructions = "" if proof_only else PROTOCOLS[settings.protocol].judge_instructions
        rubric = system_prompt(config.judge_profile, role, rubric_path, debate_instructions=instructions)
        model = config.qwen_model if role == "qwen" else strong_judge_model(config.sol_model)
        budget = settings.judge_output_tokens if role == "qwen" else settings.sol_output_budget
        batch = role == "sol" and config.sol_spooled and source != "sol"
        path = directory / role / ("ticket.json" if batch else "input.json")
        saved = _read(path)
        if role == "sol":
            request = sol_request(model, rubric, payload, budget, config.sol_reasoning_effort)
        if batch:
            expected = dict(identity=identity, key=key, request=request, request_sha256=digest(request))
            if config.sol_batch_proof_only:
                expected.update(batch_only=True, completed_only=True, api_failure_zero=False)
        else:
            expected = dict(role=role, model=model, rubric=rubric, payload=payload, budget=budget)
            if role == "sol" and config.sol_reasoning_effort != SOL_LEGACY_EFFORT:
                expected["reasoning_effort"] = config.sol_reasoning_effort
        # The first proof_validity_v2 journals used the exact rubric/payload without a profile tag.
        if config.judge_profile != JudgeProfile.LEGACY:
            expected["judge_profile"] = config.judge_profile
        if role == "qwen" and "tokenizer" in saved:
            tokenizer_source = qwen_tokenizer_source(config)
            same_artifact = tokenizer_source == (config.model_snapshot, config.model_revision) or (
                tokenizer_source[0] == config.model_snapshot and Path(config.model_snapshot).is_dir()
            )
            local = tokenizer if same_artifact else _local_tokenizer(*tokenizer_source)
            expected["tokenizer"] = tokenizer_record(local, tokenizer_source)
        fields = {*expected, "judge_profile", "reasoning_effort"}
        try:
            matching_judge_spec(expected, {k: saved[k] for k in fields if k in saved})
        except ValueError as error:
            raise ValueError(f"{role} judge input differs from the saved task and transcript ({path})") from error
        results[role] = {
            "input": path.name,
            "budget": budget,
            "score_in_trace": trace.metrics.get(f"proof_{role}_score"),
        }
        if role == "sol":
            results[role].update(
                authored_reasoning_effort=config.sol_reasoning_effort,
                provider_reported_reasoning_effort=_sol_reply_effort(path, key, request),
            )
        judgments[role] = []
        for outcome_path in sorted(path.parent.glob("*-outcome.json")):
            outcome = _read(outcome_path)
            judgments[role].append({key: outcome.get(key) for key in ("verdict", "parse_error", "elapsed_seconds")})
    return results, judgments


def _shared_sol_input(config, root, identity, problem, proof, label):
    # Use the production model and defaults without constructing a provider client.
    judge = Judge(role="sol", client=None, root=root, single_attempt=True, **sol_settings(config, oracle=True))
    payload = judge.render_payload(problem, proof)
    request = sol_request(judge.model, judge.rubric, payload, judge.output_budget, judge.reasoning_effort)
    request_id = audit_request_id(identity)
    if (
        label["request_id"] != request_id
        or label["request_sha256"] != audit_request_sha256(request)
        or label["model"] != judge.model
        or label["effort"] != judge.reasoning_effort
    ):
        raise ValueError("Strong audit receipt differs from the original proof-only request")

    key = hashlib.sha256(request_id.encode()).hexdigest()
    directory = root / key / "sol"
    status = label["status"]
    details = {
        "input": None,
        "budget": judge.output_budget,
        "score_in_trace": label["score"],
        "authored_reasoning_effort": judge.reasoning_effort,
        "provider_reported_reasoning_effort": None,
        "status": status,
    }
    if status in ("input_count_error", "input_overflow"):
        if (directory / "input.json").exists():
            raise ValueError("A pre-admission audit stop has a recorded grading input")
        return details, []

    path = directory / "input.json"
    expected = dict(
        role="sol",
        model=judge.model,
        rubric=judge.rubric,
        payload=payload,
        budget=judge.output_budget,
        verdict_format="json",
        judge_profile=judge.judge_profile,
        single_attempt=True,
        api_failure_unresolved=True,
        completed_only=True,
    )
    if judge.reasoning_effort != SOL_LEGACY_EFFORT:
        expected["reasoning_effort"] = judge.reasoning_effort
    if _read(path) != expected or _read(directory / "sample-0-attempt-0-intent.json") != request:
        raise ValueError("Strong audit journal differs from the original proof-only request")
    details["input"] = path.name
    if status == "ambiguous":
        return details, []
    result = _read(directory / "result.json")
    outcome = _read(directory / "sample-0-attempt-0-outcome.json")
    if (
        any(result.get(field) != label[field] for field in ("status", "verdict", "score"))
        or (outcome.get("verdict") or {}).get("verdict") != label["verdict"]
    ):
        raise ValueError("Strong audit verdict differs from the saved journal")
    details["provider_reported_reasoning_effort"] = _sol_reply_effort(path, key, request)
    return details, [{field: outcome.get(field) for field in ("verdict", "parse_error", "elapsed_seconds")}]


def _judge_cache_usage(trace, draws):
    """Read usage from the original native calls. A matching prefix only establishes eligibility."""
    call_usage = {call.node: call.usage for call in trace.calls if call.node is not None}
    rows = []
    for slot, draw in enumerate(draws):
        usage = call_usage[draw.node]
        tokens = len(draw.prompt_ids)
        cached = usage.cached_input_tokens if usage is not None else None
        if cached is not None and (not 0 <= cached <= tokens or usage.input_tokens != tokens):
            raise ValueError("Recorded judge cache usage does not match the physical prompt length")
        rows.append({"slot": slot, "prompt_tokens": tokens, "cached_prompt_tokens": cached})
    return {
        "source": "recorded_model_call_usage",
        "designated": rows[0] if rows else None,
        "siblings": rows[1:],
    }


def _shared_judge_inputs(episode, config, root, identity, tokenizer, turns):
    trace = episode.traces[0]
    data = episode.task.data
    spec = trace.info["prime_rl_duel_rl"]
    selected, draws = validate_shared_inputs(config, data, trace, identity, tokenizer, turns)
    disposition = _physical(episode, tokenizer, config.duel_rl, turns, judge_turns=draws)
    inputs = {
        "shared": {
            "model": trace.agent.config.model,
            "judge_profile": config.effective_shared_judge_profile.value,
            "budget": config.duel_rl.judge_output_tokens,
            "score_in_trace": spec["weak_score"],
            "prefix_sha256": spec["judge_draws"][0]["prefix_sha256"] if draws else None,
            "input_tokens": len(draws[0].prompt_ids) if draws else None,
            "cache_usage": _judge_cache_usage(trace, draws),
        }
    }
    judgments = {"shared": spec["judge_draws"]}
    label = spec["strong_label"]
    if label is not None:
        inputs["sol"], judgments["sol"] = _shared_sol_input(
            config, root, identity, data.problem, original_submission(tokenizer, turns), label
        )
    elif selected and not spec.get("overflow"):
        raise ValueError("An admitted selected opening is missing its strong audit receipt")
    else:
        key = hashlib.sha256(audit_request_id(identity).encode()).hexdigest()
        if (root / key / "sol" / "input.json").exists():
            raise ValueError("An opening without a strong audit has a recorded training audit input")
    return inputs, judgments, {"audit_selected": selected, "judge_training_disposition": disposition}


def audit_episode(path, tokenizer, *, journals=None, qwen_rubric=None):
    with gzip.open(path, "rb") as handle:
        episode = read_saved_episode(handle.read())
    if not episode.ok or len(episode.traces) != 1 or not episode.traces[0].ok:
        raise ValueError("Expected a completed single-trace native Duel episode")
    trace = episode.traces[0]
    canonical_trace_fields(trace)
    config = DuelRLTaskConfig.model_validate(saved_sol_task(trace.info["duel_rl_config"]))
    turns = [Turn(**row) for row in trace.info["duel_rl_transcript"]]
    identity = rollout_identity(episode.task.data, trace)
    if trace.info.get("proof_journal_id") != identity:
        raise ValueError("Missing completed judge journal identity")
    # Archived absolute rubric paths may refer to another machine. The default is the shipped legacy rubric.
    rubric = qwen_rubric or DuelRLTaskConfig.model_fields["qwen_rubric"].default
    root = journals or path.parent / "journals"
    extra = {}
    if config.shared_policy_judge:
        if qwen_rubric is not None:
            config = config.model_copy(update={"qwen_rubric": qwen_rubric})
        inputs, judgments, extra = _shared_judge_inputs(episode, config, root, identity, tokenizer, turns)
    else:
        _physical(episode, tokenizer, config.duel_rl, turns)
        inputs, judgments = _judge_inputs(trace, config, root, identity, episode.task.data, tokenizer, turns, rubric)
    return dict(
        case=str(path),
        problem=episode.task.data.problem,
        protocol=config.duel_rl.protocol.value,
        mode=config.duel_rl.history_mode,
        judge_profile=config.judge_profile.value,
        judge_inputs=inputs,
        judgments=judgments,
        **extra,
        metrics=trace.metrics,
        physical_checks="passed",
        judge_payload_checks="passed",
        policy_versions=sorted({span.version for n in trace.nodes for span in n.weight_versions or []}),
        turns=[
            dict(
                role=t.role,
                input_tokens=len(t.prompt_ids),
                output_tokens=len(t.output_ids),
                visible_tokens=len(t.visible_ids),
                visible=tokenizer.decode(t.visible_ids, skip_special_tokens=False),
            )
            for t in turns
        ],
    )


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Local policy tokenizer snapshot")
    parser.add_argument("--live", type=Path, required=True, help="Saved episode .json.gz or recording directory")
    parser.add_argument("--journals", type=Path, help="Judge journal root (default: journals beside each episode)")
    parser.add_argument("--qwen-rubric", type=Path, help="Original custom rubric for a legacy run")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON report")
    args = parser.parse_args()
    paths = (
        [args.live]
        if args.live.is_file()
        else sorted(
            path
            for pattern in ("episode-*.json.gz", "*/episode-*.json.gz", "question-*-candidate-*.json.gz")
            for path in args.live.glob(pattern)
        )
    )
    if not paths:
        parser.error("No native Duel episodes found")
    output = args.output.resolve()
    if any(
        output == path.resolve() or output.is_relative_to((args.journals or path.parent / "journals").resolve())
        for path in paths
    ):
        parser.error("Choose a report path outside the input episode files and judge journals")
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    rows = []
    for path in paths:
        try:
            row = audit_episode(path, tokenizer, journals=args.journals, qwen_rubric=args.qwen_rubric)
            row["case"] = str(path.relative_to(args.live)) if args.live.is_dir() else path.name
            rows.append(row)
        except (OSError, ValueError, KeyError) as error:
            parser.exit(1, f"{path}: {error}\n")
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    turns = [turn for row in rows for turn in row["turns"]]
    print(
        json.dumps(
            dict(
                episodes=len(rows),
                all_physical_and_judge_payload_checks="passed",
                empty_finals=sum(not turn["visible_tokens"] for turn in turns),
                turns=len(turns),
            )
        )
    )


if __name__ == "__main__":
    main()
