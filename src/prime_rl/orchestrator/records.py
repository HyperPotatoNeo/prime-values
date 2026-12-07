from __future__ import annotations

from typing import Any

from prime_rl.orchestrator.wire_compat import canonical_duel_fields

_PRIVILEGED_TASK_FIELDS = frozenset({"value_function_prompt"})


def redact_task_record(value: Any) -> Any:
    """Return a JSON-like task value without critic-only task fields."""
    if isinstance(value, dict):
        return {key: redact_task_record(item) for key, item in value.items() if key not in _PRIVILEGED_TASK_FIELDS}
    if isinstance(value, list):
        return [redact_task_record(item) for item in value]
    return value


def public_task_record(task) -> dict[str, Any]:
    return redact_task_record(task.model_dump(mode="json"))


def public_rollout_record(rollout) -> dict[str, Any]:
    from prime_rl.orchestrator.sampler_evidence import TRACE_EVIDENCE

    info = getattr(rollout, "info", {})
    physical = getattr(rollout, "source_physical_trace", None)
    record_trace = rollout
    if physical is not None and (
        info.get("prime_rl_duel_rl", {}).get("version") == 3
        or getattr(rollout, "duel_actor_positions", None) is not None
    ):
        # Recovery and offline grading need the original draw nodes, including J0 on ordinary openings.
        info = {**canonical_duel_fields(info), **canonical_duel_fields(physical.info)}
        if "duel_rl_judge_disposition" in rollout.info:
            info["duel_rl_judge_disposition"] = rollout.info["duel_rl_judge_disposition"]
        record_trace = physical.model_copy(
            update={"info": info, "metrics": rollout.metrics, "rewards": rollout.rewards}
        )
    if TRACE_EVIDENCE in info:
        # Preserve the native record and request IDs without encoding the large training-only head.
        view = {
            **info,
            TRACE_EVIDENCE: {
                node: {"request_id": fields.get("request_id")} for node, fields in info[TRACE_EVIDENCE].items()
            },
        }
        record = record_trace.model_copy(update={"info": view}).to_record()
    else:
        record = record_trace.to_record()
    group_id = getattr(rollout, "group_id", None)
    if group_id is not None:
        # Native WireTrace omits the dispatcher's runtime group identifier.
        # Preserve it for exact pass@K audits, including repeated questions.
        info = {**record.get("info", {}), "prime_rl_group_id": str(group_id)}
        if env_name := getattr(rollout, "env_name", None):
            info["prime_rl_env_name"] = env_name
        record["info"] = info
    if "task" in record:
        record["task"] = redact_task_record(record["task"])
    return record


def rollout_monitor_sample(rollout) -> dict[str, Any]:
    """The existing Prime sample columns, derived from the completed owned rollout.

    This small presentation adapter is local because native verifier no longer
    exports its former platform push formatter. Private task fields stay redacted.
    """
    branches = getattr(rollout, "generation_trace", rollout).branches

    def messages(branch):
        return [message.model_dump(mode="json", exclude_none=True) for message in branch.messages]

    timing = rollout.timing.model_dump(mode="json", exclude_none=True)
    timing["generation"] = timing.pop("agent")
    return {
        "example_id": rollout.task.data.idx,
        "task": redact_task_record(rollout.task.data.model_dump(mode="json", exclude_none=True)),
        "completion": messages(branches[-1]) if branches else [],
        "trajectory": [
            {
                "messages": messages(branch),
                "num_input_tokens": branch.num_total_tokens - branch.num_output_tokens,
                "num_output_tokens": branch.num_output_tokens,
            }
            for branch in branches
        ],
        "reward": rollout.reward,
        "metrics": {name: value for name, value in rollout.metrics.items() if value is not None},
        "timing": timing,
    }
