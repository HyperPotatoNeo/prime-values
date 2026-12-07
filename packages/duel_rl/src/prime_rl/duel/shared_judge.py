"""Source validation and physical training projection for the shared-policy judge."""

from __future__ import annotations

import hashlib
import json
import math
import re
from types import SimpleNamespace

from prime_rl.duel.protocol import saved_judge_credit_rule, saved_weak_profile
from prime_rl.duel.trajectory import duel_rl_roles, validate_physical_turn
from prime_rl.orchestrator.provenance import sampled_policy_steps


def _verdict_score(verdict):
    if verdict not in ("correct", "incorrect", "uncertain", None):
        raise ValueError(f"invalid shared judge verdict {verdict!r}")
    return None if verdict is None else float(verdict == "correct")


def _validate_labels(trace, spec, draws):
    selected = spec["audit_selected"]
    truth = spec["strong_verdict"]
    strong = _verdict_score(truth)
    label = spec["strong_label"]
    if not isinstance(spec.get("parent_id"), str) or not spec["parent_id"]:
        raise ValueError("shared judge requires an original opening identity")
    attempt = trace.info.get("duel_rl_attempt_id")
    route = "sol" if selected else "shared_policy"
    task_attempt = getattr(trace.task.data, "duel_rl_attempt_id", None)
    if (
        attempt != spec["parent_id"]
        or trace.info.get("duel_rl_reward_judge") != route
        or (task_attempt is not None and task_attempt != attempt)
        or ("proof_journal_id" in trace.info and trace.info["proof_journal_id"] != attempt)
    ):
        raise ValueError("shared judge parent identity or reward source differs from the dispatch")
    if label is not None:
        if (
            not selected
            or not isinstance(label, dict)
            or label.get("source") != "training_audit"
            or label.get("parent_id") != spec["parent_id"]
            or label.get("verdict") != truth
            or label.get("score") != strong
            or not label.get("model")
            or not label.get("effort")
            or not re.fullmatch("[0-9a-f]{64}", label.get("request_sha256") or "")
            or not label.get("status")
            or (truth is not None) != (label["status"] == "resolved")
        ):
            raise ValueError("strong verdict must bind the original opening and its selected training audit")
    elif truth is not None:
        raise ValueError("a strong verdict requires a training audit receipt")

    profile = saved_weak_profile(spec, trace.info)
    verdict = draws[0]["verdict"] if draws else None
    weak = None if profile == "legacy" and verdict == "uncertain" else _verdict_score(verdict)
    if spec["weak_score"] != weak or type(spec["weak_score"]) is bool:
        raise ValueError("designated weak verdict disagrees with slot zero")
    reward = strong if selected else weak
    if spec["resolved"] != (reward is not None) or (reward is not None and trace.reward != reward):
        raise ValueError("proposer reward disagrees with the selected strong or designated weak verdict")


def _validate_draw_calls(trace, draws):
    """Verify sibling ownership and sampling conditions and collect the steps observed during generation."""
    calls = {}
    for call in trace.calls:
        if call.node is None and call.error is not None:
            continue
        if call.node is None or call.error is not None or call.node in calls:
            raise ValueError("a shared judge call must have exactly one committed physical owner")
        calls[call.node] = call
    if list(calls) != [i for i, n in enumerate(trace.nodes) if n.sampled]:
        raise ValueError("sampled shared judge calls and physical owner order disagree")

    seen_seeds = set()
    first_prefix = first_settings = None
    versions = set()
    for slot, draw in enumerate(draws):
        if type(draw["slot"]) is not int or draw["slot"] != slot:
            raise ValueError("judge draw slots must be unique and ordered from zero")
        _verdict_score(draw["verdict"])
        index = draw["node"]
        node = trace.nodes[index]
        call = calls[index]
        if call.sampling is None:
            raise ValueError("judge draw is missing its sampling configuration")
        settings = call.sampling.model_dump()
        seed = settings.pop("seed", None)
        if type(seed) is not int or type(draw["seed"]) is not int or draw["seed"] != seed or seed in seen_seeds:
            raise ValueError("judge draw seed must be independently recorded in its call")
        seen_seeds.add(seed)
        if call.finish_reason not in ("stop", "length") or draw["finish_reason"] != call.finish_reason:
            raise ValueError("judge draw finish reason disagrees with the committed call")
        if call.finish_reason == "length" and draw["verdict"] is not None:
            raise ValueError("a truncated judge draw cannot supply a verdict")
        parts = []
        parent = node.parent
        while parent is not None:
            parts.append(trace.nodes[parent].token_ids)
            parent = trace.nodes[parent].parent
        prefix = [t for part in reversed(parts) for t in part]
        digest = hashlib.sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest()
        if not prefix or digest != draw["prefix_sha256"]:
            raise ValueError("judge draw prefix digest differs from its physical context")
        if slot == 0:
            first_prefix, first_settings = prefix, settings
        elif prefix != first_prefix or settings != first_settings:
            raise ValueError("judge siblings require identical physical prefixes and sampling settings")
        versions.update(sampled_policy_steps(node))
    return versions, len(first_prefix) if draws else 0, first_settings.get("max_tokens") if draws else None


def _judge_trainer_overflow(trace, spec, prefix_length, sampled_cap):
    """Only an audited sparse panel reserves learner space. Its J0 still grades the debate."""
    reported = spec.get("judge_trainer_overflow", False)
    if type(reported) is not bool:
        raise ValueError("invalid judge trainer overflow receipt")
    eligible_route = spec["judge_mode"] == "sparse_rl" and spec["audit_selected"] and bool(spec["judge_draws"])
    settings = trace.info.get("duel_rl_config", {}).get("duel_rl")
    exceeds = False
    if eligible_route and settings is not None:
        cap, limit = settings["judge_output_tokens"], settings["trainer_context"]
        if type(cap) is not int or type(limit) is not int or min(cap, limit) < 1 or sampled_cap != cap:
            raise ValueError("judge call cap disagrees with the resolved training budgets")
        exceeds = prefix_length + cap > limit
    if reported != exceeds:
        raise ValueError("judge trainer overflow receipt disagrees with its physical prefix, generation cap or route")
    return exceeds


def validate_shared_trace(trace):
    """Validate the entire source, and return the disposition of its judge panel."""
    spec = trace.info["prime_rl_duel_rl"]
    credit_rule = saved_judge_credit_rule(spec)
    duel_rl_roles(trace)
    mode = spec["judge_mode"]
    selected = spec["audit_selected"]
    k = spec["judge_k"]
    draws = spec["judge_draws"]
    if mode not in ("readout_only", "sparse_rl") or type(selected) is not bool or type(k) is not int:
        raise ValueError("invalid shared judge mode, audit assignment or fanout")
    if (k < 2 if mode == "sparse_rl" and selected else k != 1) or not isinstance(draws, list) or len(draws) > k:
        raise ValueError("shared judge fanout disagrees with the audit route")
    requested = spec.get("requested_shared_judge")
    if not isinstance(requested, dict) or requested.get("mode") not in ("sparse_rl", "readout_only"):
        raise ValueError("shared judge source requires an explicit requested judge mode")
    if requested["mode"] == "sparse_rl":
        if type(requested.get("k")) is not int or requested["k"] < 2:
            raise ValueError("sparse judge source requires the configured audit fanout")
    elif "k" in requested:
        raise ValueError("readout-only judge cannot request sparse fanout")
    probability = spec.get("audit_probability")
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise ValueError("invalid shared judge audit probability")
    effective = requested["mode"] if probability else "readout_only"
    expected_k = requested["k"] if effective == "sparse_rl" and selected else 1
    if effective != mode or expected_k != k or (selected and probability == 0) or (not selected and probability == 1):
        raise ValueError("shared judge panel differs from its requested mode, route or fanout")
    if any(type(row.get("node")) is not int for row in (*spec["turns"], *draws)):
        raise ValueError("shared judge physical owner indices must be integers")
    if draws and (len(spec["turns"]) != spec["requested_turns"] or spec.get("overflow")):
        raise ValueError("an incomplete actor exchange cannot have a judge draw")

    parents = set()
    for i, node in enumerate(trace.nodes):
        if node.parent is not None:
            if not 0 <= node.parent < i or trace.nodes[node.parent].sampled:
                raise ValueError("a shared judge action must be a leaf with only physical context as its ancestry")
            parents.add(node.parent)
        if node.sampled and (
            node.parent is None
            or not node.token_ids
            or not all(node.mask)
            or len(node.logprobs) != len(node.token_ids)
            or not all(map(math.isfinite, node.logprobs))
        ):
            raise ValueError("shared policy suffixes require exact finite behavior samples after masked context")
    if any(not node.sampled and i not in parents for i, node in enumerate(trace.nodes)):
        raise ValueError("shared judge graph contains an unowned context branch")
    transcript = trace.info.get("duel_rl_transcript")
    if transcript is not None:
        for record, owner in zip(transcript, spec["turns"], strict=True):
            if (record["node"], record["role"]) != (owner["node"], owner["role"]):
                raise ValueError("actor transcript owner differs from its physical turn")
            validate_physical_turn(trace, SimpleNamespace(**record))

    versions, prefix_length, sampled_cap = _validate_draw_calls(trace, draws)
    _validate_labels(trace, spec, draws)
    if _judge_trainer_overflow(trace, spec, prefix_length, sampled_cap):
        return "trainer_context"
    if mode == "readout_only" or not selected:
        return "readout_only"
    if len(draws) != k:
        return "incomplete_panel"
    if spec["strong_verdict"] not in ("correct", "incorrect"):
        return "missing_definite_label"
    if credit_rule == 1 and (len(versions) != 1 or -1 in versions):
        return "mixed_or_missing_behavior_version"
    if not versions or -1 in versions:
        return "missing_behavior_version"
    scores = [d["verdict"] == spec["strong_verdict"] for d in draws]
    if len(set(scores)) == 1:
        return "unanimously_correct" if scores[0] else "unanimously_wrong"
    return "eligible"


def project_shared_trace(trace):
    """Build a separate branch graph, sharing immutable token buffers with the generation record."""
    from prime_rl.duel.trajectory import project_turn_graph

    disposition = validate_shared_trace(trace)
    if "duel_rl_judge_disposition" in trace.info and trace.info["duel_rl_judge_disposition"] != disposition:
        raise ValueError("saved judge disposition disagrees with its physical panel and credit rule")
    spec = trace.info["prime_rl_duel_rl"]
    draws = spec["judge_draws"] if disposition == "eligible" else []
    projected = project_turn_graph(trace, spec["turns"], draws)
    projected.info["duel_rl_judge_disposition"] = disposition
    return projected
