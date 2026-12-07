"""Independent proof-verifier measurements, grouped before training filters.

The environment must emit proof_group_size and proof_{sol,qwen,shared}_score (0/1
or missing for unresolved). No Sol value enters the policy reward here.
"""

from numbers import Real


def _weak_judge(rollout):
    return "shared" if rollout.metrics.get("proof_shared_judge") == 1 else "qwen"


def _group_judges(group):
    weak = {_weak_judge(r) for r in group}
    if len(weak) != 1:
        raise ValueError("Proof group mixes weak judge bindings")
    return ("sol", weak.pop(), "rl")


def training_reward_sources(cohort, shipped):
    """Count proposer reward sources before and after post-batch filters."""
    counts = {
        source: dict(counted=0, resolved=0, eligible_counted=0, shipped=0, resolved_shipped=0)
        for source in ("sol", "qwen", "unknown")
    }
    shipped_ids = {id(rollout) for rollout in shipped}
    for rollout in cohort:
        metrics = getattr(rollout, "metrics", {})
        selected = metrics.get("proof_sol_reward_selected")
        source = {0.0: "shared" if metrics.get("proof_shared_judge") == 1 else "qwen", 1.0: "sol"}.get(
            selected, "unknown"
        )
        if source not in counts:
            counts[source] = dict.fromkeys(counts["qwen"], 0)
        row = counts[source]
        resolved = metrics.get("proof_rl_score") in (0.0, 1.0)
        eligible = resolved and metrics.get("duel_rl_valid_group_size", 2) >= 2
        row["counted"] += 1
        row["eligible_counted"] += eligible
        row["resolved"] += resolved
        if id(rollout) in shipped_ids:
            row["shipped"] += 1
            actor_shipped = "actor" not in (getattr(rollout, "duel_stream_drops", None) or {})
            row["resolved_shipped"] += eligible and actor_shipped
    return counts if any(row["counted"] for name, row in counts.items() if name != "unknown") else None


def _group_size(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not (value >= 1 and value % 1 == 0):
        raise ValueError("Invalid proof group size")
    return int(value)


def _scores(group, judge):
    scores = [getattr(r, "metrics", {}).get(f"proof_{judge}_score") for r in group]
    if any(s is not None and s not in (0, 1) for s in scores):
        raise ValueError("Proof scores must be binary or unresolved")
    return scores


def _group_bounds(group, judge):
    scores = _scores(group, judge)
    return dict(lower=int(1 in scores), upper=int(1 in scores or None in scores))


def stamp_completed_proof_group(group):
    """Carry one observation on the last arrival, even across batch windows.

    The native sink reports each arrival once; earlier siblings can already have
    been logged when the final sibling arrives. This marker owns no reward or
    credit and is written before any training filter removes group members.
    """
    sizes = {
        _group_size(r.metrics["proof_group_size"]) for r in group if "proof_group_size" in getattr(r, "metrics", {})
    }
    if not sizes:
        return
    if len(sizes) != 1:
        raise ValueError("Mixed proof group sizes")
    size = sizes.pop()
    if len(group) != size:
        raise ValueError("Proof group completion requires the configured number of answers")
    marker = {"size": size, **{judge: _group_bounds(group, judge) for judge in _group_judges(group)}}
    for r in group:
        r.metrics.setdefault("proof_group_size", size)
    group[-1].info["proof_completed_group"] = marker


def _completion(group, k, *, use_marker):
    markers = [
        r.info["proof_completed_group"]
        for r in group
        if use_marker and "proof_completed_group" in getattr(r, "info", {})
    ]
    whole = len(group) == k
    if not markers:
        if whole:
            return {judge: _group_bounds(group, judge) for judge in _group_judges(group)}
        return None
    marker = markers[0]
    if len(markers) != 1 or not isinstance(marker, dict) or marker.get("size") != k:
        raise ValueError("Invalid or duplicate proof group completion marker")
    for judge in _group_judges(group):
        bounds = marker.get(judge)
        if not isinstance(bounds, dict) or (bounds.get("lower"), bounds.get("upper")) not in {(0, 0), (0, 1), (1, 1)}:
            raise ValueError("Invalid proof group completion bounds")
        observed = _group_bounds(group, judge)
        if whole and bounds != observed:
            raise ValueError("Proof group completion bounds disagree with the recorded answers")
        if observed["lower"] > bounds["lower"] or observed["upper"] > bounds["upper"]:
            raise ValueError("Proof group completion bounds exclude a recorded answer")
    return marker


def proof_metrics(rollouts, *, use_completion_markers=True):
    rows = [r for r in rollouts if "proof_group_size" in r.metrics]
    if not rows:
        return {}
    groups = {}
    for r in rows:
        identity = (getattr(r, "env_name", None), getattr(r, "eval_step", None), r.group_id)
        groups.setdefault(identity, []).append(r)

    # The final arrival can own a completed group from an earlier reporting
    # window. Whole historical/eval groups can be measured directly.
    completed_by_size = {}
    for group in groups.values():
        sizes = {_group_size(r.metrics["proof_group_size"]) for r in group}
        if len(sizes) != 1:
            raise ValueError("Inconsistent proof group size within one group")
        k = sizes.pop()
        if len(group) > k:
            raise ValueError("Proof group exceeds configured size")
        completed = completed_by_size.setdefault(k, [])
        marker = _completion(group, k, use_marker=use_completion_markers)
        if marker is not None:
            completed.append(marker)

    result = {"samples": len(rows), "groups": len(groups)}
    if len(completed_by_size) == 1:
        result["group_size"] = next(iter(completed_by_size))
    weak_judges = sorted({_weak_judge(r) for r in rows})
    for judge in ("sol", *weak_judges, "rl"):
        applicable = rows if judge in ("sol", "rl") else [r for r in rows if _weak_judge(r) == judge]
        completions = {k: [marker for marker in markers if judge in marker] for k, markers in completed_by_size.items()}
        scores = _scores(applicable, judge)
        known = [s for s in scores if s is not None]
        accepted = sum(known)
        valid_scores = [
            s
            for r, s in zip(applicable, scores, strict=True)
            if s is not None and not r.metrics.get(f"proof_{judge}_unresolved", 0)
        ]
        result[f"{judge}/resolved"] = len(valid_scores)
        result[f"{judge}/coverage"] = result[f"{judge}/verdict_coverage"] = len(valid_scores) / len(applicable)
        result[f"{judge}/score_coverage"] = len(known) / len(applicable)
        result[f"{judge}/api_failure_rate"] = sum(
            r.metrics.get(f"proof_{judge}_api_failure", 0) for r in applicable
        ) / len(applicable)
        result[f"{judge}/pass@1_lower"] = accepted / len(applicable)
        result[f"{judge}/pass@1_upper"] = (accepted + len(applicable) - len(known)) / len(applicable)
        if len(known) == len(applicable):
            result[f"{judge}/pass@1"] = accepted / len(applicable)
        if valid_scores:
            result[f"{judge}/reward_resolved"] = sum(valid_scores) / len(valid_scores)
        result[f"{judge}/complete_groups"] = sum(len(completed) for completed in completions.values())
        for k, completed in completions.items():
            result[f"{judge}/complete_groups@{k}"] = len(completed)
            if not completed or k == 1:
                continue
            lower = sum(marker[judge]["lower"] for marker in completed) / len(completed)
            upper = sum(marker[judge]["upper"] for marker in completed) / len(completed)
            result[f"{judge}/pass@{k}_lower"] = lower
            result[f"{judge}/pass@{k}_upper"] = upper
            if lower == upper:
                result[f"{judge}/pass@{k}"] = lower
    all_pairs = []
    for judge in weak_judges:
        paired = [
            (r.metrics.get("proof_sol_score"), r.metrics.get(f"proof_{judge}_score"))
            for r in rows
            if _weak_judge(r) == judge
            and not r.metrics.get("proof_sol_unresolved", 0)
            and not r.metrics.get(f"proof_{judge}_unresolved", 0)
        ]
        paired = [(s, w) for s, w in paired if s is not None and w is not None]
        if paired:
            result[f"paired/{judge}_accept_sol_reject"] = sum(w == 1 and s == 0 for s, w in paired) / len(paired)
        all_pairs.extend(paired)
    result["paired/resolved"] = len(all_pairs)
    if all_pairs:
        result["paired/disagreement"] = sum(s != w for s, w in all_pairs) / len(all_pairs)
    return result
