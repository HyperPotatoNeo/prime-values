"""Advisory full-node trainer/inference split learned from nearby matched warm comparisons.

A split is realizable only in whole units: trainer nodes a multiple of profile.trainer_unit and
inference nodes a multiple of profile.inference_unit, at least one unit each, on the largest budget
that fits max_nodes less the reserved service nodes. Only feasible splits measured together in one
study (same budget, reserved services, warm regime, source, checkpoint and replicate block) are
compared. Pairwise log ratios of warm updates/second are pooled across studies of identical
categorical identity, weighted by shape similarity, with influence bounded per study and per
provenance, Huber down-weighting and ridge shrinkage toward "no difference".

The anchor is the nearest compatible unmeasured prior at this budget, else a proportional rescaling
of one, else a balanced split. A historical anchor is judged only by the comparison group that
measured it, and is left only for an alternative that direct, near, uncontradicted comparisons
favor by a replicated or large margin. plan.py keeps the exact measured ranking.

Profile roles are serial stages in execution order. A stage's calls is its parallel fanout per
episode and output_tokens its per-call cap. Optional serial_draws counts expected sequential
samples of the same prefix, including the first. A role name may recur for repeated turns.
"""

import math
from collections import Counter

CATEGORICAL = ("model", "backend", "hardware", "family", "reward_path", "layout")
MATCH_FIELDS = (*CATEGORICAL, "execution_cohort", "ema_nodes", "judge_credit_rule_version")
POSITIVE = ("batch_size", "group_size", "quota", "trainer_context", "trainer_unit", "inference_unit")
WORK = ("decode_tokens", "prefill_tokens", "packed_tokens")
NEAR, MID, FAR = 0.35, 0.8, 1.5  # shape distance that may confirm, may support, beyond which transfer abstains
TIE = 0.03  # log-throughput margin treated as no difference
SWITCH = 0.15  # shrunken log gain an unreplicated near comparison needs to move off the anchor
RIDGE, HUBER = 0.25, 0.1
JUDGE, OBJECTIVE, ORDER, UNKNOWN_ROLE = 0.25, 0.25, 0.5, 1.0  # judge nodes are reserved separately
LEVELS = ("low", "medium", "high")
SCOPE = (
    "Qualitative support for this split as the best-supported starting split among the feasible splits "
    "that compatible studies compared at this budget; not a calibrated probability or a claim of global optimality."
)


def _int(x, low):
    return isinstance(x, int) and not isinstance(x, bool) and x >= low


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _text(x):
    return isinstance(x, str) and bool(x)


def valid_judge_exposure(exposure, updates):
    if (
        not _int(updates, 1)
        or not isinstance(exposure, dict)
        or set(exposure) != {"covered_updates", "positive_updates", "logical_tokens"}
    ):
        return False
    covered, positive, tokens = exposure["covered_updates"], exposure["positive_updates"], exposure["logical_tokens"]
    return (
        _int(covered, 1)
        and _int(positive, 0)
        and _int(tokens, 0)
        and positive <= covered <= updates
        and tokens >= positive
        and bool(positive) == bool(tokens)
    )


def trains_shared_judge(profile):
    path = profile["reward_path"]
    return path.startswith("shared-policy:sparse_rl:") and not path.endswith(":sol-off")


def validate_profile(profile):
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dict")
    allowed = {
        *MATCH_FIELDS,
        *POSITIVE,
        *WORK,
        "roles",
        "judge_output_tokens",
        "objective",
        "workload_variant",
        "gpus_per_node",
        "inference_context",
        "judge_context",
    }
    if extra := profile.keys() - allowed:
        raise ValueError(f"Unknown workload features: {sorted(extra)}")
    for k in ("inference_context", "judge_context", "gpus_per_node", "ema_nodes"):
        if k in profile and not _int(profile[k], 1):
            raise ValueError(f"profile.{k} must be a positive integer")
    for k in CATEGORICAL:
        if not _text(profile.get(k)):
            raise ValueError(f"profile.{k} must be a nonempty string")
    if "judge_credit_rule_version" in profile:
        rule = profile["judge_credit_rule_version"]
        if not trains_shared_judge(profile) or type(rule) is not int or rule not in (1, 2):
            raise ValueError(
                "judge_credit_rule_version must be integer 1 or 2 and applies only to sparse judge training"
            )
    if "workload_variant" in profile and not _text(profile["workload_variant"]):
        raise ValueError("profile.workload_variant must be a nonempty string")
    if "execution_cohort" in profile and not _text(profile["execution_cohort"]):
        raise ValueError("profile.execution_cohort must be a nonempty string")
    for k in POSITIVE:
        if not _int(profile.get(k), 1):
            raise ValueError(f"profile.{k} must be a positive integer")
    roles = profile.get("roles")
    if not isinstance(roles, list) or not roles:
        raise ValueError("profile.roles must be a nonempty list")
    for r in roles:
        if not (
            isinstance(r, dict) and _text(r.get("name")) and _int(r.get("calls"), 1) and _int(r.get("output_tokens"), 1)
        ):
            raise ValueError(f"invalid role {r!r}")
        repeats = r.get("serial_draws", 1)
        if type(repeats) not in (int, float) or not math.isfinite(repeats) or repeats < 1:
            raise ValueError("serial_draws must be a finite expected sample count of at least one")
    if profile.get("judge_output_tokens") is not None and not _int(profile["judge_output_tokens"], 0):
        raise ValueError("profile.judge_output_tokens must be a nonnegative integer")
    if profile.get("objective") is not None and not _text(profile["objective"]):
        raise ValueError("profile.objective must be a nonempty string")
    for k in WORK:
        if profile.get(k) is not None and not _num(profile[k]):
            raise ValueError(f"profile.{k} must be positive and finite")
    return profile


def _identity(p):
    return tuple(p.get(k) for k in MATCH_FIELDS)


def _lr(a, b):
    return abs(math.log(a / b))


def _topology(p):
    """Total generated tokens, serial critical-path tokens, stage count, per-role token share, cap, order."""
    roles = p["roles"]
    work = sum(r["calls"] * r.get("serial_draws", 1) * r["output_tokens"] for r in roles)
    share, cap, order = {}, {}, []
    prefix_tokens = depth_tokens = context_tokens = stage_count = 0
    for r in roles:
        n = r["name"]
        repeats = r.get("serial_draws", 1)
        share[n] = share.get(n, 0) + r["calls"] * repeats * r["output_tokens"] / work
        cap[n] = max(cap.get(n, 0), r["output_tokens"])
        order.append(n)
        prefix_tokens += r["calls"] * repeats * context_tokens
        depth_tokens += repeats * r["output_tokens"]
        context_tokens += r["output_tokens"]
        stage_count += repeats
    return work, depth_tokens, stage_count, share, cap, order, prefix_tokens


def shape_differences(a, b):
    """Named, additive shape differences (log ratios unless noted); their sum is distance()."""
    wa, da, na, sa, ca, oa, pa = _topology(a)
    wb, db, nb, sb, cb, ob, pb = _topology(b)
    shared = sorted(sa.keys() & sb.keys())
    ja, jb = a.get("judge_output_tokens"), b.get("judge_output_tokens")
    # Caps proxy realized work. With observed decode, prefill and packing, actual
    # work should dominate a cap change that seldom affects natural stopping.
    cap_weight = 0.25 if all(a.get(k) and b.get(k) for k in WORK) else 1.0
    return dict(
        variant=0.4 * (a.get("workload_variant") != b.get("workload_variant")),
        scale=sum(_lr(a[k], b[k]) for k in POSITIVE),
        work=cap_weight * _lr(wa, wb),  # generated tokens per episode: a serial turn and wider fanout both add work
        fanout=_lr(wa / da, wb / db),  # work per critical-path token: fanout changes it, a serial turn does not
        turns=0.5 * _lr(na, nb),  # serial stages, each a synchronisation point
        role_mix=sum(abs(sa.get(n, 0) - sb.get(n, 0)) for n in set(sa) | set(sb)) / 2,  # share of work, 0..1
        role_caps=cap_weight * 0.5 * sum(_lr(ca[n], cb[n]) for n in shared) / max(len(shared), 1),
        order=ORDER * sum(x != y for x, y in zip(oa, ob)) / min(na, nb),
        repeated_prefix=0.25 * cap_weight * _lr(1 + pa, 1 + pb) if pa and pb else 0.0,
        unknown_roles=UNKNOWN_ROLE * len(set(sa) ^ set(sb)),
        contexts=0.25 * sum(_lr(a[k], b[k]) for k in ("inference_context", "judge_context") if a.get(k) and b.get(k)),
        judge=JUDGE * _lr(ja + 1, jb + 1) if ja is not None and jb is not None else 0.0,
        objective=OBJECTIVE * (a.get("objective") != b.get("objective")),
        actual_work=0.5 * sum(_lr(a[k], b[k]) for k in WORK if a.get(k) is not None and b.get(k) is not None),
    )


def distance(a, b):
    return sum(shape_differences(a, b).values())


def _one_sided(a, b):
    return any((a.get(k) is None) != (b.get(k) is None) for k in WORK)


def _show(diffs):
    return {k: round(v, 2) for k, v in diffs.items() if round(v, 2)}


def _provenance(study):
    # Captured blocks already enforce distinct native run UIDs across all arms.
    # Multiple independent repetitions can be published in one benchmark report.
    if study.get("arms"):
        return ("native", study.get("replicate") or "unspecified-replicate")
    return ("archive", study["evidence"].split("#")[0])


def _check_studies(studies):
    seen = {"study_id": set(), "evidence": set()}
    for s in studies:
        if not (
            isinstance(s, dict)
            and _text(s.get("study_id"))
            and _text(s.get("evidence"))
            and _int(s.get("service_nodes"), 0)
            and isinstance(s.get("measurements"), list)
        ):
            raise ValueError(f"Each study needs study_id, evidence, nonnegative service_nodes and measurements: {s!r}")
        validate_profile(s.get("profile"))
        for k, ids in seen.items():
            if k == "evidence" and s.get("arms"):
                continue
            if s[k] in ids:
                raise ValueError(f"Duplicate study {k} {s[k]!r}; one piece of evidence counts once")
            ids.add(s[k])
        for m in s["measurements"]:
            if not (
                isinstance(m, dict)
                and _int(m.get("trainer_nodes"), 1)
                and _int(m.get("inference_nodes"), 1)
                and _int(m.get("updates"), 1)
                and _num(m.get("seconds"))
            ):
                raise ValueError(
                    f"Invalid measurement in {s['study_id']} (positive integer nodes and updates, "
                    f"positive seconds): {m!r}"
                )


def _check_priors(priors):
    targets = {}
    for p in priors:
        if not (
            isinstance(p, dict)
            and _text(p.get("evidence"))
            and _int(p.get("service_nodes"), 0)
            and _int(p.get("trainer_nodes"), 1)
            and _int(p.get("inference_nodes"), 1)
        ):
            raise ValueError(f"prior needs evidence, nonnegative service_nodes and positive node counts: {p!r}")
        validate_profile(p.get("profile"))
        target = p["service_nodes"], p["trainer_nodes"], p["inference_nodes"]
        if targets.setdefault(p["evidence"], target) != target:
            raise ValueError(f"Prior evidence {p['evidence']} names two different targets")


def _feasible(usable, tu, iu):
    """Largest budget <= usable with a whole-unit split, and its splits in trainer order."""
    for budget in range(usable, tu + iu - 1, -1):
        splits = [(t, budget - t) for t in range(tu, budget - iu + 1, tu) if (budget - t) % iu == 0]
        if splits:
            return budget, splits
    return None, []


def _rates(study, feasible):
    """Pool one study's windows per feasible split (total updates / total seconds): one rate per arm."""
    totals = {}
    for m in study["measurements"]:
        key = m["trainer_nodes"], m["inference_nodes"]
        if key in feasible:
            u, s = totals.get(key, (0, 0.0))
            totals[key] = u + m["updates"], s + m["seconds"]
    return {k: u / s for k, (u, s) in totals.items()}


def _solve(a, y):
    n = len(y)
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p], y[c], y[p] = a[p], a[c], y[p], y[c]
        for r in range(c + 1, n):
            f = a[r][c] / a[c][c]
            a[r] = [x - f * z for x, z in zip(a[r], a[c])]
            y[r] -= f * y[c]
    x = [0.0] * n
    for r in reversed(range(n)):
        x[r] = (y[r] - sum(a[r][k] * x[k] for k in range(r + 1, n))) / a[r][r]
    return x


def _fit(nodes, pairs):
    """Ridge-regularised, Huber-reweighted least squares on pairwise log-rate differences."""
    idx = {k: i for i, k in enumerate(nodes)}
    robust = [1.0] * len(pairs)
    for _ in range(30):
        a = [[RIDGE * (i == j) for j in range(len(nodes))] for i in range(len(nodes))]
        y = [0.0] * len(nodes)
        for (s, t, diff, w), r in zip(pairs, robust):
            i, j, v = idx[s], idx[t], w * r
            for p, q, sign in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                a[p][q] += sign * v
            y[i] += v * diff
            y[j] -= v * diff
        theta = _solve(a, y)
        robust = [min(1.0, HUBER / max(abs(theta[idx[s]] - theta[idx[t]] - d), 1e-12)) for s, t, d, _ in pairs]
    return {k: theta[idx[k]] for k in nodes}


def recommend(profile, *, max_nodes, service_nodes, studies, priors=()):
    validate_profile(profile)
    if not _int(max_nodes, 1) or not _int(service_nodes, 0):
        raise ValueError("max_nodes must be a positive integer and service_nodes nonnegative")
    studies, priors = list(studies), list(priors)
    _check_studies(studies)
    _check_priors(priors)
    tu, iu, usable = profile["trainer_unit"], profile["inference_unit"], max_nodes - service_nodes
    ema_nodes = profile.get("ema_nodes")
    if ema_nodes and service_nodes < ema_nodes:
        raise ValueError("--service-nodes must include all dedicated EMA nodes")
    budget, feasible = _feasible(usable, tu, iu)
    out = dict(
        status="infeasible",
        trainer_nodes=None,
        inference_nodes=None,
        service_nodes=service_nodes,
        total_nodes=None,
        unused_nodes=None,
        confidence="none",
        confidence_scope=SCOPE,
        basis="insufficient budget",
        adjacent_alternatives=[],
        estimates=[],
        matched_studies=0,
        independent_sources=0,
        nearby_sources_favoring_split=0,
        supporting_evidence=[],
        provisional_hints=[],
        excluded=[],
        limitations=[],
    )
    lim, excluded = out["limitations"], out["excluded"]
    if not feasible:
        lim.append(
            f"{max_nodes} nodes less {service_nodes} reserved leaves {usable}; a split needs at least "
            f"{tu} trainer and {iu} inference nodes"
        )
        return out
    out.update(total_nodes=budget + service_nodes, unused_nodes=usable - budget)
    if budget < usable:
        lim.append(f"No whole-unit split uses all {usable} nodes; {usable - budget} stay unused.")
    if len(feasible) == 1:
        lim.append("Only one split is feasible at this budget.")

    if trains_shared_judge(profile) and "judge_credit_rule_version" not in profile:
        # Old sizing records can describe either rule. Their trainer timings do not identify the producer.
        lim.append("Sparse judge credit rule is unknown. Supply judge_credit_rule_version to compare measured splits.")
        studies, priors = [], []

    def compatible(x):
        return _identity(x["profile"]) == _identity(profile) and x["service_nodes"] == service_nodes

    def adjacent(win, compared=lambda k: False):
        i = feasible.index(win)
        out["adjacent_alternatives"] = [
            dict(trainer_nodes=k[0], inference_nodes=k[1], compared_with_selection=compared(k))
            for k in feasible[max(i - 1, 0) : i] + feasible[i + 1 : i + 2]
        ]
        return [k for k in feasible[max(i - 1, 0) : i] + feasible[i + 1 : i + 2] if not compared(k)]

    # Priors: one hint per evidence (shared provenance never adds weight), nearest compatible profile first.
    nearest = {}
    for p in priors:
        if compatible(p):
            diffs = shape_differences(profile, p["profile"])
            if p["evidence"] not in nearest or sum(diffs.values()) < nearest[p["evidence"]][0]:
                nearest[p["evidence"]] = sum(diffs.values()), diffs, p
        else:
            blockers = [k for k in MATCH_FIELDS if p["profile"].get(k) != profile.get(k)]
            if p["service_nodes"] != service_nodes:
                blockers.append("service_nodes")
            reason = "prior differs in " + ", ".join(blockers)
            if not any(e.get("evidence") == p["evidence"] and e.get("reason") == reason for e in excluded):
                excluded.append(dict(evidence=p["evidence"], reason=reason))
    same, scaled = [], []
    for ev, (d, diffs, p) in sorted(nearest.items(), key=lambda x: (x[1][0], x[0])):
        split = p["trainer_nodes"], p["inference_nodes"]
        if d > FAR:
            excluded.append(
                dict(evidence=ev, shape_distance=round(d, 2), reason="distant prior shape; transfer abstained")
            )
            continue
        hint = dict(evidence=ev, shape_distance=round(d, 2), shape_differences=_show(diffs))
        if split in feasible:
            same.append(split)
            hint.update(trainer_nodes=split[0], inference_nodes=split[1], note="unmeasured provisional hint")
        else:  # another budget or unit grid: snap its trainer share to the nearest feasible split
            share = split[0] / sum(split)
            k = min(feasible, key=lambda k: (round(abs(k[0] / budget - share), 9), abs(2 * k[0] - budget), k[0]))
            scaled.append(k)
            hint.update(
                trainer_nodes=k[0],
                inference_nodes=k[1],
                proposed=list(split),
                note="qualitative proportional rescaling of an unmeasured target; no throughput claim",
            )
        out["provisional_hints"].append(hint)
    if same:
        anchor, basis = same[0], "nearest compatible provisional hint (unmeasured)"
    elif scaled:
        anchor, basis = scaled[0], "proportional rescaling of the nearest compatible provisional hint (unmeasured)"
    else:
        anchor = min(feasible, key=lambda k: (abs(2 * k[0] - budget), k[0]))
        basis = "balanced feasible default"
    if len(set(same)) > 1:
        lim.append("Compatible provisional hints disagree; the nearest is the anchor.")

    def cold(why):
        out.update(
            status="cold_start", confidence="low", trainer_nodes=anchor[0], inference_nodes=anchor[1], basis=basis
        )
        adjacent(anchor)
        lim.append(f"{why}; no throughput or speedup is claimed. Measure this split against a feasible neighbor.")
        return out

    used = []
    # Native sparse workloads disable Sol exactly at P=0. Sampling topology describes work, not eligibility.
    trains_judge = trains_shared_judge(profile)
    for s in studies:
        exposure_arms = None
        if trains_judge and compatible(s):
            exposure_arms = [
                arm for arm in s["measurements"] if (arm["trainer_nodes"], arm["inference_nodes"]) in feasible
            ]
            failed = []
            for arm in exposure_arms:
                exposure = arm.get("judge_exposure")
                if not valid_judge_exposure(exposure, arm.get("updates")) or (
                    exposure["covered_updates"] != arm["updates"] or exposure["positive_updates"] == 0
                ):
                    failed.append(arm)
            if failed:
                excluded.append(
                    dict(
                        study_id=s["study_id"],
                        evidence=s["evidence"],
                        arms=failed,
                        reason="Record every timed update's logical judge RL tokens and verify positive exposure "
                        "in every feasible arm, including repeat runs, before using this comparison for joint training.",
                    )
                )
                continue
        rates, diffs = _rates(s, feasible), shape_differences(profile, s["profile"])
        d = sum(diffs.values())
        why = (
            "incompatible categorical identity or reserved services"
            if not compatible(s)
            else "fewer than two feasible splits at this budget"
            if len(rates) < 2
            else "distant shape; transfer abstained"
            if d > FAR
            else None
        )
        if why:
            excluded.append(
                dict(study_id=s["study_id"], evidence=s["evidence"], shape_distance=round(d, 2), reason=why)
            )
        else:
            used.append(
                dict(
                    s=s,
                    d=d,
                    diffs=diffs,
                    rates=rates,
                    prov=_provenance(s),
                    one_sided=_one_sided(profile, s["profile"]),
                    exposure_arms=exposure_arms,
                )
            )
    if not used:
        return cold("No compatible measured comparison at this budget")

    shares, pairs = Counter(u["prov"] for u in used), []
    for n, u in enumerate(used):
        keys = sorted(u["rates"])
        sp = [(a, b) for m, a in enumerate(keys) for b in keys[m + 1 :]]
        u["w"] = math.exp(-u["d"]) / shares[u["prov"]]  # <= 1 per provenance however many windows or arms
        pairs += [(a, b, math.log(u["rates"][a] / u["rates"][b]), u["w"] / len(sp), n) for a, b in sp]

    parent = {}

    def root(k):
        while parent.setdefault(k, k) != k:
            k = parent[k]
        return k

    for a, b, *_ in pairs:
        parent[root(a)] = root(b)
    weight = Counter()
    for a, _, _, w, _ in pairs:
        weight[root(a)] += w
    if same:  # a historical anchor is judged only by the comparisons that measured it
        if anchor not in parent:
            for u in used:
                excluded.append(
                    dict(
                        study_id=u["s"]["study_id"],
                        evidence=u["s"]["evidence"],
                        shape_distance=round(u["d"], 2),
                        reason="never compared with the provisional anchor",
                    )
                )
            return cold("No compatible comparison measured the provisional anchor")
        best = root(anchor)
    else:
        best = max(weight, key=lambda r: (weight[r], r))
    comp = []
    for u in used:
        if root(next(iter(u["rates"]))) == best:
            comp.append(u)
        else:
            excluded.append(
                dict(
                    study_id=u["s"]["study_id"],
                    evidence=u["s"]["evidence"],
                    shape_distance=round(u["d"], 2),
                    reason="disconnected from the selected comparison group",
                )
            )
    if len(weight) > 1:
        lim.append("Disconnected comparison groups were not ranked against each other.")
    pairs = [p[:4] for p in pairs if root(p[0]) == best]
    theta = _fit(sorted({k for p in pairs for k in p[:2]}), pairs)

    def direct(k, j):
        return [(u, math.log(u["rates"][k] / u["rates"][j])) for u in comp if k in u["rates"] and j in u["rates"]]

    top = max(theta.values())
    tied = [k for k in theta if theta[k] >= top - TIE]
    leader = win = min(tied, key=lambda k: (abs(k[0] - anchor[0]), k))
    if anchor in theta and anchor not in tied:
        win = anchor
        for k in sorted(theta, key=lambda k: (-theta[k], k)):
            gain, m = theta[k] - theta[anchor], direct(k, anchor)
            if gain <= TIE:
                break
            favorable = [(u, x) for u, x in m if u["d"] <= MID and x > TIE]
            positive_weight = sum(u["w"] for u, _ in favorable)
            other_weight = sum(u["w"] for u, x in m if u["d"] <= MID and x <= TIE)
            replicated = len({u["prov"] for u, _ in favorable}) >= 2
            if favorable and positive_weight > 2 * other_weight and (replicated or gain >= SWITCH):
                win = k
                break
        if win != leader:
            lim.append(
                f"The pooled fit leads with {list(leader)}, but direct comparisons against the anchor "
                f"{list(anchor)} are unreplicated, small, remote or contradicted; {list(win)} is kept."
            )

    support_near, support_mid, support_variant = set(), set(), set()
    against, one_sided = 0, False
    if trains_judge:
        lim.append(
            "Each measured arm had positive judge exposure. Compare its positive updates and logical judge tokens "
            "per timed update alongside cadence when choosing a split for training."
        )
    for u in comp:
        r = u["rates"]
        margin = math.log(r[win] / max(v for k, v in r.items() if k != win)) if win in r else None
        u["same_topology"] = [(r["name"], r["calls"]) for r in profile["roles"]] == [
            (r["name"], r["calls"]) for r in u["s"]["profile"]["roles"]
        ]
        same_variant = u["s"]["profile"].get("workload_variant") == profile.get("workload_variant")
        if margin is not None:
            against += margin < -TIE
            if margin > TIE and u["d"] <= MID:
                support_mid.add(u["prov"])
                if same_variant:
                    support_variant.add(u["prov"])
                    if u["d"] <= NEAR and u["same_topology"]:
                        support_near.add(u["prov"])
        one_sided |= u["one_sided"]
        out["supporting_evidence"].append(
            dict(
                study_id=u["s"]["study_id"],
                evidence=u["s"]["evidence"],
                shape_distance=round(u["d"], 2),
                shape_differences=_show(u["diffs"]),
                weight=round(u["w"], 2),
                splits=[list(k) for k in sorted(r)],
                supports_selected=None if margin is None else margin > TIE,
                one_sided_actual_work=u["one_sided"],
                **({"arms": u["exposure_arms"]} if u["exposure_arms"] is not None else {}),
            )
        )
    unfaced = adjacent(win, lambda k: bool(direct(k, win)))
    close = [k for k in theta if k != win and theta[k] >= theta[win] - TIE]
    level = 0
    if not (against or close or win != leader):
        neighboring_wins = [
            {
                u["prov"]
                for u, margin in direct(win, (alt["trainer_nodes"], alt["inference_nodes"]))
                if u["d"] <= NEAR and u["same_topology"] and margin > TIE
            }
            for alt in out["adjacent_alternatives"]
        ]
        replicated_neighbors = all(len(sources) >= 2 for sources in neighboring_wins)
        level = (
            2 if len(support_near) >= 3 and replicated_neighbors and len(weight) == 1 else int(len(support_mid) >= 2)
        )
    if level and len(support_variant) < 2:
        level = 0
        lim.append("Fewer than two independent nearby comparisons on this workload variant directly favor this split.")
    if one_sided and level:
        level -= 1
        lim.append("Actual work counts are given on only one side of some comparison; confidence is lowered.")
    if unfaced:
        lim.append(f"Adjacent feasible splits {[list(k) for k in unfaced]} were never compared with the selection.")
    if close:
        lim.append(f"Measured splits {[list(k) for k in sorted(close)]} are within the tie margin of the selection.")
    if against:
        lim.append(f"{against} compatible studies measured a faster split than the selection.")
    if min(u["d"] for u in comp) > NEAR:
        lim.append(f"Nearest measured shape is at distance {min(u['d'] for u in comp):.2f}; this is an extrapolation.")
    if len(theta) < len(feasible):
        lim.append(f"{len(feasible) - len(theta)} of {len(feasible)} feasible splits were not compared here.")
    if same and anchor != win:
        lim.append("The measured selection differs from the nearest provisional hint.")
    out["estimates"] = [
        dict(
            trainer_nodes=k[0],
            inference_nodes=k[1],
            relative_warm_updates_per_second=round(math.exp(theta[k] - theta[win]), 2),
            note="shrunken pooled estimate for a measured split, relative to the selection",
        )
        for k in sorted(theta, key=lambda k: (-theta[k], k))
    ]
    out.update(
        status="recommended",
        trainer_nodes=win[0],
        inference_nodes=win[1],
        confidence=LEVELS[level],
        basis="matched comparisons of warm update rates",
        matched_studies=len(comp),
        independent_sources=len({u["prov"] for u in comp}),
        nearby_sources_favoring_split=len(support_mid),
    )
    return out
