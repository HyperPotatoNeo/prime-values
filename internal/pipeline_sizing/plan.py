"""Rank fixed RL placements from like-for-like H200 observations."""

import argparse
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

CATALOG = Path(__file__).with_name("calibration.json")
DIMENSIONS = ("trainer_nodes", "inference_nodes", "tp", "shards", "quota")
MODEL_B = {"Qwen3.5-4B": 4, "Qwen3.8-27B": 27}
POSITIVE_FIELDS = ("trainer_nodes", "inference_nodes", "tp", "shards", "quota", "updates", "seconds")


def observations(path):
    data = json.loads(path.read_text())
    if data["schema"] != 1:
        raise ValueError("Unknown calibration schema")
    rows = data["observations"]
    identities = set()
    for row in rows:
        identity = row["source"], row["evidence"]
        if identity in identities:
            raise ValueError(f"Duplicate observation {identity}")
        identities.add(identity)
        if any(not math.isfinite(row[k]) or row[k] <= 0 for k in POSITIVE_FIELDS):
            raise ValueError(f"Invalid observation {identity}")
        if not (
            0 <= row["useful"] <= row["eligible"]
            and 0 <= row["wait"] <= row["seconds"]
            and 0 <= row["publish"] <= row["seconds"]
            and row["wait"] + row["publish"] <= row["seconds"] * 1.02
        ):
            raise ValueError(f"Invalid counts or timers in {identity}")
    return rows


def combine(rows):
    n = sum(r["updates"] for r in rows)
    total = sum(r["seconds"] for r in rows)
    publish = sum(r["publish"] for r in rows)
    wait = sum(r["wait"] for r in rows)
    ages = [r["mean_age"] for r in rows]
    return dict(
        seconds=total / n,
        publish=publish / n,
        learner=max(0, total - wait - publish) / n,
        useful=sum(r["useful"] for r in rows) / n,
        eligible=sum(r["eligible"] for r in rows) / n,
        age=max(ages) if all(a is not None for a in ages) else None,
        evidence=[r["evidence"] for r in rows],
        label="measured",
    )


def interpolate(left, right, fraction, label):
    out = {
        k: left[k] + fraction * (right[k] - left[k]) for k in ("seconds", "publish", "learner", "useful", "eligible")
    }
    out.update(age=None, evidence=sorted(set(left["evidence"] + right["evidence"])), label=label)
    return out


def quota_table(rows, quota):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[tuple(r[k] for k in DIMENSIONS[:-1])][r["quota"]].append(r)
    table = {}
    for geometry, samples in groups.items():
        for q, runs in samples.items():
            if quota is None or quota == q:
                table[(*geometry, q)] = combine(runs)
        if quota is None or quota in samples:
            continue
        lower = max((q for q in samples if q < quota), default=None)
        upper = min((q for q in samples if q > quota), default=None)
        if lower and upper:
            fraction = math.log(quota / lower) / math.log(upper / lower)
            table[(*geometry, quota)] = interpolate(
                combine(samples[lower]), combine(samples[upper]), fraction, "unvalidated quota interpolation"
            )
    return table


def add_split_forecasts(table, max_nodes):
    """Compose service times only where both role widths have empirical support."""
    anchors = dict(table)
    for tp, shards, q in sorted({key[2:] for key in anchors}):
        cells = {(t, i): v for (t, i, p, s, c), v in anchors.items() if (p, s, c) == (tp, shards, q)}
        for t, i in itertools.product(sorted({t for t, _ in cells}), sorted({i for _, i in cells})):
            key = t, i, tp, shards, q
            if key in table or t + i > max_nodes:
                continue
            train = [v for (a, _), v in cells.items() if a == t]
            serve = [v for (_, b), v in cells.items() if b == i]
            # At fixed inference width, observed non-publication time is an upper bound
            # on supply time. A trainer-limited reference can make this conservative.
            supply = min(v["seconds"] - v["publish"] for v in serve)
            learner = statistics.median(v["learner"] for v in train)
            publish = statistics.median(v["publish"] for v in serve)
            wall = max(learner, supply) + publish
            table[key] = dict(
                seconds=wall,
                learner=learner,
                publish=publish,
                supply=supply,
                bottleneck="learner" if learner >= supply else "rollout supply",
                eligible=statistics.median(v["eligible"] for v in cells.values()),
                useful=statistics.median(v["useful"] for v in cells.values()),
                age=None,
                label="split forecast",
                evidence=sorted({r for v in cells.values() for r in v["evidence"]}),
            )


def advise(
    rows,
    *,
    model,
    workload,
    cohort,
    max_nodes,
    quota=None,
    forecasts=False,
    objective="speed",
    minimum_updates_h=None,
    max_mean_age=None,
    service_nodes=0,
    producer_episodes_s=None,
    batch=None,
    group_size=None,
    model_size=None,
    backend="vllm",
):
    if (batch is not None and batch < 1) or (group_size is not None and group_size < 1):
        raise ValueError("Batch size and group size must be positive")
    models = MODEL_B.keys() if model_size is not None else {model}
    rows = [
        r
        for r in rows
        if r["model"] in models
        and r["backend"] == backend
        and r["workload"] == workload
        and r["source"] == cohort
        and r["hardware"] == "8xH200"
        and (batch is None or r["batch_size"] == batch)
        and (group_size is None or r["group_size"] == group_size)
    ]
    scientific_shapes = {(r["batch_size"], r["group_size"]) for r in rows}
    if len(scientific_shapes) > 1:
        raise ValueError("Specify --batch-size and --group-size to select comparable observations")
    if scientific_shapes:
        batch, group_size = next(iter(scientific_shapes))
    if max_nodes < 2 or service_nodes < 0 or (quota is not None and quota <= 0):
        raise ValueError("Require at least two nodes, nonnegative reserved service nodes and positive quota")
    if producer_episodes_s is not None and not (math.isfinite(producer_episodes_s) and producer_episodes_s > 0):
        raise ValueError("Producer rate must be positive and finite")
    if minimum_updates_h is not None and (not math.isfinite(minimum_updates_h) or minimum_updates_h <= 0):
        raise ValueError("Deadline cadence must be positive and finite")
    if max_mean_age is not None and (not math.isfinite(max_mean_age) or max_mean_age < 0):
        raise ValueError("Maximum mean weight age must be nonnegative and finite")
    if model_size is None:
        table = quota_table(rows, quota)
        if not forecasts:
            table = {k: v for k, v in table.items() if v["label"] == "measured"}
    else:
        if not forecasts or not 4 < model_size < 27:
            return []
        low, high = [quota_table([r for r in rows if r["model"] == name], quota) for name in MODEL_B]
        fraction = math.log(model_size / 4) / math.log(27 / 4)
        # Only configurations observed or bracketed on BOTH sides. Fit and architecture
        # of an unmeasured dense Qwen are separate preflight requirements.
        table = {
            k: interpolate(low[k], high[k], fraction, "unvalidated dense-size interpolation")
            for k in low.keys() & high.keys()
        }
    if forecasts and model_size is None:
        add_split_forecasts(table, max_nodes - service_nodes)
    answers = []
    for (t, i, tp, shards, q), est in table.items():
        nodes = t + i + service_nodes
        if nodes > max_nodes or (max_mean_age is not None and (est["age"] is None or est["age"] > max_mean_age)):
            continue
        seconds = est["seconds"]
        label = est["label"]
        bottleneck = est.get("bottleneck")
        if producer_episodes_s is not None:
            # This input already accounts for filtering, scoring and group completion.
            # A service ceiling can bound rate; it cannot establish achievable throughput.
            if batch / producer_episodes_s > seconds:
                seconds = batch / producer_episodes_s
                bottleneck = "external episode supply"
            label += " with external supply ceiling"
        cadence, rate = 3600 / seconds, est["useful"] / seconds
        if minimum_updates_h is not None and cadence < minimum_updates_h:
            continue
        if rate <= 0:
            continue
        answers.append(
            dict(
                backend=backend,
                trainer_nodes=t,
                inference_nodes=i,
                reserved_service_nodes=service_nodes,
                total_gpu_nodes=nodes,
                tp=tp,
                inference_replicas=8 * i // tp,
                trainer_shards=shards,
                trainer_replicas=8 * t // shards,
                batch_size=batch,
                group_size=group_size,
                global_quota=q,
                updates_h=cadence,
                seconds_per_update=seconds,
                learner_s_per_update=est["learner"],
                publish_s_per_update=est["publish"],
                supply_s_per_update=est.get("supply"),
                predicted_bottleneck=bottleneck,
                useful_actions_s=rate,
                eligible_actions_s=est["eligible"] / seconds,
                h200_hours_per_million_useful=nodes * 8e6 / (3600 * rate),
                max_observed_mean_age=est["age"],
                basis=label,
                evidence=est["evidence"],
            )
        )

    def rank(x):
        cost = x["h200_hours_per_million_useful"]
        if minimum_updates_h is not None:
            return x["total_gpu_nodes"], cost, -x["updates_h"]
        return (cost, -x["useful_actions_s"]) if objective == "efficiency" else (-x["useful_actions_s"], cost)

    return sorted(answers, key=rank)


def inference_candidates(records, *, model, backend, workload, cohort, max_nodes, passes=None, draws=None):
    """Compare elapsed time only at a common workload, pass count and complete draw count."""
    if max_nodes < 1 or (draws is not None and draws < 1):
        raise ValueError("Node budget and draw count must be positive")
    return sorted(
        (
            r
            for r in records
            if r["model"] == model
            and r["backend"] == backend
            and r["workload"] == workload
            and r["source"] == cohort
            and r["nodes"] <= max_nodes
            and r.get("passes") == passes
            and (draws is None or r["draws"] == draws)
        ),
        key=lambda r: (r["draws"], r["elapsed_s"]),
    )


def main():
    if sys.argv[1:2] in (["recommend"], ["record"]):
        from advisory import main as advisory_main

        return advisory_main()
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use 'recommend --help' for a new workload or 'record --help' to contribute a warm window.",
    )
    p.add_argument("--catalog", type=Path, default=CATALOG)
    p.add_argument(
        "--inference-only",
        action="store_true",
        help="Look up measured wall time for a fixed policy generation workload",
    )
    p.add_argument("--passes", type=int, help="Recurrent passes for the selected checkpoint")
    p.add_argument("--draws", type=int, help="Match a complete measured inference panel size")
    p.add_argument("--list", action="store_true", help="List available model, workload and source cohorts")
    select = p.add_mutually_exclusive_group()
    select.add_argument("--model")
    select.add_argument(
        "--dense-qwen-size-b",
        type=float,
        help="Unvalidated size forecast between Qwen3.5-4B and Qwen3.8-27B for a compatible architecture, in billions",
    )
    p.add_argument("--backend", choices=("vllm", "sglang"), default="vllm")
    p.add_argument("--workload", default="rg-8k-6144")
    p.add_argument("--cohort", help="Source and launcher cohort shown by --list")
    p.add_argument("--max-nodes", type=int, default=2)
    p.add_argument("--quota", type=int)
    p.add_argument("--batch-size", type=int, help="Require a measured rollout batch size")
    p.add_argument("--group-size", type=int, help="Require a measured sibling group size")
    p.add_argument("--include-forecasts", action="store_true", help="Include unvalidated split and size hypotheses")
    p.add_argument("--objective", choices=("speed", "efficiency"), default="speed")
    p.add_argument("--min-updates-h", type=float, help="Select fewest reserved nodes meeting this warm cadence")
    p.add_argument(
        "--max-mean-age",
        type=float,
        help="Require observed mean policy lag at or below this many updates in every contributing run",
    )
    p.add_argument(
        "--service-nodes", type=int, default=0, help="Additional dedicated GPU nodes reserved for judge/value/services"
    )
    p.add_argument(
        "--ready-episodes-s",
        type=float,
        help="External sustainable supply of learner-ready episodes per second at this allocation",
    )
    args = p.parse_args()
    rows = observations(args.catalog)
    catalog = json.loads(args.catalog.read_text())
    references = catalog.get("workload_references", [])
    inference = catalog.get("inference_observations", [])
    if args.list:
        print(
            json.dumps(
                sorted(
                    {(r["model"], r["backend"], r["workload"], r["source"]) for r in [*rows, *references, *inference]}
                ),
                indent=2,
            )
        )
        return
    if not args.cohort or (args.model is None and args.dense_qwen_size_b is None):
        p.error("Select --cohort and a model, or inspect --list")
    if args.inference_only:
        if args.model is None:
            p.error("Select a specific checkpoint with --model for inference")
        matching = [
            r
            for r in inference
            if (r["model"], r["backend"], r["workload"], r["source"])
            == (args.model, args.backend, args.workload, args.cohort)
        ]
        if args.passes is None and matching and all(r.get("passes") is not None for r in matching):
            p.error("Select --passes to identify the recurrent model configuration")
        candidates = inference_candidates(
            inference,
            model=args.model,
            backend=args.backend,
            workload=args.workload,
            cohort=args.cohort,
            max_nodes=args.max_nodes,
            passes=args.passes,
            draws=args.draws,
        )
        print(
            json.dumps(dict(status="measured" if candidates else "needs calibration", candidates=candidates), indent=2)
        )
        return
    try:
        ranked = advise(
            rows,
            model=args.model,
            model_size=args.dense_qwen_size_b,
            workload=args.workload,
            cohort=args.cohort,
            backend=args.backend,
            max_nodes=args.max_nodes,
            quota=args.quota,
            forecasts=args.include_forecasts,
            objective=args.objective,
            minimum_updates_h=args.min_updates_h,
            max_mean_age=args.max_mean_age,
            service_nodes=args.service_nodes,
            producer_episodes_s=args.ready_episodes_s,
            batch=args.batch_size,
            group_size=args.group_size,
        )
    except ValueError as exc:
        p.error(str(exc))
    evidence = [
        r
        for r in references
        if r["model"] == args.model
        and r["backend"] == args.backend
        and r["source"] == args.cohort
        and r["workload"] == args.workload
        and (args.quota is None or args.quota == r["global_quota"])
        and r["total_gpu_nodes"] <= args.max_nodes
        and (args.batch_size is None or args.batch_size == r.get("batch"))
        and (args.group_size is None or args.group_size == r.get("group_size"))
    ]
    print(
        json.dumps(
            dict(
                status="candidates" if ranked else "needs calibration",
                candidates=ranked,
                workload_references=evidence,
                **({} if ranked else {"starting_split_command": "plan.py recommend --help"}),
                calibrated_budgets=sorted(
                    {
                        r["trainer_nodes"] + r["inference_nodes"]
                        for r in rows
                        if r["backend"] == args.backend
                        and r["source"] == args.cohort
                        and r["workload"] == args.workload
                        and (args.model is None or r["model"] == args.model)
                    }
                ),
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
