"""Audit proof metrics across saved arrival windows without loading token streams together."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from prime_rl.orchestrator.proof_metrics import proof_metrics


def _group_metric(key):
    metric = key.rsplit("/", 1)[-1]
    return metric.startswith("complete_groups") or (metric.startswith("pass@") and metric.split("_", 1)[0] != "pass@1")


def audit(rollouts, output, *, legacy_first_epoch=False):
    output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    emitted = set()
    seen = set()
    unattributed = set()
    summaries = []
    cumulative = []
    windows = {}
    group_sizes = {}
    # Historical synthetic failures can precede the first sibling whose
    # producer reported a proof size. Read heavy traces once, keeping only the
    # compact answer fields needed to attribute those slots.
    for path in sorted(rollouts.glob("step_*/train_rollouts.jsonl"), key=lambda p: int(p.parent.name[5:])):
        step = int(path.parent.name[5:])
        records = windows[step] = []
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                info = row.get("info", {})
                metrics = row.get("metrics", {})
                group_id = info.get("prime_rl_group_id")
                if group_id is None and legacy_first_epoch:
                    group_id = row.get("task", {}).get("data", {}).get("problem_uuid")
                identity = (info.get("prime_rl_env_name"), group_id)
                if "proof_group_size" in metrics:
                    if group_id is None:
                        raise ValueError("Missing dispatch group identity; legacy first-epoch audit must be explicit")
                    size = metrics["proof_group_size"]
                    if group_sizes.setdefault(identity, size) != size:
                        raise ValueError("Inconsistent proof group size within one group")
                if group_id is not None:
                    records.append(
                        (
                            identity,
                            dict(
                                id=row["id"],
                                group_id=group_id,
                                env_name=identity[0],
                                arrival_step=step,
                                metrics=metrics,
                                timing=row.get("timing", {}),
                                input_tokens=row.get("num_input_tokens", 0),
                                output_tokens=row.get("num_output_tokens", 0),
                            ),
                        )
                    )
    with (output / "answers.jsonl").open("w") as compact:
        for step in list(windows):
            records = windows.pop(step)
            arrivals, completed = [], []
            window_unattributed = set()
            for identity, record in records:
                if record["id"] in seen:
                    raise ValueError("A trace occurs in more than one arrival window")
                seen.add(record["id"])
                if identity not in group_sizes:
                    window_unattributed.add(identity)
                    continue
                size = group_sizes[identity]
                record["metrics"].setdefault("proof_group_size", size)
                compact.write(json.dumps(record) + "\n")
                item = SimpleNamespace(group_id=identity[1], env_name=identity[0], metrics=record["metrics"])
                arrivals.append(item)
                cumulative.append(item)
                group = groups[identity]
                group.append(item)
                if len(group) > size:
                    raise ValueError("Repeated question group or inconsistent group identity")
                if len(group) == size:
                    emitted.add(identity)
                    completed.extend(group)
            unattributed.update(window_unattributed)
            arrivals_metrics = proof_metrics(arrivals)
            completed_metrics = proof_metrics(completed)
            # pass@1 owns each new answer once; pass@K owns each newly completed
            # group once, including its earlier-window siblings.
            corrected = {k: v for k, v in arrivals_metrics.items() if not _group_metric(k)}
            corrected.update({k: 0 for k in arrivals_metrics if "/complete_groups@" in k})
            corrected.update({k: v for k, v in completed_metrics.items() if _group_metric(k)})
            for judge in ("sol", "qwen", "rl"):
                corrected.setdefault(f"{judge}/complete_groups", 0)
            summaries.append(
                dict(
                    step=step,
                    unattributed_groups=len(window_unattributed),
                    unattributed_attempts=len(records) - len(arrivals),
                    arrival_window=arrivals_metrics,
                    corrected=corrected,
                    cumulative=proof_metrics(cumulative),
                )
            )
    result = dict(
        legacy_first_epoch=legacy_first_epoch,
        unique_answers=len(cumulative),
        completed_groups=len(emitted),
        partial_groups=len(groups) - len(emitted),
        unattributed_groups=len(unattributed),
        unattributed_attempts=len(seen) - len(cumulative),
        steps=summaries,
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--legacy-first-epoch", action="store_true", help="Only for a verified single-epoch run without saved group IDs"
    )
    a = p.parse_args()
    result = audit(a.rollouts, a.output, legacy_first_epoch=a.legacy_first_epoch)
    print(json.dumps({k: v for k, v in result.items() if k != "steps"}))


if __name__ == "__main__":
    main()
