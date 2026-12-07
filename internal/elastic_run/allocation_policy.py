"""Rank executable trainer/serving splits at a capacity event. Only the owner can apply one."""

import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median
from sys import float_info
from typing import NamedTuple


@dataclass(frozen=True)
class AllocationCandidate:
    """Every offer uses the same number of nodes. Its trainer GPU count identifies the split."""

    trainer_gpus: int
    inference_gpus: int
    node_count: int
    trainer_replicas: int
    inference_units: int
    change: str


@dataclass(frozen=True)
class AllocationObservation:
    """Recent completed updates and serving samples from the currently running placement."""

    attempt_uid: str
    branch_id: str
    generation: int
    membership_revision: int
    first_update_at: float
    last_update_at: float
    updates: int
    serving_samples: int
    wait_fraction: float
    compute_fraction: float
    mean_waiting_per_endpoint: float


# A policy receives the owner's deterministic fallback first. Return a trainer GPU count
# from those offers, or None to abstain. No Pod identities or writable placements cross here.
AllocationPolicy = Callable[[AllocationObservation | None, Sequence[AllocationCandidate]], int | None]


def _lookup_schedule(observation, choices, *, schedule, target_nodes):
    count = choices[0].node_count
    return schedule.get(str(count)) if count < target_nodes else None


def _bottleneck(observation, choices):
    if observation is None:
        return None
    # Only move one offered split away from the target fallback, even after a burst of arrivals.
    baseline = choices[0].trainer_gpus
    widths = [choice.trainer_gpus for choice in choices]
    if observation.wait_fraction >= 0.30 and observation.mean_waiting_per_endpoint >= 1:
        return max((width for width in widths if width < baseline), default=baseline)
    if (
        observation.wait_fraction <= 0.10
        and observation.compute_fraction >= 0.60
        and observation.mean_waiting_per_endpoint < 1
    ):
        return min((width for width in widths if width > baseline), default=baseline)
    return None


# A factory binds admission-validated settings and the run's node ceiling to
# one pure ranking function. Registering a local chooser changes only owner code.
def _lookup_policy(settings, target_nodes):
    return partial(_lookup_schedule, schedule=settings["schedule"], target_nodes=target_nodes)


class PolicyRegistration(NamedTuple):
    bind: Callable[[Mapping, int], AllocationPolicy | None]
    defaults: Mapping
    uses_metrics: bool = False


_INSTALLED = {
    "target_split": PolicyRegistration(lambda settings, target_nodes: None, {}),
    "lookup_schedule": PolicyRegistration(_lookup_policy, {"schedule": {}}),
    "bottleneck": PolicyRegistration(lambda settings, target_nodes: _bottleneck, {}, uses_metrics=True),
}


def registered_policy(name) -> PolicyRegistration:
    if name not in _INSTALLED:
        raise ValueError(f"Unknown installed allocation policy: {name}")
    return _INSTALLED[name]


def validate_policy(settings: Mapping) -> dict:
    from prime_rl.configs.allocation import AllocationPolicyConfig

    config = AllocationPolicyConfig.model_validate(settings)
    defaults = registered_policy(config.name).defaults
    options = config.model_dump(exclude={"name"}, exclude_none=True)
    if unsupported := options.keys() - defaults.keys():
        raise ValueError(f"{config.name} does not accept allocation options {sorted(unsupported)}")
    return {"name": config.name, **deepcopy(defaults), **options}


def choose_layout(policy: Mapping, options: Sequence[dict], observation, *, target_nodes: int, current=None) -> dict:
    """Translate the selected split back to the exact witness offered by the planner."""
    fallback = options[0]
    choose = registered_policy(policy["name"]).bind(deepcopy(dict(policy)), target_nodes)
    if choose is None or len(options) == 1:
        return fallback

    def candidate(rung):
        trainer, inference = rung["trainer"], rung["inference"]
        change = "start"
        if current is not None:
            change = "add_serving" if trainer == current["trainer"] else "reshape_trainer"
        return AllocationCandidate(
            trainer["world_gpus"],
            inference["gpus"],
            rung["node_count"],
            trainer["replication"],
            inference["units"],
            change,
        )

    choices = tuple(candidate(rung) for rung in options)
    selected = choose(observation, choices)
    if selected is None:
        return fallback
    if type(selected) is int:
        for choice, layout in zip(choices, options, strict=True):
            if choice.trainer_gpus == selected:
                return layout
    # The owner still executes the deterministic offer and records why the advice was unusable.
    raise ValueError("Allocation policy selected a trainer width outside the offered splits")


def _finite(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _samples(canonical, context, kind, axis, since, now):
    """Bound shared-filesystem I/O at the choice. Ignore a torn last row and partial first row."""
    if not context:
        return []
    path = Path(canonical) / "metrics" / context["role"] / f"{context['incarnation']}.jsonl"
    limit = 6 << 20  # Up to five full 1 MiB producer records plus a partial boundary.
    try:
        with path.open("rb") as stream:
            start = max(0, stream.seek(0, 2) - limit)
            stream.seek(start)
            lines = stream.read(limit).split(b"\n")[:-1]
            if start:
                lines = lines[1:]
    except OSError:
        return []
    rows = []
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(row, dict) or row.get("event_kind") != kind or row.get("step_axis") != axis:
            continue
        if any(
            row.get(key) != context[key]
            for key in ("run_uid", "attempt_uid", "branch_id", "role", "incarnation", "generation")
        ):
            continue
        when, metrics = row.get("observed_at"), row.get("metrics")
        if isinstance(metrics, dict) and _finite(when) and since <= when <= now:
            rows.append((when, row.get("step"), metrics))
    return rows


def observe_allocation(record, *, canonical, trainer, orchestrator, now) -> AllocationObservation | None:
    """Summarize up to five updates and the serving polls within their time window.

    Producer UTC clocks may differ. Without enough recent overlapping evidence we abstain.
    Trainer fractions share one clock and use summed seconds, so slow steps keep their weight.
    """
    since = max(now - 1800, record.get("phase_started_at", 0))
    updates = _samples(canonical, trainer, "update", "policy_update", since, now)[:5]
    if len(updates) < 2:
        return None
    steps = [step for _, step, _ in updates]
    if any(type(step) is not int for step in steps) or any(a != b + 1 for a, b in zip(steps, steps[1:])):
        return None
    elapsed = wait = compute = 0.0
    durations = []
    for completed, _, metrics in updates:
        duration, waiting, working = (
            metrics.get(key) for key in ("time/step", "time/wait_for_batch", "time/forward_backward")
        )
        if not all(_finite(v) for v in (duration, waiting, working)) or not (
            duration > 0 and 0 <= waiting <= duration and 0 <= working <= duration
        ):
            return None
        if completed - duration < since:
            break  # The oldest retained step can straddle the window boundary.
        durations.append(duration)
        elapsed += duration
        wait += waiting
        compute += working
    if len(durations) < 2:
        return None
    updates = updates[: len(durations)]
    begin = updates[-1][0] - durations[-1]
    end = updates[0][0]
    if now - end > max(60, 2 * median(durations)) or any(new[0] <= old[0] for new, old in zip(updates, updates[1:])):
        return None
    polls = _samples(canonical, orchestrator, "sample", "wall_time", begin, now)
    revision = record.get("membership_revision", 0)
    queue = []
    times = []
    first_poll = True
    for when, _, metrics in polls:
        # Other periodic orchestrator measurements share this axis.
        if "inference/agg/membership_revision" not in metrics:
            continue
        if metrics["inference/agg/membership_revision"] != revision:
            return None
        waiting = metrics.get("inference/agg/waiting_requests")
        endpoints = metrics.get("inference/agg/endpoints_expected")
        complete = (
            metrics.get("inference/agg/interval_coverage") == 1
            and _finite(waiting)
            and waiting >= 0
            and type(endpoints) is int
            and endpoints > 0
        )
        if first_poll and not complete:
            return None
        first_poll = False
        if complete:
            times.append(when)
            if when <= end:
                queue.append(waiting / endpoints)
    # Polls are scheduled every five seconds. An outage or a long unobserved
    # interval makes the queue evidence too weak to drive a reshape.
    if len(queue) < 2 or any(a - b > 20 or a < b for a, b in zip([now, *times], [*times, begin])):
        return None
    return AllocationObservation(
        record["attempt_uid"],
        trainer["branch_id"],
        record["generation"],
        revision,
        begin,
        end,
        len(updates),
        len(queue),
        wait / elapsed,
        compute / elapsed,
        sum(queue) / len(queue),
    )
