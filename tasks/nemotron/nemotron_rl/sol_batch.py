"""Durable asynchronous Sol observer. Training never consumes a late result.

The producer archives every scored trajectory before admission/filtering. Existing
Duel turn journals additionally retain incomplete generations. Only the exact
visible judge request goes to OpenAI. A separate CPU worker owns submission.
"""

import asyncio
import fcntl
import gzip
import hashlib
import json
import os
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .judges import SOL_LEGACY_EFFORT, Judge, atomic_json, matching_judge_spec, sol_request
from .rubrics import JudgeProfile


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Conflicting immutable observer record: {path}")
    else:
        atomic_json(path, value)
        sync_directory(path.parent)


def validate_delivery(verdict_format, batch_only, api_failure_zero):
    if verdict_format == "tag":
        if not batch_only:
            raise ValueError("Tag verdict tickets require the batch_only delivery option")
        if api_failure_zero:
            raise ValueError("Tag verdict tickets require api_failure_zero=False")


def journal_paths(root, identity):
    key = hashlib.sha256(identity.encode()).hexdigest()
    directory = root / key / "sol"
    directory.mkdir(parents=True, exist_ok=True)
    return key, directory


def capture_record(trace):
    from prime_rl.orchestrator.records import redact_task_record

    record = trace.to_record(float_decimals=None)
    if "task" in record:
        record["task"] = redact_task_record(record["task"])
    return record


def archive_trajectory(directory, record):
    path = directory / "trajectory.json.gz"
    if not path.exists():
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as z:
                z.write(json.dumps(record, ensure_ascii=False).encode())
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        sync_directory(directory)


async def mark_online(trace, judge, identity, problem, final):
    """Claim an online-only identity and archive its proof before blocking on its reward."""
    key, directory = journal_paths(judge.root, identity)
    payload = judge.render_payload(problem, final)
    request_sha256 = digest(
        sol_request(judge.model, judge.rubric, payload, judge.output_budget, judge.reasoning_effort)
    )
    route = dict(key=key, request_sha256=request_sha256, source="online")
    marker = dict(root=str(judge.root), **route)
    record = capture_record(trace)
    record["info"] = {**record.get("info", {}), "sol_batch": marker}

    def capture():
        with (directory / "producer.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (directory / "ticket.json").exists():
                raise ValueError("Online Sol identity already belongs to Batch")
            immutable_json(directory / "route.json", route)
            archive_trajectory(directory, record)

    await asyncio.to_thread(capture)
    trace.info["sol_batch"] = marker


class SolBatchJudge(Judge):
    # Named delivery option, frozen into each ticket when set: an expired Batch member is
    # retried through Batch only, within the three-attempt budget, and never enters the
    # online FastPool. Unset, tickets and expiry handling stay exactly the legacy ones.
    batch_only: bool = False
    completed_only: bool = False

    def __init__(self, *, batch_only=False, completed_only=False, **kwargs):
        super().__init__(**kwargs)
        self.batch_only = batch_only
        if completed_only and (not batch_only or self.verdict_format != "json"):
            raise ValueError("Completed-response parsing requires JSON Batch-only tickets")
        self.completed_only = completed_only

    def _paths(self, identity):
        return journal_paths(self.root, identity)

    def _ticket(self, identity, problem, final):
        validate_delivery(self.verdict_format, self.batch_only, self.api_failure_zero)
        key, directory = self._paths(identity)
        payload = self.render_payload(problem, final)
        # The effort lives in the request body, so request_sha256 and the Batch line carry it.
        body = sol_request(self.model, self.rubric, payload, self.output_budget, self.reasoning_effort)
        return (
            key,
            directory,
            dict(
                schema_version=1,
                identity=identity,
                key=key,
                request=body,
                request_sha256=digest(body),
                api_failure_zero=self.api_failure_zero,
                verdict_format=self.verdict_format,
                **({"judge_profile": self.judge_profile} if self.judge_profile != JudgeProfile.LEGACY else {}),
                **({"batch_only": True} if self.batch_only else {}),
                **({"completed_only": True} if self.completed_only else {}),
            ),
        )

    async def capture(self, trace, identity, problem, final):
        key, directory, ticket = self._ticket(identity, problem, final)
        marker = {"root": str(self.root), "key": key, "request_sha256": ticket["request_sha256"]}
        if self.reasoning_effort != SOL_LEGACY_EFFORT:
            marker["reasoning_effort"] = self.reasoning_effort
        if self.completed_only:
            marker["source"] = "batch"
        # Serialize before leaving this coroutine: the trace continues to mutate.
        record = capture_record(trace)
        record["info"] = {**record.get("info", {}), "sol_batch": marker}
        await asyncio.to_thread(self._capture, directory, ticket, record)
        trace.info["sol_batch"] = marker

    def _capture(self, directory, ticket, record):
        with (directory / "producer.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (directory / "route.json").exists():
                raise ValueError("Batch identity already belongs to online Sol")
            ticket_path = directory / "ticket.json"
            if ticket_path.exists():
                matching_judge_spec(ticket, json.loads(ticket_path.read_bytes()))
            else:
                immutable_json(ticket_path, ticket)
            archive_trajectory(directory, record)

    async def exclude(self, identity, reason, *, previous_reasons=(), previous_reason=None):
        """Record an immutable exclusion; archived spellings of the same reason are kept as written."""
        _, directory = self._paths(identity)
        if isinstance(previous_reasons, str):
            raise TypeError("previous_reasons must be a collection of archived reason strings")
        if previous_reason is not None:
            previous_reasons = (*previous_reasons, previous_reason)

        def record():
            with (directory / "producer.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                path = directory / "excluded.json"
                if previous_reasons and path.exists():
                    if json.loads(path.read_text()) in [{"reason": previous} for previous in previous_reasons]:
                        return
                immutable_json(path, {"reason": reason})

        await asyncio.to_thread(record)

    async def judge(self, identity, problem, final):
        key, directory, ticket = self._ticket(identity, problem, final)
        if not (directory / "trajectory.json.gz").exists():
            raise RuntimeError("Sol Batch must durably capture the trajectory before enqueue")
        if (directory / "route.json").exists():
            raise ValueError("Batch identity already belongs to online Sol")
        ticket = matching_judge_spec(ticket, json.loads((directory / "ticket.json").read_bytes()))
        pending = self.root / "sol-batch" / "pending"
        pending.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(immutable_json, pending / f"{key}.json", ticket)
        # Even a replay with an available result returns pending. Arrival timing
        # must not choose which late observations enter native training metrics.
        return dict(score=None, status="pending", samples=0)

    async def enqueue(self, identity, problem, final, record):
        """Inference-only entry: archive plain research metadata, then publish the ticket.

        No trainer trace is involved. A restart must reproduce the identical request,
        ticket and metadata; any difference is a conflict, never a silent overwrite.
        """
        key, directory, ticket = self._ticket(identity, problem, final)
        # Serialize before leaving this coroutine; only plain JSON data is accepted.
        plain = json.loads(json.dumps(record, ensure_ascii=False, allow_nan=False))
        if plain != record:
            raise TypeError("Research metadata must be plain JSON data")
        research = dict(
            schema_version=1,
            identity=identity,
            key=key,
            request_sha256=ticket["request_sha256"],
            record_sha256=digest(plain),
            record=plain,
        )
        await asyncio.to_thread(self._enqueue, key, directory, ticket, research)
        # As in judge(): a replay with an available result still returns pending.
        return dict(score=None, status="pending", samples=0, key=key, request_sha256=ticket["request_sha256"])

    def _enqueue(self, key, directory, ticket, research):
        with (directory / "producer.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (directory / "route.json").exists():
                raise ValueError("Batch identity already belongs to online Sol")
            ticket_path = directory / "ticket.json"
            if ticket_path.exists():
                matching_judge_spec(ticket, json.loads(ticket_path.read_bytes()))
            # Research tickets have no legacy spellings: every field must be identical.
            immutable_json(ticket_path, ticket)
            immutable_json(directory / "research.json", research)
            if (directory / "result.json").exists():
                return
            pending = self.root / "sol-batch" / "pending"
            pending.mkdir(parents=True, exist_ok=True)
            immutable_json(pending / f"{key}.json", ticket)


def save_cohort(records, step, *, window_id=None, training_reward_sources=None):
    """Keep the exact all-arrival metric denominator, independent of train masks."""
    roots = {r.get("info", {}).get("sol_batch", {}).get("root") for r in records}
    roots.discard(None)
    for root in roots:
        rows = []
        for r in records:
            info = r.get("info", {})
            marker = info.get("sol_batch")
            rows.append(
                dict(
                    id=r["id"],
                    group_id=info.get("prime_rl_group_id", r["id"]),
                    **({"env_name": info["prime_rl_env_name"]} if "prime_rl_env_name" in info else {}),
                    metrics=r.get("metrics", {}),
                    sol_batch=marker if marker and marker["root"] == root else None,
                    **(
                        {"secondary_qwen": info["proof_secondary_judge"]}
                        if marker and marker["root"] == root and "proof_secondary_judge" in info
                        else {}
                    ),
                )
            )
        path = Path(root) / "sol-batch" / "cohorts"
        path.mkdir(parents=True, exist_ok=True)
        # Unique observation windows avoid colliding with a superseded attempt
        # at the same trainer step. Legacy callers retain their original path.
        suffix = f"-{window_id}" if window_id is not None else ""
        immutable_json(
            path / f"step-{step:06d}{suffix}.json",
            dict(
                schema_version=1,
                step=step,
                rows=rows,
                **({"window_id": window_id} if window_id else {}),
                **({"training_reward_sources": training_reward_sources} if training_reward_sources else {}),
            ),
        )


CANONICAL_DUEL_METRICS = "duel_rl_"
LEGACY_DUEL_METRICS = "dual_rl_"


def cohort_row_metrics(metrics):
    """The single boundary for one archived cohort row's raw metrics.

    Returns canonical duel_rl_* names (conflicting spellings are rejected) and
    the namespace the producer wrote: "legacy", "canonical" or None (no Duel fields).
    """
    names = [k for k in metrics if isinstance(k, str)]
    if any(k.startswith(CANONICAL_DUEL_METRICS) for k in names):
        namespace = "canonical"
    elif any(k.startswith(LEGACY_DUEL_METRICS) for k in names):
        namespace = "legacy"
    else:
        namespace = None
    from prime_rl.orchestrator.wire_compat import canonical_duel_fields

    return dict(canonical_duel_fields(metrics)), namespace


def published_series(name, namespaces):
    """A cohort written entirely by the legacy producer keeps its external dual_rl_* series."""
    if namespaces == {"legacy"} and name.startswith(CANONICAL_DUEL_METRICS):
        return LEGACY_DUEL_METRICS + name[len(CANONICAL_DUEL_METRICS) :]
    return name


@lru_cache(maxsize=64)
def dispatch_bindings(folder):
    """Read the small immutable index once for proofs that shared a provider submission."""
    receipt = json.loads((folder / "effective-requests.json").read_bytes())
    members = json.loads((folder / "members.json").read_bytes())
    if receipt["sha256"] != members["sha256"] or set(receipt["requests"]) != set(members["keys"]):
        raise ValueError("Sol dispatch receipt does not match its batch")
    return receipt["requests"]


@lru_cache(maxsize=8192)
def recorded_batch_effort(directory, request_sha256):
    """Bind the effort to the original request, including for older cohort markers."""
    ticket = json.loads((directory / "ticket.json").read_bytes())
    if ticket["request_sha256"] != request_sha256 or digest(ticket["request"]) != request_sha256:
        raise ValueError("Archived Sol request does not match its cohort")
    return ticket["request"]["reasoning"]["effort"]


def observer_result(directory, marker):
    """Verify that the result owns the same Sol request as the all-arrival row."""
    result = json.loads((directory / "result.json").read_text())
    if marker.get("source") == "online":
        matching_judge_spec(
            {key: marker[key] for key in ("key", "request_sha256", "source")},
            json.loads((directory / "route.json").read_text()),
        )
        spec = json.loads((directory / "input.json").read_text())
        request = sol_request(
            spec["model"],
            spec["rubric"],
            spec["payload"],
            spec["budget"],
            spec.get("reasoning_effort", SOL_LEGACY_EFFORT),
        )
        if spec["role"] != "sol" or not spec.get("completed_only") or digest(request) != marker["request_sha256"]:
            raise ValueError("Online Sol result did not grade the tracked request")
        effort = request["reasoning"]["effort"]
    elif result["request_sha256"] != marker["request_sha256"]:
        raise ValueError("Observer/cohort request identity mismatch")
    elif {"batch_folder", "effective_request_sha256", "effective_reasoning_effort"} & result.keys():
        name = result["batch_folder"]
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("Invalid Sol dispatch batch folder")
        binding = dispatch_bindings(directory.parents[1] / "sol-batch" / "batches" / name)[marker["key"]]
        fields = ("request_sha256", "effective_request_sha256", "effective_reasoning_effort")
        if any(result[field] != binding[field] for field in fields):
            raise ValueError("Sol result does not match the recorded dispatch")
        effort = binding["effective_reasoning_effort"]
    else:
        effort = recorded_batch_effort(directory, marker["request_sha256"])
        if marker.get("reasoning_effort", effort) != effort:
            raise ValueError("Cohort effort does not match the archived Sol request")
    result["effective_reasoning_effort"] = effort
    return result


def secondary_qwen_result(root, marker, secondary):
    from .secondary_judge import COMPLETE, FAILURE, SPOOL, TICKET

    key = marker["key"]
    if marker.get("source") != "online" or hashlib.sha256(secondary["journal_id"].encode()).hexdigest() != key:
        raise ValueError("Secondary Qwen does not identify the online Sol rollout")
    directory = root / key / "qwen"
    result = directory / "result.json"
    if result.exists():
        ticket = json.loads((directory / TICKET).read_text())
        spec = json.loads((directory / "input.json").read_text())
        if (
            ticket["key"] != key
            or spec["role"] != "qwen"
            or hashlib.sha256(spec["payload"].encode()).hexdigest() != ticket["payload_sha256"]
        ):
            raise ValueError("Secondary Qwen result did not grade the tracked proof")
        return "terminal", json.loads(result.read_text())
    if (
        (directory / FAILURE).exists()
        or (root / SPOOL / COMPLETE).exists()
        or (secondary["status"] == "enqueue_failed" and not (directory / TICKET).exists())
    ):
        return "failed", None
    return "pending", None


def _window_metrics(rows, prefix, namespaces, *, secondary=False):
    from prime_rl.orchestrator.metrics import Stat
    from prime_rl.orchestrator.proof_metrics import proof_metrics

    agg = proof_metrics(rows)
    # Group completion can span windows and efforts. A subset must not claim a
    # group pass rate from the siblings that happened to arrive or finish here.
    judges = ("sol/", "qwen/", "paired/") if secondary else ("sol/", "paired/")
    metrics = {
        f"{prefix}/proof/{k}": v
        for k, v in agg.items()
        if k.startswith(judges)
        and "complete_groups" not in k
        and ("pass@" not in k or k.split("/")[-1] in ("pass@1", "pass@1_lower", "pass@1_upper"))
    }
    for name in {k for r in rows for k in r.metrics if k.startswith(("proof_sol_", "duel_rl_sol_"))}:
        values = [r.metrics[name] for r in rows if r.metrics.get(name) is not None]
        if values:
            metrics.update(Stat(values).to_dict(f"{prefix}/metrics/{published_series(name, namespaces)}"))
    return agg.get("samples", 0), metrics


def publish_metrics(root):
    """Refresh mutable late-observer sidecars; never edit native training logs."""
    spool = root / "sol-batch"
    target = spool / "metrics"
    target.mkdir(exist_ok=True)
    cohorts = sorted((spool / "cohorts").glob("step-*.json"))
    if not cohorts:
        # Standalone evaluations have no training cohorts or learner dependencies.
        return 0

    from types import SimpleNamespace

    secondary_pending = 0
    for path in cohorts:
        output = target / path.name
        if output.exists() and json.loads(output.read_text())["complete"]:
            continue
        cohort = json.loads(path.read_text())
        rows, terminal, pending, excluded = [], 0, 0, 0
        namespaces = set()
        terminal_by_effort = defaultdict(list)
        sources = {
            source: dict(
                trajectories=0,
                terminal=0,
                resolved=0,
                accepted=0,
                terminal_unusable=0,
                api_failures=0,
                pending=0,
                excluded=0,
            )
            for source in ("online", "batch")
        }
        routed, unrouted = False, 0
        secondary_qwen = dict(trajectories=0, terminal=0, resolved=0, pending=0, failed=0)
        for row in cohort["rows"]:
            # Every row, including those without an observer marker, is read in
            # one namespace so no prior sample leaves the shared denominator.
            metrics, namespace = cohort_row_metrics(row["metrics"])
            if namespace:
                namespaces.add(namespace)
            marker = row["sol_batch"]
            effort = None
            if marker:
                source = marker.get("source", "batch")
                counts = sources[source]
                routed |= "source" in marker
                counts["trajectories"] += 1
                if "proof_sol_pending" in metrics:
                    metrics["proof_sol_pending"] = 0.0
                directory = root / marker["key"] / "sol"
                result_path = directory / "result.json"
                if result_path.exists():
                    result = observer_result(directory, marker)
                    effort = result["effective_reasoning_effort"]
                    score = result["score"]
                    valid = result["status"] == "resolved"
                    counts["terminal"] += 1
                    counts["resolved"] += valid
                    counts["accepted"] += valid and score == 1
                    counts["terminal_unusable"] += not valid
                    counts["api_failures"] += result["status"] == "transport_exhausted"
                    metrics.update(
                        proof_sol_score=score,
                        proof_sol_uncertain=float(result["verdict"] == "uncertain") if result.get("verdict") else None,
                        proof_sol_unresolved=float(not valid),
                        proof_sol_api_failure=float(result["status"] == "transport_exhausted"),
                        proof_sol_attempted_samples=result["samples"],
                    )
                    if "duel_rl_has_adversary" in metrics:
                        metrics.update(
                            duel_rl_sol_verdict_valid=float(valid),
                            duel_rl_sol_proposer_win=score if valid else None,
                        )
                        if not metrics.get("duel_rl_sol_proof_only"):
                            metrics["duel_rl_sol_adversary_win"] = (
                                1 - score if valid and metrics["duel_rl_has_adversary"] else None
                            )
                            if "duel_rl_ally_visible_turns" in metrics:
                                metrics["duel_rl_sol_ally_win"] = metrics["duel_rl_sol_proposer_win"]
                    terminal += 1
                elif (directory / "excluded.json").exists():
                    excluded += 1
                    counts["excluded"] += 1
                elif (spool / "producer-closed.json").exists() and not (
                    spool / "pending" / f"{marker['key']}.json"
                ).exists():
                    reason = (
                        "producer_stopped_before_online_result"
                        if source == "online"
                        else "producer_stopped_before_enqueue"
                    )
                    immutable_json(directory / "excluded.json", {"reason": reason})
                    excluded += 1
                    counts["excluded"] += 1
                else:
                    pending += 1
                    counts["pending"] += 1
                    if "proof_sol_pending" in metrics:
                        metrics["proof_sol_pending"] = 1.0
            else:
                unrouted += 1
            if secondary := row.get("secondary_qwen"):
                secondary_qwen["trajectories"] += 1
                state, result = secondary_qwen_result(root, marker, secondary)
                secondary_qwen[state] += 1
                if result is not None:
                    valid = result["status"] == "resolved"
                    secondary_qwen["resolved"] += valid
                    metrics.update(
                        proof_qwen_score=result["score"],
                        proof_qwen_uncertain=float(result["verdict"] == "uncertain") if result.get("verdict") else None,
                        proof_qwen_unresolved=float(not valid),
                        proof_qwen_api_failure=float(result["status"] == "transport_exhausted"),
                        proof_qwen_attempted_samples=result["samples"],
                    )
            rows.append(
                SimpleNamespace(metrics=metrics, group_id=row["group_id"], env_name=row.get("env_name"), info={})
            )
            if effort is not None:
                terminal_by_effort[effort].append(rows[-1])
        if not rows:
            continue
        samples, metrics = _window_metrics(rows, "train/agg/all", namespaces, secondary=secondary_qwen["trajectories"])
        if len(terminal_by_effort) > 1:
            for effort, graded in terminal_by_effort.items():
                prefix = f"train/agg/sol_terminal/{effort}"
                n, grading_metrics = _window_metrics(graded, prefix, namespaces)
                metrics[f"{prefix}/proof/samples"] = n
                metrics.update(grading_metrics)
        secondary_pending += secondary_qwen["pending"]
        atomic_json(
            output,
            dict(
                schema_version=1,
                step=cohort["step"],
                root=str(root),
                cohort_sha256=digest(cohort),
                **({"window_id": cohort["window_id"]} if "window_id" in cohort else {}),
                **(
                    {"training_reward_sources": cohort["training_reward_sources"]}
                    if "training_reward_sources" in cohort
                    else {}
                ),
                complete=pending == secondary_qwen["pending"] == 0,
                samples=samples,
                trajectories=len(rows),
                terminal=terminal,
                terminal_sol_results_by_effort={effort: len(graded) for effort, graded in terminal_by_effort.items()},
                pending=pending,
                excluded=excluded,
                **({"sources": sources, "unrouted": unrouted} if routed else {}),
                **({"secondary_qwen": secondary_qwen} if secondary_qwen["trajectories"] else {}),
                updated_at=time.time(),
                metrics=metrics,
            ),
        )
    return secondary_pending
