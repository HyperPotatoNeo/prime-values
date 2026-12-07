"""Canonical role metric streams for allocation-owned execution.

Standard library only and self-contained, so collectors and plotters can load
this file without Torch, vLLM or the training package.

Writer: one exclusively created JSONL file per role incarnation at
``<canonical_dir>/metrics/<role>/<incarnation>.jsonl``. Every line is a bounded
compact JSON record: identity, a stable ``event_id``, a declared step axis and
step, and an opaque metric map. Nonfinite and unsupported values are listed
under ``missing`` with a reason instead of being written as numbers. Records
reach the operating system on every write; ``fsync`` happens only at a completed
update and at close, so the tail after a machine crash may be lost or torn.

Reader: ``iter_records(logical_root)`` follows ``logical-run.json`` from the
first ancestor to the active attempt. An ancestor contributes a role's records
only through that role's explicit cut on the cut's own axis; steps are never
compared across roles, branches or axes. Everything it cannot establish is
yielded as an ``event_kind == "diagnostic"`` record, never repaired or guessed.
"""

import hashlib
import json
import math
import numbers
import os
import threading
import time
from contextvars import ContextVar
from pathlib import Path

SCHEMA_VERSION = 1
MAX_RECORD_BYTES = 1 << 20
MAX_PENDING_UPDATES = 16
OUTCOMES = ("finished", "failed", "cancelled")
ELAPSED_AXIS = "elapsed_run_seconds"
_IDENTITY = ("run_uid", "attempt_uid", "branch_id", "role", "term", "generation", "incarnation", "metric_stream_id")
_DROP = object()


PROVIDER_INIT_SECONDS = 120.0
PROVIDER_CLOSE_SECONDS = 30.0
_PROVIDER_EXPIRED = ContextVar("elastic_provider_expired", default=None)


def provider_call_expired():
    event = _PROVIDER_EXPIRED.get()
    return event is not None and event.is_set()


def provider_budget(context, limit):
    deadline = context.get("deadline")
    return limit if deadline is None else max(0.0, min(limit, deadline - time.time()))


def provider_timeout_path(context, provider, phase):
    state = Path(context.get("metric_state_dir", Path(context["canonical_dir"]) / "metrics" / context["role"]))
    return state / "provider" / context["incarnation"] / f"{provider}-{phase}-timeout.json"


def bounded_provider_call(function, *, context, provider, phase, limit, late_result=None):
    """Bound optional SDK work, without claiming its daemon or service has stopped.

    Timeout evidence is immutable. A late return never erases it or becomes a
    delivery acknowledgement. Only a separate confirmed finalization can prove
    remote delivery; process exit still requires the supervisor's group proof.
    """
    done, expired, lock, state = threading.Event(), threading.Event(), threading.Lock(), {}

    def invoke():
        token = _PROVIDER_EXPIRED.set(expired)
        try:
            try:
                outcome = (True, function())
            except BaseException as error:
                outcome = (False, error)
            with lock:
                state["outcome"] = outcome
                abandoned = expired.is_set()
            done.set()
            if abandoned and outcome[0] and late_result is not None:
                try:
                    late_result(outcome[1])
                except BaseException:
                    pass  # Cleanup is still daemon-owned and has no delivery claim.
        finally:
            _PROVIDER_EXPIRED.reset(token)

    budget = provider_budget(context, limit)
    if budget > 0:
        threading.Thread(target=invoke, name=f"elastic-provider-{provider}-{phase}", daemon=True).start()
        done.wait(budget)
    with lock:
        outcome = state.get("outcome")
        if outcome is None:
            expired.set()
    if outcome is None or (not outcome[0] and isinstance(outcome[1], TimeoutError)):
        expired.set()
        from prime_rl.utils.elastic_execution.storage import atomic_json

        atomic_json(
            provider_timeout_path(context, provider, phase),
            {
                "schema_version": 1,
                **{key: context[key] for key in ("run_uid", "attempt_uid", "role", "incarnation")},
                "provider": provider,
                "phase": phase,
                "status": "UNCERTAIN",
                "reason": "PROVIDER_TIMEOUT",
            },
            immutable=True,
        )
        if outcome is not None:
            raise outcome[1]
        raise TimeoutError(f"Optional {provider} {phase} exceeded its bounded wait")
    if not outcome[0]:
        raise outcome[1]
    return outcome[1]


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _save_json(path, data):
    """Replace one small JSON file atomically."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    with open(temporary, "w") as stream:
        json.dump(data, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _clean(value, key, missing):
    """JSON form of one metric value; anything without one is recorded in `missing` and dropped."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number):
            return number
        missing[key] = "nonfinite:" + ("nan" if number != number else "inf" if number > 0 else "-inf")
        return _DROP
    if isinstance(value, dict):
        items = ((str(name), _clean(item, f"{key}/{name}", missing)) for name, item in value.items())
        return {name: item for name, item in items if item is not _DROP}
    if isinstance(value, (list, tuple)):
        items = (_clean(item, f"{key}/{index}", missing) for index, item in enumerate(value))
        return [None if item is _DROP else item for item in items]
    missing[key] = f"unsupported:{type(value).__name__}"
    return _DROP


def _step(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Metric step must be a number, got {value!r}")
    if isinstance(value, numbers.Integral):
        return int(value)
    if not math.isfinite(value):
        raise ValueError(f"Metric step must be finite, got {value!r}")
    return float(value)


class CanonicalWriter:
    """Single writer of one role incarnation's canonical metric records."""

    def __init__(self, context: dict, *, clock=time.time):
        for key in ("run_uid", "attempt_uid", "branch_id", "role", "incarnation", "metric_stream_id", "metric_axis"):
            if not isinstance(context.get(key), str) or not context[key]:
                raise ValueError(f"Elastic metrics context lacks {key}")
        for key in ("term", "generation"):
            if type(context.get(key)) is not int or context[key] < 0:
                raise ValueError(f"Elastic metrics context has an invalid {key}")
        for key in ("role", "incarnation"):
            if context[key] in (".", "..") or any(part in context[key] for part in ("/", "\\", "\x00")):
                raise ValueError(f"Elastic metrics {key} is not a safe file name")
        if not isinstance(context.get("canonical_dir"), str) or not Path(context["canonical_dir"]).is_absolute():
            raise ValueError("Elastic metrics context lacks an absolute canonical_dir")
        # Run and attempt origins are UTC epoch seconds from the owner; an absent origin leaves the
        # elapsed fields null, never zero.
        self.origins = {}
        for name in ("run", "attempt"):
            origin = context.get(f"{name}_origin_epoch")
            if origin is not None and (type(origin) not in (int, float) or not math.isfinite(origin)):
                raise ValueError(f"Elastic metrics context has an invalid {name}_origin_epoch")
            self.origins[name] = origin
        # Which population this writer's native counters cover (for example one trainer rank of a
        # given world size). Counters are recorded raw; without a declared scope it is unknown.
        scope = context.get("metric_scope")
        if scope is not None and not isinstance(scope, dict):
            raise ValueError("Elastic metrics context has an invalid metric_scope")
        self.set_metric_scope({"population": "unknown"} if scope is None else scope)
        self.context = context
        self.identity = {key: context[key] for key in _IDENTITY}
        self.axis = context["metric_axis"]
        self._clock = clock
        directory = Path(context["canonical_dir"]) / "metrics" / context["role"]
        directory.mkdir(parents=True, exist_ok=True)
        self.resumed = any(directory.glob("*.jsonl"))
        self.path = directory / f"{context['incarnation']}.jsonl"
        # O_EXCL: a second writer for this incarnation fails instead of interleaving lines.
        self._descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)
        _fsync_directory(directory)
        self._pending: dict = {}
        self._sequence = 0
        self._lock = threading.RLock()
        self.closed = False

    def set_metric_scope(self, scope):
        """The producer declares native metric populations; the monitor derives none."""
        if not isinstance(scope, dict):
            raise ValueError("Metric scope must be a producer-declared mapping")
        cleaned = _clean(scope, "metric_scope", {})
        if len(json.dumps(cleaned).encode()) > 4096:
            raise ValueError("Producer metric scope exceeds its finite metadata bound")
        self.scope = cleaned

    def record(
        self, metrics, *, step, axis=None, kind="sample", event_id=None, detail=None, sync=False, comparable=None
    ) -> str:
        """Append one record on `axis` (the role's declared axis by default) and return its event ID.

        `metrics` stays the producer's native map under `metric_scope`. `comparable` holds only
        quantities the producer states are comparable across layouts; nothing is derived here.
        """
        missing: dict = {}
        cleaned = _clean(dict(metrics), "", missing)
        with self._lock:
            return self._append(cleaned, missing, step, axis, kind, event_id, detail, sync, comparable)

    def _append(self, cleaned, missing, step, axis, kind, event_id, detail, sync, comparable):
        if self.closed:
            raise ValueError(f"Canonical metric stream is closed: {self.path}")
        if event_id is None:
            event_id = f"{kind}/{self.identity['role']}/{self.identity['incarnation']}/{self._sequence}"
        observed = self._clock()
        record = {
            "schema_version": SCHEMA_VERSION,
            "event_id": event_id,
            "event_kind": kind,
            **self.identity,
            "step_axis": self.axis if axis is None else axis,
            "step": None if step is None else _step(step),
            # The writer host's UTC clock. Skew between hosts is unknown, so elapsed values are
            # neither clamped nor corrected.
            "observed_at": observed,
            "clock": "utc_epoch_skew_unknown",
            "elapsed_run_seconds": self.elapsed("run", observed),
            "attempt_elapsed_seconds": self.elapsed("attempt", observed),
            "metric_scope": self.scope,
            "metrics": cleaned,
        }
        if comparable is not None:
            record["comparable"] = _clean(dict(comparable), "comparable", missing)
        if missing:
            record["missing"] = {key.lstrip("/"): reason for key, reason in missing.items()}
        if detail is not None:
            record["detail"] = _clean(detail, "detail", {})
        line = self._encode(record)
        if len(line) > MAX_RECORD_BYTES:
            record["metrics"] = {}
            record["missing"] = {"*": f"oversize:{len(line)}"}
            record.pop("detail", None)
            record.pop("comparable", None)
            line = self._encode(record)
        if len(line) > MAX_RECORD_BYTES:
            raise ValueError("Canonical metric identity/scope exceeds its record bound")
        remaining = memoryview(line)
        while remaining:
            written = os.write(self._descriptor, remaining)
            if written <= 0:
                raise OSError("Canonical metric write made no progress")
            remaining = remaining[written:]
        self._sequence += 1
        if sync:
            os.fsync(self._descriptor)
        return event_id

    def elapsed(self, origin: str, at: float) -> float | None:
        """Seconds from the run or attempt origin to `at`; None when that origin is unknown."""
        return None if self.origins[origin] is None else at - self.origins[origin]

    @staticmethod
    def _encode(record):
        return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()

    def fragment(self, metrics, step) -> None:
        """Hold one fragment of an update in memory until `complete_update` commits its step."""
        with self._lock:
            if self.closed:
                raise ValueError(f"Canonical metric stream is closed: {self.path}")
            step = _step(step)
            self._pending.setdefault(step, {}).update(metrics)
            while len(self._pending) > MAX_PENDING_UPDATES:
                self._abandon(next(iter(self._pending)))

    def _abandon(self, step):
        self.record(self._pending.pop(step), step=step, kind="diagnostic", detail={"reason": "incomplete_update"})

    def complete_update(self, step, comparable=None) -> str:
        """Commit the fragments of one completed update as a single durable row.

        The fragments are this writer's native values (per-rank counters included). The trainer
        owner may pass `comparable`: denominators it states are global across layouts.
        """
        with self._lock:
            step = _step(step)
            metrics = self._pending.pop(step, None)
            for earlier in [pending for pending in self._pending if pending < step]:
                self._abandon(earlier)
            if metrics is None:
                return self.record(
                    {}, step=step, kind="diagnostic", detail={"reason": "update_without_metrics"}, sync=True
                )
            identity = self.identity
            event_id = f"update/{identity['role']}/{self.axis}/{step}/t{identity['term']}g{identity['generation']}"
            return self.record(metrics, step=step, kind="update", event_id=event_id, sync=True, comparable=comparable)

    def close(self, *, terminal: bool = False, outcome: str | None = None) -> None:
        """Flush and release the stream.

        A stop or park has no outcome. A terminal close must state the truthful one of
        `OUTCOMES`; a stream with no close record at all is pending, not finished.
        """
        if terminal != (outcome is not None) or (terminal and outcome not in OUTCOMES):
            raise ValueError(f"A terminal close states one of {OUTCOMES}; a stop or park states none")
        with self._lock:
            if self.closed:
                return
            failed = True
            try:
                for step in list(self._pending):
                    self._abandon(step)
                detail = {"terminal": True, "outcome": outcome} if terminal else {"terminal": False}
                self.record({}, step=None, kind="close", detail=detail, sync=True)
                failed = False
            finally:
                self.closed = True
                try:
                    os.close(self._descriptor)
                except OSError:
                    if not failed:
                        raise


def record_transition(writer: CanonicalWriter, name: str, *, started_at, ended_at=None, detail=None) -> str:
    """Owner diagnostic for a startup, reshape, warmup or failure interval; never a training row.

    Times are UTC epoch seconds. The event sits on the elapsed-run axis at the interval's end, or
    at its start while `ended_at` is still unknown; its step is null when the run origin is unknown.
    """
    at = started_at if ended_at is None else ended_at
    body = {
        **(detail or {}),
        "reason": "transition",
        "name": name,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_seconds": None if ended_at is None else ended_at - started_at,
    }
    return writer.record(
        {}, step=writer.elapsed("run", at), axis=ELAPSED_AXIS, kind="diagnostic", detail=body, sync=True
    )


class AxisBindings:
    """Persisted first-emission binding of each provider metric name to one step axis.

    A name already bound to another axis keeps its series; the newcomer gets the
    reversible name ``metrics/<axis>/<key>``. User keys inside that reserved
    namespace are published under ``metrics/~/<key>``. A custom axis's own step
    field takes a name in the same space (see `field`).
    """

    def __init__(self, path):
        self.path = Path(path)
        self.bound = json.loads(self.path.read_text()) if self.path.exists() else {}
        self._names = {(e["key"], e["axis"]): name for name, e in self.bound.items() if not e.get("step_field")}
        self._fields = {e["axis"]: name for name, e in self.bound.items() if e.get("step_field")}
        self._dirty = False

    def field(self, axis: str) -> str:
        """Name of the step field a custom axis is published under, held like a metric name.

        First emission wins here too: a metric key that already holds the axis name keeps its
        series and the field becomes ``metrics/~axis/<axis>``; a later key of that name is renamed.
        """
        name = self._fields.get(axis)
        if name is None:
            reserved = axis in ("step", "_timestamp") or axis.startswith("metrics/") or axis in self.bound
            name = f"metrics/~axis/{axis}" if reserved else axis
            self.bound[name] = {"key": axis, "axis": axis, "step_field": True}
            self._fields[axis], self._dirty = name, True
        return name

    def bind(self, key: str, axis: str) -> str:
        name = self._names.get((key, axis))
        if name is None:
            name = f"metrics/~/{key}" if key.startswith("metrics/") else key
            entry = {"key": key, "axis": axis}
            if name in self.bound:
                entry["collides_with_axis"] = self.bound[name]["axis"]
                name = f"metrics/{axis}/{key}"
            self.bound[name], self._names[key, axis], self._dirty = entry, name, True
        return name

    def save(self) -> None:
        """Persist new bindings before they are published, so a restart cannot rebind them."""
        if self._dirty:
            _save_json(self.path, self.bound)
            self._dirty = False


class CanonicalMonitor:
    """Canonical-first wrapper around the configured providers, including the no-op one.

    Canonical write errors propagate. Provider errors are counted and reported
    through `warn`; they never reach the caller or the canonical stream.
    """

    def __init__(self, inner, writer: CanonicalWriter, *, warn=None):
        self.inner = inner
        self.writer = writer
        self.combine_updates = writer.identity["role"] == "trainer"
        self.provider_failures = 0
        self.last_provider_failure: str | None = None
        self.unsupported_axes: dict = {}
        self._warn = warn

    @property
    def history(self):
        return self.inner.history

    def _provider(self, target, name, *args, bounded=False, **kwargs):
        try:
            function = lambda: getattr(target, name)(*args, **kwargs)
            if bounded:
                return bounded_provider_call(
                    function,
                    context=self.writer.context,
                    provider=type(target).__name__,
                    phase=name,
                    limit=PROVIDER_CLOSE_SECONDS,
                )
            return function()
        except Exception as error:
            self.provider_failures += 1
            self.last_provider_failure = f"{type(target).__name__}.{name}: {error!r}"
            if self._warn is not None:
                self._warn(f"Metric provider call failed ({self.last_provider_failure})")

    def _providers(self):
        return getattr(self.inner, "monitors", [self.inner])

    def log(self, metrics, step) -> None:
        self.log_filtered(metrics, step, provider_filter=lambda metrics: metrics)

    def log_filtered(self, metrics, step, provider_filter) -> None:
        """Canonical keeps the producer's raw metrics; providers receive only its filtered view."""
        if self.combine_updates:
            self.writer.fragment(metrics, step)
        else:
            self.writer.record(metrics, step=step)
        self._provider(self.inner, "log", provider_filter(metrics), step=step)

    def set_metric_scope(self, scope):
        self.writer.set_metric_scope(scope)

    def bind_metrics(self, keys, *, axis):
        """Declare an optional provider's metric axes before concurrent emission."""
        for provider in self._providers():
            if hasattr(provider, "bind_metrics"):
                self._provider(provider, "bind_metrics", keys, axis=axis)

    def complete_update(self, step, comparable=None) -> str:
        """Commit the trainer fragments logged for `step` as one canonical completed-update row."""
        return self.writer.complete_update(step, comparable)

    def log_event(self, metrics, *, axis, step, kind="sample", detail=None) -> None:
        """Record on an explicit axis (periodic samples, evaluation cohorts, diagnostics).

        A provider that cannot publish on an explicit axis does not receive these metrics. That
        gap is written once per provider and axis as a canonical diagnostic and counted; the
        metrics are never rerouted onto the provider's ordinary step axis.
        """
        self.writer.record(metrics, step=step, axis=axis, kind=kind, detail=detail)
        if kind == "diagnostic" or not metrics:
            return
        for provider in self._providers():
            name = type(provider).__name__
            if hasattr(provider, "log_event"):
                self._provider(provider, "log_event", metrics, axis=axis, step=step)
            elif name != "NoOpMonitor":
                self.unsupported_axes[name, axis] = self.unsupported_axes.get((name, axis), 0) + 1
                if self.unsupported_axes[name, axis] == 1:
                    gap = {"reason": "provider_axis_unsupported", "provider": name, "axis": axis}
                    self.writer.record({}, step=None, axis=axis, kind="diagnostic", detail=gap)
                    if self._warn is not None:
                        self._warn(f"{name} cannot publish metrics on axis {axis!r}; they are canonical only")

    def log_samples(self, rollouts, step) -> None:
        self._provider(self.inner, "log_samples", rollouts=rollouts, step=step)

    def log_eval_samples(self, rollouts, env_name, step) -> None:
        self._provider(self.inner, "log_eval_samples", rollouts=rollouts, env_name=env_name, step=step)

    def log_distributions(self, distributions, step) -> None:
        self._provider(self.inner, "log_distributions", distributions=distributions, step=step)

    def save_final_summary(self, filename: str = "final_summary.json") -> None:
        self._provider(self.inner, "save_final_summary", filename=filename)

    def close(self, terminal: bool = False, outcome: str | None = None) -> None:
        """Stop or park by default. `terminal=True, outcome=...` is the stable owner's truthful end."""
        if self.writer.closed:
            return
        self.writer.close(terminal=terminal, outcome=outcome)
        for provider in self._providers():
            if getattr(provider, "supports_terminal_close", False):
                self._provider(provider, "close", bounded=True, terminal=terminal, outcome=outcome)
            else:
                self._provider(provider, "close", bounded=True)


def _diagnostic(reason, **detail):
    return {"event_kind": "diagnostic", "source": "reader", "reason": reason, "detail": detail}


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def _finite_number(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def iter_stream(path, *, stop_at=None):
    """Yield the records of one stream file in order, with a diagnostic for each unreadable line.

    A final line without its newline is a torn tail: reported, never parsed, and
    the valid records before it are unaffected. `stop_at` pins an append-only
    file prefix while the offline reader takes its snapshot.
    """
    with open(path, "rb") as stream:

        def read_line(limit):
            if stop_at is not None:
                limit = min(limit, max(0, stop_at - stream.tell()))
            return stream.readline(limit)

        number = 0
        while line := read_line(MAX_RECORD_BYTES + 1):
            number += 1
            if not line.endswith(b"\n"):
                if len(line) <= MAX_RECORD_BYTES:
                    yield _diagnostic("truncated_tail", file=str(path), line=number, bytes=len(line))
                    return
                while (rest := read_line(MAX_RECORD_BYTES)) and not rest.endswith(b"\n"):
                    pass
                yield _diagnostic("oversize_record", file=str(path), line=number)
                continue
            try:
                record = json.loads(line, parse_constant=_reject_constant, parse_float=_finite_float)
                if (
                    not isinstance(record, dict)
                    or "source" in record
                    or record.get("schema_version") != SCHEMA_VERSION
                    or not isinstance(record.get("event_id"), str)
                    or not isinstance(record.get("event_kind"), str)
                    or not isinstance(record.get("metrics"), dict)
                    or any(
                        not isinstance(record.get(key), str) or not record[key]
                        for key in _IDENTITY
                        if key not in ("term", "generation")
                    )
                    or any(type(record.get(key)) is not int or record[key] < 0 for key in ("term", "generation"))
                    or not isinstance(record.get("step_axis"), str)
                    or not _finite_number(record.get("observed_at"))
                    or record.get("step") is not None
                    and not _finite_number(record["step"])
                ):
                    raise ValueError("not a canonical metric record")
            except ValueError as error:
                yield _diagnostic("corrupt_record", file=str(path), line=number, error=str(error))
                continue
            yield record


def _load_receipt(root):
    path = root / "logical-run.json"
    if path.stat().st_size > MAX_RECORD_BYTES:
        raise ValueError("logical-run.json exceeds the receipt bound")
    receipt = json.loads(path.read_bytes(), parse_constant=_reject_constant, parse_float=_finite_float)
    if not isinstance(receipt, dict) or receipt.get("schema_version") != 1:
        raise ValueError("Unsupported logical-run.json schema")
    attempts = receipt.get("attempts")
    if not isinstance(receipt.get("run_uid"), str) or not isinstance(attempts, dict):
        raise ValueError("logical-run.json lacks run_uid or attempts")
    chain, uid = [], receipt.get("active_attempt")
    while uid is not None:
        attempt = attempts.get(uid)
        if not isinstance(attempt, dict) or uid in chain:
            raise ValueError(f"logical-run.json has an unknown or cyclic attempt: {uid!r}")
        relative = attempt.get("root")
        if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(f"Attempt {uid!r} needs a relative root inside the logical run")
        if not isinstance(attempt.get("branch_id"), str):
            raise ValueError(f"Attempt {uid!r} lacks branch_id")
        # A row is one execution branch of a physical attempt. Branch 0 rows are keyed by the
        # attempt UID (attempt_uid implied); an in-attempt branch row is keyed by its branch_id.
        physical = attempt.get("attempt_uid", uid)
        if not isinstance(physical, str) or (physical != uid and attempt["branch_id"] != uid):
            raise ValueError(f"Lineage row {uid!r} must be keyed by its attempt or its branch_id")
        chain.append(uid)
        uid = attempt.get("parent")
    if not chain:
        raise ValueError("logical-run.json lacks active_attempt")
    return receipt, chain[::-1]


def _cuts(attempt):
    """Valid explicit cuts {role: (axis, step)} of an attempt from its parent; anything else is unknown."""
    cuts = attempt.get("parent_role_cuts")
    known = {}
    for role, cut in cuts.items() if isinstance(cuts, dict) else ():
        if isinstance(cut, dict) and isinstance(cut.get("axis"), str) and type(cut.get("step")) is int:
            known[role] = (cut["axis"], cut["step"])
    return known


def _first(path):
    """Ordering key of a stream file: its writer's term, generation and first observation."""
    for record in iter_stream(path):
        if record.get("source") != "reader":
            return (record.get("term", 0), record.get("generation", 0), record.get("observed_at", 0.0), path.name)
    return (math.inf, math.inf, math.inf, path.name)


def _uncommitted(record, generations):
    """Why a completed-update row is not committed history under the attempt's generation ranges."""
    if generations is None:
        return None
    entry = generations.get(str(record.get("generation")))
    if (
        not isinstance(entry, dict)
        or entry.get("status") not in ("ACTIVATING", "COMMITTED", "FAILED")
        or type(entry.get("start_step")) is not int
        or type(entry.get("end_step")) not in (int, type(None))
    ):
        return "generation_unknown"
    if entry["status"] != "COMMITTED":
        return f"generation_{entry['status'].lower()}"
    step, end = record.get("step"), entry["end_step"]
    if type(step) is not int or step < entry["start_step"] or (end is not None and step > end):
        return "outside_generation_range"
    return None


def _owned(record, run_uid, attempt_uid, branch_id, role):
    """The record belongs to this stream; ``branch_id`` None accepts any branch of the attempt."""
    return (record.get("run_uid"), record.get("attempt_uid"), record.get("role")) == (run_uid, attempt_uid, role) and (
        branch_id is None or record.get("branch_id") == branch_id
    )


def _skip_row(db, reason, axis=None, generation=None):
    db.execute(
        "INSERT INTO skipped VALUES (?, 1) ON CONFLICT(key) DO UPDATE SET count=count+1",
        (json.dumps((reason, axis, generation)),),
    )


def _index_role(db, files, generations, *, run_uid, attempt_uid, branch_id, role):
    """Index the frozen JSONL prefixes on disk before choosing any winner."""
    db.execute("PRAGMA temp_store=FILE")
    db.execute(
        "CREATE TABLE events(id BLOB, digest BLOB, file INTEGER, coordinate TEXT, writer TEXT, epoch TEXT, display_step TEXT, record TEXT)"
    )
    db.execute("CREATE TABLE skipped(key TEXT PRIMARY KEY, count INTEGER) WITHOUT ROWID")
    ends = [path.stat().st_size for path in files]
    for file, (path, end) in enumerate(zip(files, ends, strict=True)):
        for record in iter_stream(path, stop_at=end):
            if record.get("source") == "reader":
                db.execute("INSERT INTO events(record) VALUES (?)", (json.dumps(record),))
                continue
            if not _owned(record, run_uid, attempt_uid, branch_id, role):
                _skip_row(db, "foreign_record")
                continue
            kind, step = record["event_kind"], record.get("step")
            coordinate = writer = epoch = display_step = None
            if (
                type(step) in (int, float)
                and kind not in ("diagnostic", "close")
                and (kind != "update" or _uncommitted(record, generations) is None)
            ):
                # Python's step keys compare 1.0 == 1; avoid SQLite's 64-bit integer coercion.
                number = int(step) if isinstance(step, float) and step.is_integer() else step
                coordinate = json.dumps((record["step_axis"], number))
                display_step = json.dumps(step) if type(number) != type(step) else None
                writer = json.dumps(record["incarnation"])
                if kind == "update":
                    epoch = json.dumps((record["term"], record["generation"]))
            digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).digest()
            db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record["event_id"].encode("utf-8", "surrogatepass"),
                    digest,
                    file,
                    coordinate,
                    writer,
                    epoch,
                    display_step,
                    json.dumps(record, separators=(",", ":")),
                ),
            )
    db.executescript("""
        CREATE INDEX by_event ON events(id);
        CREATE INDEX by_coordinate ON events(coordinate) WHERE coordinate IS NOT NULL;
        CREATE TABLE ids(first INTEGER PRIMARY KEY, id BLOB, conflict INTEGER);
        INSERT INTO ids SELECT min(rowid), id, min(digest) != max(digest)
            FROM events WHERE id IS NOT NULL GROUP BY id;
        CREATE TABLE conflicts AS SELECT coordinate,
                CASE WHEN count(DISTINCT epoch) > 1 THEN min(CASE WHEN epoch IS NOT NULL THEN rowid END)
                     ELSE min(rowid) END AS first, count(DISTINCT writer) > 1 AS writers,
                count(DISTINCT epoch) > 1 AS epochs
            FROM events WHERE coordinate IS NOT NULL GROUP BY coordinate HAVING writers OR epochs;
        CREATE UNIQUE INDEX by_conflict ON conflicts(coordinate);
    """)


def _index_diagnostics(db, files, where):
    for (event,) in db.execute("SELECT id FROM ids WHERE conflict ORDER BY id"):
        paths = db.execute("SELECT DISTINCT file FROM events WHERE id=?", (event,))
        yield _diagnostic(
            "conflicting_event_id",
            event_id=event.decode("utf-8", "surrogatepass"),
            files=sorted(str(files[i]) for (i,) in paths),
            **where,
        )

    def tuple_order(key, display=None):
        parts = json.loads(key)
        if display is not None:
            parts[-1] = json.loads(display)
        return repr(tuple(parts)).encode("utf-8", "surrogatepass")

    db.create_function("tuple_order", -1, tuple_order)
    for coordinate, epochs, display in db.execute("""
        SELECT c.coordinate, c.epochs, e.display_step FROM conflicts c JOIN events e ON e.rowid=c.first
        ORDER BY c.epochs, tuple_order(c.coordinate, e.display_step)
    """):
        axis, step = json.loads(coordinate)
        if display is not None:
            step = json.loads(display)
        if epochs:
            order = db.execute(
                "SELECT DISTINCT epoch FROM events WHERE coordinate=? AND epoch IS NOT NULL", (coordinate,)
            )
            detail = {"term_generations": sorted(tuple(json.loads(entry)) for (entry,) in order)}
            reason = "ambiguous_update_generation"
        else:
            order = db.execute("SELECT DISTINCT writer FROM events WHERE coordinate=?", (coordinate,))
            detail = {"incarnations": sorted(json.loads(entry) for (entry,) in order)}
            reason = "ambiguous_writer_step"
        yield _diagnostic(reason, axis=axis, step=step, **detail, **where)


def _iter_role(run_uid, uid, branch_id, role, files, lower, upper, generations, label=None):
    """Records of one role in one attempt, bounded by the cut into it and, for an ancestor, the cut out of it.

    Completed-update rows are kept only from a COMMITTED generation inside its explicit step range.
    Without a generation map, a step written by several generations has no selectable owner.
    """
    import sqlite3
    from contextlib import closing

    where = {"attempt_uid": uid, "role": role, **({} if branch_id == uid else {"branch_id": branch_id})}
    # An allocation stream spans every branch of its physical attempt: a writer restarted during a
    # later branch may stamp that branch, and its records are still this attempt's resource history.
    match = None if label == "allocation" else branch_id
    files = sorted(files, key=_first)
    # An empty SQLite filename is a private temporary database deleted on close, including
    # generator.close() and errors. Only the offline reader creates it.
    with closing(sqlite3.connect("", check_same_thread=False)) as db:
        _index_role(db, files, generations, run_uid=run_uid, attempt_uid=uid, branch_id=match, role=role)
        yield from _index_diagnostics(db, files, where)
        yield from _indexed_rows(db, role, lower, upper, generations, label, where)


def _indexed_rows(db, role, lower, upper, generations, label, where):
    # Emit from the same snapshot used for conflicts. A truncation, replacement or append
    # after the pre-scan cannot substitute a different row for a previously verified winner.
    rows = db.execute("""
        SELECT e.record, c.writers FROM events e LEFT JOIN ids i ON i.first=e.rowid
        LEFT JOIN conflicts c ON c.coordinate=e.coordinate
        WHERE e.id IS NULL OR i.conflict=0 ORDER BY e.rowid
    """)
    for encoded, writer_conflict in rows:
        record = json.loads(encoded)
        if record.get("source") == "reader":
            record["detail"].update(where)
            yield record
            continue
        kind, axis, step = record["event_kind"], record.get("step_axis"), record.get("step")
        if kind in ("diagnostic", "close"):
            yield {**record, "lineage": label or ("active" if upper is None else "ancestor")}
            continue
        reason, generation = None, None
        if type(step) not in (int, float):
            reason = "record_without_step"
        elif kind == "update" and (reason := _uncommitted(record, generations)) is not None:
            generation = record.get("generation")
        elif writer_conflict:
            continue  # Reported once per step before any row.
        elif role in lower and lower[role][0] == axis and step <= lower[role][1]:
            reason = "at_or_before_parent_cut"
        elif upper is not None and (role not in upper or upper[role][0] != axis):
            reason = "ancestor_without_cut"
        elif upper is not None and step > upper[role][1]:
            reason = "superseded_after_cut"
        if reason == "ancestor_without_cut":
            yield {
                **record,
                "event_kind": "diagnostic",
                "lineage": "ancestor_unqualified",
                "original_event_kind": kind,
                "reader_reason": reason,
            }
        if reason is not None:
            _skip_row(db, reason, axis, generation)
            continue
        yield {**record, "lineage": label or ("active" if upper is None else "ancestor")}
    for key, count in db.execute("SELECT key, count FROM skipped ORDER BY tuple_order(key)"):
        reason, axis, generation = json.loads(key)
        extra = {} if generation is None else {"generation": generation}
        yield _diagnostic(reason, axis=axis, records=count, **extra, **where)


def iter_records(logical_root):
    """Stream the active branch of a logical run: ancestor prefixes through explicit cuts, then the active attempt.

    Yields canonical records with an added ``lineage`` (``ancestor`` or
    ``active``) and reader diagnostics (``source == "reader"``). Not yielded,
    and reported as diagnostics instead: ancestor records of a role or axis
    without an explicit cut, records after a cut, completed-update rows from a
    generation that the attempt's ``generations`` map does not mark COMMITTED
    for that step, and update steps with more than one possible owner. SQLite spools
    one role at a time to private temporary storage. Provide local disk for its JSONL
    payload plus indexes (about 1.5 times the input bytes in the reference fixture).
    """
    root = Path(logical_root)
    receipt, chain = _load_receipt(root)
    attempts = receipt["attempts"]
    # Every edge to the active attempt must retain this role on the same axis.
    # A later critic reset breaks all earlier history, even if an intermediate
    # attempt restored that critic. A later rollback also limits earlier cuts.
    uppers, effective = {}, None
    for uid in reversed(chain):
        uppers[uid] = effective
        cuts = _cuts(attempts[uid])
        effective = (
            cuts
            if effective is None
            else {
                role: (axis, min(step, effective[role][1]))
                for role, (axis, step) in cuts.items()
                if role in effective and effective[role][0] == axis
            }
        )

    def physical_of(uid):
        return attempts[uid].get("attempt_uid", uid)

    # A descriptor row may declare roles whose stream belongs to the physical allocation lifetime
    # (the Owner writes one stream per physical attempt, in branch 0's directory, across every
    # in-attempt branch). Declared roles are emitted once per physical attempt with no cut or
    # generation filter, labelled "allocation", so resource cost is never rolled back. Rows
    # without a declaration (every legacy descriptor) are read exactly as before.
    allocation = {}
    for uid in chain:
        declared = attempts[uid].get("allocation_roles", [])
        if not isinstance(declared, list) or any(not isinstance(role, str) for role in declared):
            raise ValueError(f"Lineage row {uid!r} has invalid allocation_roles")
        allocation.setdefault(physical_of(uid), set()).update(declared)
    for uid in chain:
        lower = _cuts(attempts[uid])
        upper = uppers[uid]
        branch_zero = physical_of(uid) == uid
        generations = attempts[uid].get("generations")
        generations = generations if isinstance(generations, dict) else None
        directory = root / attempts[uid]["root"] / "canonical" / "metrics"
        roles = sorted(path for path in directory.iterdir() if path.is_dir()) if directory.is_dir() else []
        physical = attempts[uid].get("attempt_uid", uid)
        if not roles:
            branch = attempts[uid]["branch_id"]
            yield _diagnostic(
                "missing_metrics",
                attempt_uid=physical,
                **({} if branch == physical else {"branch_id": branch}),
                directory=str(directory),
            )
        for role in roles:
            scoped = role.name in allocation[physical]
            if scoped and not branch_zero:
                continue  # an allocation stream is read once, from the physical attempt's branch-0 directory
            yield from _iter_role(
                receipt["run_uid"],
                physical,
                attempts[uid]["branch_id"],
                role.name,
                role.glob("*.jsonl"),
                {} if scoped else lower,
                None if scoped else upper,
                None if scoped else generations,
                label="allocation" if scoped else None,
            )
