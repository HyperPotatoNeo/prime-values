"""Canonical metric stream, logical-run reader and collector-hook checks; Python 3.12 unittest, no training stack."""

import ast
import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

COMPONENT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(COMPONENT / "src"))

from prime_rl.utils.elastic_execution import metrics as canonical_metrics  # noqa: E402
from prime_rl.utils.elastic_execution.metrics import (  # noqa: E402
    AxisBindings,
    CanonicalMonitor,
    CanonicalWriter,
    iter_records,
    record_transition,
)

AXES = {"trainer": "policy_update", "orchestrator": "shipping_step", "value_trainer": "value_update"}


class Provider:
    """A configured provider: keeps the ordinary history and remembers every call it received."""

    def __init__(self, fail=False):
        self.history, self.calls, self.fail = [], [], fail

    def log(self, metrics, step):
        if self.fail:
            raise ConnectionError("provider offline")
        self.history.append(metrics)
        self.calls.append(("log", metrics, step))

    def log_event(self, metrics, *, axis, step):
        self.calls.append(("log_event", metrics, axis, step))

    def log_eval_samples(self, rollouts, env_name, step):
        self.calls.append(("log_eval_samples", env_name, step))

    def close(self):
        self.calls.append(("close",))


class LogicalRun(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.attempts = {}

    def attempt(self, uid, parent=None, cuts=None, resume_step=None, generations=None):
        self.attempts[uid] = {
            "root": f"attempts/{uid}",
            "parent": parent,
            "branch_id": uid,
            "resume_step": resume_step,
            "parent_role_cuts": cuts or {},
            **({} if generations is None else {"generations": generations}),
        }
        receipt = {"schema_version": 1, "run_uid": "run", "active_attempt": uid, "attempts": self.attempts}
        (self.root / "logical-run.json").write_text(json.dumps(receipt))

    def writer(self, role, attempt="A", generation=0, incarnation=None, origins=True):
        context = {
            "run_uid": "run",
            "attempt_uid": attempt,
            "branch_id": attempt,
            "role": role,
            "term": 1,
            "generation": generation,
            "incarnation": incarnation or f"{role}-{attempt}-g{generation}",
            "canonical_dir": str(self.root / "attempts" / attempt / "canonical"),
            "metric_stream_id": f"run-{attempt}-{role}",
            "wandb_run_id": f"wandb-{attempt}-{role}",
            "metric_axis": AXES[role],
            "metric_state_dir": str(self.root / "attempts" / attempt / "metric-state" / role),
            **({"run_origin_epoch": 400.0, "attempt_origin_epoch": 900.0} if origins else {}),
        }
        return CanonicalWriter(context, clock=lambda: 1000.0)

    def read(self):
        rows, diagnostics = [], []
        for record in iter_records(self.root):
            (diagnostics if record.get("source") == "reader" else rows).append(record)
        return rows, [(d["reason"], d["detail"]) for d in diagnostics]

    def steps(self, rows, role, kind):
        return [(r["step_axis"], r["step"]) for r in rows if r["role"] == role and r["event_kind"] == kind]


class CanonicalStreamTests(LogicalRun):
    def test_optional_provider_close_is_bounded_after_canonical_fsync_and_timeout_survives_late_return(self):
        self.attempt("A")
        writer = self.writer("orchestrator")
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()

        class SlowProvider(Provider):
            def close(self):
                assert writer.closed
                assert list(canonical_metrics.iter_stream(writer.path))[-1]["event_kind"] == "close"
                entered.set()
                release.wait(2)
                finished.set()

        monitor = CanonicalMonitor(SlowProvider(), writer)
        try:
            with patch.object(canonical_metrics, "PROVIDER_CLOSE_SECONDS", 0.02):
                monitor.close()
            assert entered.is_set() and not finished.is_set()
            assert monitor.provider_failures == 1
            receipt = canonical_metrics.provider_timeout_path(writer.context, "SlowProvider", "close")
            original = receipt.read_bytes()
            assert json.loads(original)["status"] == "UNCERTAIN"
            with self.assertRaisesRegex(ValueError, "closed"):
                monitor.log({"late": 1}, step=1)
        finally:
            release.set()
        assert finished.wait(1)
        assert receipt.read_bytes() == original
        monitor.close()  # No retry or timeout-to-success rewrite after a late return.
        assert receipt.read_bytes() == original

    def test_optional_constructor_late_result_is_closed_without_removing_timeout_evidence(self):
        self.attempt("A")
        writer = self.writer("trainer")
        release, closed = threading.Event(), threading.Event()

        class LateProvider:
            def close(self):
                closed.set()

        def construct():
            release.wait(2)
            return LateProvider()

        try:
            with self.assertRaises(TimeoutError):
                canonical_metrics.bounded_provider_call(
                    construct,
                    context=writer.context,
                    provider="LateProvider",
                    phase="init",
                    limit=0.02,
                    late_result=lambda instance: instance.close(),
                )
            receipt = canonical_metrics.provider_timeout_path(writer.context, "LateProvider", "init")
            original = receipt.read_bytes()
            writer.record({"loss": 0.5}, step=1, sync=True)
            writer.close()
        finally:
            release.set()
        assert closed.wait(1)
        assert receipt.read_bytes() == original and json.loads(original)["status"] == "UNCERTAIN"
        assert [row["event_kind"] for row in canonical_metrics.iter_stream(writer.path)] == ["sample", "close"]

    def test_expired_attempt_never_starts_optional_provider_work(self):
        self.attempt("A")
        writer = self.writer("trainer")
        function = Mock(side_effect=AssertionError("Expired attempt started provider work"))
        with self.assertRaises(TimeoutError):
            canonical_metrics.bounded_provider_call(
                function,
                context={**writer.context, "deadline": 1},
                provider="Unused",
                phase="init",
                limit=120,
            )
        function.assert_not_called()
        writer.close()

    def test_diagnostics_and_empty_events_remain_canonical_without_changing_provider_history(self):
        self.attempt("A")
        provider = Provider()
        writer = self.writer("orchestrator")
        monitor = CanonicalMonitor(provider, writer)

        monitor.log_event({"eval/reward": 0.5}, axis="evaluation_cohort", step=10)
        monitor.log_event(
            {"eval/reward": 0.0}, axis="evaluation_cohort", step=9, kind="diagnostic", detail={"reason": "stale"}
        )
        monitor.log_event(
            {"eval/reward": 0.0}, axis="evaluation_cohort", step=10, kind="diagnostic", detail={"reason": "incomplete"}
        )
        monitor.log_event({}, axis="evaluation_cohort", step=100)
        monitor.log_event({"eval/reward": 0.75}, axis="evaluation_cohort", step=11)

        assert provider.calls == [
            ("log_event", {"eval/reward": 0.5}, "evaluation_cohort", 10),
            ("log_event", {"eval/reward": 0.75}, "evaluation_cohort", 11),
        ]
        rows = list(canonical_metrics.iter_stream(writer.path))
        assert [(row["event_kind"], row["step"], row["metrics"], row.get("detail")) for row in rows] == [
            ("sample", 10, {"eval/reward": 0.5}, None),
            ("diagnostic", 9, {"eval/reward": 0.0}, {"reason": "stale"}),
            ("diagnostic", 10, {"eval/reward": 0.0}, {"reason": "incomplete"}),
            ("sample", 100, {}, None),
            ("sample", 11, {"eval/reward": 0.75}, None),
        ]

    def test_canonical_record_needs_no_wandb_and_marks_unrepresentable_values_missing(self):
        self.attempt("A")
        provider = Provider()
        monitor = CanonicalMonitor(provider, self.writer("orchestrator"))
        opaque = object()
        payload = {"train/reward": 0.5, "step": 3, "loss": float("nan"), "peak": float("-inf"), "table": opaque}

        monitor.log(payload, step=3)

        path = self.root / "attempts/A/canonical/metrics/orchestrator/orchestrator-A-g0.jsonl"
        expected = {
            "schema_version": 1,
            "event_id": "sample/orchestrator/orchestrator-A-g0/0",
            "event_kind": "sample",
            "run_uid": "run",
            "attempt_uid": "A",
            "branch_id": "A",
            "role": "orchestrator",
            "term": 1,
            "generation": 0,
            "incarnation": "orchestrator-A-g0",
            "metric_stream_id": "run-A-orchestrator",
            "step_axis": "shipping_step",
            "step": 3,
            "observed_at": 1000.0,
            "clock": "utc_epoch_skew_unknown",
            "elapsed_run_seconds": 600.0,
            "attempt_elapsed_seconds": 100.0,
            "metric_scope": {"population": "unknown"},
            "metrics": {"train/reward": 0.5, "step": 3},
            "missing": {"loss": "nonfinite:nan", "peak": "nonfinite:-inf", "table": "unsupported:object"},
        }
        self.assertEqual([json.loads(line) for line in path.read_text().splitlines()], [expected])
        self.assertEqual(self.read(), ([{**expected, "lineage": "active"}], []))
        self.assertIs(provider.calls[0][1], payload)
        self.assertEqual(set(payload), {"train/reward", "step", "loss", "peak", "table"})
        self.assertIs(monitor.history, provider.history)
        with self.assertRaises(FileExistsError):
            self.writer("orchestrator")

    def test_short_writes_complete_one_durable_record_without_losing_bytes(self):
        self.attempt("A")
        writer = self.writer("trainer")
        write, calls = os.write, []

        def short_write(descriptor, data):
            if descriptor == writer._descriptor:
                calls.append(len(data))
                return write(descriptor, data[:7])
            return write(descriptor, data)

        writer.fragment({"loss": 0.25}, 1)
        with patch.object(canonical_metrics.os, "write", side_effect=short_write):
            writer.complete_update(1)
        assert len(calls) > 1
        rows, diagnostics = self.read()
        assert diagnostics == [] and [(r["step"], r["metrics"]) for r in rows] == [(1, {"loss": 0.25})]
        writer.close()

    def test_partial_write_zero_progress_or_error_propagates_before_reporting_success(self):
        self.attempt("A")
        write = os.write
        for fail in ("zero", "error"):
            with self.subTest(fail=fail):
                writer = self.writer("trainer", incarnation=fail)
                self.addCleanup(os.close, writer._descriptor)
                calls = []

                def partial_then_fail(descriptor, data):
                    if descriptor != writer._descriptor:
                        return write(descriptor, data)
                    calls.append(len(data))
                    if len(calls) == 1:
                        return write(descriptor, data[:7])
                    if fail == "zero":
                        return 0
                    raise OSError("quota exhausted")

                writer.fragment({"loss": 0.25}, 1)
                with patch.object(canonical_metrics.os, "write", side_effect=partial_then_fail):
                    with self.assertRaisesRegex(OSError, "no progress" if fail == "zero" else "quota exhausted"):
                        writer.complete_update(1)
                assert len(calls) == 2 and writer._sequence == 0
                records = list(canonical_metrics.iter_stream(writer.path))
                assert len(records) == 1 and records[0]["reason"] == "truncated_tail"

    def test_failed_close_releases_descriptor_and_rejects_concurrent_later_records(self):
        self.attempt("A")
        for phase in ("pending_write", "close_write", "fsync"):
            with self.subTest(phase=phase):
                writer = self.writer("trainer", incarnation=phase)
                if phase == "pending_write":
                    writer.fragment({"loss": 0.25}, 1)
                entered, release = threading.Event(), threading.Event()
                errors, later_errors = [], []
                failure = OSError("original close failure")
                target = "fsync" if phase == "fsync" else "write"

                def blocked_failure(*_):
                    entered.set()
                    assert release.wait(2), "failure barrier was not released"
                    raise failure

                def close():
                    try:
                        writer.close()
                    except BaseException as error:
                        errors.append(error)

                def record():
                    try:
                        writer.record({"loss": 1.0}, step=2)
                    except BaseException as error:
                        later_errors.append(error)

                with patch.object(canonical_metrics.os, target, side_effect=blocked_failure):
                    closer = threading.Thread(target=close)
                    closer.start()
                    try:
                        assert entered.wait(2)
                        recorder = threading.Thread(target=record)
                        recorder.start()
                    finally:
                        release.set()
                        closer.join(2)
                        if "recorder" in locals():
                            recorder.join(2)
                assert not closer.is_alive() and not recorder.is_alive()
                assert errors == [failure] and writer.closed
                assert len(later_errors) == 1 and isinstance(later_errors[0], ValueError)
                with self.assertRaises(OSError):
                    os.fstat(writer._descriptor)
                if phase != "fsync":
                    assert not [r for r in canonical_metrics.iter_stream(writer.path) if r.get("event_kind") == "close"]
                writer.close()  # Closed is still idempotent after a failed close.

    def test_close_cleanup_error_does_not_replace_original_write_error(self):
        self.attempt("A")
        writer = self.writer("orchestrator")
        close, original = os.close, OSError("original write failure")

        def closed_then_failed(descriptor):
            close(descriptor)
            raise OSError("secondary cleanup failure")

        with (
            patch.object(canonical_metrics.os, "write", side_effect=original),
            patch.object(canonical_metrics.os, "close", side_effect=closed_then_failed),
        ):
            with self.assertRaises(OSError) as caught:
                writer.close()
        assert caught.exception is original and writer.closed
        with self.assertRaises(OSError):
            os.fstat(writer._descriptor)

    def test_close_serializes_last_record_flag_and_descriptor_with_concurrent_record(self):
        self.attempt("A")
        writer = self.writer("orchestrator")
        close_written, release_close, record_started, record_done = (threading.Event() for _ in range(4))
        record, errors = writer.record, []

        def paused_close_record(*args, **kwargs):
            result = record(*args, **kwargs)
            if kwargs.get("kind") == "close":
                close_written.set()
                assert release_close.wait(2), "close barrier was not released"
            return result

        def append_after_close_record():
            record_started.set()
            try:
                writer.record({"reward": 0.5}, step=1)
            except BaseException as error:
                errors.append(error)
            finally:
                record_done.set()

        with patch.object(writer, "record", side_effect=paused_close_record):
            closer = threading.Thread(target=writer.close)
            closer.start()
            try:
                assert close_written.wait(2)
                recorder = threading.Thread(target=append_after_close_record)
                recorder.start()
                assert record_started.wait(2)
                assert not record_done.wait(0.1), "record passed the stream's pending close"
            finally:
                release_close.set()
                closer.join(2)
                if "recorder" in locals():
                    recorder.join(2)
        assert not closer.is_alive() and not recorder.is_alive()
        assert writer.closed and len(errors) == 1 and isinstance(errors[0], ValueError)
        assert [r["event_kind"] for r in canonical_metrics.iter_stream(writer.path)] == ["close"]

    def test_trainer_fragments_become_one_row_only_when_the_update_completes(self):
        self.attempt("A")
        monitor = CanonicalMonitor(Provider(), self.writer("trainer"))

        monitor.log({"perf/throughput": 900.0, "step": 7}, step=7)
        # The producer's provider filter shapes only what providers receive; canonical keeps every key.
        drop_probs = lambda metrics: {k: v for k, v in metrics.items() if not k.startswith("trainer_probs/")}
        stats = {"optim/lr": 1e-06, "trainer_probs/calibration/mean": 0.9, "step": 7}
        monitor.log_filtered(stats, step=7, provider_filter=drop_probs)
        before, _ = self.read()
        event_id = monitor.complete_update(7)
        monitor.log({"perf/throughput": 950.0}, step=8)  # update 8 is abandoned: its completion never arrives
        monitor.log({"perf/throughput": 940.0}, step=9)
        monitor.complete_update(9)
        monitor.log({"perf/throughput": 930.0}, step=10)  # the process stops before update 10 completes
        monitor.close()

        rows, diagnostics = self.read()
        self.assertEqual(before, [])
        self.assertEqual(event_id, "update/trainer/policy_update/7/t1g0")
        self.assertEqual(
            [(r["event_kind"], r["step"], r["metrics"], r.get("detail")) for r in rows],
            [
                ("update", 7, {**stats, "perf/throughput": 900.0}, None),
                ("diagnostic", 8, {"perf/throughput": 950.0}, {"reason": "incomplete_update"}),
                ("update", 9, {"perf/throughput": 940.0}, None),
                ("diagnostic", 10, {"perf/throughput": 930.0}, {"reason": "incomplete_update"}),
                ("close", None, {}, {"terminal": False}),
            ],
        )
        self.assertEqual(diagnostics, [])
        self.assertEqual(len(monitor.inner.calls), 6)  # five ordinary fragments and the close reached the provider
        self.assertEqual(monitor.inner.calls[1], ("log", {"optim/lr": 1e-06, "step": 7}, 7))

    def trainer_updates(self, updates):
        writers = {}
        for generation, step, loss in updates:
            if generation not in writers:
                writers[generation] = self.writer("trainer", generation=generation)
            writers[generation].fragment({"loss": loss}, step)
            writers[generation].complete_update(step)

    def test_only_a_committed_generation_inside_its_range_supplies_training_rows(self):
        # Generation 0 stopped at 40. Candidate 1 wrote update 41 but no publication of it was ever
        # adopted; the fallback generation 2 redid 41 with a different loss and was committed.
        ranges = {
            "0": {"start_step": 1, "end_step": 40, "status": "COMMITTED"},
            "1": {"start_step": 41, "end_step": 41, "status": "FAILED"},
            "2": {"start_step": 41, "end_step": None, "status": "COMMITTED"},
        }
        self.attempt("A", generations=ranges)
        self.trainer_updates([(0, 40, 0.75), (0, 41, 0.625), (1, 41, 0.5), (2, 41, 0.25), (2, 42, 0.125)])

        rows, diagnostics = self.read()

        self.assertEqual(
            [(r["generation"], r["step"], r["metrics"]) for r in rows],
            [(0, 40, {"loss": 0.75}), (2, 41, {"loss": 0.25}), (2, 42, {"loss": 0.125})],
        )
        where = {"axis": "policy_update", "records": 1, "attempt_uid": "A", "role": "trainer"}
        self.assertEqual(
            diagnostics,
            [
                ("generation_failed", {**where, "generation": 1}),
                ("outside_generation_range", {**where, "generation": 0}),
            ],
        )

    def test_a_bootstrap_generation_still_activating_has_no_training_row_yet(self):
        self.attempt("A", generations={"0": {"start_step": 1, "end_step": None, "status": "ACTIVATING"}})
        self.trainer_updates([(0, 1, 0.75)])

        activating = self.read()
        self.attempt("A", generations={"0": {"start_step": 1, "end_step": None, "status": "COMMITTED"}})
        committed, _ = self.read()

        where = {"axis": "policy_update", "records": 1, "generation": 0, "attempt_uid": "A", "role": "trainer"}
        self.assertEqual(activating, ([], [("generation_activating", where)]))
        self.assertEqual([(r["step"], r["metrics"]) for r in committed], [(1, {"loss": 0.75})])

    def test_without_generation_ranges_a_step_written_twice_has_no_canonical_row(self):
        self.attempt("A")
        self.trainer_updates([(0, 40, 0.75), (1, 40, 0.5), (1, 41, 0.25)])

        rows, diagnostics = self.read()

        self.assertEqual([(r["generation"], r["step"], r["metrics"]) for r in rows], [(1, 41, {"loss": 0.25})])
        ambiguous = {"axis": "policy_update", "step": 40, "term_generations": [(1, 0), (1, 1)]}
        self.assertEqual(
            diagnostics, [("ambiguous_update_generation", {**ambiguous, "attempt_uid": "A", "role": "trainer"})]
        )

    def test_torn_tail_is_reported_without_hiding_earlier_records_or_conflicts(self):
        self.attempt("A")
        writer = self.writer("trainer")
        for step in (1, 2):
            writer.fragment({"loss": float(step)}, step)
            writer.complete_update(step)
        text = writer.path.read_text()
        replay = json.loads(text.splitlines()[1])
        replay["metrics"] = {"loss": 99.0}
        other = writer.path.with_name("trainer-A-replay.jsonl")
        other.write_text(json.dumps(replay) + "\n" + text.splitlines()[0] + "\n")
        with writer.path.open("a") as stream:
            stream.write('{"schema_version":1,"event_id":"update/trainer/policy_update/3/t1g0","metr')

        rows, diagnostics = self.read()

        self.assertEqual([(r["step"], r["metrics"]) for r in rows], [(1, {"loss": 1.0})])
        where = {"attempt_uid": "A", "role": "trainer"}
        conflict = {
            "event_id": "update/trainer/policy_update/2/t1g0",
            "files": sorted([str(other), str(writer.path)]),
            **where,
        }
        self.assertCountEqual(
            diagnostics,
            [
                ("truncated_tail", {"file": str(writer.path), "line": 3, "bytes": 74, **where}),
                ("conflicting_event_id", conflict),
            ],
        )

    def test_provider_failure_never_reaches_the_caller_or_the_canonical_stream(self):
        self.attempt("A")
        warnings = []
        monitor = CanonicalMonitor(Provider(fail=True), self.writer("orchestrator"), warn=warnings.append)

        monitor.log({"train/reward": 0.25}, step=1)
        monitor.log_event({"inference/agg/throughput": 10.0}, axis="wall_time", step=1700000000.5)

        rows, diagnostics = self.read()
        self.assertEqual(
            [(r["step_axis"], r["step"], r["metrics"]) for r in rows],
            [
                ("shipping_step", 1, {"train/reward": 0.25}),
                ("wall_time", 1700000000.5, {"inference/agg/throughput": 10.0}),
            ],
        )
        self.assertEqual(diagnostics, [])
        self.assertEqual(monitor.provider_failures, 1)
        self.assertEqual(len(warnings), 1)
        self.assertIn("ConnectionError('provider offline')", monitor.last_provider_failure)
        monitor.close()
        with self.assertRaisesRegex(ValueError, "Canonical metric stream is closed"):
            monitor.log({"train/reward": 0.5}, step=2)  # a canonical failure is not swallowed

    def test_park_leaves_the_stream_open_and_a_terminal_close_states_its_true_outcome(self):
        class Stream(Provider):
            supports_terminal_close = True

            def close(self, terminal=False, outcome=None):
                self.calls.append(("close", terminal, outcome))

        self.attempt("A")
        parked, crashed, owner, undecided = Stream(), Stream(), Stream(), Stream()
        CanonicalMonitor(parked, self.writer("trainer", generation=0)).close()
        CanonicalMonitor(crashed, self.writer("trainer", generation=1)).log({"loss": 1.0}, step=5)
        CanonicalMonitor(owner, self.writer("orchestrator")).close(terminal=True, outcome="failed")
        open_stream = CanonicalMonitor(undecided, self.writer("value_trainer"))
        for arguments in ({"terminal": True}, {"outcome": "finished"}, {"terminal": True, "outcome": "succeeded"}):
            with self.subTest(arguments), self.assertRaisesRegex(ValueError, "terminal close states one of"):
                open_stream.close(**arguments)

        rows, _ = self.read()
        closes = [(r["role"], r["generation"], r["detail"]) for r in rows if r["event_kind"] == "close"]
        self.assertEqual(
            closes,
            [("orchestrator", 0, {"terminal": True, "outcome": "failed"}), ("trainer", 0, {"terminal": False})],
        )  # trainer generation 1 and the value trainer have no close record: pending, not finished
        self.assertEqual(
            (parked.calls, crashed.calls[1:], owner.calls, undecided.calls),
            ([("close", False, None)], [], [("close", True, "failed")], []),
        )

    def test_owner_transition_is_a_diagnostic_on_the_elapsed_run_axis(self):
        self.attempt("A")
        reshape = {"from_generation": 0, "to_generation": 1}
        record_transition(
            self.writer("orchestrator"), "trainer_reshape", started_at=940.0, ended_at=1000.0, detail=reshape
        )
        record_transition(self.writer("trainer", origins=False), "startup", started_at=990.0)

        rows, diagnostics = self.read()

        ended = {"reason": "transition", "name": "trainer_reshape", "started_at": 940.0, "ended_at": 1000.0}
        started = {"reason": "transition", "name": "startup", "started_at": 990.0, "ended_at": None}
        self.assertEqual(
            [
                (r["role"], r["event_kind"], r["step_axis"], r["step"], r["attempt_elapsed_seconds"], r["detail"])
                for r in rows
            ],
            [
                # the run began at 400 and this attempt at 900 on the writer's clock, which reads 1000
                (
                    "orchestrator",
                    "diagnostic",
                    "elapsed_run_seconds",
                    600.0,
                    100.0,
                    {**reshape, **ended, "duration_seconds": 60.0},
                ),
                # no origin in the context: elapsed time is unknown, not zero
                ("trainer", "diagnostic", "elapsed_run_seconds", None, None, {**started, "duration_seconds": None}),
            ],
        )
        self.assertEqual(diagnostics, [])

    def test_value_versions_stay_on_their_own_axis_and_a_repeated_version_is_kept(self):
        self.attempt("A")
        trainer, value = self.writer("trainer"), CanonicalMonitor(Provider(), self.writer("value_trainer"))
        trainer.fragment({"loss": 0.5}, 12)
        trainer.complete_update(12)

        value.log({"value/mae": 0.4}, step=300)
        value.log({"value/mae": 0.3}, step=301)
        value.log({"value/checkpoint_seconds": 2.0}, step=301)  # finalization at the same version

        rows, diagnostics = self.read()
        self.assertEqual(self.steps(rows, "trainer", "update"), [("policy_update", 12)])
        self.assertEqual(
            [(r["step_axis"], r["step"], r["metrics"]) for r in rows if r["role"] == "value_trainer"],
            [
                ("value_update", 300, {"value/mae": 0.4}),
                ("value_update", 301, {"value/mae": 0.3}),
                ("value_update", 301, {"value/checkpoint_seconds": 2.0}),
            ],
        )
        self.assertEqual(diagnostics, [])

    def test_in_attempt_branch_rows_read_by_physical_attempt_and_branch_without_duplicates(self):
        # Retained recovery: attempt A rolls back to its cut at 3 inside the same attempt.
        self.attempt("A")
        trainer = self.writer("trainer")
        for step in range(1, 6):
            trainer.fragment({"loss": 1.0}, step)
            trainer.complete_update(step)
        self.attempts["A.b1"] = {
            "root": "attempts/A/branches/1",
            "attempt_uid": "A",
            "parent": "A",
            "branch_id": "A.b1",
            "resume_step": 3,
            "parent_role_cuts": {"trainer": {"axis": "policy_update", "step": 3}},
        }
        receipt = {"schema_version": 1, "run_uid": "run", "active_attempt": "A.b1", "attempts": self.attempts}
        (self.root / "logical-run.json").write_text(json.dumps(receipt))
        context = {
            **self.writer("trainer", incarnation="unused").context,
            "branch_id": "A.b1",
            "generation": 1,
            "incarnation": "trainer-A-b1-g1",
            "canonical_dir": str(self.root / "attempts/A/branches/1/canonical"),
            "metric_stream_id": "run-A-b1-trainer",
        }
        branch = CanonicalWriter(context, clock=lambda: 1000.0)
        for step in range(4, 7):
            branch.fragment({"loss": 0.5}, step)
            branch.complete_update(step)

        rows, diagnostics = self.read()

        updates = [
            (r["attempt_uid"], r["branch_id"], r["lineage"], r["step"]) for r in rows if r["event_kind"] == "update"
        ]
        expected = [("A", "A", "ancestor", step) for step in (1, 2, 3)]
        expected += [("A", "A.b1", "active", step) for step in (4, 5, 6)]
        self.assertEqual(updates, expected)  # the rolled-back 4..5 of branch 0 never appear
        superseded = (
            "superseded_after_cut",
            {"attempt_uid": "A", "role": "trainer", "axis": "policy_update", "records": 2},
        )
        assert superseded in diagnostics  # branch 0 diagnostics keep today's shape
        self.attempts["X"] = {**self.attempts.pop("A.b1"), "branch_id": "A.b1"}
        receipt.update(active_attempt="X", attempts=self.attempts)
        (self.root / "logical-run.json").write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "keyed by its attempt or its branch_id"):
            self.read()

    def test_native_branch_layout_keeps_science_prefix_and_owner_cost_once_across_an_owner_restart(self):
        for restart_branch in ("A", "A.b1"):
            with self.subTest(owner_restart_branch=restart_branch):
                self.setUp()
                self.native_branch_run(restart_branch)
                rows, diagnostics = self.read()
                updates = [(r["branch_id"], r["step"]) for r in rows if r["event_kind"] == "update"]
                self.assertEqual(
                    updates,
                    [("A", 1), ("A", 2), ("A", 3), ("A.b1", 4), ("A.b1", 5), ("A.b1", 6)]
                    + [("A.b2", 7), ("A.b2", 8), ("B", 9), ("B", 10)],
                )
                cost = [
                    (r["lineage"], r["metrics"]["gpus"])
                    for r in rows
                    if r["role"] == "owner" and r["event_kind"] == "sample"
                ]
                self.assertEqual(cost, [("allocation", 24), ("allocation", 16), ("allocation", 16), ("allocation", 8)])
                self.assertFalse([d for d in diagnostics if d[0] == "foreign_record"])
                self.assertEqual(
                    {r["branch_id"]: r["attempt_uid"] for r in rows if r["event_kind"] == "update"},
                    {"A": "A", "A.b1": "A", "A.b2": "A", "B": "B"},
                )
                recovery = [r for r in rows if r["role"] == "owner" and r["event_kind"] == "diagnostic"]
                self.assertEqual([(r["lineage"], r["detail"]["name"]) for r in recovery], [("allocation", "RECOVER")])
                assert not any(d[0] == "ancestor_without_cut" and d[1].get("role") == "owner" for d in diagnostics)

    def test_rollback_follows_each_role_cut_and_never_the_largest_step(self):
        # Attempt A trained to update 100; the run rolled back to its checkpoint at 40 and attempt B reached 50.
        self.attempt("A")
        trainer, orchestrator = self.writer("trainer"), CanonicalMonitor(Provider(), self.writer("orchestrator"))
        value = CanonicalMonitor(Provider(), self.writer("value_trainer"))
        for step in range(1, 101):
            trainer.fragment({"loss": 1.0}, step)
            trainer.complete_update(step)
        for step in range(1, 105):
            orchestrator.log({"train/reward": 0.1}, step=step)
        # Triggered before the cut, but it may have sampled weights that the rollback discarded.
        orchestrator.log_event({"eval/proofs/avg@1": 0.9}, axis="evaluation_cohort", step=30)
        for version in (250, 300, 301):
            value.log({"value/mae": 0.5}, step=version)
        self.attempt(
            "B",
            parent="A",
            resume_step=40,
            cuts={
                "trainer": {"axis": "policy_update", "step": 40},
                "orchestrator": {"axis": "shipping_step", "step": 44},
                "value_trainer": {"axis": "value_update", "step": None},  # the critic cut was not recorded
            },
        )
        trainer_b, orchestrator_b = self.writer("trainer", "B"), self.writer("orchestrator", "B")
        for step in range(41, 51):
            trainer_b.fragment({"loss": 0.5}, step)
            trainer_b.complete_update(step)
        for step in (44, *range(45, 53)):  # 44 replays the window that attempt A already owns
            orchestrator_b.record({"train/reward": 0.2}, step=step)
        self.writer("value_trainer", "B").record({"value/mae": 0.4}, step=1)

        rows, diagnostics = self.read()

        updates = [(r["attempt_uid"], r["lineage"], r["step"]) for r in rows if r["event_kind"] == "update"]
        expected = [("A", "ancestor", step) for step in range(1, 41)]
        expected += [("B", "active", step) for step in range(41, 51)]
        self.assertEqual(updates, expected)
        shipped = [(r["attempt_uid"], r["step"]) for r in rows if r["step_axis"] == "shipping_step"]
        self.assertEqual(shipped, [("A", step) for step in range(1, 45)] + [("B", step) for step in range(45, 53)])
        self.assertEqual(self.steps(rows, "value_trainer", "sample"), [("value_update", 1)])
        cohorts = [r for r in rows if r["step_axis"] == "evaluation_cohort"]
        assert len(cohorts) == 1
        assert (cohorts[0]["event_kind"], cohorts[0]["lineage"], cohorts[0]["metrics"]) == (
            "diagnostic",
            "ancestor_unqualified",
            {"eval/proofs/avg@1": 0.9},
        )
        self.assertEqual(
            [(d["attempt_uid"], d["role"], d["axis"], reason, d["records"]) for reason, d in diagnostics],
            [
                ("A", "orchestrator", "evaluation_cohort", "ancestor_without_cut", 1),
                ("A", "orchestrator", "shipping_step", "superseded_after_cut", 60),
                ("A", "trainer", "policy_update", "superseded_after_cut", 60),
                ("A", "value_trainer", "value_update", "ancestor_without_cut", 3),
                ("B", "orchestrator", "shipping_step", "at_or_before_parent_cut", 1),
            ],
        )

    def test_a_key_keeps_its_first_axis_across_restarts_and_a_collision_gets_a_reversible_name(self):
        path = self.root / "provider-axes.json"
        first = AxisBindings(path)
        names = [
            first.bind("loss", "policy_update"),
            first.bind("loss", "evaluation_cohort"),
            first.bind("metrics/evaluation_cohort/loss", "policy_update"),
        ]
        first.save()

        restarted = AxisBindings(path)

        self.assertEqual(names, ["loss", "metrics/evaluation_cohort/loss", "metrics/~/metrics/evaluation_cohort/loss"])
        self.assertEqual(restarted.bind("loss", "evaluation_cohort"), "metrics/evaluation_cohort/loss")
        self.assertEqual(
            restarted.bound["metrics/evaluation_cohort/loss"],
            {"key": "loss", "axis": "evaluation_cohort", "collides_with_axis": "policy_update"},
        )


# vLLM exposition names for the rollup attributes these tests drive.
VLLM_METRIC_NAMES = {
    "generation_tokens_total": "vllm:generation_tokens_total",
    "running_requests": "vllm:num_requests_running",
}
PROCESS_ONLY_EXPOSITION = "# TYPE process_cpu_seconds_total counter\nprocess_cpu_seconds_total 12.5\n"


class Engine:
    """Admin client of one serving process: answers /metrics with Prometheus text for its current
    vLLM measurements, or fails."""

    def __init__(self):
        self.base_url, self.state = "http://engine", None

    async def get(self, path, timeout):
        if self.state is None:
            raise ConnectionError("scrape failed")
        lines = [f'{VLLM_METRIC_NAMES[key]}{{engine="0"}} {float(value)}' for key, value in self.state.items()]
        if "generation_tokens_total" in self.state:
            lines.append('vllm:prompt_tokens_total{engine="0"} 0')
        return SimpleNamespace(text="\n".join(lines) + "\n", raise_for_status=lambda: None)


def exposition_families(text):
    """Line-level stand-in for prometheus_client's text parser, used only where the library is absent.

    Yields one family per sample line, with the parsed name, labels and value; a line that is not a
    sample raises ValueError, as the library does.
    """
    import re

    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z_:][\w:]*)(?:\{([^}]*)\})?\s+(\S+)", line.strip())
        if match is None:
            raise ValueError(f"Not a Prometheus sample line: {line!r}")
        labels = dict(re.findall(r'(\w+)="([^"]*)"', match.group(2) or ""))
        sample = SimpleNamespace(name=match.group(1), labels=labels, value=float(match.group(3)))
        yield SimpleNamespace(samples=[sample])


class InferenceCollectorTests(unittest.TestCase):
    def setUp(self):
        self.wandb = SimpleNamespace(calls=[])
        self.wandb.define_metric = lambda *args, **kwargs: self.wandb.calls.append(("define_metric", args, kwargs))
        self.wandb.log = lambda payload: self.wandb.calls.append(("log", payload))
        stubs = {"wandb": self.wandb, "httpx": SimpleNamespace(AsyncClient=object)}
        # The production parse_prometheus_text always runs. Where prometheus_client is installed it
        # parses the exposition text too; elsewhere only its text tokenizer is replaced.
        try:
            import prometheus_client.parser  # noqa: F401

            self.real_prometheus_parser = True
        except ImportError:
            self.real_prometheus_parser = False
            stubs["prometheus_client"] = ModuleType("prometheus_client")
            stubs["prometheus_client.parser"] = SimpleNamespace(text_string_to_metric_families=exposition_families)
        source = COMPONENT / "src/prime_rl/orchestrator/inference_metrics.py"
        spec = importlib.util.spec_from_file_location("inference_metrics_under_test", source)
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {**stubs, spec.name: self.module}):
            spec.loader.exec_module(self.module)
        module = self.module

        self.now = 0.0
        for target, name, value in (
            (module, "get_logger", lambda: SimpleNamespace(debug=lambda message: None)),
            (module.time, "monotonic", lambda: self.now),
            (module.time, "time", lambda: 1700000000.0 + self.now),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    async def start_and_stop(collector):
        await collector.start()
        await collector.stop()

    def poll(self, collector, seconds=5.0):
        self.now += seconds
        asyncio.run(collector.collect_and_log())

    def test_counter_baselines_and_smoothing_restart_with_the_serving_incarnation(self):
        engine, samples = Engine(), []
        member = {"pod_uid": "pod-1", "incarnation": "boot-1", "state": "routable"}
        standby = {"pod_uid": "pod-2", "incarnation": "boot-1", "state": "prepared"}
        pool = SimpleNamespace(
            revision=4,
            members={"unit-a": member, "unit-b": standby},
            endpoints={
                "unit-a": SimpleNamespace(admin_clients=[engine]),
                "unit-b": SimpleNamespace(admin_clients=[Engine()]),
            },
        )
        collector = self.module.InferenceMetricsCollector(
            [], membership=pool, sink=lambda metrics, observed_at: samples.append(metrics)
        )

        def observed():
            sample = samples[-1]
            keys = ("throughput", "running_requests", "endpoints_expected", "endpoints_responding")
            keys += ("endpoints_rate_covered", "endpoints_probationary", "membership_revision")
            return tuple(sample.get(f"inference/agg/{key}") for key in keys)

        asyncio.run(self.start_and_stop(collector))
        engine.state = {"generation_tokens_total": 1000.0, "running_requests": 8.0}
        self.poll(collector)
        first = observed()
        engine.state = {"generation_tokens_total": 1500.0, "running_requests": 4.0}
        self.poll(collector)
        steady = observed()
        # The pod restarts under the same revision: its new counter already exceeds the old process's last value.
        pool.members = {"unit-a": {**member, "incarnation": "boot-2"}, "unit-b": standby}
        engine.state = {"generation_tokens_total": 9000.0, "running_requests": 2.0}
        self.poll(collector)
        restarted = observed()
        engine.state = {"generation_tokens_total": 9250.0, "running_requests": 2.0}
        self.poll(collector)
        recovered = observed()
        pool.revision = 5  # a new committed membership with the same serving process
        engine.state = {"generation_tokens_total": 9500.0, "running_requests": 6.0}
        self.poll(collector)
        recommitted = observed()
        engine.state = None
        self.poll(collector)
        outage = observed()
        engine.state = {"generation_tokens_total": 10500.0, "running_requests": 10.0}
        self.poll(collector)
        returned = observed()

        #                  tokens/s  running  expected  responding  rate-covered  probationary  revision
        self.assertEqual(first, (None, 8.0, 1, 1, 0, 1, 4))  # first sample: a gauge, no rate yet
        self.assertEqual(steady, (100.0, 6.0, 1, 1, 1, 1, 4))  # (1500 - 1000) / 5 s; gauge smoothed over 8, 4
        self.assertEqual(restarted, (None, 2.0, 1, 1, 0, 1, 4))  # not (9000 - 1500) / 5 = 1500; new window
        self.assertEqual(recovered, (50.0, 2.0, 1, 1, 1, 1, 4))  # (9250 - 9000) / 5 s within boot-2
        self.assertEqual(recommitted, (None, 6.0, 1, 1, 0, 1, 5))  # fresh baseline and window per revision
        self.assertEqual(outage, (None, None, 1, 0, 0, 1, 5))  # missing, not zero
        self.assertEqual(returned, (100.0, 10.0, 1, 1, 1, 1, 5))  # (10500 - 9500) / 10 s; no average over the gap
        self.assertEqual(samples[-2]["inference/agg/interval_coverage"], 0.0)
        self.assertEqual(self.wandb.calls, [])

    def test_fixed_collector_logs_metrics_and_scrape_coverage_together(self):
        engine = Engine()
        collector = self.module.InferenceMetricsCollector([engine])

        asyncio.run(self.start_and_stop(collector))
        engine.state = {"generation_tokens_total": 1000.0, "running_requests": 8.0}
        self.poll(collector)

        define, log = self.wandb.calls
        self.assertEqual(define, ("define_metric", ("inference/*",), {"step_metric": "_timestamp"}))
        self.assertEqual(
            log,
            (
                "log",
                {
                    "inference/agg/endpoints_expected": 1,
                    "inference/agg/endpoints_responding": 1,
                    "inference/agg/running_requests": 8.0,
                    "inference/agg/waiting_requests": 0.0,
                    "inference/agg/running_imbalance": 0.0,
                    "inference/agg/waiting_imbalance": 0.0,
                    "inference/agg/nixl_failed_transfers_total": 0.0,
                    "inference/agg/nixl_failed_notifications_total": 0.0,
                    "inference/agg/nixl_kv_expired_requests_total": 0.0,
                    "inference/agg/kv_cache_usage_mean": 0.0,
                    "inference/agg/kv_cache_usage_max": 0.0,
                    "_timestamp": 1700000005.0,
                },
            ),
        )
        self.assertEqual((collector.membership, collector.sink), (None, None))

    def test_partial_scrape_cannot_depress_later_full_coverage_rates(self):
        first, second, samples = Engine(), Engine(), []
        pool = SimpleNamespace(
            revision=1,
            members={
                name: {"pod_uid": name, "incarnation": "boot", "state": "routable"} for name in ("first", "second")
            },
            endpoints={
                "first": SimpleNamespace(admin_clients=[first]),
                "second": SimpleNamespace(admin_clients=[second]),
            },
        )
        collector = self.module.InferenceMetricsCollector([], membership=pool, sink=lambda row, at: samples.append(row))
        for left, right in ((0, 0), (500, 500), (1000, None), (1500, 1500)):
            first.state = {"generation_tokens_total": left}
            second.state = None if right is None else {"generation_tokens_total": right}
            self.poll(collector)
        self.assertEqual(
            [(row["inference/agg/throughput"], row["inference/agg/endpoints_responding"]) for row in samples[1:]],
            [(200.0, 2), (100.0, 1), (200.0, 2)],
        )

    def test_fixed_poll_keeps_healthy_endpoint_when_another_returns_malformed_metrics(self):
        class Malformed(Engine):
            async def get(self, path, timeout):
                if self.state is None:
                    return SimpleNamespace(text="not a metrics payload", raise_for_status=lambda: None)
                return await super().get(path, timeout)

        healthy, malformed = Engine(), Malformed()
        malformed.base_url = "http://malformed"
        collector = self.module.InferenceMetricsCollector([healthy, malformed], roles=["prefill", "decode"])
        healthy.state = {"generation_tokens_total": 1000.0, "running_requests": 4.0}
        self.poll(collector)
        self.assertEqual(set(collector.previous), {healthy.base_url})

        healthy.state["generation_tokens_total"] = 1250.0
        self.poll(collector)
        self.assertEqual(self.wandb.calls[-1][1]["inference/agg/throughput"], 50.0)

        malformed.state = {"running_requests": 3}
        self.poll(collector)
        malformed.state = None
        self.poll(collector)
        partial = self.wandb.calls[-1][1]
        self.assertNotIn("inference/decode/running_requests", partial)

        healthy.state = None
        self.poll(collector)
        rows = [row for _, row in self.wandb.calls]
        self.assertEqual([row["inference/agg/endpoints_expected"] for row in rows], [2] * 5)
        self.assertEqual([row["inference/agg/endpoints_responding"] for row in rows], [1, 1, 2, 1, 0])
        self.assertEqual([row.get("inference/agg/running_requests") for row in rows], [4, 4, 7, 4, None])
        self.assertNotIn("inference/agg/throughput", rows[-1])

    def test_enabled_scrape_without_vllm_measurements_is_missing_not_idle(self):
        class Uninstrumented(Engine):
            async def get(self, path, timeout):
                return SimpleNamespace(text=self.state, raise_for_status=lambda: None)

        bare, measured, samples = Uninstrumented(), Engine(), []
        pool = SimpleNamespace(
            revision=1,
            members={name: {"pod_uid": name, "incarnation": "boot", "state": "routable"} for name in ("bare", "ok")},
            endpoints={
                "bare": SimpleNamespace(admin_clients=[bare]),
                "ok": SimpleNamespace(admin_clients=[measured]),
            },
        )
        collector = self.module.InferenceMetricsCollector([], membership=pool, sink=lambda row, at: samples.append(row))
        for text, tokens in (("", 0), (PROCESS_ONLY_EXPOSITION, 500), (PROCESS_ONLY_EXPOSITION, 1000)):
            bare.state = text
            measured.state = {"generation_tokens_total": tokens, "running_requests": 3}
            self.poll(collector)
        self.assertEqual(
            [
                tuple(row.get(f"inference/agg/{key}") for key in ("throughput", "running_requests"))
                + tuple(row[f"inference/agg/{key}"] for key in ("endpoints_responding", "endpoints_rate_covered"))
                for row in samples
            ],
            [(None, 3.0, 1, 0), (100.0, 3.0, 1, 1), (100.0, 3.0, 1, 1)],
        )
        self.assertEqual(samples[-1]["inference/agg/interval_coverage"], 0.5)
        self.assertEqual(set(collector.previous), {"ok/ok/boot/0"})  # no baseline from the bare scrape

        # The default-off path keeps upstream parsing: the same bare scrape is a responding endpoint.
        self.assertEqual(self.module.parse_prometheus_text(PROCESS_ONLY_EXPOSITION).engine_count, 1)

    def test_malformed_endpoint_is_a_coverage_gap_but_sink_failure_propagates(self):
        class Malformed(Engine):
            async def get(self, path, timeout):
                return SimpleNamespace(text="not a metrics payload", raise_for_status=lambda: None)

        samples = []
        member = {"pod_uid": "pod", "incarnation": "boot", "state": "routable"}
        pool = SimpleNamespace(
            revision=1,
            members={"unit": member},
            endpoints={
                "unit": SimpleNamespace(admin_clients=[Malformed()]),
            },
        )
        collector = self.module.InferenceMetricsCollector([], membership=pool, sink=lambda row, at: samples.append(row))
        self.poll(collector)
        assert samples[-1]["inference/agg/endpoints_expected"] == 1
        assert samples[-1]["inference/agg/endpoints_responding"] == 0
        assert samples[-1]["inference/agg/interval_coverage"] == 0

        def failed_write(row, at):
            raise OSError("canonical sink failed")

        collector.sink = failed_write
        with self.assertRaisesRegex(OSError, "canonical sink failed"):
            self.poll(collector)


def load(relative, name, stubs):
    """Execute one source file under a private name, with its heavy imports replaced by `stubs`."""
    spec = importlib.util.spec_from_file_location(name, COMPONENT / "src/prime_rl" / relative)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**stubs, name: module}):
        spec.loader.exec_module(module)
    return module


class ProviderHookTests(LogicalRun):
    """The enabled hooks in setup_monitor and WandbMonitor against a recording double of the W&B SDK.

    The real SDK is NOT run by these tests; `tests.integration.wandb_offline_probe` runs it.
    """

    def setUp(self):
        super().setUp()
        calls = self.calls = []
        self.init_arguments = []
        self.run = SimpleNamespace(
            project="proofs",
            entity="team",
            summary={},
            finish=lambda exit_code=None: calls.append(("finish", exit_code)),
        )

        def init(**kwargs):
            self.init_arguments.append(kwargs)
            self.run.id = kwargs.get("id")
            self.run.entity = kwargs.get("entity") or os.environ.get("WANDB_ENTITY", "team")
            self.run.settings = SimpleNamespace(
                base_url=kwargs["settings"].get("base_url", os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai"))
            )
            calls.append(("init", {key: kwargs[key] for key in ("id", "resume", "group", "config") if key in kwargs}))
            calls.append(("settings", kwargs["settings"]))
            return self.run

        wandb = SimpleNamespace(
            init=init,
            Settings=lambda **kwargs: kwargs,
            define_metric=lambda *args, **kwargs: calls.append(("define_metric", *args, kwargs)),
            log=lambda payload: calls.append(("log", payload)),  # no step argument: the SDK index stays synthetic
        )
        base = load("utils/monitor/base.py", "monitor_base_under_test", {})
        package = ModuleType("prime_rl.utils.monitor")
        package.__path__ = []
        self.stubs = {
            "wandb": wandb,
            "wandb.errors": SimpleNamespace(CommError=ConnectionError),
            "wandb.sdk.mailbox.mailbox_handle": SimpleNamespace(ServerResponseError=TimeoutError),
            "wandb_workspaces": ModuleType("wandb_workspaces"),
            "wandb_workspaces.reports": ModuleType("wandb_workspaces.reports"),
            "wandb_workspaces.reports.v2": ModuleType("wandb_workspaces.reports.v2"),
            "wandb_workspaces.workspaces": ModuleType("wandb_workspaces.workspaces"),
            "wandb_workspaces._graphql": SimpleNamespace(execute_graphql=None),
            "transformers.tokenization_utils": SimpleNamespace(PreTrainedTokenizer=object),
            "prime_rl.configs.shared": SimpleNamespace(
                WandbConfig=type("WandbConfig", (), {}),
                WandbWithExtrasConfig=type("WandbWithExtrasConfig", (), {}),
                PrimeMonitorConfig=object,
            ),
            "prime_rl.orchestrator.records": SimpleNamespace(public_task_record=None),
            "prime_rl.utils.config": SimpleNamespace(BaseConfig=object),
            "prime_rl.utils.monitor": package,
            "prime_rl.utils.monitor.base": base,
        }
        self.module = load("utils/monitor/wandb.py", "wandb_monitor_under_test", self.stubs)
        self.warnings = []
        logger = SimpleNamespace(warning=self.warnings.append, info=lambda message: None)
        for name, value in (("get_logger", lambda: logger), ("ensure_overview_view", lambda *args, **kwargs: None)):
            patcher = patch.object(self.module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.config = SimpleNamespace(project="proofs", entity="team", name="run", group=None, tags=None, offline=False)
        # The trainer's emitted child config carries its rung; its frozen request does not.
        self.run_config = SimpleNamespace(model_dump=lambda: {"max_steps": 500})
        self.requested = {"max_steps": 500, "model": {"dp_replicate": 2}}
        self.requested_path = self.root / "launch" / "native-original.json"

    def writer(self, role, *args, **kwargs):
        writer = super().writer(role, *args, **kwargs)
        if role == "trainer":
            if not self.requested_path.exists():
                self.requested_path.parent.mkdir(exist_ok=True)
                self.requested_path.write_text(json.dumps({"trainer": self.requested}))
            # As build_assignments names the attempt's launch-time request in every trainer context.
            writer.context["requested_run_config"] = str(self.requested_path)
        return writer

    def monitor(self, **elastic):
        with patch.dict(os.environ, {"WANDB_MODE": "online"}):
            os.environ.pop("WANDB_SHARED_MODE", None)
            return self.module.WandbMonitor(self.config, output_dir=self.root, run_config=self.run_config, **elastic)

    def setup_monitor(self, environment, wandb_monitor=object, **arguments):
        stubs = {
            **self.stubs,
            "prime_rl.utils.monitor.multi": SimpleNamespace(MultiMonitor=list),
            "prime_rl.utils.monitor.prime": SimpleNamespace(PrimeMonitor=object),
            "prime_rl.utils.monitor.wandb": SimpleNamespace(WandbMonitor=wandb_monitor),
        }
        package = load("utils/monitor/__init__.py", "monitor_setup_under_test", stubs)
        logger = SimpleNamespace(warning=self.warnings.append)
        with patch.dict(os.environ, environment), patch.object(package, "get_logger", lambda: logger):
            for name in ("PRIME_ELASTIC_CONTEXT", "RANK", "DP_RANK"):
                if name not in environment:
                    os.environ.pop(name, None)
            return package.setup_monitor(**arguments)

    def elastic_environment(self):
        """A supervisor binding for the orchestrator role of attempt A."""
        self.attempt("A")
        writer = self.writer("orchestrator")
        os.unlink(writer.path)
        binding = {
            **writer.context,
            "schema_version": 1,
            "slot_uid": "slot",
            "pod_uid": "pod",
            "restored_step": 0,
            "seed": 0,
            "deadline": 4102444800,
            **{key: str(self.root / key) for key in ("control_dir", "scratch_dir", "checkpoint_dir")},
        }
        (self.root / "context.json").write_text(json.dumps(binding))
        return {"PRIME_ELASTIC_CONTEXT": str(self.root / "context.json")}

    def test_clean_exit_never_reenters_global_sdk_for_elastic_roles_and_preserves_legacy_finish(self):
        distributed = SimpleNamespace(is_initialized=lambda: False)
        torch = ModuleType("torch")
        torch.distributed = distributed
        finish = Mock()
        module = load(
            "utils/utils.py",
            "clean_exit_under_test",
            {"torch": torch, "torch.distributed": distributed, "wandb": SimpleNamespace(finish=finish)},
        )
        logger = SimpleNamespace(error=lambda message: None)
        logger.opt = lambda **kwargs: logger
        with patch.object(module, "get_logger", lambda: logger):
            for enabled in (False, True):
                for asynchronous in (False, True):
                    for failed in (False, True):
                        with self.subTest(enabled=enabled, asynchronous=asynchronous, failed=failed):
                            finish.reset_mock()

                            def body():
                                if failed:
                                    raise ValueError("Role failed before or after monitor setup")
                                return 7

                            async def async_body():
                                return body()

                            wrapped = module.clean_exit(async_body if asynchronous else body)
                            with patch.dict(os.environ):
                                if enabled:
                                    os.environ["PRIME_ELASTIC_CONTEXT"] = "/owned/supervisor-context.json"
                                else:
                                    os.environ.pop("PRIME_ELASTIC_CONTEXT", None)
                                if failed:
                                    with self.assertRaises(SystemExit) as error:
                                        asyncio.run(wrapped()) if asynchronous else wrapped()
                                    assert error.exception.code == 1
                                else:
                                    assert (asyncio.run(wrapped()) if asynchronous else wrapped()) == 7
                            if enabled:
                                finish.assert_not_called()
                            elif failed:
                                finish.assert_called_once_with(exit_code=1)
                            else:
                                finish.assert_called_once_with()

    def test_default_off_wandb_calls_are_the_legacy_ones(self):
        monitor = self.monitor()

        monitor.log({"loss": 0.5, "step": 3}, step=3)
        monitor.close()

        self.assertEqual(
            self.calls,
            [
                ("init", {"id": None, "resume": None, "group": None, "config": {"max_steps": 500}}),
                ("settings", {"mode": "online"}),
                ("define_metric", "*", {"step_metric": "step"}),
                ("log", {"loss": 0.5, "step": 3}),
            ],
        )
        self.assertEqual((list(self.root.iterdir()), self.run.summary), ([], {}))

    def test_periodic_axis_prebinding_is_independent_of_step_wall_emission_order(self):
        for uid, axes in (
            ("step-first", ("shipping_step", "wall_time")),
            ("wall-first", ("wall_time", "shipping_step")),
        ):
            self.attempt(uid)
            writer = self.writer("orchestrator", uid)
            provider = self.monitor(elastic=writer.context)
            monitor = CanonicalMonitor(provider, writer)
            monitor.bind_metrics(["value/updates"], axis="wall_time")
            start = len(self.calls)
            for axis in axes:
                if axis == "wall_time":
                    monitor.log_event({"value/updates": 7}, axis=axis, step=1000.0)
                else:
                    monitor.log({"value/updates": 7}, step=5)
            rows = [entry[1] for entry in self.calls[start:] if entry[0] == "log"]
            assert {tuple(sorted(row.items())) for row in rows} == {
                (("_timestamp", 1000.0), ("value/updates", 7)),
                (("metrics/shipping_step/value/updates", 7), ("step", 5)),
            }
            restarted = self.monitor(elastic={**writer.context, "generation": 1}, resumed=True)
            restarted.bind_metrics(["value/updates"], axis="wall_time")
            assert restarted._bindings.bind("value/updates", "wall_time") == "value/updates"
            assert restarted._bindings.bind("value/updates", "shipping_step") == "metrics/shipping_step/value/updates"

    def test_enabled_generations_share_one_stream_with_explicit_per_key_axes_and_a_truthful_end(self):
        first = self.monitor(elastic=self.writer("trainer", generation=1).context, resumed=False)
        first.log({"loss": 0.5, "step": 41}, step=41)
        first.close()  # generation 1 parks
        second = self.monitor(elastic=self.writer("trainer", generation=2).context, resumed=True)
        second.log({"loss": 0.25, "step": 42}, step=42)
        second.log_event({"loss": 0.9, "step": 42.0}, axis="evaluation_cohort", step=40)
        second.log_event({"inference/agg/throughput": 12.0}, axis="wall_time", step=1700000000.0)
        second.close(terminal=True, outcome="cancelled")

        stream = {"id": "wandb-A-trainer", "resume": "allow", "group": "run"}
        open_state = (
            "settings",
            {
                "mode": "online",
                "x_update_finish_state": False,
                "symlink": False,
                "init_timeout": 90,
                "x_service_wait": 30,
                "finish_timeout": 30,
                "finish_timeout_raises": True,
            },
        )
        reattach_state = ("settings", {**open_state[1], "base_url": "https://api.wandb.ai"})
        on_step = {"step_metric": "step", "step_sync": False}
        self.assertEqual(
            self.calls,
            [
                ("init", {**stream, "config": self.requested}),
                open_state,
                ("define_metric", "loss", on_step),
                ("log", {"loss": 0.5, "step": 41}),
                ("finish", None),
                ("init", {**stream, "resume": "must", "config": None}),
                reattach_state,  # same confirmed target; the frozen config is not uploaded again
                ("define_metric", "loss", on_step),
                ("log", {"loss": 0.25, "step": 42}),  # the component step continues; nothing resets it
                (
                    "define_metric",
                    "metrics/evaluation_cohort/loss",
                    {"step_metric": "evaluation_cohort", "step_sync": False},
                ),
                ("log", {"metrics/evaluation_cohort/loss": 0.9, "step": 42.0, "evaluation_cohort": 40}),
                ("define_metric", "inference/agg/throughput", {"step_metric": "_timestamp", "step_sync": False}),
                ("log", {"inference/agg/throughput": 12.0, "_timestamp": 1700000000.0}),
                ("finish", None),
                ("init", {"id": "wandb-A-trainer", "resume": "must"}),
                (
                    "settings",
                    {
                        "mode": "online",
                        "x_update_finish_state": True,
                        "init_timeout": 60,
                        "finish_timeout": 60,
                        "finish_timeout_raises": True,
                        "symlink": False,
                        "base_url": "https://api.wandb.ai",
                    },
                ),
                ("finish", 1),  # cancelled is not a successful exit
            ],
        )
        self.assertEqual(
            self.run.summary,
            {"elastic_provider_rows": "uncertain; canonical reader is authoritative", "elastic_outcome": "cancelled"},
        )

    def test_setup_monitor_wraps_providers_only_under_an_elastic_context(self):
        environment = self.elastic_environment()

        disabled = self.setup_monitor({})
        files_when_disabled = sorted(path.name for path in self.root.rglob("*.jsonl"))
        other_rank = self.setup_monitor({**environment, "RANK": "1"})
        enabled = self.setup_monitor(environment)

        no_op = self.stubs["prime_rl.utils.monitor.base"].NoOpMonitor
        self.assertEqual((type(disabled), type(other_rank), files_when_disabled), (no_op, no_op, []))
        self.assertIsInstance(enabled, CanonicalMonitor)
        self.assertIsInstance(enabled.inner, no_op)
        enabled.log({"train/reward": 0.5}, step=1)
        self.assertEqual([r["metrics"] for r in self.read()[0]], [{"train/reward": 0.5}])

    def test_setup_monitor_does_not_attach_a_provider_whose_constructor_timed_out(self):
        environment = self.elastic_environment()
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()

        class SlowMonitor(Provider):
            def __init__(self, **kwargs):
                super().__init__()
                entered.set()
                release.wait(2)

            def close(self):
                closed.set()

        try:
            with patch.object(canonical_metrics, "PROVIDER_INIT_SECONDS", 0.02):
                enabled = self.setup_monitor(environment, wandb_monitor=SlowMonitor, wandb_config=self.config)
            assert entered.is_set() and not closed.is_set()
            enabled.log({"reward": 0.5}, step=1)
            enabled.close()
            context = enabled.writer.context
            receipt = canonical_metrics.provider_timeout_path(context, "SlowMonitor", "init")
            original = receipt.read_bytes()
            assert enabled.inner.history == [{"reward": 0.5}]
        finally:
            release.set()
        assert closed.wait(1)
        assert receipt.read_bytes() == original
        assert enabled.inner.history == [{"reward": 0.5}]
        assert [r["event_kind"] for r in self.read()[0]] == ["diagnostic", "sample", "close"]

    def test_elastic_sdk_initialization_has_one_attempt_and_no_retry_sleep(self):
        writer = self.writer("trainer")
        with (
            patch.object(self.module.wandb, "init", side_effect=ConnectionError("unavailable")) as initialize,
            patch.object(self.module.time, "sleep", side_effect=AssertionError("Elastic provider retried")),
            self.assertRaisesRegex(ConnectionError, "unavailable"),
        ):
            self.monitor(elastic=writer.context)
        assert initialize.call_count == 1
        assert initialize.call_args.kwargs["settings"]["init_timeout"] == 90
        writer.close()

    def test_timed_out_role_close_cannot_later_publish_its_terminal_state(self):
        writer = self.writer("trainer")
        provider = self.monitor(elastic=writer.context)
        entered, release = threading.Event(), threading.Event()
        late_done = threading.Event()

        def slow_finish():
            entered.set()
            release.wait(2)

        provider.wandb.finish = slow_finish
        publish = Mock(side_effect=AssertionError("Timed-out role claimed terminal delivery"))

        def close():
            provider.close(terminal=True, outcome="finished")
            late_done.set()

        from prime_rl.utils.elastic_execution import storage

        save = storage.atomic_json

        def delayed_timeout_receipt(*args, **kwargs):
            # The SDK returns before the timeout file is visible. Per-call
            # cancellation must already prevent a terminal delivery claim.
            release.set()
            assert late_done.wait(1)
            return save(*args, **kwargs)

        try:
            with (
                patch.object(self.module, "finalize_stream", publish),
                patch.object(storage, "atomic_json", delayed_timeout_receipt),
                self.assertRaises(TimeoutError),
            ):
                canonical_metrics.bounded_provider_call(
                    close,
                    context=writer.context,
                    provider="WandbMonitor",
                    phase="close",
                    limit=0.02,
                )
            assert entered.is_set()
            receipt = canonical_metrics.provider_timeout_path(writer.context, "WandbMonitor", "close")
            original = receipt.read_bytes()
            release.set()
            assert late_done.wait(1)
            assert receipt.read_bytes() == original
            publish.assert_not_called()
        finally:
            release.set()
            writer.close()

    def test_an_unavailable_wandb_provider_blocks_only_the_default_off_role(self):
        def unavailable(**arguments):
            raise ConnectionError("W&B init failed")

        environment = self.elastic_environment()

        with self.assertRaisesRegex(ConnectionError, "W&B init failed"):
            self.setup_monitor({}, wandb_monitor=unavailable, wandb_config=self.config)  # legacy behaviour
        enabled = self.setup_monitor(environment, wandb_monitor=unavailable, wandb_config=self.config)

        enabled.log({"train/reward": 0.5}, step=1)
        rows = self.read()[0]
        assert rows[0]["event_kind"] == "diagnostic"
        assert rows[0]["detail"]["reason"] == "provider_init_failed"
        assert [r["metrics"] for r in rows if r["event_kind"] != "diagnostic"] == [{"train/reward": 0.5}]
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("canonical metrics continue", self.warnings[0])

    def test_planned_generation_preserves_axis_binding_run_id_and_first_config_upload(self):
        self.attempt("A")
        first = self.monitor(elastic=self.writer("trainer", "A").context)
        first.log({"loss": 0.5, "evaluation_cohort": 0.25}, step=1)  # a metric named like a later axis
        first.close()
        context = self.writer("trainer", "A", generation=1).context
        self.requested_path.unlink()  # a reattachment never reads the request again
        second = self.monitor(elastic=context, resumed=False)
        second.log_event({"loss": 0.75, "evaluation_cohort": 0.5}, axis="evaluation_cohort", step=2)
        # Neither the earlier series nor the event's own metric of that name is overwritten or dropped.
        assert self.calls[-1] == (
            "log",
            {
                "metrics/evaluation_cohort/loss": 0.75,
                "metrics/evaluation_cohort/evaluation_cohort": 0.5,
                "metrics/~axis/evaluation_cohort": 2,
            },
        )
        second.log_event({"custom/value": 7}, axis="step", step=99)
        assert self.calls[-1] == ("log", {"custom/value": 7, "metrics/~axis/step": 99})
        inits = [entry[1] for entry in self.calls if entry[0] == "init"]
        assert inits[0]["config"] == self.requested
        assert inits[1]["config"] is None
        assert inits[0]["id"] == inits[1]["id"] == "wandb-A-trainer"
        bindings = json.loads((Path(context["metric_state_dir"]) / "provider-axes.json").read_text())
        assert bindings["loss"]["axis"] == "policy_update"
        assert bindings["metrics/evaluation_cohort/loss"]["axis"] == "evaluation_cohort"
        assert bindings["metrics/~axis/evaluation_cohort"] == {
            "key": "evaluation_cohort",
            "axis": "evaluation_cohort",
            "step_field": True,
        }
        with self.assertRaisesRegex(ValueError, "identity cannot change"):
            self.monitor(elastic={**context, "wandb_run_id": "another-run"})

    def test_trainer_without_a_readable_launch_request_does_not_upload_its_rung_config(self):
        """Older or damaged contexts: no upload, the marker stays NOT_REQUESTED and metrics continue."""
        old_style = self.root / "requested.json"  # a whole trainer config, without a role section
        old_style.write_text(json.dumps(self.requested))
        undecodable = self.root / "undecodable.json"
        undecodable.write_bytes(b'{"trainer": "\xff"}')
        for index, binding in enumerate((None, str(old_style), str(undecodable), str(self.root / "absent.json"))):
            with self.subTest(binding=binding):
                attempt = f"A{index}"
                self.attempt(attempt)
                context = self.writer("trainer", attempt).context
                if binding is None:
                    del context["requested_run_config"]
                else:
                    context["requested_run_config"] = binding
                monitor = self.monitor(elastic=context)
                monitor.log({"loss": 0.5}, step=1)
                inits = [entry[1] for entry in self.calls if entry[0] == "init"]
                assert inits[-1]["config"] is None
                state = json.loads((Path(context["metric_state_dir"]) / "wandb-stream.json").read_text())
                assert (state["config_upload_state"], state["config_uploaded"]) == ("NOT_REQUESTED", False)
                assert self.calls[-1] == ("log", {"loss": 0.5, "step": 1})
        assert sum("no readable launch-time request" in warning for warning in self.warnings) == 4

    def test_uncertain_config_upload_is_not_reissued_by_a_planned_generation(self):
        self.attempt("A")
        context = self.writer("trainer", "A").context
        with patch.object(self.module.wandb, "init", side_effect=RuntimeError("reply unknown")):
            with self.assertRaisesRegex(RuntimeError, "reply unknown"):
                self.monitor(elastic=context)
        state_path = Path(context["metric_state_dir"]) / "wandb-stream.json"
        unconfirmed = json.loads(state_path.read_text())
        assert unconfirmed["config_upload_state"] == "ISSUED" and "confirmed_target" not in unconfirmed
        self.monitor(elastic=self.writer("trainer", "A", generation=1).context)
        inits = [entry[1] for entry in self.calls if entry[0] == "init"]
        assert inits[-1]["config"] is None
        assert json.loads(state_path.read_text())["config_uploaded"] is False
        assert any("uncertain" in warning for warning in self.warnings)

    def test_confirmed_target_overrides_changed_role_and_owner_environment_defaults(self):
        self.config.entity = None
        for mode, run_id in (("online", "wandb-online-trainer"), ("shared", "wandb-shared-trainer")):
            with self.subTest(mode=mode):
                self.attempt(mode)
                context = self.writer("trainer", mode).context
                self.init_arguments.clear()
                with patch.dict(
                    os.environ,
                    {"WANDB_MODE": mode, "WANDB_ENTITY": "role-team", "WANDB_BASE_URL": "https://role.example"},
                ):
                    self.module.WandbMonitor(self.config, output_dir=self.root, elastic=context).close()
                target = {
                    "entity": "role-team",
                    "project": "proofs",
                    "run_id": run_id,
                    "base_url": "https://role.example",
                }
                state = json.loads((Path(context["metric_state_dir"]) / "wandb-stream.json").read_text())
                assert state["entity"] is None and state["confirmed_target"] == target

                with patch.dict(
                    os.environ,
                    {
                        "WANDB_MODE": mode,
                        "WANDB_ENTITY": "different-team",
                        "WANDB_BASE_URL": "https://different.example",
                    },
                ):
                    self.module.WandbMonitor(
                        self.config,
                        output_dir=self.root,
                        elastic={**context, "generation": 1, "incarnation": "next-generation"},
                    ).close()
                    assert self.module.finalize_stream(
                        run_id,
                        project=target["project"],
                        entity=target["entity"],
                        base_url=target["base_url"],
                        outcome="cancelled",
                        mode=mode,
                    )
                assert [
                    (row["entity"], row["settings"].get("base_url"), row["resume"]) for row in self.init_arguments
                ] == [
                    (None, None, "allow"),
                    ("role-team", "https://role.example", "must"),
                    ("role-team", "https://role.example", "must"),
                ]

    def test_unconfirmed_or_different_online_target_cannot_publish_terminal_outcome(self):
        wrong = SimpleNamespace(
            id="run",
            project="proofs",
            entity="wrong-owner-default",
            settings=SimpleNamespace(base_url="https://api.wandb.ai"),
            summary={},
            finish=lambda **kwargs: self.calls.append(("wrong-finish", kwargs)),
        )
        for mode in ("online", "shared"):
            with self.subTest(mode=mode):
                assert not self.module.finalize_stream(
                    "run", project="proofs", entity=None, outcome="cancelled", mode=mode
                )
                assert self.init_arguments == []
                with patch.object(self.module.wandb, "init", return_value=wrong) as init:
                    assert not self.module.finalize_stream(
                        "run",
                        project="proofs",
                        entity="role-team",
                        base_url="https://api.wandb.ai",
                        outcome="finished",
                        mode=mode,
                    )
                assert init.call_args.kwargs["resume"] == "must"
                assert wrong.summary == {} and self.calls == []

    def test_cold_attempt_uses_a_new_provider_and_axis_state_grouped_by_logical_run(self):
        self.attempt("A")
        first_context = self.writer("trainer", "A").context
        first = self.monitor(elastic=first_context)
        first.log({"loss": 0.5}, step=10)
        first.close()
        self.attempt("B", parent="A", cuts={"trainer": {"axis": "policy_update", "step": 4}})
        context = self.writer("trainer", "B").context
        second = self.monitor(elastic=context)
        second.log({"loss": 0.75}, step=5)
        inits = [entry[1] for entry in self.calls if entry[0] == "init"]
        assert [entry["id"] for entry in inits] == ["wandb-A-trainer", "wandb-B-trainer"]
        assert [entry["group"] for entry in inits] == ["run", "run"]
        assert [entry["config"] for entry in inits] == [self.requested, self.requested]
        assert context["metric_state_dir"] != first_context["metric_state_dir"]


class OrchestratorCallSiteTests(LogicalRun):
    """The orchestrator's own evaluation metric call sites, run from its source against light doubles.

    The module itself needs the training stack, so its methods are compiled out of the file.
    """

    def setUp(self):
        super().setUp()
        source = (COMPONENT / "src/prime_rl/orchestrator/orchestrator.py").read_text()
        owner = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Orchestrator")
        names = ("evaluation_cohort", "report_interrupted_evaluations", "finalize_eval_batch")
        methods = [node for node in owner.body if getattr(node, "name", None) in names]
        quiet = SimpleNamespace(success=lambda message: None, warning=lambda message: None)
        self.namespace = {
            "asyncio": asyncio,
            "time": SimpleNamespace(perf_counter=lambda: 0.0),
            "EvalBatch": object,
            "get_logger": lambda: quiet,
            "format_time": str,
            "public_rollout_record": lambda rollout: {},
            "get_rollout_dir": lambda output_dir: output_dir,
            "get_step_path": lambda directory, step: directory / f"step_{step}",
            "save_rollouts": lambda records, path: None,
        }
        exec(compile(ast.Module(body=methods, type_ignores=[]), "orchestrator.py", "exec"), self.namespace)

    def orchestrator(self, monitor, context):
        class Rollouts(list):
            effective = property(lambda self: Rollouts(r for r in self if not r.errored))
            metrics = property(lambda self: Metrics(len(self)))

        class Metrics:
            def __init__(self, count):
                self.count = count

            def to_wandb(self, prefix, subset):
                return {f"{prefix}/{subset}/count": self.count}

            def __getattr__(self, name):
                return SimpleNamespace(mean=lambda: 0.0)

        environment = SimpleNamespace(config=SimpleNamespace(group_size=2), examples=["task-0", "task-1"])
        fake = SimpleNamespace(
            execution_context=context,
            monitor=monitor,
            config=SimpleNamespace(output_dir=self.root),
            eval_envs=SimpleNamespace(get=lambda name: environment),
            eval_triggered_at={("proofs", 40): 0.0, ("proofs", 60): 0.0},
        )
        for name in ("evaluation_cohort", "report_interrupted_evaluations", "finalize_eval_batch"):
            setattr(fake, name, self.namespace[name].__get__(fake))
        rollouts = [SimpleNamespace(policy_version=version, errored=version == 39) for version in (38, 39, 39)]
        return fake, SimpleNamespace(env_name="proofs", step=40, rollouts=Rollouts(rollouts))

    def test_evaluation_metrics_use_the_cohort_axis_and_pending_cohorts_are_reported_discarded(self):
        self.attempt("A")
        writer = self.writer("orchestrator")
        orchestrator, batch = self.orchestrator(CanonicalMonitor(Provider(), writer), writer.context)

        asyncio.run(orchestrator.finalize_eval_batch(batch))
        orchestrator.report_interrupted_evaluations()

        rows, _ = self.read()
        identity = {"attempt_uid": "A", "branch_id": "A", "env": "proofs"}
        bounds = {"lower_bound": 38, "lower_bound_basis": "group_start_version", "group_start_version_max": 39}
        counts = {"expected_rollouts": 4, "returned_rollouts": 3, "effective_rollouts": 1}
        self.assertEqual(
            [(r["event_kind"], r["step_axis"], r["step"], r["detail"]) for r in rows],
            [
                (
                    "sample",
                    "evaluation_cohort",
                    40,
                    {
                        **identity,
                        "cohort_id": "A/A/proofs/40",
                        "trigger_step": 40,
                        "state": "partial",
                        **counts,
                        "source_policy": {**bounds, "upper_bound": None, "provenance": "mixed"},
                    },
                ),
                (
                    "diagnostic",
                    "evaluation_cohort",
                    60,
                    {
                        **identity,
                        "cohort_id": "A/A/proofs/60",
                        "trigger_step": 60,
                        "reason": "evaluation_interrupted",
                        "state": "discarded",
                        "resume": "ordinary restart keeps no evaluation journal",
                    },
                ),
            ],
        )
        self.assertEqual(
            rows[0]["metrics"],
            {
                "eval/proofs/all/count": 3,
                "eval/proofs/effective/count": 1,
                "eval/proofs/policy_version": 38.0,
                "step": 40.0,
            },
        )

    def test_default_off_evaluation_metrics_still_go_through_the_ordinary_log_call(self):
        provider = Provider()
        orchestrator, batch = self.orchestrator(provider, None)

        asyncio.run(orchestrator.finalize_eval_batch(batch))

        expected = {"eval/proofs/all/count": 3, "eval/proofs/effective/count": 1, "eval/proofs/policy_version": 38.0}
        self.assertEqual(provider.calls, [("log_eval_samples", "proofs", 40), ("log", {**expected, "step": 40.0}, 40)])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_completed_empty_evaluation_is_not_reported_interrupted(self):
        self.attempt("A")
        writer = self.writer("orchestrator")
        orchestrator, batch = self.orchestrator(CanonicalMonitor(Provider(), writer), writer.context)
        batch.rollouts.clear()
        asyncio.run(orchestrator.finalize_eval_batch(batch))
        orchestrator.report_interrupted_evaluations()
        rows, _ = self.read()
        assert [(row["step"], row["detail"]["state"]) for row in rows] == [(40, "empty"), (60, "discarded")]
        assert rows[0]["detail"]["returned_rollouts"] == 0
        assert ("proofs", 40) not in orchestrator.eval_triggered_at


class ReviewedMetricBoundaryTests(LogicalRun):
    def test_replaced_stream_cannot_substitute_new_bytes_for_a_verified_snapshot(self):
        self.attempt("A")
        first = self.writer("trainer", incarnation="first")
        second = self.writer("trainer", incarnation="second")
        first.record({"loss": 1.0}, step=1)
        second.record({"loss": 2.0}, step=2)
        first.close()
        second.close()
        snapshot = iter_records(self.root)
        assert next(snapshot)["metrics"] == {"loss": 1.0}
        replacement = json.loads(second.path.read_text().splitlines()[0])
        replacement["metrics"] = {"loss": 9.0}
        second.path.unlink()
        second.path.write_text(json.dumps(replacement) + "\n")
        assert [row["metrics"] for row in snapshot] == [{}, {"loss": 2.0}, {}]
        assert [row["metrics"] for row in iter_records(self.root)] == [{"loss": 1.0}, {}, {"loss": 9.0}]

    def test_abandoning_snapshot_closes_its_private_conflict_database(self):
        import sqlite3
        from concurrent.futures import ThreadPoolExecutor

        self.attempt("A")
        writer = self.writer("trainer")
        writer.record({"loss": 0.5}, step=1)
        writer.close()
        connect = sqlite3.connect
        opened = []

        def capture(name, **options):
            assert name == ""  # SQLite creates an automatically removed private temporary file.
            db = connect(name, **options)
            opened.append(db)
            return db

        with patch.object(sqlite3, "connect", side_effect=capture):
            snapshot = iter_records(self.root)
            assert next(snapshot)["metrics"] == {"loss": 0.5}
            with ThreadPoolExecutor(1) as worker:
                assert worker.submit(next, snapshot).result()["event_kind"] == "close"
                worker.submit(snapshot.close).result()
        with self.assertRaises(sqlite3.ProgrammingError):
            opened[0].execute("SELECT 1")

    def test_index_preserves_numeric_step_equality_and_arbitrary_precision(self):
        self.attempt("A")
        first = self.writer("trainer", incarnation="first")
        second = self.writer("trainer", incarnation="second")
        first.record({"loss": 1.0}, step=-0.0)
        second.record({"loss": 1.0}, step=0)
        first.record({"loss": 1.0}, step=10**30)
        second.record({"loss": 1.0}, step=10**30 + 1)
        rows, diagnostics = self.read()
        assert [r["step"] for r in rows] == [10**30, 10**30 + 1]
        assert [(reason, detail["step"], detail["incarnations"]) for reason, detail in diagnostics] == [
            ("ambiguous_writer_step", -0.0, ["first", "second"]),
        ]
        assert type(diagnostics[0][1]["step"]) is float
        first.close()
        second.close()

    def test_generation_conflict_uses_the_first_update_step_type(self):
        self.attempt("A")
        first = self.writer("trainer", incarnation="sample")
        first.record({}, step=-0.0)
        first.close()
        for generation in (1, 2):
            writer = self.writer("trainer", generation=generation)
            writer.fragment({"loss": 0.5}, 0)
            writer.complete_update(0)
            writer.close()
        _, diagnostics = self.read()
        step = next(detail["step"] for reason, detail in diagnostics if reason == "ambiguous_update_generation")
        assert type(step) is int and step == 0

    def test_live_append_after_conflict_scan_is_deferred_to_the_next_snapshot(self):
        self.attempt("A")
        first = self.writer("orchestrator", incarnation="first")
        second = self.writer("orchestrator", incarnation="second")
        first.record({"reward": 0.4}, step=11)
        first.record({"reward": 0.5}, step=12)
        second.record({"reward": 0.9}, step=11)
        snapshot = iter_records(self.root)
        initial = next(snapshot)  # Its conflict diagnostic proves the pre-scan finished.
        assert initial["reason"] == "ambiguous_writer_step" and initial["detail"]["step"] == 11
        second.record({"reward": 0.9}, step=12)
        second.record({"reward": 0.8}, step=13)
        rows = [r for r in snapshot if r.get("source") != "reader"]
        assert [(r["incarnation"], r["step"]) for r in rows] == [("first", 12)]
        rows, diagnostics = self.read()
        assert [r["step"] for r in rows] == [13]
        assert [(reason, detail["step"]) for reason, detail in diagnostics] == [
            ("ambiguous_writer_step", 11),
            ("ambiguous_writer_step", 12),
        ]
        first.close()
        second.close()

    def test_bounded_stream_does_not_drain_an_oversized_tail_into_later_appends(self):
        self.attempt("A")
        writer = self.writer("orchestrator")
        writer.record({"reward": 0.5}, step=1)
        record = writer.path.read_bytes()
        with writer.path.open("ab") as stream:
            stream.write(b"x" * (canonical_metrics.MAX_RECORD_BYTES + 7))
            boundary = stream.tell()
            stream.write(b"\n" + record)
        records = list(canonical_metrics.iter_stream(writer.path, stop_at=boundary))
        assert [r.get("step") for r in records if r.get("source") != "reader"] == [1]
        assert [r["reason"] for r in records if r.get("source") == "reader"] == ["oversize_record"]
        writer.close()

    def test_foreign_branch_cannot_supply_or_suppress_selected_metrics(self):
        self.attempt("A")
        writer = self.writer("value_trainer")
        writer.record({"reward": 0.5}, step=1)
        foreign = json.loads(writer.path.read_text())
        foreign.update(branch_id="other-branch", metrics={"reward": 99})
        writer.path.with_name("foreign.jsonl").write_text(json.dumps(foreign) + "\n")
        rows, diagnostics = self.read()
        assert [(r["branch_id"], r["metrics"]) for r in rows] == [("A", {"reward": 0.5})]
        assert [reason for reason, _ in diagnostics] == ["foreign_record"]

    def test_distinct_writers_at_a_fractional_step_are_ambiguous(self):
        self.attempt("A")
        for incarnation in ("first", "second"):
            self.writer("orchestrator", incarnation=incarnation).record(
                {"throughput": 10}, step=1700000000.5, axis="wall_time"
            )
        rows, diagnostics = self.read()
        assert rows == []
        assert [reason for reason, _ in diagnostics] == ["ambiguous_writer_step"]

    def test_malformed_numeric_or_reserved_fields_do_not_hide_other_records(self):
        self.attempt("A")
        writer = self.writer("value_trainer")
        writer.record({"reward": 0.5}, step=1)
        valid = json.loads(writer.path.read_text())
        invalid = [
            {**valid, "metrics": {"reward": "OVERFLOW"}},
            {**valid, "source": "reader"},
            {**valid, "source": "reader", "detail": []},
        ]
        large = {**valid, "event_id": "large-step", "step": 10**400}
        writer.path.with_name("numeric.jsonl").write_text(
            "".join(json.dumps(row).replace('"OVERFLOW"', "1e999") + "\n" for row in [*invalid, large])
        )
        rows, diagnostics = self.read()
        assert sorted(r["step"] for r in rows) == [1, 10**400]
        assert [reason for reason, _ in diagnostics] == ["corrupt_record"] * 3

    def test_descendant_critic_reset_breaks_every_earlier_ancestor(self):
        self.attempt("A")
        self.writer("value_trainer", "A").record({"value/mae": 0.5}, step=3)
        self.writer("trainer", "A").record({"loss": 1.0}, step=2)
        self.attempt(
            "B",
            parent="A",
            cuts={
                "trainer": {"axis": "policy_update", "step": 2},
                "value_trainer": {"axis": "value_update", "step": 3},
            },
        )
        self.writer("value_trainer", "B").record({"value/mae": 0.4}, step=4)
        self.attempt("C", parent="B", cuts={"trainer": {"axis": "policy_update", "step": 5}})
        self.writer("value_trainer", "C").record({"value/mae": 0.8}, step=1)

        rows, diagnostics = self.read()

        assert [
            (r["attempt_uid"], r["step"]) for r in rows if r["role"] == "value_trainer" and r["event_kind"] == "sample"
        ] == [("C", 1)]
        assert [(r["attempt_uid"], r["step"]) for r in rows if r["role"] == "trainer"] == [("A", 2)]
        assert [(d["attempt_uid"], d["role"]) for reason, d in diagnostics if reason == "ancestor_without_cut"] == [
            ("A", "value_trainer"),
            ("B", "value_trainer"),
        ]

    def test_later_rollback_or_axis_change_also_limits_earlier_ancestors(self):
        self.attempt("A")
        writer = self.writer("value_trainer", "A")
        writer.record({"value/mae": 0.5}, step=3)
        writer.record({"value/mae": 0.4}, step=7)
        self.attempt("B", parent="A", cuts={"value_trainer": {"axis": "value_update", "step": 7}})
        self.writer("value_trainer", "B").record({"value/mae": 0.3}, step=8)
        self.attempt("C", parent="B", cuts={"value_trainer": {"axis": "value_update", "step": 5}})
        rows, _ = self.read()
        assert [(r["attempt_uid"], r["step"]) for r in rows if r["event_kind"] == "sample"] == [("A", 3)]

        self.attempt("C", parent="B", cuts={"value_trainer": {"axis": "another_axis", "step": 5}})
        rows, _ = self.read()
        assert not [r for r in rows if r["event_kind"] == "sample"]

    def test_all_conflicting_incarnations_are_withheld_for_every_role(self):
        self.attempt("A")
        for role in ("trainer", "orchestrator", "value_trainer"):
            for incarnation, value in (("abandoned", 1.0), ("replacement", 2.0)):
                writer = self.writer(role, incarnation=incarnation)
                if role == "trainer":
                    writer.fragment({"loss": value}, 4)
                    writer.complete_update(4)
                else:
                    writer.record({"reward": value}, step=4)
            rows, diagnostics = self.read()
            assert not [row for row in rows if row["role"] == role]
            assert any(reason == "ambiguous_writer_step" and detail["role"] == role for reason, detail in diagnostics)

    def test_malformed_writer_identity_is_diagnostic_before_conflict_selection(self):
        self.attempt("A")
        writer = self.writer("orchestrator")
        writer.record({"reward": 1.0}, step=1)
        malformed = json.loads(writer.path.read_text())
        malformed.pop("incarnation")
        writer.path.with_name("malformed.jsonl").write_text(json.dumps(malformed) + "\n")
        rows, diagnostics = self.read()
        assert len(rows) == 1 and rows[0]["metrics"] == {"reward": 1.0}
        assert [reason for reason, _ in diagnostics] == ["corrupt_record"]

    def test_ancestor_wall_time_retains_raw_metrics_and_original_detail(self):
        self.attempt("A")
        writer = self.writer("orchestrator")
        writer.record({"inference/agg/throughput": 12.0}, step=1700000000, axis="wall_time", detail={"coverage": 0.5})
        self.attempt("B", parent="A", cuts={"orchestrator": {"axis": "shipping_step", "step": 2}})
        rows, _ = self.read()
        assert len(rows) == 1
        assert (
            rows[0]["event_kind"],
            rows[0]["lineage"],
            rows[0]["original_event_kind"],
            rows[0]["reader_reason"],
        ) == ("diagnostic", "ancestor_unqualified", "sample", "ancestor_without_cut")
        assert rows[0]["metrics"] == {"inference/agg/throughput": 12.0}
        assert rows[0]["detail"] == {"coverage": 0.5}

    def test_provider_without_event_axis_is_a_visible_canonical_gap(self):
        self.attempt("A")
        calls, warnings = [], []
        provider = SimpleNamespace(history=[], log=lambda *args, **kwargs: calls.append((args, kwargs)))
        monitor = CanonicalMonitor(provider, self.writer("orchestrator"), warn=warnings.append)
        for step in (10, 11):
            monitor.log_event({"eval/reward": 0.5}, axis="evaluation_cohort", step=step)
        rows, _ = self.read()
        gaps = [row for row in rows if row["event_kind"] == "diagnostic"]
        assert len(gaps) == 1 and gaps[0]["detail"]["reason"] == "provider_axis_unsupported"
        assert monitor.unsupported_axes == {("SimpleNamespace", "evaluation_cohort"): 2}
        assert len(warnings) == 1 and calls == []

    def test_raw_counter_scope_and_global_denominators_are_producer_declared(self):
        self.attempt("A")
        monitor = CanonicalMonitor(Provider(), self.writer("trainer"))
        scope = {
            "population": "mixed_native",
            "rank": 0,
            "world_size": 8,
            "counters": {"total_samples": "rank_local_microbatches"},
        }
        monitor.set_metric_scope(scope)
        with self.assertRaisesRegex(ValueError, "metadata bound"):
            monitor.set_metric_scope({"population": "x" * 4097})
        monitor.log({"total_samples": 3, "loss": 0.5}, step=1)
        monitor.complete_update(1, comparable={"rl_denominator": 128})
        rows, _ = self.read()
        assert rows[0]["metrics"] == {"total_samples": 3, "loss": 0.5}
        assert rows[0]["metric_scope"] == scope
        assert rows[0]["comparable"] == {"rl_denominator": 128}


if __name__ == "__main__":
    unittest.main()
