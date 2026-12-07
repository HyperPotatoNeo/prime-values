import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import feedback
from feedback import KEYS, capture, gpus_per_node, load_studies, save_record
from recommendation import _rates, recommend

PROFILE = {
    "model": "Qwen3.5-4B",
    "backend": "vllm",
    "hardware": "8xH200",
    "family": "qwen3.5",
    "reward_path": "rg",
    "layout": "disaggregated",
    "batch_size": 512,
    "group_size": 8,
    "quota": 768,
    "trainer_context": 8192,
    "trainer_unit": 1,
    "inference_unit": 1,
    "roles": [{"name": "policy", "calls": 1, "output_tokens": 6144}],
}
URL = "https://example.org/measurements/arm-a"
REPO_PATH = "measurements/sizing/README.md#arm-b"


def update(step, when, run="run-a", role="trainer", incarnation="trainer-0001", world_size=16, **extra):
    return {
        "schema_version": 1,
        "event_id": f"update/{role}/{incarnation}/{step}",
        "event_kind": "update",
        "run_uid": run,
        "attempt_uid": f"{run}-attempt",
        "branch_id": "main",
        "role": role,
        "incarnation": incarnation,
        "generation": 0,
        "term": 1,
        "metric_stream_id": "s",
        "step_axis": "policy_update",
        "step": step,
        "observed_at": when,
        "clock": "utc_epoch_skew_unknown",
        "metric_scope": {"population": "mixed_native", "rank": 0, "world_size": world_size},
        "metrics": {"time/step": 10.0, "secret/token": "do-not-copy"},
        **extra,
    }


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = self.root / "store"
        self.count = 0

    def tearDown(self):
        self.temp.cleanup()

    def trace(self, rows, noise=True):
        self.count += 1
        path = self.root / f"trace-{self.count}.jsonl"
        with path.open("w") as stream:
            if noise:
                stream.write('{"event_kind": "update", "step_axis": "policy_upd\n')  # partial first row
            for row in rows:
                if noise:
                    stream.write(
                        json.dumps({"event_kind": "sample", "step_axis": "wall_time", "role": "orchestrator"}) + "\n"
                    )
                    stream.write(json.dumps({"event_kind": "diagnostic", "source": "reader"}) + "\n")
                stream.write(json.dumps(row) + "\n")
            if noise:
                stream.write('{"event_kind": "update", "step')  # torn last row
        return path

    def steady(self, run="run-a", first=0, last=12, origin=1000.0, period=10.0, **extra):
        return [
            update(step, origin + period * step + (0.3 if step % 3 else 0.0), run=run, **extra)
            for step in range(first, last + 1)
        ]

    def capture(
        self,
        path,
        block="block-1",
        evidence="ev-1",
        trainer=2,
        inference=2,
        service=0,
        first=2,
        last=10,
        profile=PROFILE,
    ):
        return capture(
            path,
            block_id=block,
            evidence=evidence,
            profile=profile,
            trainer_nodes=trainer,
            inference_nodes=inference,
            service_nodes=service,
            first_step=first,
            last_step=last,
        )


class CaptureTest(Base):
    def test_record_config_uses_the_measured_credit_rule(self):
        import advisory
        from profiles import Workload

        profile = {
            **PROFILE,
            "reward_path": "shared-policy:sparse_rl:proof_review:sol-sync",
            "judge_credit_rule_version": 2,
        }
        config = self.root / "run.toml"
        config.touch()
        trace = self.trace(self.steady())
        args = [
            "plan.py", "record", "--config", str(config), "--hardware", profile["hardware"],
            "--feedback-dir", str(self.store), "--trace", str(trace), "--block", "trial", "--evidence", URL,
            "--trainer-nodes", "2", "--inference-nodes", "2", "--service-nodes", "0", "--first-step", "2", "--last-step", "10",
        ]  # fmt: skip
        with (
            mock.patch.object(advisory, "resolve_config", return_value=Workload(profile, 0, ())),
            mock.patch.object(sys, "argv", args),
            redirect_stdout(StringIO()),
        ):
            error = StringIO()
            with self.assertRaises(SystemExit), redirect_stderr(error):
                advisory.main()
            self.assertIn("needs the deployed rule", error.getvalue())
            self.assertFalse(self.store.exists())
            args.extend(["--judge-credit-rule-version", "1"])
            advisory.main()
        (record,) = self.store.glob("*.json")
        self.assertEqual(json.loads(record.read_text())["profile"]["judge_credit_rule_version"], 1)

    def test_shared_judge_exposure_counts_only_timed_updates_and_qualifies_each_arm(self):
        logical, raw = "loss/logical_judge_rl_tokens", "loss/judge_rl_tokens"
        judge = {"name": "judge", "calls": 1, "output_tokens": 128, "serial_draws": 1.7}
        profile = {
            **PROFILE,
            "reward_path": "shared-policy:sparse_rl:proof_review:sol-sync:proposer-sol-p0.1",
            "judge_credit_rule_version": 2,
            "roles": [judge],
        }

        def record(run, trainer, samples, block="block-1", period=10.0):
            rows = self.steady(run=run, last=3, world_size=8 * trainer, period=period)
            for row, sample in zip(rows, [{logical: 999}, *samples], strict=True):
                row["metric_scope"]["cp"] = 2
                row["comparable"] = sample
            result = self.capture(
                self.trace(rows),
                profile=profile,
                first=0,
                last=3,
                trainer=trainer,
                inference=4 - trainer,
                evidence=run,
                block=block,
            )
            save_record(self.store, result)
            return result

        good = record("complete", 2, [{raw: 12}, {logical: 0}, {logical: 4, raw: 8}])
        self.assertEqual(good["judge_exposure"], dict(covered_updates=3, positive_updates=2, logical_tokens=10))
        partial = record("partial", 1, [{}, {raw: 5}, {raw: 6}])
        self.assertEqual(partial["judge_exposure"], dict(covered_updates=1, positive_updates=1, logical_tokens=3))
        record("zero", 3, [{logical: 0}] * 3)
        self.assertNotIn("judge_exposure", record("legacy", 1, [{}] * 3))

        def advice(query):
            return recommend(query, max_nodes=4, service_nodes=0, studies=load_studies(self.store))

        record("one-positive", 1, [{logical: 0}, {logical: 1}, {logical: 0}])
        first = advice(profile)  # Two healthy splits plus failed repeats in this same block.
        self.assertEqual(first["matched_studies"], 0)
        self.assertEqual({a["run_uid"] for a in first["excluded"][0]["arms"]}, {"partial", "zero", "legacy"})
        without_serial_hint = {**profile, "roles": [{k: v for k, v in judge.items() if k != "serial_draws"}]}
        self.assertEqual(advice(without_serial_hint)["matched_studies"], 0)
        readout = {
            **profile,
            "reward_path": "shared-policy:sparse_rl:proof_review:sol-off",
            "roles": [{**judge, "serial_draws": 1}],
        }
        del readout["judge_credit_rule_version"]
        control = {**load_studies(self.store)[0], "profile": readout}
        self.assertEqual(recommend(readout, max_nodes=4, service_nodes=0, studies=[control])["matched_studies"], 1)
        record("fresh-a", 1, [{logical: 0}, {logical: 1}, {logical: 0}], block="fresh")
        record("fresh-b", 2, [{logical: 2}] * 3, block="fresh")
        record("fresh-repeat", 1, [{logical: 1}] * 3, block="fresh", period=30.0)
        support = advice(profile)["supporting_evidence"][0]
        self.assertEqual({a["run_uid"] for a in support["arms"]}, {"fresh-a", "fresh-b", "fresh-repeat"})
        self.assertEqual(support["evidence"], "fresh-a + fresh-b + fresh-repeat")
        transient = next(s for s in load_studies(self.store) if s["study_id"] == "fresh")
        # A legacy or unclassified timing cannot stand in for a different sparse-judge workload.
        unknown = profile.copy()
        del unknown["judge_credit_rule_version"]
        historical = {**profile, "judge_credit_rule_version": 1}
        for query, measured in ((profile, historical), (historical, profile), (profile, unknown), (unknown, unknown)):
            with self.subTest(
                query=query.get("judge_credit_rule_version"), arm=measured.get("judge_credit_rule_version")
            ):
                result = recommend(query, max_nodes=4, service_nodes=0, studies=[{**transient, "profile": measured}])
                self.assertEqual((result["status"], result["matched_studies"]), ("cold_start", 0))
        # An exposure in the provenance alone cannot qualify a timing from another arm.
        self.assertAlmostEqual(_rates(transient, [(1, 3)])[(1, 3)], 6 / (30 + 90))
        transient["arms"][0]["judge_exposure"] = transient["measurements"][0].pop("judge_exposure")
        self.assertEqual(recommend(profile, max_nodes=4, service_nodes=0, studies=[transient])["matched_studies"], 0)

        for extra, expected in (
            ({"missing": {"*": "oversize"}}, None),
            ({"missing": {f"comparable/{logical}": "nonfinite:nan"}}, None),
            ({"comparable": {raw: 12, logical: 7}}, None),
            ({"metric_scope": {"world_size": 16, "cp": 3}}, None),
            ({"metric_scope": {"world_size": 16, "cp": 2}}, 6),
        ):
            row = {"comparable": {raw: 12}, "metric_scope": {"cp": 2, "world_size": 16}, **extra}
            self.assertEqual(feedback._logical_judge_tokens(row), expected)
        invalid = {**good, "judge_exposure": {**good["judge_exposure"], "covered_updates": 4}}
        invalid["record_id"] = feedback._digest(invalid)
        with self.assertRaisesRegex(ValueError, "exposure"):
            save_record(self.store, invalid)

    def test_noisy_canonical_trace_uses_last_minus_first_completed_update(self):
        rows = self.steady()
        record = self.capture(self.trace(rows))
        self.assertEqual(set(record), KEYS)
        self.assertEqual(record["updates"], 8)
        self.assertAlmostEqual(record["seconds"], rows[10]["observed_at"] - rows[2]["observed_at"])
        self.assertEqual(
            record["source"],
            {
                "run_uid": "run-a",
                "attempt_uid": "run-a-attempt",
                "branch_id": "main",
                "incarnation": "trainer-0001",
                "generation": 0,
            },
        )
        self.assertNotIn("do-not-copy", json.dumps(record))
        self.assertNotIn(str(self.root), json.dumps(record))
        self.assertEqual(self.capture(self.trace(rows, noise=False)), record)  # Identity is not the path.

    def test_rejects_invalid_windows(self):
        rows = self.steady()
        cases = {
            "missing": rows[:5] + rows[6:],
            "duplicate": rows[:6] + [rows[5]] + rows[6:],
            "replayed": rows + [update(4, 2000.0)],
            "out of time order": rows[:5] + [{**rows[5], "observed_at": rows[4]["observed_at"]}] + rows[6:],
            "nonfinite": rows[:5] + [{**rows[5], "observed_at": float("nan")}] + rows[6:],
            "wrong role": rows + [update(20, 3000.0, role="inference")],
            "other incarnation": rows[:5] + [{**rows[5], "incarnation": "trainer-0002"}] + rows[6:],
            "other generation": rows[:5] + [{**rows[5], "generation": 1}] + rows[6:],
            "negative generation": [{**row, "generation": -1} for row in rows],
            "boolean generation": [{**row, "generation": False} for row in rows],
            "no identity": rows[:5] + [{**rows[5], "attempt_uid": None}] + rows[6:],
            "string step": rows[:5] + [{**rows[5], "step": "5"}] + rows[6:],
            "short trace": rows[:8],
        }
        for name, case in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.capture(self.trace(case))

    def test_rejects_bad_arguments(self):
        path = self.trace(self.steady())
        for kwargs in (
            {"first": 2, "last": 4},
            {"block": "../x"},
            {"block": "a/b"},
            {"evidence": ""},
            {"evidence": "two words"},
            {"evidence": "line\nbreak"},
            {"evidence": "x" * 2049},
            {"evidence": 7},
            {"service": -1},
            {"inference": True},
            {"trainer": 0},
            {"trainer": True},
            {"profile": {**PROFILE, "batch_size": 0}},
        ):
            with self.subTest(kwargs), self.assertRaises(ValueError):
                self.capture(path, **kwargs)

    def test_evidence_accepts_urls_and_repository_paths(self):
        path = self.trace(self.steady())
        for evidence in (URL, REPO_PATH, "ev-1"):
            with self.subTest(evidence):
                self.assertEqual(self.capture(path, evidence=evidence)["evidence"], evidence)

    def width_rows(self, world_size, **changes):
        return self.trace([{**row, **changes} for row in self.steady(world_size=world_size)])

    def test_width_from_node_class_or_profile_field(self):
        generic = {**PROFILE, "hardware": "gb200-nvl"}
        self.assertEqual(gpus_per_node(PROFILE), 8)
        self.assertEqual(gpus_per_node({**PROFILE, "hardware": "4XA100"}), 4)
        self.assertEqual(gpus_per_node({**PROFILE, "gpus_per_node": 8}), 8)
        self.assertEqual(gpus_per_node({**generic, "gpus_per_node": 4}), 4)
        self.assertIsNone(gpus_per_node(generic))
        self.assertIsNone(gpus_per_node({**PROFILE, "hardware": "h200x"}))
        for bad in (
            {**PROFILE, "gpus_per_node": 4},
            {**generic, "gpus_per_node": 0},
            {**generic, "gpus_per_node": True},
            {**generic, "gpus_per_node": "8"},
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                gpus_per_node(bad)

    def test_checks_admitted_width_when_the_profile_states_it(self):
        self.assertEqual(self.capture(self.width_rows(16), trainer=2)["trainer_nodes"], 2)
        with self.assertRaises(ValueError):
            self.capture(self.width_rows(16), trainer=1)  # 8xH200: 16 GPUs are two nodes.
        four = {**PROFILE, "hardware": "gb200-nvl", "gpus_per_node": 4}
        self.assertEqual(self.capture(self.width_rows(16), trainer=4, inference=4, profile=four)["trainer_nodes"], 4)
        with self.assertRaises(ValueError):
            self.capture(self.width_rows(16), trainer=2, profile=four)
        with self.assertRaises(ValueError):
            self.capture(self.width_rows(16), profile={**PROFILE, "gpus_per_node": 4})  # contradicts 8x

    def test_unknown_width_still_checks_native_rows(self):
        generic = {**PROFILE, "hardware": "gb200-nvl"}
        self.assertEqual(self.capture(self.width_rows(16), trainer=1, inference=3, profile=generic)["trainer_nodes"], 1)
        self.assertEqual(self.capture(self.width_rows(16), trainer=4, inference=4, profile=generic)["trainer_nodes"], 4)
        rows = self.steady(world_size=16)
        cases = {
            "not divisible by trainer nodes": (self.width_rows(16), 3),
            "zero": (self.width_rows(0), 1),
            "boolean": (self.width_rows(True), 1),
            "string": (self.width_rows("16"), 1),
            "absent": (self.trace([{**row, "metric_scope": {"population": "mixed_native"}} for row in rows]), 1),
            "changes in window": (
                self.trace(
                    rows[:6] + [update(s, r["observed_at"], world_size=32) for s, r in enumerate(rows) if s >= 6]
                ),
                1,
            ),
        }
        for name, (path, trainer) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.capture(path, trainer=trainer, inference=1, profile=generic)
        unscoped = [{**row, "metric_scope": {"population": "unknown"}} for row in rows]
        with self.assertRaisesRegex(ValueError, "rank-zero"):
            self.capture(self.trace(unscoped), trainer=1, inference=3)


class StoreTest(Base):
    def record(
        self, run, block="block-1", evidence="ev-1", trainer=2, inference=2, first=2, last=10, period=10.0, **kwargs
    ):
        rows = self.steady(run=run, last=max(12, last), period=period, world_size=8 * trainer)
        return self.capture(
            self.trace(rows),
            block=block,
            evidence=evidence,
            trainer=trainer,
            inference=inference,
            first=first,
            last=last,
            **kwargs,
        )

    def listing(self, directory=None):
        return sorted(p.name for p in (directory or self.store).iterdir())

    def test_conflicting_merged_data_is_reported_without_losing_other_blocks(self):
        rows = [
            self.record("a", block="mixed", first=2, last=10),
            self.record("b", block="mixed", first=3, last=11),
            self.record("c", block="healthy"),
        ]
        self.store.mkdir(exist_ok=True)
        for row in rows:
            (self.store / f"{row['record_id']}.json").write_text(json.dumps(row))
        (self.store / "broken.json").write_text("{")
        warnings = []
        self.assertEqual([s["study_id"] for s in load_studies(self.store, warnings)], ["healthy"])
        self.assertEqual(len(warnings), 2)
        with self.assertRaises(ValueError):
            load_studies(self.store)

    def test_published_feedback_is_consistent(self):
        load_studies(Path(__file__).with_name("feedback"))

    def test_save_is_idempotent_atomic_and_never_overwrites(self):
        record = self.record("run-a")
        path = save_record(self.store, record)
        self.assertEqual(save_record(self.store, record), path)
        self.assertEqual(self.listing(), [path.name])  # No lock or pending files are left behind.
        self.assertEqual(json.loads(path.read_text()), record)
        path.write_text(json.dumps({**record, "seconds": 1.0}))
        with self.assertRaises(ValueError):
            save_record(self.store, record)
        with self.assertRaises(ValueError):
            load_studies(self.store)
        with self.assertRaises(ValueError):
            save_record(self.store, {**record, "seconds": record["seconds"] + 1})  # ID no longer matches
        for change in ({"updates": 8.0}, {"evidence": "two words"}, {"source": {**record["source"], "generation": -1}}):
            bad = {**record, **change}
            bad["record_id"] = feedback._digest(bad)  # Consistent ID, so only the field check can refuse it.
            with self.subTest(change), self.assertRaises(ValueError):
                save_record(self.root / "fresh", bad)
        self.assertFalse((self.root / "fresh").exists())  # Invalid records do not even create the store.

    def test_name_held_by_a_non_record_is_never_replaced(self):
        record = self.record("run-a")
        self.store.mkdir()
        target = self.root / "elsewhere.txt"
        target.write_text("keep")
        os.symlink(target, self.store / f"{record['record_id']}.json")
        with self.assertRaises(ValueError):
            save_record(self.store, record)
        self.assertEqual(target.read_text(), "keep")
        self.assertEqual(self.listing(), [f"{record['record_id']}.json"])

    def test_conflicting_reuse_is_refused_and_leaves_the_store_unchanged(self):
        save_record(self.store, self.record("run-a"))
        before = {p.name: p.read_bytes() for p in self.store.iterdir()}
        conflicts = {
            "same run in another block": self.record("run-a", block="block-2", evidence="ev-2", first=20, last=28),
            "same run at another split": self.record("run-a", trainer=1, inference=3),
            "same run at a later window": self.record("run-a", first=20, last=28),
            "other profile": self.record("run-b", profile={**PROFILE, "quota": 512}),
            "other service": self.record("run-b", service=1),
            "other budget": self.record("run-b", trainer=2, inference=3),
            "other window length": self.record("run-b", first=2, last=11),
            "shifted window of equal length": self.record("run-b", first=3, last=11),
            "later checkpoint stage": self.record("run-b", first=20, last=28),
        }
        for name, record in conflicts.items():
            with self.subTest(name), self.assertRaises(ValueError):
                save_record(self.store, record)
        self.assertEqual({p.name: p.read_bytes() for p in self.store.iterdir()}, before)

    def test_concurrent_conflicting_saves_publish_exactly_one(self):
        # Two writers for one run in different blocks. _read is slowed so that, without the lock,
        # both would check against the same empty catalog and both would publish.
        records = [self.record("run-a", block=f"block-{n}", evidence=f"ev-{n}") for n in (1, 2)]
        real_read, outcomes, start = feedback._read, [], threading.Barrier(len(records))

        def slow_read(directory):
            found = real_read(directory)
            time.sleep(0.3)
            return found

        def save(record):
            start.wait()
            try:
                outcomes.append(save_record(self.store, record))
            except ValueError as error:
                outcomes.append(error)

        self.store.mkdir()
        with mock.patch.object(feedback, "_read", slow_read):
            threads = [threading.Thread(target=save, args=(record,)) for record in records]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(sorted(type(o).__name__ for o in outcomes), ["PosixPath", "ValueError"])
        self.assertEqual(len(self.listing()), 1)
        self.assertEqual(len(load_studies(self.store)), 1)

    def test_concurrent_identical_saves_are_idempotent(self):
        record = self.record("run-a")
        paths, start = [], threading.Barrier(4)

        def save():
            start.wait()
            paths.append(save_record(self.store, record))

        threads = [threading.Thread(target=save) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(set(paths)), 1)
        self.assertEqual(len(paths), 4)
        self.assertEqual(self.listing(), [paths[0].name])

    def test_blocks_pool_matched_arms_and_trace_each_arm(self):
        records = [
            self.record("run-a", trainer=2, inference=2, period=10.0, evidence=URL),
            self.record("run-b", trainer=1, inference=3, period=12.0, evidence=REPO_PATH),
            self.record("run-c", trainer=2, inference=2, period=11.0, evidence=URL),  # replicate: pooled
            self.record("run-d", block="block-2", evidence="ev-2", trainer=3, inference=1, first=0, last=5),
            self.record("run-f", block="block-2", evidence="ev-2", trainer=1, inference=3, first=0, last=5),
            self.record("run-e", block="block-3", evidence="ev-3"),  # archived single
        ]
        for record in records:
            save_record(self.store, record)
        (self.store / "notes.txt").write_text("ignored")
        os.symlink(self.store / f"{records[0]['record_id']}.json", self.store / "alias.json")
        studies = load_studies(self.store)
        self.assertEqual([s["study_id"] for s in studies], ["block-1", "block-2", "block-3"])
        first = studies[0]
        self.assertEqual(
            (first["evidence"], first["profile"], first["service_nodes"]), (f"{URL} + {REPO_PATH}", PROFILE, 0)
        )
        self.assertEqual((first["first_step"], first["last_step"]), (2, 10))
        pooled = records[0]["seconds"] + records[2]["seconds"]
        self.assertEqual(
            first["measurements"],
            [
                {"trainer_nodes": 1, "inference_nodes": 3, "updates": 8, "seconds": records[1]["seconds"]},
                {"trainer_nodes": 2, "inference_nodes": 2, "updates": 16, "seconds": pooled},
            ],
        )
        self.assertEqual(
            first["arms"],
            [
                {
                    "trainer_nodes": t,
                    "inference_nodes": i,
                    "run_uid": r["source"]["run_uid"],
                    "record_id": r["record_id"],
                    "evidence": r["evidence"],
                }
                for r, (t, i) in ((records[1], (1, 3)), (records[0], (2, 2)), (records[2], (2, 2)))
            ],
        )
        self.assertEqual(studies[1]["evidence"], "ev-2")
        self.assertEqual([(m["trainer_nodes"], m["updates"]) for m in studies[1]["measurements"]], [(1, 5), (3, 5)])
        self.assertEqual(len(studies[2]["measurements"]), 1)
        other = self.root / "other"
        for record in reversed(records):
            save_record(other, record)
        self.assertEqual(load_studies(other), studies)  # Study identity and evidence do not depend on order.
        self.assertEqual(load_studies(self.root / "absent"), [])


if __name__ == "__main__":
    unittest.main()
