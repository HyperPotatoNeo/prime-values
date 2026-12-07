"""Exercise the published command and the accumulated feedback across process boundaries."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from recommendation import recommend

PLAN = Path(__file__).with_name("plan.py")


def cli(*args):
    stdout = subprocess.check_output([sys.executable, "-B", str(PLAN), *map(str, args)], text=True)
    return json.loads(stdout)


class AdvisoryIntegration(unittest.TestCase):
    def test_catalog_and_unseen_debate(self):
        budget = ["--max-nodes", 9, "--service-nodes", 1]
        profile = cli("recommend", "--known-profile", "nemotron-maxrl-32k", *budget)["profile"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            for stage in profile["roles"][1:]:
                stage["output_tokens"] = 24576
            profile["judge_output_tokens"] = 8192
            for extra in ([], [dict(profile["roles"][1])]):
                profile["roles"].extend(extra)
                path.write_text(json.dumps(profile))
                result = cli("recommend", "--profile", path, *budget)
                self.assertEqual(result["trainer_nodes"] + result["inference_nodes"], 8)
                self.assertEqual(result["confidence"], "low")
                self.assertFalse(result["estimates"])
        result = cli("recommend", "--known-profile", "rg-4b", "--max-nodes", 3, "--service-nodes", 0)
        self.assertEqual((result["trainer_nodes"], result["inference_nodes"]), (1, 2))
        self.assertEqual(result["confidence"], "low")

    def test_opposing_split_results_transfer_to_the_closer_workload(self):
        base = cli("recommend", "--known-profile", "rg-4b", "--max-nodes", 3, "--service-nodes", 0)["profile"]
        branched = copy.deepcopy(base)
        branched["roles"][0]["calls"] = 8
        branched["quota"] *= 2
        studies = []
        for regime, shape, faster_trainers in [("single", base, 2), ("branched", branched, 1)]:
            for seed in range(3):
                key = f"{regime}-{seed}"
                measurements = [
                    dict(
                        trainer_nodes=t,
                        inference_nodes=3 - t,
                        updates=20,
                        seconds=100 + seed if t == faster_trainers else 180 + seed,
                    )
                    for t in (1, 2)
                ]
                studies.append(
                    dict(study_id=key, evidence=key, profile=shape, service_nodes=0, measurements=measurements)
                )
        for shape, expected in [(base, 2), (branched, 1)]:
            nearby = dict(shape, quota=shape["quota"] + 5)
            answer = recommend(nearby, max_nodes=3, service_nodes=0, studies=studies)
            self.assertEqual(answer["trainer_nodes"], expected)

    def test_new_independent_runs_can_change_the_next_recommendation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            flags = [
                "--feedback-dir",
                directory / "feedback",
                "--known-profile",
                "nemotron-maxrl-32k",
                "--service-nodes",
                1,
            ]
            for seed in range(3):
                for trainers, seconds in [(3, 100), (4, 64 + seed)]:
                    trace = directory / "trainer.jsonl"
                    rows = [
                        dict(
                            event_kind="update",
                            step_axis="policy_update",
                            role="trainer",
                            step=step,
                            observed_at=1e6 + seconds * step,
                            generation=0,
                            attempt_uid="attempt",
                            branch_id="branch",
                            incarnation="trainer-0",
                            run_uid=f"experiment-{seed}-{trainers}",
                            metric_scope=dict(population="mixed_native", world_size=8 * trainers, rank=0),
                            metrics={"time/step": seconds},
                        )
                        for step in range(40, 47)
                    ]
                    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
                    args = [
                        "record",
                        *flags,
                        "--trace",
                        trace,
                        "--first-step",
                        40,
                        "--last-step",
                        46,
                        "--block",
                        f"trial-{seed}" if seed else "rg-27b-three-node",
                        "--replicate",
                        f"seed-{seed}",
                        "--evidence",
                        "studies/shared-placement-report",
                        "--trainer-nodes",
                        trainers,
                        "--inference-nodes",
                        8 - trainers,
                    ]
                    self.assertEqual(cli(*args), cli(*args))
            result = cli("recommend", *flags, "--max-nodes", 9)
            self.assertEqual((result["trainer_nodes"], result["inference_nodes"]), (4, 4))
            self.assertEqual(len(result["supporting_evidence"]), 3)
            self.assertEqual(len(list((directory / "feedback").glob("*.json"))), 6)
