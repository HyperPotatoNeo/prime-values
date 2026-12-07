import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

from nemotron_rl.protocol import parse_tag_verdict, parse_verdict, visible_ids

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("proof_metrics", ROOT / "src/prime_rl/orchestrator/proof_metrics.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def row(group, sol, qwen, k=8):
    return SimpleNamespace(group_id=group, metrics=dict(proof_group_size=k, proof_sol_score=sol, proof_qwen_score=qwen))


class ContractTests(unittest.TestCase):
    def test_final_is_first_close_and_only_terminal_eos_removed(self):
        self.assertEqual(visible_ids([3, 9, 4, 9, 5, 0], 9, {0}), ([4, 9, 5], True, 1))
        self.assertEqual(visible_ids([3, 4], 9, {0}), ([], False, 2))

    def test_strict_verdict_is_not_repaired(self):
        self.assertEqual(parse_verdict("correct")[1], "missing_final_json")
        self.assertEqual(
            parse_verdict('{"verdict":"correct","material_errors":[],"rationale":"ok"}')[0]["verdict"], "correct"
        )
        self.assertIsNotNone(parse_verdict('{"verdict":"correct"}')[1])

    def test_terminal_tag_requires_one_complete_verdict(self):
        self.assertEqual(parse_tag_verdict("reason\n<verdict>correct</verdict>")[0]["verdict"], "correct")
        for text in (
            "correct",
            "<verdict>correct</verdict>extra",
            "<verdict>correct</verdict><verdict>incorrect</verdict>",
        ):
            self.assertIsNotNone(parse_tag_verdict(text)[1])

    def test_dual_judges_do_not_share_reward(self):
        rows = [row("a", int(i == 0), 0) for i in range(8)] + [row("b", 0, 1) for _ in range(8)]
        m = module.proof_metrics(rows)
        self.assertEqual(m["sol/pass@1"], 1 / 16)
        self.assertEqual(m["qwen/pass@1"], 0.5)
        self.assertEqual(m["sol/pass@8"], 0.5)
        self.assertEqual(m["paired/disagreement"], 9 / 16)

    def test_unresolved_bounds_and_incomplete_groups(self):
        rows = [row("a", None, 0)] + [row("a", 0, 0) for _ in range(7)] + [row("b", 1, 1)]
        m = module.proof_metrics(rows)
        self.assertEqual(m["sol/pass@8_lower"], 0)
        self.assertEqual(m["sol/pass@8_upper"], 1)
        self.assertEqual(m["sol/complete_groups"], 1)
        self.assertNotIn("sol/pass@1", m)
        self.assertNotIn("sol/pass@8", m)

    def test_group_completion_crosses_arrival_windows_without_losing_or_repeating_it(self):
        rows = [row("a", 1, 0)] + [row("a", 0, 0) for _ in range(7)]
        for r in rows:
            r.info = {}
        first = module.proof_metrics(rows[:5])
        self.assertEqual(first["sol/complete_groups"], 0)
        module.stamp_completed_proof_group(rows)
        last = module.proof_metrics(rows[5:])
        self.assertEqual(last["samples"], 3)
        self.assertEqual(last["sol/pass@1"], 0)
        self.assertEqual(last["sol/complete_groups"], 1)
        self.assertEqual(last["sol/pass@8"], 1)
        self.assertEqual(last["qwen/pass@8"], 0)
        self.assertEqual(module.proof_metrics(rows)["sol/complete_groups"], 1)

    def test_arrival_weighting_and_distinct_complete_group_denominators(self):
        rows = [row("wide", 0, 0, 4) for _ in range(4)]
        rows[-1].metrics["proof_sol_score"] = 1
        for r in rows:
            r.info = {}
        module.stamp_completed_proof_group(rows)
        window = rows[-1:] + [
            row("a", None, 0, 2),
            row("a", 0, 0, 2),
            row("b", 1, 0, 2),
            row("b", 0, 0, 2),
            row("partial", 0, 0, 3),
            row("single", 0, 0, 1),
        ]
        m = module.proof_metrics(window)
        self.assertEqual(m["sol/pass@1_lower"], 2 / 7)
        self.assertEqual(m["sol/pass@1_upper"], 3 / 7)
        self.assertEqual(m["sol/pass@2_lower"], 0.5)
        self.assertEqual(m["sol/pass@2_upper"], 1)
        self.assertEqual(m["sol/pass@4"], 1)
        self.assertEqual(m["sol/complete_groups"], 4)
        self.assertEqual([m[f"sol/complete_groups@{k}"] for k in (1, 2, 3, 4)], [1, 2, 0, 1])
        for name in ("group_size", "sol/pass@1", "sol/pass@2", "sol/pass@3"):
            self.assertNotIn(name, m)
        with self.assertRaisesRegex(ValueError, "within one group"):
            module.proof_metrics([row("bad", 1, 0, 2), row("bad", 0, 0, 3)])

    def test_completion_marker_must_agree_with_available_evidence(self):
        group = [row("g", 0, 0, 2), row("g", 0, 0, 2)]
        for r in group:
            r.info = {}
        module.stamp_completed_proof_group(group)
        group[-1].info["proof_completed_group"]["sol"] = {"lower": 1, "upper": 1}
        with self.assertRaisesRegex(ValueError, "disagree"):
            module.proof_metrics(group)
        group[-1].info["proof_completed_group"]["sol"] = {"lower": 0, "upper": 0}
        group[-1].metrics["proof_sol_score"] = 1
        with self.assertRaisesRegex(ValueError, "exclude"):
            module.proof_metrics(group[-1:])

    def test_bad_scores_and_oversized_groups_fail(self):
        with self.assertRaises(ValueError):
            module.proof_metrics([row("a", 0.5, 0)])
        with self.assertRaises(ValueError):
            module.proof_metrics([row("a", 0, 0) for _ in range(9)])
        self.assertEqual(module.proof_metrics([SimpleNamespace(metrics={})]), {})


if __name__ == "__main__":
    unittest.main()
