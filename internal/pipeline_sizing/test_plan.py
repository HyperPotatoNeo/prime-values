import json
import unittest

from plan import CATALOG, advise, inference_candidates, observations


class SizingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = observations(CATALOG)

    def candidates(self, **settings):
        params = dict(model="Qwen3.5-4B", backend="vllm", workload="rg-8k-6144", cohort="fixed-multinode", max_nodes=3)
        return advise(self.rows, **(params | settings))

    def test_three_node_incumbents(self):
        best = self.candidates()[0]
        self.assertEqual((best["trainer_nodes"], best["inference_nodes"], best["tp"]), (1, 2, 1))
        self.assertGreater(best["useful_actions_s"], 12000)

    def test_frozen_four_node_forecasts_preserve_the_three_node_baseline(self):
        anchors = [r for r in self.rows if r["trainer_nodes"] + r["inference_nodes"] <= 3]
        for model, cadence, useful in [("Qwen3.5-4B", 377.355, 10214.448), ("Qwen3.8-27B", 186.222, 8055.25)]:
            candidates = advise(
                anchors, model=model, workload="rg-8k-6144", cohort="fixed-multinode", max_nodes=4, forecasts=True
            )
            row = next(r for r in candidates if (r["trainer_nodes"], r["inference_nodes"]) == (2, 2))
            self.assertAlmostEqual(row["updates_h"], cadence, places=2)
            self.assertAlmostEqual(row["useful_actions_s"], useful, places=2)
            self.assertIsNotNone(row["predicted_bottleneck"])

    def test_no_cross_backend_or_workload_guess(self):
        self.assertEqual(self.candidates(batch=512), [])
        self.assertEqual(self.candidates(group_size=2), [])
        self.assertEqual(self.candidates(batch=64, group_size=8)[0]["batch_size"], 64)
        self.assertEqual(self.candidates(backend="unobserved"), [])
        self.assertEqual(self.candidates(workload="uniform-proposer-first"), [])

    def test_unrelated_model_cannot_make_a_measured_shape_ambiguous(self):
        row = next(r for r in self.rows if r["model"] == "Qwen3.5-4B" and r["source"] == "fixed-multinode")
        query = dict(model=row["model"], workload=row["workload"], cohort=row["source"], max_nodes=4)
        other_shape = dict(row, batch_size=row["batch_size"] * 2)
        expected = advise([row], **query)
        self.assertTrue(expected)
        self.assertEqual(advise([row, dict(other_shape, model="other")], **query), expected)
        with self.assertRaisesRegex(ValueError, "comparable observations"):
            advise([row, other_shape], **query)

    def test_service_nodes_count_against_budget(self):
        self.assertEqual(self.candidates(service_nodes=1), [])
        results = self.candidates(max_nodes=4, service_nodes=1, producer_episodes_s=1.0)
        self.assertTrue(results)
        self.assertTrue(all(r["updates_h"] <= 3600 / 64 and r["total_gpu_nodes"] == 4 for r in results))

    def test_quota_estimates_are_bounded(self):
        self.assertEqual(self.candidates(cohort="fixed-two-node", quota=768), [])
        interpolated = self.candidates(cohort="fixed-two-node", quota=768, forecasts=True)
        self.assertTrue(any(r["basis"] == "unvalidated quota interpolation" for r in interpolated))
        self.assertEqual(self.candidates(cohort="fixed-two-node", quota=4096), [])
        self.assertEqual(self.candidates(cohort="fixed-two-node", quota=768, max_mean_age=5), [])

    def test_proof_lookup_requires_matching_depth_panel_and_budget(self):
        rows = json.loads(CATALOG.read_bytes())["inference_observations"]
        query = dict(
            model="recurrent-model-B",
            backend="vllm",
            workload="nemotron-uniform-standard8-duel8x4x4",
            cohort="best-of-n",
            max_nodes=4,
            draws=200,
            passes=3,
        )
        selected = inference_candidates(rows, **query)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["passes"], 3)
        for different in ({"draws": 96}, {"passes": 1}, {"max_nodes": 3}, {"backend": "sglang"}):
            self.assertFalse(inference_candidates(rows, **(query | different)))

    def test_intermediate_size_requires_matching_anchors(self):
        results = self.candidates(cohort="fixed-two-node", model=None, model_size=12, forecasts=True, quota=512)
        self.assertTrue(results)
        self.assertTrue(all("size interpolation" in r["basis"] for r in results))
        self.assertEqual(self.candidates(model=None, model_size=60, forecasts=True), [])


if __name__ == "__main__":
    unittest.main()
