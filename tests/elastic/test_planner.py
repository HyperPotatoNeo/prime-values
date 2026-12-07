"""Layout planning and scientific-config comparison checks for elastic execution."""

import unittest
from pathlib import Path

from internal.elastic_run.planner import (
    PlanError,
    ScienceMismatch,
    assert_same_science,
    plan_layouts,
    semantic_fingerprint,
)


def request(**changes):
    """Tiny profile: two 4-GPU trainer islands and eight 1-GPU engines on two 8-GPU nodes."""
    tiny = {"max_nodes": 2, "trainer_gpus": 8, "trainer_island_gpus": 4, "inference_gpus": 8, "inference_unit_gpus": 1}
    return {**tiny, **changes}


def shape(plan):
    return [(rung["nodes"], rung["trainer"]["replication"], rung["inference"]["units"]) for rung in plan["ladder"]]


class LayoutTests(unittest.TestCase):
    def test_dedicated_default_needs_the_whole_two_node_core(self):
        whole = {
            "node_count": 2,
            "nodes": [{"trainer": 8}, {"inference": 8}],
            "trainer": {"world_gpus": 8, "island_gpus": 4, "replication": 2},
            "inference": {"gpus": 8, "unit_gpus": 1, "units": 8},
            "retained": [],
        }

        plan = plan_layouts(request())

        expected = {"node_gpus": 8, "max_nodes": 2, "colocation_validated": False, "core": whole, "ladder": [whole]}
        self.assertEqual(plan, expected)

    def test_validated_colocation_starts_on_one_node_and_repeats_it(self):
        plan = plan_layouts(request(colocation_validated=True))

        one_node = {
            "node_count": 1,
            "nodes": [{"trainer": 4, "inference": 4}],
            "trainer": {"world_gpus": 4, "island_gpus": 4, "replication": 1},
            "inference": {"gpus": 4, "unit_gpus": 1, "units": 4},
            "retained": [],
        }
        two_nodes = {
            "node_count": 2,
            "nodes": [{"trainer": 4, "inference": 4}, {"trainer": 4, "inference": 4}],
            "trainer": {"world_gpus": 8, "island_gpus": 4, "replication": 2},
            "inference": {"gpus": 8, "unit_gpus": 1, "units": 8},
            "retained": [],
        }
        self.assertEqual(plan["core"], one_node)
        self.assertEqual(plan["ladder"], [one_node, two_nodes])

    def test_retained_role_cannot_share_a_trainer_node_without_its_exact_composition_proof(self):
        with self.assertRaises(PlanError):
            plan_layouts(
                request(
                    trainer_gpus=4,
                    retained_units=[{"role": "value_trainer", "gpus": 4, "count": 1}],
                    colocation_validated=True,
                ),
                trainer_node_gpus=4,
                node_compositions=[{"trainer": 4, "inference": 4}],
            )

    def test_colocated_growth_fills_uneven_and_complementary_maxima(self):
        shared, paired = {"trainer": 4, "inference": 4}, {"trainer": 6, "inference": 2}
        cases = [
            (
                "serving heavy",
                {"trainer_gpus": 4, "inference_gpus": 12},
                [([shared], 1, 4), ([shared, {"inference": 8}], 1, 12)],
            ),
            (
                "trainer heavy",
                {"trainer_gpus": 12, "inference_gpus": 4},
                [([shared], 1, 4), ([shared, {"trainer": 8}], 3, 4)],
            ),
            (
                "three nodes",
                {"max_nodes": 3, "inference_gpus": 16},
                [([shared], 1, 4), ([shared, {"inference": 8}], 1, 12), ([shared, {"inference": 8}, shared], 2, 16)],
            ),
            (
                "one-GPU islands split the core at the requested 8:8, not 1 trainer + 7 inference",
                {"trainer_island_gpus": 1},
                [([shared], 4, 4), ([shared, shared], 8, 8)],
            ),
            (
                "core takes a second island so later nodes still fill",  # 3 + 5 would strand 15 + 1 on two nodes
                {"max_nodes": 3, "trainer_gpus": 18, "trainer_island_gpus": 3, "inference_gpus": 6},
                [([paired], 2, 2), ([paired, paired], 4, 4), ([paired, paired, paired], 6, 6)],
            ),
        ]
        for name, changes, expected in cases:
            with self.subTest(name):
                self.assertEqual(shape(plan_layouts(request(colocation_validated=True, **changes))), expected)

    def test_dedicated_growth_adds_one_role_node_per_rung_toward_the_requested_ratio(self):
        plan = plan_layouts(request(max_nodes=5, trainer_gpus=16, trainer_island_gpus=8, inference_gpus=24))

        trainer, serving = {"trainer": 8}, {"inference": 8}
        expected = [
            ([trainer, serving], 1, 8),
            ([trainer, serving, serving], 1, 16),
            ([trainer, serving, serving, trainer], 2, 16),
            ([trainer, serving, serving, trainer, serving], 2, 24),
        ]
        self.assertEqual(shape(plan), expected)

    def test_eighty_node_request_starts_on_two_nodes_and_adds_one_node_per_rung(self):
        plan = plan_layouts(request(max_nodes=80, trainer_gpus=64, trainer_island_gpus=8, inference_gpus=576))

        top = plan["ladder"][-1]
        self.assertEqual(plan["core"]["nodes"], [{"trainer": 8}, {"inference": 8}])
        self.assertEqual([rung["node_count"] for rung in plan["ladder"]], list(range(2, 81)))
        self.assertEqual((top["nodes"].count({"trainer": 8}), top["nodes"].count({"inference": 8})), (8, 72))
        self.assertEqual((top["trainer"]["replication"], top["inference"]["units"]), (8, 576))

    def test_retained_value_core_is_fixed_while_policy_roles_grow(self):
        value = [{"role": "value_trainer", "gpus": 8, "count": 1}, {"role": "value_evaluator", "gpus": 8, "count": 1}]

        plan = plan_layouts(
            request(max_nodes=6, trainer_gpus=16, trainer_island_gpus=8, inference_gpus=16, retained_units=value)
        )

        fixed = [{"value_trainer": 8}, {"value_evaluator": 8}]
        self.assertEqual(plan["core"]["nodes"], [*fixed, {"trainer": 8}, {"inference": 8}])
        # Either role would sit equally near the requested 16:16 at five nodes; serving is added first.
        self.assertEqual(plan["ladder"][-1]["nodes"][4:], [{"inference": 8}, {"trainer": 8}])
        self.assertEqual([rung["node_count"] for rung in plan["ladder"]], [4, 5, 6])
        for rung in plan["ladder"]:
            self.assertEqual(rung["retained"], value, msg=f"Nodes: {rung['node_count']}")
            self.assertEqual(rung["nodes"][:2], fixed, msg=f"Nodes: {rung['node_count']}")

    def test_validated_colocation_lets_small_retained_judges_share_a_serving_node(self):
        judges = [{"role": "judge", "gpus": 1, "count": 4}]
        nine_nodes = request(
            max_nodes=9, trainer_gpus=16, trainer_island_gpus=8, inference_gpus=52, retained_units=judges
        )

        plan = plan_layouts({**nine_nodes, "colocation_validated": True})

        self.assertEqual(plan["core"]["nodes"], [{"judge": 4, "inference": 4}, {"trainer": 8}])
        self.assertEqual([rung["nodes"][0] for rung in plan["ladder"]], [{"judge": 4, "inference": 4}] * 8)
        with self.assertRaisesRegex(PlanError, "inference units total 52 GPUs.*requires colocation_validated"):
            plan_layouts(nine_nodes)

    def test_island_larger_than_a_node_spans_whole_nodes(self):
        plan = plan_layouts(request(max_nodes=4, trainer_gpus=16, trainer_island_gpus=16, inference_gpus=16))

        span = [{"trainer": 8}, {"trainer": 8}]
        self.assertEqual(
            shape(plan), [([*span, {"inference": 8}], 1, 8), ([*span, {"inference": 8}, {"inference": 8}], 1, 16)]
        )

    def test_every_rung_is_whole_nodes_and_the_top_rung_keeps_each_role_maximum(self):
        judges = [{"role": "judge", "gpus": 2, "count": 3}]
        requests = [
            request(max_nodes=9, trainer_gpus=16, trainer_island_gpus=8, inference_gpus=56),
            request(max_nodes=9, trainer_gpus=16, inference_gpus=50, retained_units=judges, colocation_validated=True),
            request(max_nodes=3, trainer_gpus=9, trainer_island_gpus=3, inference_gpus=15, colocation_validated=True),
            request(max_nodes=7, trainer_gpus=32, trainer_island_gpus=16, inference_gpus=24, inference_unit_gpus=2),
            request(max_nodes=80, trainer_gpus=64, trainer_island_gpus=8, inference_gpus=576),
            request(
                max_nodes=80, trainer_gpus=64, inference_gpus=570, retained_units=judges, colocation_validated=True
            ),
        ]
        for wanted in requests:
            with self.subTest(wanted):
                ladder = plan_layouts(wanted)["ladder"]

                for smaller, larger in zip(ladder, ladder[1:]):
                    self.assertLess(smaller["node_count"], larger["node_count"])
                    self.assertEqual(larger["nodes"][: smaller["node_count"]], smaller["nodes"])
                for rung in ladder:
                    self.assertEqual({sum(node.values()) for node in rung["nodes"]}, {8})
                    self.assertGreaterEqual(rung["trainer"]["replication"], 1)
                    self.assertGreaterEqual(rung["inference"]["units"], 1)
                top = ladder[-1]
                self.assertEqual(top["node_count"], wanted["max_nodes"])
                self.assertEqual(sum(node.get("trainer", 0) for node in top["nodes"]), wanted["trainer_gpus"])
                self.assertEqual(sum(node.get("inference", 0) for node in top["nodes"]), wanted["inference_gpus"])
                self.assertEqual(top["trainer"]["world_gpus"], wanted["trainer_gpus"])
                self.assertEqual(top["inference"]["gpus"], wanted["inference_gpus"])

    def test_unplaceable_or_ambiguous_requests_are_rejected_with_the_reason(self):
        value = {"role": "value", "gpus": 8, "count": 1}
        without_inference = request()
        del without_inference["inference_gpus"]
        cases = [
            (request(max_nodes=3), "total 16 GPUs but max_nodes 3 means exactly 24 GPUs"),
            (
                request(trainer_gpus=10, inference_gpus=6),
                "trainer_gpus 10 is not a whole number of 4-GPU trainer islands",
            ),
            (request(inference_unit_gpus=3), "inference_gpus 8 is not a whole number of 3-GPU inference units"),
            (request(trainer_gpus=4, inference_gpus=12), "trainer islands total 4 GPUs.*requires colocation_validated"),
            (
                request(max_nodes=4, inference_gpus=24, inference_unit_gpus=3),
                "inference unit of 3 GPUs does not divide a dedicated 8-GPU node",
            ),
            (
                request(trainer_gpus=12, trainer_island_gpus=12, inference_gpus=4, colocation_validated=True),
                "trainer island of 12 GPUs exceeds one 8-GPU node without spanning whole nodes",
            ),
            (
                request(trainer_gpus=4, inference_gpus=12, inference_unit_gpus=3, colocation_validated=True),
                "has 4 free GPUs that no remaining whole 4-GPU trainer islands and 3-GPU inference units fill",
            ),
            (request(max_nodes=True), "max_nodes must be a positive integer, got True"),
            (request(trainer_gpus=8.0), "trainer_gpus must be a positive integer, got 8.0"),
            (request(inference_gpus="8"), "inference_gpus must be a positive integer, got '8'"),
            (request(inference_unit_gpus=0), "inference_unit_gpus must be a positive integer, got 0"),
            (request(max_nodes=257), "max_nodes 257 exceeds the planner bound of 256 nodes"),
            (request(colocation_validated=1), "colocation_validated must be a bool"),
            (request(max_inflight_rollouts=256), r"unknown fields \['max_inflight_rollouts'\]"),
            (without_inference, r"missing fields \['inference_gpus'\]"),
            (
                request(max_nodes=3, retained_units=[{**value, "count": True}]),
                "retained value count must be a positive",
            ),
            (request(max_nodes=4, retained_units=[value, value]), "retained role 'value' is listed twice"),
            (request(max_nodes=3, retained_units=[{**value, "role": "trainer"}]), "other than trainer/inference"),
            (request(max_nodes=3, retained_units=[{**value, "colocate": True}]), "exactly role, gpus and count"),
        ]
        for wanted, reason in cases:
            with self.subTest(reason):
                with self.assertRaisesRegex(PlanError, reason):
                    plan_layouts(wanted)


LEAVES = (
    ("orchestrator", "model", "client", "base_url", "*"),
    ("orchestrator", "model", "client", "dp_rank_count"),
    ("orchestrator", "num_train_workers"),
    ("execution_time_limit_seconds",),
)


def config():
    client = {"base_url": ["http://engine-0:8000/v1"], "dp_rank_count": 1, "timeout": 1200}
    return {
        "max_steps": 500,
        "orchestrator": {
            "batch_size": 512,
            "max_inflight_rollouts": 512,
            "num_train_workers": 4,
            "model": {"name": "Qwen/Qwen3-0.6B", "client": client},
            "env": [{"id": "proofs", "args": {"port": 5000}}, {"id": "rg-mix", "args": {"port": 5001}}],
        },
        "trainer": {"loss": {"kl_coef": 0.0005}, "model": {"compile": False}},
    }


class ScienceTests(unittest.TestCase):
    def test_only_the_enumerated_execution_leaves_may_differ(self):
        grown = config()
        grown["execution_time_limit_seconds"] = 3600
        grown["orchestrator"]["num_train_workers"] = 8
        grown["orchestrator"]["model"]["client"]["dp_rank_count"] = 4
        grown["orchestrator"]["model"]["client"]["base_url"] = ["http://engine-0:8000/v1", "http://engine-1:8000/v1"]
        reordered = dict(reversed(grown.items()))

        assert_same_science(config(), grown, LEAVES)

        self.assertEqual(semantic_fingerprint(grown, LEAVES), semantic_fingerprint(config(), LEAVES))
        self.assertEqual(semantic_fingerprint(reordered, LEAVES), semantic_fingerprint(config(), LEAVES))
        self.assertNotEqual(semantic_fingerprint(config(), LEAVES[:3]), semantic_fingerprint(config(), LEAVES))
        self.assertNotEqual(semantic_fingerprint(grown, ()), semantic_fingerprint(config(), ()))

    def test_unknown_and_changed_scientific_values_are_protected(self):
        def add_unknown_nested_field(changed):
            changed["orchestrator"]["env"][1]["args"]["new_credit_knob"] = 0.1

        def change_sibling_of_an_exempt_leaf(changed):
            changed["orchestrator"]["model"]["client"]["timeout"] = 600

        def lower_inflight(changed):
            changed["orchestrator"]["max_inflight_rollouts"] = 256

        def integer_becomes_float(changed):
            changed["orchestrator"]["batch_size"] = 512.0

        def boolean_becomes_integer(changed):
            changed["trainer"]["model"]["compile"] = 0

        def target_becomes_indefinite(changed):
            changed["max_steps"] = None

        def reorder_environments(changed):
            changed["orchestrator"]["env"].reverse()

        def drop_an_environment(changed):
            del changed["orchestrator"]["env"][1]

        env = ("orchestrator", "env")
        cases = [
            (add_unknown_nested_field, [(*env, "1", "args", "new_credit_knob")]),
            (change_sibling_of_an_exempt_leaf, [("orchestrator", "model", "client", "timeout")]),
            (lower_inflight, [("orchestrator", "max_inflight_rollouts")]),
            (integer_becomes_float, [("orchestrator", "batch_size")]),
            (boolean_becomes_integer, [("trainer", "model", "compile")]),
            (target_becomes_indefinite, [("max_steps",)]),
            (
                reorder_environments,
                [(*env, "0", "args", "port"), (*env, "0", "id"), (*env, "1", "args", "port"), (*env, "1", "id")],
            ),
            (drop_an_environment, [env]),
        ]
        for change, paths in cases:
            with self.subTest(change.__name__):
                changed = config()
                change(changed)

                with self.assertRaises(ScienceMismatch) as caught:
                    assert_same_science(config(), changed, LEAVES)

                self.assertEqual(caught.exception.paths, paths)
                self.assertNotEqual(semantic_fingerprint(changed, LEAVES), semantic_fingerprint(config(), LEAVES))

    def test_an_exemption_must_name_exact_scalar_leaves(self):
        cases = [
            ((("orchestrator", "model", "client"),), "orchestrator.model.client is a dict subtree"),
            ((("orchestrator", "model", "client", "base_url"),), "client.base_url is a list subtree"),
            ((("orchestrator", "env", "*"),), r"orchestrator.env.\* is a dict subtree"),
            ((("orchestrator", "env", "args", "port"),), "crosses a list: name an explicit index or '\\*', not 'args'"),
            (("orchestrator.num_train_workers",), "must be a nonempty tuple of nonempty strings"),
            ((("orchestrator", 0),), "must be a nonempty tuple of nonempty strings"),
            ([("orchestrator", "num_train_workers")], "execution_leaves must be a tuple"),
        ]
        for leaves, reason in cases:
            with self.subTest(reason):
                with self.assertRaisesRegex(ValueError, reason):
                    semantic_fingerprint(config(), leaves)
                with self.assertRaisesRegex(ValueError, reason):
                    assert_same_science(config(), config(), leaves)

    def test_a_list_index_exempts_that_element_only(self):
        first_port = (("orchestrator", "env", "0", "args", "port"),)
        first_moved, second_moved = config(), config()
        first_moved["orchestrator"]["env"][0]["args"]["port"] = 6000
        second_moved["orchestrator"]["env"][1]["args"]["port"] = 6001

        assert_same_science(config(), first_moved, first_port)

        with self.assertRaises(ScienceMismatch) as caught:
            assert_same_science(config(), second_moved, first_port)
        self.assertEqual(caught.exception.paths, [("orchestrator", "env", "1", "args", "port")])

    def test_values_without_a_canonical_json_form_are_rejected(self):
        cases = [
            (float("nan"), "trainer.loss.kl_coef: nonfinite number nan"),
            (float("-inf"), "trainer.loss.kl_coef: nonfinite number -inf"),
            ((0.0005, 0.001), "trainer.loss.kl_coef: unsupported tuple value"),
            ({0.0005}, "trainer.loss.kl_coef: unsupported set value"),
            (Path("kl.json"), "trainer.loss.kl_coef: unsupported PosixPath value"),
            ({1: 0.0005}, "trainer.loss.kl_coef: non-string key 1"),
        ]
        for value, reason in cases:
            with self.subTest(reason):
                unsupported = config()
                unsupported["trainer"]["loss"]["kl_coef"] = value

                with self.assertRaisesRegex(ValueError, reason):
                    semantic_fingerprint(unsupported, LEAVES)


if __name__ == "__main__":
    unittest.main()
