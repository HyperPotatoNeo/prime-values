import json
import unittest

from recommendation import FAR, NEAR, distance, recommend, shape_differences, validate_profile


def duel(tokens, turns=1, calls=1):
    return [dict(name="proposer", calls=1, output_tokens=49152)] + [
        dict(name=n, calls=calls, output_tokens=tokens) for _ in range(turns) for n in ("adversary", "ally")
    ]


def profile(**changes):
    base = dict(
        model="Qwen3.5-4B",
        backend="vllm",
        hardware="8xH200",
        family="proposer-first",
        reward_path="local-judge",
        layout="tp1-fsdp8-history2",
        batch_size=512,
        group_size=8,
        quota=768,
        trainer_context=49152,
        trainer_unit=1,
        inference_unit=1,
        objective="max_rl",
        judge_output_tokens=8192,
        roles=[
            dict(name="proposer", calls=1, output_tokens=49152),
            dict(name="adversary", calls=1, output_tokens=32768),
        ],
    )
    return base | changes


def study(sid, rates, service_nodes=1, windows=1, evidence=None, **changes):
    rows = [
        dict(trainer_nodes=t, inference_nodes=i, updates=round(r * 1000), seconds=1000.0)
        for (t, i), r in rates.items()
        for _ in range(windows)
    ]
    return dict(
        study_id=sid,
        evidence=evidence or f"run-{sid}",
        profile=profile(**changes),
        service_nodes=service_nodes,
        measurements=rows,
    )


def prior(t, i, evidence="p", service_nodes=1, **changes):
    return dict(
        profile=profile(**changes), service_nodes=service_nodes, trainer_nodes=t, inference_nodes=i, evidence=evidence
    )


AGREE = {(1, 3): 1.0, (2, 2): 1.3, (3, 1): 0.8}
NOISE = (1.0, 1.04, 0.97)


def agree(n, **kw):
    return study(f"s{n}", {k: v * NOISE[n] for k, v in AGREE.items()}, **kw)


class RecommendationTests(unittest.TestCase):
    def test_dedicated_ema_reserves_service_nodes_without_fixing_trainer_width(self):
        out = recommend(profile(ema_nodes=2), max_nodes=10, service_nodes=3, studies=[])
        assert out["status"] == "cold_start"
        assert (out["trainer_nodes"], out["inference_nodes"]) == (3, 4)
        assert out["service_nodes"] == 3
        assert out["total_nodes"] == 10
        assert out["unused_nodes"] == 0
        assert out["basis"] == "balanced feasible default"
        assert [(alt["trainer_nodes"], alt["inference_nodes"]) for alt in out["adjacent_alternatives"]] == [
            (2, 5),
            (4, 3),
        ]
        assert all(not alt["compared_with_selection"] for alt in out["adjacent_alternatives"])
        with self.assertRaisesRegex(ValueError, "dedicated EMA"):
            recommend(profile(ema_nodes=2), max_nodes=10, service_nodes=1, studies=[])

    def test_dedicated_ema_allows_unequal_trainer_width_and_enforces_whole_node_budget(self):
        favors_wide_trainer = [
            study(
                "s1",
                {(1, 3): 0.6, (2, 2): 0.9, (3, 1): 1.6},
                service_nodes=3,
                ema_nodes=2,
            ),
            study(
                "s2",
                {(1, 3): 0.62, (2, 2): 0.92, (3, 1): 1.58},
                service_nodes=3,
                ema_nodes=2,
            ),
        ]
        out = recommend(profile(ema_nodes=2), max_nodes=7, service_nodes=3, studies=favors_wide_trainer)
        assert (out["trainer_nodes"], out["inference_nodes"]) == (3, 1)
        assert out["trainer_nodes"] != 2
        assert any((alt["trainer_nodes"], alt["inference_nodes"]) == (2, 2) for alt in out["adjacent_alternatives"])

        # Empty feasible space with positive usable budget returns status="infeasible".
        infeasible = recommend(
            profile(ema_nodes=2, trainer_unit=2, inference_unit=1),
            max_nodes=5,
            service_nodes=3,
            studies=[],
        )
        assert infeasible["status"] == "infeasible"
        assert infeasible["trainer_nodes"] is None
        assert infeasible["inference_nodes"] is None
        assert infeasible["basis"] == "insufficient budget"

        # Zero usable budget after reserving service/EMA nodes deterministically reports infeasible.
        zero_usable = recommend(profile(ema_nodes=2), max_nodes=3, service_nodes=3, studies=[])
        assert zero_usable["status"] == "infeasible"
        assert zero_usable["trainer_nodes"] is None
        assert zero_usable["inference_nodes"] is None
        assert zero_usable["service_nodes"] == 3
        assert zero_usable["total_nodes"] is None
        assert zero_usable["unused_nodes"] is None
        assert zero_usable["basis"] == "insufficient budget"
        assert zero_usable["adjacent_alternatives"] == []

        # Service budget must still cover all dedicated EMA nodes.
        with self.assertRaisesRegex(ValueError, "dedicated EMA"):
            recommend(profile(ema_nodes=2), max_nodes=5, service_nodes=1, studies=[])

    def run_case(self, studies, priors=(), max_nodes=5, service_nodes=1, **changes):
        out = recommend(
            profile(**changes), max_nodes=max_nodes, service_nodes=service_nodes, studies=studies, priors=priors
        )
        json.dumps(out, allow_nan=False)
        for k in (
            "status",
            "trainer_nodes",
            "inference_nodes",
            "service_nodes",
            "total_nodes",
            "confidence",
            "basis",
            "adjacent_alternatives",
            "supporting_evidence",
            "limitations",
            "confidence_scope",
        ):
            self.assertIn(k, out)
        return out

    def split(self, out):
        return out["trainer_nodes"], out["inference_nodes"]

    # Feasibility
    def test_insufficient_budget_is_infeasible(self):
        out = self.run_case([], max_nodes=3, service_nodes=2)
        self.assertEqual((out["status"], out["trainer_nodes"], out["confidence"]), ("infeasible", None, "none"))
        out = self.run_case([], max_nodes=8, trainer_unit=4, inference_unit=4)
        self.assertEqual(out["status"], "infeasible")

    def test_cold_start_is_balanced_low_and_numberless(self):
        out = self.run_case([], max_nodes=9)
        self.assertEqual((out["status"], self.split(out)), ("cold_start", (4, 4)))
        self.assertEqual((out["confidence"], out["estimates"], out["total_nodes"]), ("low", [], 9))
        self.assertEqual(
            [(a["trainer_nodes"], a["compared_with_selection"]) for a in out["adjacent_alternatives"]],
            [(3, False), (5, False)],
        )

    def test_units_use_largest_feasible_budget_and_only_feasible_rates(self):
        out = self.run_case([], max_nodes=8, trainer_unit=2, inference_unit=2)
        self.assertEqual((self.split(out), out["total_nodes"], out["unused_nodes"]), ((2, 4), 7, 1))
        rates = {(2, 4): 1.0, (3, 3): 2.0, (4, 2): 1.3}  # 3/3 is not realizable in units of two
        out = self.run_case(
            [study("u", rates, trainer_unit=2, inference_unit=2)], max_nodes=8, trainer_unit=2, inference_unit=2
        )
        self.assertEqual((out["status"], self.split(out), out["confidence"]), ("recommended", (4, 2), "low"))
        self.assertEqual({(e["trainer_nodes"], e["inference_nodes"]) for e in out["estimates"]}, {(2, 4), (4, 2)})
        self.assertEqual([a["trainer_nodes"] for a in out["adjacent_alternatives"]], [2])

    # Priors
    def test_prior_count_gives_no_confidence_or_speedup(self):
        priors = [prior(3, 5, f"p{n}") for n in range(5)] + [prior(1, 7, "other", service_nodes=0)]
        out = self.run_case([], priors, max_nodes=9)
        self.assertEqual((self.split(out), out["confidence"]), ((3, 5), "low"))
        self.assertEqual(len(out["provisional_hints"]), 5)
        self.assertFalse(any("speed" in k or "throughput" in k for h in out["provisional_hints"] for k in h))

    def test_shared_prior_provenance_counts_once_and_conflicts_are_rejected(self):
        same = [prior(3, 5, "doc"), prior(3, 5, "doc", objective="grpo")]
        self.assertEqual(len(self.run_case([], same, max_nodes=9)["provisional_hints"]), 1)
        with self.assertRaises(ValueError):
            self.run_case([], [prior(3, 5, "doc"), prior(2, 6, "doc", objective="grpo")], max_nodes=9)

    def test_prior_from_another_budget_is_a_proportional_feasible_hint(self):
        out = self.run_case([], [prior(3, 5)], max_nodes=13)
        self.assertEqual((out["status"], self.split(out), out["confidence"]), ("cold_start", (5, 7), "low"))
        self.assertIn("proportional", out["basis"])
        self.assertEqual(out["provisional_hints"][0]["proposed"], [3, 5])

    # Shape distance
    def test_extra_serial_turns_transfer_with_interpretable_differences(self):
        target = profile(roles=duel(24576, turns=2))
        fanout = profile(roles=duel(24576, calls=2))
        old = profile(roles=duel(32768))
        series = shape_differences(target, old)
        self.assertTrue(NEAR < sum(series.values()) < FAR and series["turns"] > 0 and series["fanout"] == 0)
        wide = shape_differences(fanout, old)
        self.assertTrue(wide["fanout"] > 0 and wide["turns"] == 0)
        self.assertEqual(shape_differences(target, fanout)["work"], 0)
        out = self.run_case(
            [study("s32", {(2, 6): 1.0, (3, 5): 1.12}, roles=duel(32768))],
            [prior(3, 5, "p16", roles=duel(16384))],
            max_nodes=9,
            roles=duel(24576, turns=2),
        )
        self.assertEqual((out["status"], self.split(out), out["confidence"]), ("recommended", (3, 5), "low"))
        self.assertGreater(out["supporting_evidence"][0]["shape_differences"]["turns"], 0)
        self.assertTrue(any("extrapolation" in x for x in out["limitations"]))

    def test_reordered_repeated_roles_change_prefix_work_and_limit_confidence(self):
        def stages(names):
            return [dict(name=n, calls=1, output_tokens=65536 if n == "P" else 512) for n in names]

        old = stages("PAPPPAAA")
        target = profile(roles=stages("PAAAAPPP"))
        diffs = shape_differences(profile(roles=old), target)
        self.assertGreater(diffs["order"], 0)
        self.assertGreater(diffs["repeated_prefix"], 0)
        result = recommend(target, max_nodes=5, service_nodes=1, studies=[agree(i, roles=old) for i in range(3)])
        self.assertNotEqual(result["confidence"], "high")

    def test_judge_cap_and_objective_are_moderate(self):
        self.assertLess(distance(profile(judge_output_tokens=32768), profile()), NEAR)
        self.assertAlmostEqual(distance(profile(objective="grpo"), profile()), 0.25)
        out = self.run_case([agree(n, judge_output_tokens=32768) for n in range(3)])
        self.assertEqual((self.split(out), out["confidence"]), ((2, 2), "high"))

    def test_unmeasured_on_variant_winner_stays_low(self):
        old = [study(f"old-{i}", {(3, 5): 1.0, (4, 4): 1.5}, workload_variant="old") for i in range(3)]
        new = study("new", {(2, 6): 0.9, (3, 5): 1.0}, workload_variant="new")
        out = recommend(profile(workload_variant="new"), max_nodes=9, service_nodes=1, studies=[*old, new])
        self.assertEqual((out["trainer_nodes"], out["confidence"]), (4, "low"))

    def test_renaming_native_blocks_cannot_replicate_one_seed(self):
        blocks = [
            dict(study(f"s{i}", AGREE), arms=[{"run_uid": f"job-{i}"}], replicate="seeds-42-42") for i in range(4)
        ]
        result = self.run_case(blocks)
        self.assertEqual(result["independent_sources"], 1)
        self.assertEqual(result["confidence"], "low")
        self.assertAlmostEqual(sum(b["weight"] for b in result["supporting_evidence"]), 1.0)

    def test_one_sided_actual_work_lowers_confidence(self):
        out = self.run_case([agree(n, packed_tokens=1e6) for n in range(3)])
        self.assertEqual((self.split(out), out["confidence"]), ((2, 2), "medium"))

    # Measured evidence
    def test_repeated_near_agreement_with_all_neighbors_is_high(self):
        out = self.run_case([agree(n) for n in range(3)])
        self.assertEqual((out["status"], self.split(out), out["confidence"]), ("recommended", (2, 2), "high"))
        self.assertEqual(out["estimates"][0]["relative_warm_updates_per_second"], 1.0)
        self.assertTrue(all(e["supports_selected"] for e in out["supporting_evidence"]))
        self.assertTrue(all(a["compared_with_selection"] for a in out["adjacent_alternatives"]))

    def test_unfaced_neighbor_caps_confidence(self):
        rates = {(1, 3): 1.0, (2, 2): 1.3}
        out = self.run_case([study(f"s{n}", rates, batch_size=512 + n) for n in range(3)])
        self.assertEqual((self.split(out), out["confidence"]), ((2, 2), "medium"))
        self.assertTrue(any("[[3, 1]]" in x for x in out["limitations"]))
        self.assertNotIn([3, 1], [[e["trainer_nodes"], e["inference_nodes"]] for e in out["estimates"]])

    def test_windows_and_long_runs_are_one_study(self):
        out = self.run_case([study("s0", AGREE, windows=20)])
        self.assertEqual((out["trainer_nodes"], out["confidence"]), (2, "low"))
        self.assertEqual(len(out["supporting_evidence"]), 1)

    def test_disagreement_and_ties_limit_confidence(self):
        out = self.run_case(
            [
                study("a", {(1, 3): 1.0, (2, 2): 1.3}),
                study("b", {(1, 3): 1.01, (2, 2): 1.3}),
                study("c", {(1, 3): 1.5, (2, 2): 1.0}),
            ]
        )
        self.assertEqual(out["confidence"], "low")
        self.assertIn(False, [e["supports_selected"] for e in out["supporting_evidence"]])
        out = self.run_case([study(f"t{n}", {(1, 3): 1.0, (2, 2): 1.0, (3, 1): 0.5}) for n in range(3)])
        self.assertEqual((self.split(out), out["confidence"]), ((2, 2), "low"))
        self.assertTrue(any("tie margin" in x for x in out["limitations"]))

    def test_disconnected_groups_are_not_compared(self):
        near = study("near", {(1, 5): 1.0, (2, 4): 1.2})
        other = study("other", {(4, 2): 2.0, (5, 1): 1.0}, batch_size=600)
        out = self.run_case([near, other], max_nodes=7)
        self.assertEqual(self.split(out), (2, 4))
        self.assertEqual(len(out["estimates"]), 2)
        self.assertTrue(any("Disconnected" in x for x in out["limitations"]))

    def test_anchor_is_protected_from_weak_disconnected_or_remote_evidence(self):
        out = self.run_case([study("weak", {(1, 7): 1.0, (2, 6): 1.5})], [prior(3, 5)], max_nodes=9)
        self.assertEqual((out["status"], self.split(out), out["confidence"]), ("cold_start", (3, 5), "low"))
        self.assertEqual(out["excluded"][0]["reason"], "never compared with the provisional anchor")
        small = {(1, 3): 1.0, (2, 2): 1.08}
        for studies, expected in (
            ([study("one", small)], (1, 3)),  # unreplicated small gain
            ([study("far", {(1, 3): 1.0, (2, 2): 1.5}, batch_size=1392)], (1, 3)),  # remote
            ([study("big", {(1, 3): 1.0, (2, 2): 1.3})], (2, 2)),  # large near gain
            ([study("r1", small), study("r2", small)], (2, 2)),
        ):  # replicated
            out = self.run_case(studies, [prior(1, 3)])
            self.assertEqual(self.split(out), expected, studies[0]["study_id"])
        self.assertEqual(out["confidence"], "medium")
        self.assertTrue(any("differs from the nearest provisional hint" in x for x in out["limitations"]))

    def test_incompatible_distant_and_single_split_studies_are_excluded(self):
        studies = [
            study("layout", AGREE, layout="tp2"),
            study("svc", AGREE, service_nodes=2),
            study("far", AGREE, batch_size=2048, quota=3072),
            study("one", {(2, 2): 1.0, (2, 3): 1.0}),
            study("roles", AGREE, roles=[dict(name="proposer", calls=1, output_tokens=49152)]),
        ]
        out = self.run_case(studies)
        self.assertEqual((out["status"], out["trainer_nodes"]), ("cold_start", 2))
        reasons = [e["reason"] for e in out["excluded"]]
        self.assertEqual(len(reasons), 5)
        self.assertEqual(reasons.count("distant shape; transfer abstained"), 2)

    # Identity and validation
    def test_duplicate_identity_is_rejected_but_identical_rates_are_not(self):
        a = study("a", AGREE)
        for dup in (dict(a, evidence="new"), dict(a, study_id="new")):
            with self.assertRaises(ValueError):
                self.run_case([a, dup])
        out = self.run_case([a, dict(a, study_id="b", evidence="run-b"), dict(a, study_id="c", evidence="run-c")])
        self.assertEqual(out["confidence"], "high")

    def test_shared_study_provenance_counts_once(self):
        out = self.run_case([agree(0, evidence="doc#a"), agree(1, evidence="doc#b"), agree(2, evidence="other")])
        self.assertEqual((self.split(out), out["confidence"]), ((2, 2), "medium"))
        self.assertEqual([e["weight"] for e in out["supporting_evidence"]], [0.5, 0.5, 1.0])

    def test_validation(self):
        self.assertIs(validate_profile(p := profile()), p)
        for bad in (
            dict(batch_size=0),
            dict(quota=True),
            dict(model=""),
            dict(roles=[]),
            dict(roles=[dict(name="x", calls=1, output_tokens=0)]),
            dict(judge_output_tokens=-1),
            dict(decode_tokens=float("nan")),
            dict(trainer_unit=0),
        ):
            with self.assertRaises(ValueError):
                validate_profile(profile(**bad))
        validate_profile(profile(judge_output_tokens=0, packed_tokens=1.5e6))
        for updates in (1.5, 0, True):
            s = study("a", AGREE)
            s["measurements"][0]["updates"] = updates
            with self.assertRaises(ValueError):
                self.run_case([s])
        with self.assertRaises(ValueError):
            self.run_case([], max_nodes=0)


if __name__ == "__main__":
    unittest.main()
