"""Regression tests for physical tree generation and exact selection probabilities."""

import asyncio
import math
import random
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product

import pytest

from prime_rl.duel.best_of_n import BestOfNTree, terminal_selection_weights


def brute_force(tree, scores, budgets):
    """Exact leaf law by enumerating every draw, every independent child outcome and every tie-break."""

    def outcome_law(prefix):
        stage = len(prefix)
        if stage == tree.depth:
            return {None if scores[prefix] is None else prefix: Fraction(1)}
        width, budget = tree.widths[stage], budgets[stage]
        minimize = tree.roles[stage] == "adversary"
        laws = [outcome_law(prefix + (child,)) for child in range(width)]
        draws = list(combinations(range(width), budget))
        law = defaultdict(Fraction)
        for draw in draws:
            for picks in product(*(laws[child].items() for child in draw)):
                prob = Fraction(1, len(draws))
                for _, p in picks:
                    prob *= p
                eligible = [leaf for leaf, _ in picks if leaf is not None]
                if not eligible:
                    law[None] += prob
                    continue
                values = [scores[leaf] for leaf in eligible]
                target = min(values) if minimize else max(values)
                tied = [leaf for leaf in eligible if scores[leaf] == target]
                for leaf in tied:
                    law[leaf] += prob / len(tied)
        return law

    law = outcome_law(())
    return {leaf: float(law.get(leaf, 0)) for leaf in tree.paths(tree.depth)}


def assert_matches(tree, scores, budgets):
    got = tree.leaf_weights(scores, budgets)
    want = brute_force(tree, scores, budgets)
    assert got.keys() == want.keys()
    for leaf, weight in want.items():
        assert got[leaf] == pytest.approx(weight, abs=1e-12), (leaf, budgets, scores)


def random_scores(tree, rng, missing=0.25):
    return {leaf: None if rng.random() < missing else rng.randint(0, 1) for leaf in tree.paths(tree.depth)}


def test_paths_are_level_synchronous():
    tree = BestOfNTree.proposer_first_duel((2, 3, 2))
    assert tree.roles == ("proposer", "adversary", "ally")
    assert tree.paths(0) == [()]
    assert tree.paths(1) == [(0,), (1,)]
    level2 = tree.paths(2)
    assert level2 == list(product(range(2), range(3)))
    leaves = tree.paths(3)
    assert len(leaves) == 12
    for index, leaf in enumerate(leaves):
        assert level2[index // 2] == leaf[:2]
    for bad in (-1, 4, 1.0):
        with pytest.raises(ValueError):
            tree.paths(bad)


@pytest.mark.parametrize("widths", [(2, 1), (2, 2)])
@pytest.mark.parametrize("roles", [("proposer", "adversary"), ("adversary", "ally"), ("proposer", "proposer")])
def test_exhaustive_two_stage_trees_match_brute_force(widths, roles):
    tree = BestOfNTree(roles, widths)
    leaves = tree.paths(2)
    for budgets in product(*(range(1, width + 1) for width in widths)):
        for labels in product((0, 1, None), repeat=len(leaves)):
            assert_matches(tree, dict(zip(leaves, labels)), budgets)


@pytest.mark.parametrize(
    "widths, budgets",
    [
        ((3, 3), (2, 2)),
        ((3, 3), (1, 2)),
        ((3, 3), (2, 1)),
        ((4, 3), (3, 2)),
        ((3, 2, 2), (2, 1, 2)),
        ((2, 3, 2), (2, 2, 1)),
    ],
)
def test_partial_budgets_with_missing_match_brute_force(widths, budgets):
    tree = BestOfNTree.proposer_first_duel(widths)
    rng = random.Random(0)
    for _ in range(25):
        assert_matches(tree, random_scores(tree, rng), budgets)


@pytest.mark.parametrize("budgets", [(3, 2, 3), (2, 4, 2), (3, 1, 4)])
def test_4x4x4_with_missing_matches_brute_force(budgets):
    tree = BestOfNTree.proposer_first_duel((4, 4, 4))
    rng = random.Random(1)
    for _ in range(2):
        assert_matches(tree, random_scores(tree, rng), budgets)


def test_all_missing_branch_propagates_missing_mass():
    tree = BestOfNTree(("proposer", "adversary"), (3, 2))
    scores = {(0, 0): None, (0, 1): None, (1, 0): 1, (1, 1): 0, (2, 0): 1, (2, 1): 1}
    weights = tree.leaf_weights(scores, (1, 2))
    assert weights == pytest.approx(
        {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 1 / 3, (2, 0): 1 / 6, (2, 1): 1 / 6}
    )
    assert sum(weights.values()) == pytest.approx(2 / 3)
    full = tree.leaf_weights(scores, (3, 2))
    assert full == pytest.approx({(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.0, (2, 0): 0.5, (2, 1): 0.5})
    for budgets in [(1, 2), (2, 1), (2, 2), (1, 1)]:
        assert_matches(tree, scores, budgets)


def test_all_missing_tree_has_zero_mass():
    tree = BestOfNTree.proposer_first_duel((2, 2))
    weights = tree.leaf_weights({leaf: None for leaf in tree.paths(2)}, (1, 2))
    assert set(weights.values()) == {0.0}


def test_missing_sibling_is_excluded_not_rejected():
    assert terminal_selection_weights([None, 0], 2) == [0.0, 1.0]
    assert terminal_selection_weights([None, 0], 1) == [0.0, 0.5]
    assert terminal_selection_weights([None, 1], 2, "adversary") == [0.0, 1.0]


def test_weak_selected_proposals_are_not_flat_weighted():
    tree = BestOfNTree.proposer_first_duel((2, 2))
    scores = {(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 0}
    full = tree.leaf_weights(scores, (2, 2))
    assert full == pytest.approx({(0, 0): 0.5, (0, 1): 0.5, (1, 0): 0.0, (1, 1): 0.0})
    # Flat weighting over winning leaves would give (1, 0) one third; the refuted proposal gets none.
    sampled = tree.leaf_weights(scores, (1, 2))
    assert sampled == pytest.approx({(0, 0): 0.25, (0, 1): 0.25, (1, 0): 0.0, (1, 1): 0.5})


def test_all_losing_choice_is_uniform_without_win_bias():
    tree = BestOfNTree(("proposer", "adversary"), (2, 2))
    scores = {(0, 0): 0, (0, 1): 0, (1, 0): 1, (1, 1): 0}
    # When both realized proposals lose, the proposer picks uniformly even though branch 1 wins more often.
    weights = tree.leaf_weights(scores, (2, 1))
    assert weights == pytest.approx({(0, 0): 0.125, (0, 1): 0.125, (1, 0): 0.5, (1, 1): 0.25})
    assert_matches(tree, scores, (2, 1))
    assert terminal_selection_weights([1, None, 1], 3, "adversary") == pytest.approx([0.5, 0.0, 0.5])
    assert terminal_selection_weights([1, 0, 1], 3, "adversary") == pytest.approx([0.0, 1.0, 0.0])
    assert terminal_selection_weights([0, 0, None], 2, "ally") == pytest.approx([0.5, 0.5, 0.0])


@pytest.mark.parametrize("budget", range(1, 9))
def test_standard_width8_matches_closed_form_and_brute_force(budget):
    tree = BestOfNTree.standard(8)
    labels = [1, 0, None, 1, 0, 0, 1, None]
    scores = {(i,): label for i, label in enumerate(labels)}
    total = math.comb(8, budget)
    win = (1 - math.comb(5, budget) / total) / 3
    loss = (math.comb(5, budget) - math.comb(2, budget)) / total / 3
    expected = {(i,): win if label == 1 else loss if label == 0 else 0.0 for i, label in enumerate(labels)}
    assert tree.leaf_weights(scores, (budget,)) == pytest.approx(expected, abs=1e-12)
    assert terminal_selection_weights(labels, budget) == pytest.approx([expected[(i,)] for i in range(8)], abs=1e-12)
    assert_matches(tree, scores, (budget,))


def test_depth3_width16_conserves_mass():
    rng = random.Random(7)
    tree = BestOfNTree.proposer_first_duel((16, 16, 16))
    leaves = tree.paths(3)
    complete = {leaf: rng.randint(0, 1) for leaf in leaves}
    weights = tree.leaf_weights(complete, (5, 7, 3))
    assert all(weight >= 0.0 for weight in weights.values())
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
    holey = {leaf: None if rng.random() < 0.3 else label for leaf, label in complete.items()}
    for budgets in [(16, 16, 16), (3, 5, 2)]:
        weights = tree.leaf_weights(holey, budgets)
        assert all(weights[leaf] == 0.0 for leaf, label in holey.items() if label is None)
        assert all(weight >= 0.0 for weight in weights.values())
        assert sum(weights.values()) <= 1.0 + 1e-9


def test_tree_validation():
    cases = [
        ((), ()),
        (("proposer",), (2, 2)),
        (("judge",), (2,)),
        (("proposer",), (0,)),
        (("proposer",), (True,)),
        (("proposer",), (2.0,)),
    ]
    for roles, widths in cases:
        with pytest.raises(ValueError):
            BestOfNTree(roles, widths)


def test_label_and_budget_validation():
    tree = BestOfNTree.proposer_first_duel((2, 2))
    leaves = tree.paths(2)
    good = {leaf: 1 for leaf in leaves}
    assert sum(tree.leaf_weights(good, (2, 2)).values()) == pytest.approx(1.0)
    partial = {leaf: 1 for leaf in leaves[:-1]}
    bad_scores = [
        partial,
        {**good, (2, 0): 1},
        {**partial, (2, 0): 1},
        {**good, leaves[0]: 2},
        {**good, leaves[0]: 0.5},
        {**good, leaves[0]: True},
        {**good, leaves[0]: 1.0},
    ]
    for scores in bad_scores:
        with pytest.raises(ValueError):
            tree.leaf_weights(scores, (2, 2))
    for budgets in [(0, 2), (3, 2), (2,), (2, 2, 1), (2, 1.0), (True, 1)]:
        with pytest.raises(ValueError):
            tree.leaf_weights(good, budgets)
    with pytest.raises(TypeError):
        tree.leaf_weights(list(good.items()), (2, 2))
    with pytest.raises(ValueError):
        terminal_selection_weights([1, 0], 3)
    with pytest.raises(ValueError):
        terminal_selection_weights([1, 2], 1)
    with pytest.raises(ValueError):
        terminal_selection_weights([1, 0], 1, "judge")


@pytest.mark.parametrize("schedule", ["level", "parent-ready"])
def test_cancelled_sample_propagates_without_expanding_its_children(schedule):
    sampled = set()

    async def sample(path, role, history):
        sampled.add(path)
        if path == (0, 0):
            raise asyncio.CancelledError
        return path

    tree = BestOfNTree.proposer_first_duel((2, 2, 2))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(tree.generate(sample, schedule=schedule))
    assert (0, 0) in sampled
    assert sampled.isdisjoint({(0, 0, 0), (0, 0, 1)})


@pytest.mark.parametrize("depth", [3, 4, 5])
@pytest.mark.parametrize("schedule", ["level", "parent-ready"])
def test_generate_reuses_each_parent_and_supplied_openings(depth, schedule):
    tree = BestOfNTree.proposer_first_duel([2] * depth)
    seen = set()

    async def sample(path, role, history):
        assert history[-1] == path[:-1]
        assert role == tree.roles[len(path) - 1]
        assert path not in seen
        seen.add(path)
        return path

    runs = asyncio.run(tree.generate(sample, openings=[(0,), (1,)], schedule=schedule))
    assert len(seen) == sum(2**d for d in range(2, depth + 1))
    assert list(runs) == [path for stage in range(depth + 1) for path in tree.paths(stage)]
    for path in tree.paths(depth):
        assert runs[path] == tuple(path[:i] for i in range(1, depth + 1))


@pytest.mark.parametrize("options", [{}, {"schedule": "parent-ready"}], ids=["default-level", "parent-ready"])
def test_generate_with_a_slow_sibling(options):
    tree = BestOfNTree.proposer_first_duel((2, 3, 1))

    async def check():
        fast_opened, release_slow, fast_leaf_sampled = (asyncio.Event() for _ in range(3))
        sampled = []

        async def sample(path, role, history):
            sampled.append(path)
            assert history == tuple(path[:d] for d in range(1, len(path)))
            assert role == tree.roles[len(path) - 1]
            if path == (0,):
                fast_opened.set()
            elif path == (1,):
                await release_slow.wait()
            elif path == (0, 2, 0):
                fast_leaf_sampled.set()
            return path

        async with asyncio.TaskGroup() as group:
            draw = group.create_task(tree.generate(sample, **options))
            await fast_opened.wait()
            if options:
                await asyncio.wait_for(fast_leaf_sampled.wait(), timeout=5)
                assert all(path[0] == 0 or path == (1,) for path in sampled)
            else:
                await asyncio.sleep(0)  # Let any eligible children of the fast opening run.
                assert sampled == [(0,), (1,)]
            release_slow.set()

        paths = [path for stage in range(tree.depth + 1) for path in tree.paths(stage)]
        assert list(draw.result()) == paths
        assert sorted(sampled) == sorted(paths[1:])

    asyncio.run(check())


@pytest.mark.parametrize("schedule", ["level", "parent-ready"])
def test_failed_sample_cancels_outstanding_sibling(schedule):
    tree = BestOfNTree.proposer_first_duel((2, 1))

    async def check():
        sibling_started, sibling_cancelled = asyncio.Event(), asyncio.Event()
        sampled = set()

        async def sample(path, role, history):
            sampled.add(path)
            if path == (0,):
                await sibling_started.wait()
                raise ValueError("sample failed")
            sibling_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise

        with pytest.raises(ExceptionGroup) as exc:
            await asyncio.wait_for(tree.generate(sample, schedule=schedule), timeout=5)
        assert [str(error) for error in exc.value.exceptions] == ["sample failed"]
        assert sibling_cancelled.is_set()
        assert sampled == {(0,), (1,)}

    asyncio.run(check())
