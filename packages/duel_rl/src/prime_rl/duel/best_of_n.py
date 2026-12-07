"""Exact selection probabilities for independently subsampled Best-of-N game trees."""

import asyncio
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb, fsum

from .protocol import DuelProtocol


def _count(value):
    return type(value) is int and value > 0


def _score(value):
    return value is None or type(value) is int and value in (0, 1)


def terminal_selection_weights(scores, budget, role="proposer"):
    """The best eligible sibling in a uniform subset, with uniform ties."""
    if role not in ("proposer", "ally", "adversary") or not all(map(_score, scores)):
        raise ValueError("Expected a known role and binary or missing scores")
    if not _count(budget) or budget > len(scores):
        raise ValueError("Budget outside candidate pool")
    preferred = int(role != "adversary")
    counts = {score: scores.count(score) for score in (preferred, 1 - preferred, None)}
    total = comb(len(scores), budget)
    no_preferred = comb(len(scores) - counts[preferred], budget)
    all_missing = comb(counts[None], budget)
    mass = {preferred: 1 - no_preferred / total, 1 - preferred: (no_preferred - all_missing) / total}
    return [0.0 if score is None else mass[score] / counts[score] for score in scores]


@lru_cache(maxsize=8192)
def _child_factors(laws, budget, preferred):
    """P(select i | value of i = s), averaged over subsets and independent sibling outcomes."""
    denominator = comb(len(laws), budget)
    factors = []
    for i, law in enumerate(laws):
        shares = []
        for score, probability in enumerate(law):
            if not probability:
                shares.append(0.0)
                continue
            # Count co-drawn siblings and ties. Selecting a better sibling contributes zero.
            mass = {(0, 0): 1.0}
            for j, other in enumerate(laws):
                if i == j:
                    continue
                tie = other[score]
                neutral = max(0.0, 1.0 - tie - (other[preferred] if score != preferred else 0.0))
                updated = defaultdict(float, mass)  # This sibling is outside the subset.
                for (drawn, ties), weight in mass.items():
                    if drawn < budget - 1:
                        updated[drawn + 1, ties] += weight * neutral
                        updated[drawn + 1, ties + 1] += weight * tie
                mass = updated
            shares.append(fsum(v / (t + 1) for (k, t), v in mass.items() if k == budget - 1) / denominator)
        factors.append(shares)
    return factors


@dataclass(frozen=True)
class BestOfNTree:
    roles: tuple[str, ...]
    widths: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "roles", tuple(self.roles))
        object.__setattr__(self, "widths", tuple(self.widths))
        if not self.roles or len(self.roles) != len(self.widths) or not all(map(_count, self.widths)):
            raise ValueError("Provide one positive physical width per stage")
        if any(role not in ("proposer", "adversary", "ally") for role in self.roles):
            raise ValueError("Unknown Best-of-N role")

    @classmethod
    def standard(cls, width):
        return cls(("proposer",), (width,))

    @classmethod
    def proposer_first_duel(cls, widths):
        roles = tuple(DuelProtocol.PROPOSER_FIRST_DUEL.role_at(i) for i in range(len(widths)))
        return cls(roles, tuple(widths))

    @property
    def depth(self):
        return len(self.roles)

    def paths(self, depth):
        if type(depth) is not int or not 0 <= depth <= self.depth:
            raise ValueError("Depth outside physical tree")
        return list(product(*(range(width) for width in self.widths[:depth])))

    async def generate(self, sample, *, openings=None, schedule="level"):
        """Return each branch's ordered turns. Precomputed openings can be shared with a standard arm.

        sample(path, role, history) generates one physical turn. With "parent-ready",
        every child becomes eligible when its own parent's sample returns. Both schedules
        expand the entire tree and return paths in depth and slot order. The sampler
        owns concurrency and durable replay. Selection and scoring consume the results.
        """
        if schedule not in ("level", "parent-ready"):
            raise ValueError(f"Unknown tree schedule {schedule!r}")
        histories = {(): ()}
        start = 1
        if openings is not None:
            if len(openings) != self.widths[0]:
                raise ValueError("Need exactly one supplied opening per physical first-stage branch")
            histories.update({(i,): (turn,) for i, turn in enumerate(openings)})
            start = 2
        if schedule == "parent-ready" and start <= self.depth:
            branch_tasks = {}

            async def grow(path, parent):
                depth = len(path)
                turn = await sample(path, self.roles[depth - 1], parent)
                history = (*parent, turn)
                if depth < self.depth:
                    for slot in range(self.widths[depth]):
                        submit((*path, slot), history)
                return history

            def submit(path, parent):
                branch_tasks[path] = group.create_task(grow(path, parent))

            async with asyncio.TaskGroup() as group:
                for path in self.paths(start):
                    submit(path, histories[path[:-1]])
            for depth in range(start, self.depth + 1):
                for path in self.paths(depth):
                    histories[path] = branch_tasks.pop(path).result()
            return histories

        for depth in range(start, self.depth + 1):
            paths = self.paths(depth)
            async with asyncio.TaskGroup() as group:
                calls = [group.create_task(sample(path, self.roles[depth - 1], histories[path[:-1]])) for path in paths]
            histories.update(
                {path: (*histories[path[:-1]], call.result()) for path, call in zip(paths, calls, strict=True)}
            )
        return histories

    def leaf_weights(self, scores, budgets):
        """Marginal probability at each physical leaf. Missing selection mass is left unassigned."""
        if not isinstance(scores, Mapping):
            raise TypeError("scores must map full physical paths to verdicts")
        if len(budgets) != self.depth or any(not _count(n) or n > w for n, w in zip(budgets, self.widths)):
            raise ValueError("Require one subset budget within each physical width")
        leaves = self.paths(self.depth)
        if scores.keys() != set(leaves) or not all(map(_score, scores.values())):
            raise ValueError("Supply a binary or missing verdict for every physical leaf")

        def select(path):
            depth = len(path)
            children = [(*path, i) for i in range(self.widths[depth])]
            budget, role = budgets[depth], self.roles[depth]
            if depth == self.depth - 1:
                weights = terminal_selection_weights([scores[c] for c in children], budget, role)
                return dict(zip(children, weights, strict=True))
            subtrees = [select(child) for child in children]
            laws = tuple(
                tuple(fsum(w for leaf, w in weights.items() if scores[leaf] == s) for s in (0, 1))
                for weights in subtrees
            )
            factors = _child_factors(laws, budget, int(role != "adversary"))
            return {
                leaf: weight * factor[label] if (label := scores[leaf]) is not None else 0.0
                for weights, factor in zip(subtrees, factors, strict=True)
                for leaf, weight in weights.items()
            }

        return select(())
