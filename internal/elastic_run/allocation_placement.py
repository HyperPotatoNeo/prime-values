"""Concrete feasible placements an elastic owner may offer at a capacity event.

Standard library only, like the planner. A placement is a rung dict of the plan's own shape.
The default policy offers ladder rungs only, exactly as the owner chose them before. An adaptive
policy is offered every distinct trainer/serving split at the greatest usable node count that

* keeps the committed placement (or, at a cold start, the frozen core) as an exact node prefix,
* appends only whole nodes of a frozen composition or complete multi-node spans,
* keeps the frozen trainer island, homogeneous trainer width, inference unit and retained roles, and
* still has some whole-node completion at the full node budget.

Appended nodes never carry retained roles and a trainer-bearing node always carries the frozen
width, so growth appends at most two homogeneous block types: a trainer-bearing block (one node of
the frozen width, or one whole multi-node trainer island) and a serving-only block (one pure serving
node, or one whole multi-node serving unit). A suffix of i trainer blocks and j serving blocks is
fixed by its aggregate (added nodes, added trainer GPUs), and fresh nodes are interchangeable, so
one canonical witness per reachable split is a complete set of choices.
"""

import copy
import hashlib
import json
from collections.abc import Mapping

from .planner import MAX_NODES
from .profile import ProfileError

DEFAULT_POLICY = "target_split"
_RUNG_KEYS = {"node_count", "nodes", "trainer", "inference", "retained"}
_GROWN_ROLES = ("trainer", "inference")


def policy_name(resolved) -> str:
    policy = resolved.get("allocation_policy")
    if policy is None:
        return DEFAULT_POLICY
    if not isinstance(policy, Mapping):
        raise ProfileError("allocation_policy must be a mapping naming an installed chooser")
    name = policy.get("name", DEFAULT_POLICY)
    if not isinstance(name, str) or not name:
        raise ProfileError("allocation_policy.name must be a nonempty string")
    return name


def is_adaptive(resolved) -> bool:
    return policy_name(resolved) != DEFAULT_POLICY


def placement_id(rung) -> str:
    """Stable identity of a concrete placement: SHA-256 of its canonical JSON."""
    text = json.dumps(rung, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _freeze(node):
    return tuple(sorted(node.items()))


class _Envelope:
    """The frozen facts of one resolved plan and the (at most two) whole-node blocks that may grow it."""

    def __init__(self, resolved):
        plan = resolved["plan"]
        ladder = plan["ladder"]
        if not ladder:
            raise ProfileError("Resolved plan has no ladder")
        self.ladder, self.core = ladder, ladder[0]
        self.n, self.N, self.mixed = plan["node_gpus"], plan["max_nodes"], plan["colocation_validated"]
        top = ladder[-1]
        self.s, self.u = top["trainer"]["island_gpus"], top["inference"]["unit_gpus"]
        self.retained = top["retained"]
        self.target = (top["trainer"]["world_gpus"], top["inference"]["gpus"])
        if top["node_count"] != self.N or not 1 <= self.core["node_count"] <= self.N <= MAX_NODES:
            raise ProfileError("Resolved plan does not end at its node budget")
        widths = {node["trainer"] for rung in ladder for node in rung["nodes"] if node.get("trainer")}
        if len(widths) != 1:
            raise ProfileError("Adaptive placement requires the frozen homogeneous trainer width")
        (self.w,) = widths
        n, s, u, w = self.n, self.s, self.u, self.w
        if (s <= n and w % s) or (s > n and (w != n or s % n)) or (u > n and u % n):
            raise ProfileError("Frozen trainer width or unit shape cannot be repeated on whole nodes")
        # Measured shared-node compositions: the installed proof's, else exactly those the
        # validated ladder already runs. Pure single-role nodes need no colocation proof.
        proof = (resolved.get("mesh_selection") or {}).get("colocation_proof") or {}
        measured = proof.get("node_compositions")
        if measured is None:
            measured = [node for rung in ladder for node in rung["nodes"]]
        compositions = {_freeze(node) for node in measured if isinstance(node, dict)}
        # The (at most) two block types: (node count, trainer GPUs, appended nodes).
        trainer = serving = None
        if s > n:
            trainer = (s // n, s, ({"trainer": n},) * (s // n))
        elif (n - w) % u == 0:
            node = {"trainer": w, **({"inference": n - w} if w < n else {})}
            # Pure single-role nodes need no colocation proof; a shared node must be measured.
            if w == n or (self.mixed and _freeze(node) in compositions):
                trainer = (1, w, (node,))
        if u > n:
            serving = (u // n, 0, ({"inference": n},) * (u // n))
        elif n % u == 0:
            serving = (1, 0, ({"inference": n},))
        self.trainer_block, self.serving_block = trainer, serving
        # Canonical witness order: a whole trainer island first, else serving before trainer nodes.
        self.blocks = [b for b in ((trainer if s > n else None), serving, (trainer if s <= n else None)) if b]
        self.single = {_freeze(nodes[0]) for size, _, nodes in self.blocks if size == 1}
        self.spans = {_freeze(nodes[0]): size for size, _, nodes in self.blocks if size > 1}
        self.node_reach = [bool(self.suffixes(count)) for count in range(self.N + 1)]

    def suffixes(self, added):
        """Every (trainer blocks, serving blocks) that appends exactly `added` nodes, fewest trainers first."""
        t_size = self.trainer_block[0] if self.trainer_block else None
        s_size = self.serving_block[0] if self.serving_block else None
        result = []
        for i in range(added // t_size + 1 if t_size else 1):
            rest = added - i * (t_size or 0)
            if s_size is None:
                if rest == 0:
                    result.append((i, 0))
            elif rest % s_size == 0:
                result.append((i, rest // s_size))
        return result

    def rung(self, nodes):
        trainer = sum(node.get("trainer", 0) for node in nodes)
        inference = sum(node.get("inference", 0) for node in nodes)
        return {
            "node_count": len(nodes),
            "nodes": [dict(node) for node in nodes],
            "trainer": {"world_gpus": trainer, "island_gpus": self.s, "replication": trainer // self.s},
            "inference": {"gpus": inference, "unit_gpus": self.u, "units": inference // self.u},
            "retained": [dict(unit) for unit in self.retained],
        }

    def witnesses(self, added):
        """Canonical appended node lists, keyed by added trainer GPUs, for exactly `added` nodes.

        A trainer block always adds trainer GPUs, so each split has exactly one suffix.
        """
        result = {}
        for i, j in self.suffixes(added):
            nodes = []
            for block in self.blocks:
                repeat = i if block is self.trainer_block else j
                nodes.extend(dict(node) for _ in range(repeat) for node in block[2])
            result[i * self.trainer_block[1] if i else 0] = nodes
        return result

    def drift(self, rung):
        """Planner drift from the authored ratio; ties prefer serving."""
        total_t, total_i = self.target
        trainer, inference = rung["trainer"]["world_gpus"], rung["inference"]["gpus"]
        return abs(trainer * (total_t + total_i) - total_t * (trainer + inference)), trainer


def _envelope(resolved):
    try:
        return _Envelope(resolved)
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, ProfileError):
            raise
        raise ProfileError(f"Resolved plan lacks its frozen placement facts: {error!r}") from error


def _check(env, rung):
    """Raise unless `rung` is a structurally admitted layout of this envelope."""
    if not isinstance(rung, dict) or set(rung) != _RUNG_KEYS or not isinstance(rung["nodes"], list):
        raise ProfileError("A placement must be a rung with exactly node_count, nodes, trainer, inference, retained")
    nodes, core = rung["nodes"], env.core["nodes"]
    if type(rung["node_count"]) is not int or rung["node_count"] != len(nodes):
        raise ProfileError("Placement node_count differs from its node list")
    if not len(core) <= len(nodes) <= env.N:
        raise ProfileError("Placement lies outside the frozen core and node budget")
    if nodes[: len(core)] != core:
        raise ProfileError("Placement does not keep the frozen core as its exact node prefix")
    counts = {}
    for node in nodes[len(core) :]:
        if (
            not isinstance(node, dict)
            or not node
            or not set(node) <= set(_GROWN_ROLES)
            or any(type(gpus) is not int or gpus < 1 for gpus in node.values())
        ):
            raise ProfileError("An appended node may hold only whole trainer/inference GPU counts")
        key = _freeze(node)
        counts[key] = counts.get(key, 0) + 1
    for key, count in counts.items():
        if key in env.single:
            continue
        if key in env.spans and count % env.spans[key] == 0:
            continue
        raise ProfileError(f"Appended node {dict(key)} is not a measured composition or a complete span")
    if rung != env.rung(nodes):
        raise ProfileError("Placement role totals, island, unit or retained roles differ from its nodes")
    if not env.node_reach[env.N - len(nodes)]:
        raise ProfileError("Placement has no whole-node completion at the full node budget")


def validate_layout(resolved, rung) -> None:
    """Accept a ladder rung always; any other rung only for an adaptive policy within the envelope."""
    if rung in resolved["plan"]["ladder"]:
        return
    if not is_adaptive(resolved):
        raise ProfileError("Role assignment layout is outside the validated native ladder")
    _check(_envelope(resolved), rung)


def admitted_envelope(resolved) -> dict:
    """Every split an adaptive owner can ever offer, and the shared nodes each trainer width places.

    `splits`: node count -> sorted trainer GPU counts. `shared_nodes`: trainer GPU count -> the
    distinct shared (trainer and serving) node compositions some offered layout of that width
    places: the core's, plus the trainer block's when the width appends one. Serving blocks are
    single-role. `full`: one witness per full-budget split.
    """
    env = _envelope(resolved)
    core, base = env.core["node_count"], env.core["trainer"]["world_gpus"]
    core_shared = {_freeze(node) for node in env.core["nodes"] if len(node) > 1}
    block_shared = {_freeze(node) for node in (env.trainer_block or (0, 0, ()))[2] if len(node) > 1}
    splits, shared = {}, {}
    for count in range(core, env.N + 1):
        if not env.node_reach[env.N - count]:
            continue
        worlds = []
        for i, _ in env.suffixes(count - core):
            world = base + (i * env.trainer_block[1] if i else 0)
            worlds.append(world)
            shared.setdefault(world, set(core_shared)).update(block_shared if i else ())
        if worlds:
            splits[str(count)] = sorted(worlds)
    return {
        "splits": splits,
        "trainer_gpus": sorted(shared),
        "shared_nodes": {str(world): [dict(key) for key in sorted(shared[world])] for world in sorted(shared)},
        "full": full_layouts(resolved, env=env),
    }


def full_layouts(resolved, *, env=None) -> list:
    """One canonical witness per split at the full node budget (the ladder top for its own split)."""
    env = env or _envelope(resolved)
    core, top = env.core["nodes"], env.ladder[-1]
    result = []
    for nodes in env.witnesses(env.N - len(core)).values():
        rung = env.rung(core + nodes)
        result.append(copy.deepcopy(top) if rung["trainer"] == top["trainer"] else rung)
    return result


def reaches_final_split(resolved, rung) -> bool:
    """Whether an admitted `rung` still completes, by whole blocks, to the frozen final geometry.

    True when some whole-node suffix at the full node budget gives exactly the ladder top's trainer
    and inference totals. Node order is not compared: fresh nodes are interchangeable, so a
    placement that reorders the top's nodes reaches it as well as a literal prefix does.
    """
    env = _envelope(resolved)
    top, missing = env.ladder[-1], env.N - rung["node_count"]
    if missing < 0:
        return False
    suffix = env.witnesses(missing).get(top["trainer"]["world_gpus"] - rung["trainer"]["world_gpus"])
    if suffix is None:
        return False
    final = env.rung(rung["nodes"] + suffix)
    return final["trainer"] == top["trainer"] and final["inference"] == top["inference"]


def placement_options(resolved, current, ready_count) -> list:
    """Concrete feasible placements for `ready_count` usable nodes, the deterministic fallback first.

    `current` is the committed rung (the exact prefix every option keeps), or None for a cold start
    or replay. The default policy returns the ladder rungs above `current` that fit, largest first,
    so the first one not excluded by the owner is exactly today's choice. An empty list means no
    placement can start or grow now.
    """
    if type(ready_count) is not int or ready_count < 0:
        raise ProfileError("ready_count must be a nonnegative integer node count")
    ladder = resolved["plan"]["ladder"]
    if not is_adaptive(resolved):
        if current is not None and current not in ladder:
            raise ProfileError("The default policy's committed layout is outside the validated ladder")
        start = 0 if current is None else ladder.index(current) + 1
        return [copy.deepcopy(rung) for rung in reversed(ladder[start:]) if rung["node_count"] <= ready_count]
    env = _envelope(resolved)
    if current is None:
        base, first = env.core, env.core["node_count"]
    else:
        if current not in ladder:
            _check(env, current)
        base, first = current, current["node_count"] + 1
    prefix = base["nodes"]
    limit = min(ready_count, env.N)
    count = next(
        (
            count
            for count in range(limit, first - 1, -1)
            if env.node_reach[count - len(prefix)] and env.node_reach[env.N - count]
        ),
        None,
    )
    if count is None:
        return []
    same = {
        rung["trainer"]["world_gpus"]: rung
        for rung in ladder
        if rung["node_count"] == count and rung["nodes"][: len(prefix)] == prefix
    }
    world = base["trainer"]["world_gpus"]
    options = [
        copy.deepcopy(same[world + added]) if world + added in same else env.rung(prefix + nodes)
        for added, nodes in env.witnesses(count - len(prefix)).items()
    ]
    # A ladder rung offered here is exactly one whose split the ladder places on this prefix.
    fallback = next((rung for rung in options if rung["trainer"]["world_gpus"] in same), None)
    fallback = fallback if fallback is not None else min(options, key=env.drift)
    return [fallback] + [rung for rung in options if rung is not fallback]


def check_policy_envelope(resolved) -> dict | None:
    """Validate the adaptive placement envelope and any explicit preferences before claiming a run."""
    name = policy_name(resolved)
    if name == DEFAULT_POLICY:
        return None
    envelope = admitted_envelope(resolved)
    if name != "lookup_schedule":
        return envelope
    schedule = resolved["allocation_policy"].get("schedule")
    if not isinstance(schedule, Mapping):
        raise ProfileError("lookup_schedule requires a schedule mapping node counts to trainer GPUs")
    splits = envelope["splits"]
    for nodes, trainer in schedule.items():
        if nodes == str(resolved["plan"]["max_nodes"]) or nodes not in splits or trainer not in splits[nodes]:
            raise ProfileError(f"lookup_schedule entry {nodes!r}: {trainer!r} is not an admitted split")
    return envelope
