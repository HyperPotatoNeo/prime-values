"""Plan whole-node growth from resource geometry.

Standard library only. The planner sees GPU counts and fixed unit shapes, never
algorithm names or learning settings.
"""

from functools import lru_cache

MAX_NODES = 256  # planner recursion/size bound; the site's actual cap is enforced separately
_REQUIRED = ("max_nodes", "trainer_gpus", "trainer_island_gpus", "inference_gpus", "inference_unit_gpus")
_DEFAULTS = {"node_gpus": 8, "retained_units": (), "colocation_validated": False}


class PlanError(ValueError):
    """The request cannot be placed; the message names the exact reason."""


def _count(name, value):
    if type(value) is not int or value < 1:
        raise PlanError(f"{name} must be a positive integer, got {value!r}")
    return value


def trainer_island_gpus(world, replication, cp, ep):
    """Check the shard and context mesh, including expert parallelism when its degree is known."""
    if world <= 0 or replication <= 0 or world % replication:
        raise PlanError("Trainer maximum is not divisible into its configured replication islands")
    island = world // replication
    if cp <= 0 or island % cp:
        raise PlanError("The configured shard/CP/EP geometry cannot form an invariant trainer island")
    if ep != "auto" and (ep <= 0 or (ep > 1 and (ep % cp or island % ep))):
        raise PlanError("The configured shard/CP/EP geometry cannot form an invariant trainer island")
    return island


def _retained(units):
    if not isinstance(units, (list, tuple)):
        raise PlanError("retained_units must be a list of {role, gpus, count} records")
    result = []
    for unit in units:
        if not isinstance(unit, dict) or set(unit) != {"role", "gpus", "count"}:
            raise PlanError(f"retained unit {unit!r} must have exactly role, gpus and count")
        role = unit["role"]
        if not isinstance(role, str) or not role or role in ("trainer", "inference"):
            raise PlanError(f"retained role {role!r} must be a nonempty name other than trainer/inference")
        if any(role == other["role"] for other in result):
            raise PlanError(f"retained role {role!r} is listed twice; its fixed count is ambiguous")
        gpus, count = _count(f"retained {role} gpus", unit["gpus"]), _count(f"retained {role} count", unit["count"])
        result.append({"role": role, "gpus": gpus, "count": count})
    return result


def plan_layouts(request: dict, *, trainer_node_gpus=None, node_compositions=None) -> dict:
    """Return the minimum core and a whole-node growth ladder ending at the requested maximum.

    Each rung keeps every earlier node unchanged and adds one fully assigned node
    (or one whole-node span), so nodes can be acquired independently.
    Internal packing constraints never change the invariant trainer island.
    """
    if not isinstance(request, dict):
        raise PlanError("request must be a dict")
    unknown = sorted(set(request) - set(_REQUIRED) - set(_DEFAULTS), key=repr)
    missing = [name for name in _REQUIRED if name not in request]
    if unknown or missing:
        raise PlanError(f"request has unknown fields {unknown} and missing fields {missing}")
    request = {**_DEFAULTS, **request}
    n, max_nodes, total_t, s, total_i, u = (_count(name, request[name]) for name in ("node_gpus", *_REQUIRED))
    mixed = request["colocation_validated"]
    if type(mixed) is not bool:
        raise PlanError(f"colocation_validated must be a bool set by code-verified validation, got {mixed!r}")
    retained = _retained(request["retained_units"])
    if trainer_node_gpus is not None:
        width = _count("trainer_node_gpus", trainer_node_gpus)
        if width > n or (s <= n and width % s) or (s > n and width != n):
            raise PlanError("Homogeneous trainer width must contain whole invariant islands or a whole-node span")

    def allowed(node):
        return (trainer_node_gpus is None or node.get("trainer", 0) in (0, trainer_node_gpus)) and (
            node_compositions is None or len(node) <= 1 or node in node_compositions
        )

    if max_nodes > MAX_NODES:
        raise PlanError(f"max_nodes {max_nodes} exceeds the planner bound of {MAX_NODES} nodes")
    if total_t % s:
        raise PlanError(f"trainer_gpus {total_t} is not a whole number of {s}-GPU trainer islands")
    if total_i % u:
        raise PlanError(f"inference_gpus {total_i} is not a whole number of {u}-GPU inference units")
    budget = total_t + total_i + sum(unit["gpus"] * unit["count"] for unit in retained)
    if budget != max_nodes * n:
        raise PlanError(
            f"requested roles total {budget} GPUs but max_nodes {max_nodes} means exactly {max_nodes * n} GPUs "
            f"on whole {n}-GPU nodes"
        )
    shapes = [("trainer island", s, total_t), ("inference unit", u, total_i)]
    shapes += [(f"retained {unit['role']} unit", unit["gpus"], unit["gpus"] * unit["count"]) for unit in retained]
    for label, size, total in shapes:
        if size > n and size % n:
            raise PlanError(f"{label} of {size} GPUs exceeds one {n}-GPU node without spanning whole nodes")
        if not mixed and (n % size if size < n else 0):
            raise PlanError(
                f"{label} of {size} GPUs does not divide a dedicated {n}-GPU node; that is a partial-node claim"
            )
        if not mixed and total % n:
            raise PlanError(
                f"{label}s total {total} GPUs, not a whole number of dedicated {n}-GPU nodes; "
                "sharing a node between roles requires colocation_validated"
            )

    nodes = []

    def place(role, size):
        if size <= n:
            for node in nodes:
                if n - sum(node.values()) >= size and (mixed or set(node) == {role}):
                    node[role] = node.get(role, 0) + size
                    return
        nodes.extend({role: min(size, n)} for _ in range(-(-size // n)))

    def fills(free, node, islands, units):
        """Exact fills of `free` GPUs by whole islands/units that respect the role-mixing rule."""
        found = []
        for da in range(min(islands, free // s) + 1):
            db, partial = divmod(free - da * s, u)
            shape = dict(node)
            if da:
                shape["trainer"] = shape.get("trainer", 0) + da * s
            if db:
                shape["inference"] = shape.get("inference", 0) + db * u
            if not partial and da + db and db <= units and (mixed or len(shape) == 1) and allowed(shape):
                found.append((da, db))
        return found

    def steps(islands, units):
        spans = [(1, 0)] * (s > n and islands > 0 and allowed({"trainer": n}))
        spans += [(0, 1)] * (u > n and units > 0 and allowed({"inference": n}))
        return spans + fills(n, {}, islands, units)

    @lru_cache(maxsize=None)
    def completable(islands, units):
        # Each level places at least one node, so the depth never exceeds max_nodes (<= MAX_NODES).
        for da, db in steps(islands, units):
            if completable(islands - da, units - db):
                return True
        return not (islands or units)

    def add(node, da, db):
        if da:
            node["trainer"] = node.get("trainer", 0) + da * s
        if db:
            node["inference"] = node.get("inference", 0) + db * u

    def grow(da, db):
        if (da and s > n) or (db and u > n):
            place("trainer", s) if da else place("inference", u)
        else:
            nodes.append({})
            add(nodes[-1], da, db)
        return islands - da, units - db

    def rung():
        trainer, inference = total_t - islands * s, total_i - units * u
        return {
            "node_count": len(nodes),
            "nodes": [dict(node) for node in nodes],
            "trainer": {"world_gpus": trainer, "island_gpus": s, "replication": trainer // s},
            "inference": {"gpus": inference, "unit_gpus": u, "units": inference // u},
            "retained": [dict(unit) for unit in retained],
        }

    def drift(step):
        """Distance of trainer GPUs from their share of the requested maximum after `step`; ties add serving."""
        da, db = step
        trainer, placed = total_t - (islands - da) * s, total_t + total_i - (islands - da) * s - (units - db) * u
        return abs(trainer * (total_t + total_i) - total_t * placed), da

    # Minimum core: every retained unit and one trainer island on the fewest nodes; each claimed
    # node is then filled exactly with the trainer/inference split nearest the requested ratio.
    for unit in sorted(retained, key=lambda unit: -unit["gpus"]):
        for _ in range(unit["count"]):
            place(unit["role"], unit["gpus"])
    place("trainer", s)
    islands, units = total_t // s - 1, total_i // u
    open_nodes = [node for node in nodes if sum(node.values()) < n]
    for index, node in enumerate(open_nodes):
        free, last = n - sum(node.values()), index == len(open_nodes) - 1
        options = [
            (da, db)
            for da, db in fills(free, node, islands, units)
            if not last or completable(islands - da, units - db)
        ]
        if last and units == total_i // u:  # the core still lacks inference: take it here if any fill allows
            options = [step for step in options if step[1]] or options
        if not options:
            raise PlanError(
                f"core node holding {node} has {free} free GPUs that no remaining whole {s}-GPU trainer islands "
                f"and {u}-GPU inference units fill exactly while the rest still fills whole nodes"
            )
        da, db = min(options, key=drift)
        add(node, da, db)
        islands, units = islands - da, units - db
    if units == total_i // u:
        options = [(da, db) for da, db in steps(islands, units) if db and completable(islands - da, units - db)]
        if not options:
            raise PlanError(f"no whole-node placement admits a first {u}-GPU inference unit beside the core")
        islands, units = grow(*min(options, key=drift))
    if any(not allowed(node) for node in nodes):
        raise PlanError("Minimum core violates the validated node composition or homogeneous trainer width")
    if not completable(islands, units):
        raise PlanError(
            f"the {islands} trainer islands and {units} inference units beyond the core cannot fill whole "
            f"{n}-GPU nodes exactly"
        )

    # Growth: one whole node (or span) per rung, by the same ratio rule.
    core, ladder = rung(), [rung()]
    while islands or units:
        options = [step for step in steps(islands, units) if completable(islands - step[0], units - step[1])]
        islands, units = grow(*min(options, key=drift))
        ladder.append(rung())
    return {"node_gpus": n, "max_nodes": max_nodes, "colocation_validated": mixed, "core": core, "ladder": ladder}
