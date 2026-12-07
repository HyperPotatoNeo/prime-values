"""Scientific configuration fingerprints for portable checkpoints."""

import hashlib
import json
import math

from prime_rl.entrypoints.elastic_planner import (
    MAX_NODES as MAX_NODES,
)
from prime_rl.entrypoints.elastic_planner import (
    PlanError as PlanError,
)
from prime_rl.entrypoints.elastic_planner import (
    plan_layouts as plan_layouts,
)

_EXEMPT = object()


class ScienceMismatch(ValueError):
    """Two configurations differ outside the enumerated execution leaves."""

    def __init__(self, paths):
        self.paths = paths
        shown = ", ".join(_show(path) for path in paths[:10])
        super().__init__(f"protected scientific configuration differs at {len(paths)} path(s): {shown}")


def _show(path):
    return ".".join(path) or "<root>"


def _copy(value, at):
    kind = type(value)
    if kind is dict:
        for key in value:
            if type(key) is not str:
                raise ValueError(f"{_show(at)}: non-string key {key!r} has no canonical JSON form")
        return {key: _copy(item, at + (key,)) for key, item in value.items()}
    if kind is list:
        return [_copy(item, at + (str(index),)) for index, item in enumerate(value)]
    if kind is float and not math.isfinite(value):
        raise ValueError(f"{_show(at)}: nonfinite number {value!r}")
    if kind not in (str, int, float, bool, type(None)):
        raise ValueError(f"{_show(at)}: unsupported {kind.__name__} value has no canonical JSON form")
    return value


def _mark(node, rest, leaf):
    head, rest = rest[0], rest[1:]
    if type(node) is dict:
        keys = [head] if head in node else []
    elif type(node) is list:
        if head == "*":
            keys = range(len(node))
        elif head.isascii() and head.isdecimal() and str(int(head)) == head:
            keys = [int(head)] if int(head) < len(node) else []
        else:
            raise ValueError(
                f"execution leaf {_show(leaf)} crosses a list: name an explicit index or '*', not {head!r}"
            )
    else:
        return
    for key in keys:
        if rest:
            _mark(node[key], rest, leaf)
        elif type(node[key]) in (dict, list):
            kind = type(node[key]).__name__
            raise ValueError(f"execution leaf {_show(leaf)} is a {kind} subtree; enumerate its exact leaves")
        else:
            node[key] = _EXEMPT


def _sweep(node):
    if type(node) is dict:
        return {key: _sweep(item) for key, item in node.items() if item is not _EXEMPT}
    if type(node) is list:
        return [_sweep(item) for item in node if item is not _EXEMPT]
    return node


def _protected(config, execution_leaves):
    if type(config) is not dict:
        raise ValueError("config must be a dict of resolved JSON values")
    if type(execution_leaves) is not tuple:
        raise ValueError("execution_leaves must be a tuple of exact leaf paths")
    for leaf in execution_leaves:
        if type(leaf) is not tuple or not leaf or any(type(part) is not str or not part for part in leaf):
            raise ValueError(f"execution leaf {leaf!r} must be a nonempty tuple of nonempty strings")
    tree = _copy(config, ())
    for leaf in execution_leaves:
        _mark(tree, leaf, leaf)
    protected = _sweep(tree)
    trainer = protected.get("trainer", {})
    if trainer.get("ema_parallel") == {} and all(path in execution_leaves for path in EMA_PARALLEL_LEAVES):
        del trainer["ema_parallel"]
    return protected


def _diff(left, right, at):
    if type(left) is dict and type(right) is dict:
        for key in sorted(left.keys() | right.keys()):
            if key in left and key in right:
                yield from _diff(left[key], right[key], at + (key,))
            else:
                yield at + (key,)
    elif type(left) is list and type(right) is list and len(left) == len(right):
        for index, (a, b) in enumerate(zip(left, right)):
            yield from _diff(a, b, at + (str(index),))
    elif type(left) is not type(right) or repr(left) != repr(right):
        yield at


def semantic_fingerprint(config: dict, execution_leaves: tuple[tuple[str, ...], ...]) -> str:
    """SHA-256 of the canonical JSON of `config` minus the exact leaves, bound to that leaf set.

    A path names dictionary keys; inside a list it must name a decimal index or
    `*` (every index). It may only remove scalars, never a dictionary or list.
    Absent paths remove nothing.
    """
    payload = {"config": _protected(config, execution_leaves), "execution_leaves": sorted(set(execution_leaves))}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


# These execution-only controls were added after scientific identities were deployed.
# A new certificate explicitly enumerates them before they can be removed. Hash
# the resulting science against the original leaf set so both placements resume
# the same objective and historical certificates retain their exact identities.
EMA_PLACEMENT_LEAVES = (
    ("deployment", "num_ema_gpus"),
    ("deployment", "num_ema_nodes"),
    ("trainer", "dedicated_ema"),
)

EMA_PARALLEL_LEAVES = tuple(
    ("trainer", "ema_parallel", key)
    for key in ("dp_replicate", "cp", "cp_style", "ep", "ep_comm_backend", "deepep_num_sms", "deepep_token_chunk_size")
)


def native_science_fingerprint(config, execution_leaves):
    for placement in (EMA_PARALLEL_LEAVES, EMA_PLACEMENT_LEAVES):
        if all(path in execution_leaves for path in placement):
            config = _protected(config, placement)
            execution_leaves = tuple(path for path in execution_leaves if path not in placement)
    return semantic_fingerprint(config, execution_leaves)


def assert_same_science(left: dict, right: dict, execution_leaves: tuple[tuple[str, ...], ...]) -> None:
    """Raise ScienceMismatch naming every protected path at which the two configurations differ."""
    paths = list(_diff(_protected(left, execution_leaves), _protected(right, execution_leaves), ()))
    if paths:
        raise ScienceMismatch(paths)
