"""Named normal trainer checkpoint owners, independent of checkpoint cadence/lifecycle.

The mapping compatibility interface routes legacy additional_state mutations
through registration. Required state cannot be replaced or silently discarded.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import MutableMapping
from contextlib import ExitStack, contextmanager
from typing import Any

from prime_rl.trainer.checkpoint_owners import RESERVED_CHECKPOINT_STATES, owner_entry, owner_inventories_match


def _token(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value) is None:
        raise ValueError(f"Invalid trainer {name}")


class StateRegistry(MutableMapping[str, Any]):
    """A complete named inventory, separate from optional ordinary checkpointing."""

    def __init__(self) -> None:
        self._states: dict[str, Any] = {}
        self._inventory: dict[str, dict[str, Any]] = {}

    @property
    def states(self):
        """Legacy mapping writes pass through the same complete registration gate."""
        return self

    def __getitem__(self, name):
        return self._states[name]

    def __iter__(self):
        return iter(self._states)

    def __len__(self):
        return len(self._states)

    def __setitem__(self, name, state):
        if name in self._states and self._states[name] is state:
            return
        self.register(name, state)

    def __delitem__(self, name):
        raise ValueError("Registered trainer state cannot be discarded")

    def resource_requirements(self):
        declarations, unknown = [], []
        for name, state in sorted(self.items()):
            descriptor = getattr(state, "resource_requirements", None)
            if not isinstance(descriptor, dict):
                unknown.append(name)
            else:
                declarations.append(
                    {"owner": name, "requirements": json.loads(json.dumps(descriptor, allow_nan=False))}
                )
        return {"component_declarations": declarations, "unverified_stateful_owners": unknown}

    def register(self, name: str, state: Any, *, schema_version: int | None = None) -> None:
        _token(name, "state name")
        if name in RESERVED_CHECKPOINT_STATES or name in self.states:
            raise ValueError(f"Duplicate/reserved trainer state: {name}")
        if not callable(getattr(state, "state_dict", None)) or not callable(getattr(state, "load_state_dict", None)):
            raise ValueError(f"Trainer state {name} must implement state_dict/load_state_dict")
        if schema_version is None:
            schema_version = getattr(state, "state_schema_version", 1)
        # A placement adapter can read and write the same portable owner schema.
        schema_type = getattr(type(state), "checkpoint_owner_type", type(state))
        self._inventory[name] = owner_entry(name, schema_type, schema_version)
        self._states[name] = state

    def register_callable(self, name: str, component: Any) -> None:
        has_save = callable(getattr(component, "state_dict", None))
        has_load = callable(getattr(component, "load_state_dict", None))
        if has_save != has_load:
            raise ValueError(f"Incomplete state interface on {name}")
        if has_save:
            self.register(name, component)

    def inventory(self) -> list[dict[str, Any]]:
        return [dict(self._inventory[name]) for name in sorted(self._inventory)]

    def layouts(self) -> dict[str, Any]:
        return {name: state_layout(planning_state(state)) for name, state in sorted(self.states.items())}

    def replicated_signatures(self) -> dict[str, str]:
        signatures = {}
        for name, owner in sorted(self.items()):
            # A remote owner can supply layout-only DTensors. Plain replicated
            # tensors still require their actual bytes for rank agreement.
            state = getattr(owner, "checkpoint_replica_state", owner.state_dict)()
            encoded = json.dumps(replicated_state(state), sort_keys=True, allow_nan=False, separators=(",", ":"))
            signatures[name] = hashlib.sha256(encoded.encode()).hexdigest()
        return signatures

    def validate(self, saved: Any, layouts: dict[str, Any] | None = None) -> None:
        if not owner_inventories_match(saved, self.inventory()):
            raise ValueError("Trainer state inventory/schema differs from saved checkpoint")
        if layouts is not None:
            if set(layouts) != set(self.states):
                raise ValueError("Trainer state layout inventory differs")
            for name, state in self.states.items():
                if state_layout(planning_state(state)) != layouts[name]:
                    prepare = getattr(state, "prepare_load", None)
                    if callable(prepare):
                        prepare(layouts[name])
                    if state_layout(planning_state(state)) != layouts[name]:
                        raise ValueError(f"State {name} cannot construct its complete saved DCP template")


def planning_state(owner):
    """Describe checkpoint leaves without fetching remote tensor contents."""
    return getattr(owner, "checkpoint_metadata", owner.state_dict)()


@contextmanager
def checkpoint_snapshots(owners):
    """Keep remotely staged owner tensors alive only while a cut is written and verified."""
    with ExitStack() as stack:
        for owner in owners.values():
            capture = getattr(owner, "checkpoint_snapshot", None)
            if capture is not None:
                stack.enter_context(capture())
        yield


def state_layout(value: Any) -> dict[str, Any]:
    """DCP cannot silently omit saved leaves absent from a component's load template."""
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Registered state dictionary keys must be strings")
        return {"kind": "dict", "items": {key: state_layout(item) for key, item in sorted(value.items())}}
    if isinstance(value, (list, tuple)):
        return {"kind": "list" if isinstance(value, list) else "tuple", "items": [state_layout(item) for item in value]}
    if hasattr(value, "shape") and hasattr(value, "dtype") and callable(getattr(value, "detach", None)):
        return {"kind": "tensor", "shape": list(value.shape), "dtype": str(value.dtype)}
    if value is None or type(value) in (bool, int, float, str, bytes):
        return {"kind": type(value).__name__}
    raise ValueError(f"Unsupported registered state leaf: {type(value).__name__}")


def replicated_state(value: Any) -> Any:
    """Reject rank-local extras unless represented by a supported distributed state."""
    if isinstance(value, dict):
        return {key: replicated_state(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [replicated_state(item) for item in value]
    if hasattr(value, "device_mesh") and hasattr(value, "placements"):
        return state_layout(value)
    if hasattr(value, "shape") and callable(getattr(value, "detach", None)):
        import torch

        if value.layout != torch.strided:
            raise ValueError("Registered sparse/opaque tensor state needs an explicit snapshot adapter")
        data = value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
        return {**state_layout(value), "sha256": hashlib.sha256(data).hexdigest()}
    if isinstance(value, bytes):
        return {"kind": "bytes", "sha256": hashlib.sha256(value).hexdigest()}
    return value
