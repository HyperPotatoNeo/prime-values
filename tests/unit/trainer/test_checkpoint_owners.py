"""Legacy checkpoint registration cannot escape required owner inventory."""

from types import SimpleNamespace

import pytest

from prime_rl.trainer.checkpoint_owners import checkpoint_owner_plan
from prime_rl.trainer.ckpt import CheckpointManager
from prime_rl.trainer.state import StateRegistry


def test_bound_checkpoint_alias_and_dict_assignment_register_without_dropping_state():
    # No model, distributed world, filesystem checkpoint, or GPU is constructed.
    manager = CheckpointManager.__new__(CheckpointManager)
    manager._state_registry, manager._additional_state = None, {}
    registry = StateRegistry()
    manager.bind_state_registry(registry)
    adaptive = SimpleNamespace(
        state_schema_version=3, state_dict=lambda: {"counter": 17}, load_state_dict=lambda value: None
    )
    reference = SimpleNamespace(
        state_schema_version=2, state_dict=lambda: {"counter": 23}, load_state_dict=lambda value: None
    )
    manager.additional_state["adaptive"] = adaptive
    manager.additional_state = {"adaptive": adaptive, "reference": reference}
    assert [entry["name"] for entry in registry.inventory()] == ["adaptive", "reference"]
    direct = StateRegistry()
    direct.register("adaptive", adaptive)
    direct.register_callable("reference", reference)
    direct.validate(registry.inventory())
    assert [entry["schema_version"] for entry in direct.inventory()] == [3, 2]
    assert manager.additional_state is registry.states
    with pytest.raises(ValueError, match="discarded"):
        manager.additional_state = {"adaptive": adaptive}
    with pytest.raises(ValueError, match="replaced"):
        manager.additional_state = {"adaptive": reference, "reference": reference}
    assert manager.additional_state["adaptive"] is adaptive


@pytest.mark.parametrize("kind", ["list", "tuple", "set", "object", "mixed"])
def test_tensor_owner_requires_native_sharded_leaves_instead_of_opaque_bytes(kind):
    import torch

    tensor = torch.tensor([1.0, 2.0])
    value = {
        "list": [tensor],
        "tuple": (tensor,),
        "set": {tensor},
        "object": SimpleNamespace(tensor=tensor),
        "mixed": {"tensor": tensor, "opaque": SimpleNamespace(tensor=tensor)},
    }[kind]
    owner = SimpleNamespace(state_dict=lambda: {"nested": {"state": value}}, load_state_dict=lambda state: None)
    registry = StateRegistry()
    registry.register("future_owner", owner)
    if kind == "tuple":
        with pytest.raises(ValueError, match="opaque tensor container"):
            checkpoint_owner_plan(registry)
    elif kind in {"set", "object", "mixed"}:
        with pytest.raises(ValueError, match="Unsupported"):
            checkpoint_owner_plan(registry)
    else:
        plan = checkpoint_owner_plan(registry)
        assert len(plan) == 1
        assert next(iter(plan.values())).tensor_data is not None


def test_optimizer_codec_is_reserved_checkpoint_metadata():
    registry = StateRegistry()
    owner = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda state: None)
    with pytest.raises(ValueError, match="reserved"):
        registry.register("optimizer_codec", owner)


@pytest.mark.parametrize("state", [{}, {"nested": {}}, {"nested": [{}]}])
def test_owner_mappings_dropped_by_dcp_reject_before_readiness(state):
    registry = StateRegistry()
    registry.register("future_owner", SimpleNamespace(state_dict=lambda: state, load_state_dict=lambda value: None))
    with pytest.raises(ValueError, match="empty mapping has no DCP leaf"):
        checkpoint_owner_plan(registry)
