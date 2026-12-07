"""CPU preflight describes the same resident state the trainer constructs."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prime_rl.configs.trainer import CustomLossConfig, DefaultLossConfig, EMAKLConfig, ReinforceLossConfig
from prime_rl.trainer.checkpoint_owners import setup_resident_owners
from prime_rl.trainer.resources import trainer_resource_requirements


@pytest.mark.parametrize("coefficient", [0.0, 0.1])
def test_ema_residency_tracks_the_normal_nonzero_coefficient_branch(coefficient):
    import torch

    config = SimpleNamespace(loss=ReinforceLossConfig(ema_kl=EMAKLConfig(coefficient=coefficient)))
    resources = trainer_resource_requirements(config)
    assert resources["resident_models"] == (
        []
        if coefficient == 0
        else [
            {
                "owner": "ema_reference",
                "shape": "policy",
                "copies": 1,
                "optimizer": False,
                "requires_checkpoint_state": True,
            }
        ]
    )
    assert resources["unverified_stateful_owners"] == []
    assert trainer_resource_requirements(SimpleNamespace(loss=DefaultLossConfig()))["resident_models"] == []
    reference_factory = Mock(side_effect=lambda: torch.nn.Linear(2, 2))
    owners = setup_resident_owners(
        config.loss,
        torch.nn.Linear(2, 2),
        reference_factory,
        declared=resources["resident_models"],
    )
    assert list(owners) == [item["owner"] for item in resources["resident_models"]]
    assert reference_factory.call_count == len(owners)


@pytest.mark.parametrize("loss_type", [DefaultLossConfig, ReinforceLossConfig])
def test_dedicated_ema_moves_one_logical_owner_off_trainer_gpus(loss_type):
    loss = loss_type(ema_kl=EMAKLConfig(coefficient=0.1, decay=0.95))
    colocated = trainer_resource_requirements(SimpleNamespace(loss=loss))
    dedicated = trainer_resource_requirements(SimpleNamespace(loss=loss, dedicated_ema=True))
    assert dedicated["resident_models"] == []
    assert (
        dedicated["dedicated_models"] == colocated["resident_models"] == loss.resource_requirements["resident_models"]
    )
    assert [item["owner"] for item in dedicated["dedicated_models"] if item["requires_checkpoint_state"]] == [
        "ema_reference"
    ]
    with pytest.raises(ValueError, match="requires its declared reference"):
        trainer_resource_requirements(SimpleNamespace(loss=loss_type(), dedicated_ema=True))


@pytest.mark.parametrize("declared", [False, True])
def test_stateful_custom_component_cannot_claim_zero_residency_without_metadata(monkeypatch, declared):
    component = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda value: None)
    if declared:
        component.resource_requirements = {"resident_models": 2, "per_rank_host_bytes": 4096}
    monkeypatch.setattr("prime_rl.utils.utils.import_object", lambda name: component)
    resources = trainer_resource_requirements(SimpleNamespace(loss=CustomLossConfig(import_path="fixture.loss")))
    assert resources["unverified_stateful_owners"] == ([] if declared else ["loss"])
    assert resources["component_declarations"] == (
        [{"owner": "loss", "requirements": {"resident_models": 2, "per_rank_host_bytes": 4096}}] if declared else []
    )


def test_custom_loss_kwargs_are_part_of_the_declaration_a_measured_fit_is_keyed_on(monkeypatch):
    component = SimpleNamespace(resource_requirements={"per_rank_gpu_bytes": 4096})
    monkeypatch.setattr("prime_rl.utils.utils.import_object", lambda name: component)

    def declared(**kwargs):
        loss = CustomLossConfig(import_path="fixture.loss", kwargs=kwargs)
        return trainer_resource_requirements(SimpleNamespace(loss=loss))["component_declarations"]

    bare = {"owner": "loss", "requirements": {"per_rank_gpu_bytes": 4096}}
    assert declared() == [bare]  # without kwargs the declaration, hence its footprint key, is as before
    assert declared(window=1024) == [{**bare, "kwargs": {"window": 1024}}]
    assert declared(window=1024) != declared(window=1 << 34)


def test_future_normal_loss_without_owner_declaration_is_unknown_not_zero():
    resources = trainer_resource_requirements(SimpleNamespace(loss=SimpleNamespace(type="future_builtin")))
    assert resources["unverified_stateful_owners"] == ["loss"]


@pytest.mark.parametrize("coefficient", [0.0, 0.1])
def test_resource_declarations_are_not_new_scientific_config_fields(coefficient):
    loss = ReinforceLossConfig(ema_kl=EMAKLConfig(coefficient=coefficient))
    assert loss.model_dump() == {
        "type": "reinforce",
        "importance_cap": 2.0,
        "ema_kl": {"coefficient": coefficient, "decay": 0.95},
    }
    assert (loss.resident_reference() is not None) is (coefficient > 0)


@pytest.mark.parametrize("loss", [ReinforceLossConfig(ema_kl=EMAKLConfig(coefficient=0.1)), DefaultLossConfig()])
def test_resident_declaration_differing_from_ordinary_construction_is_rejected_before_allocation(loss):
    def forbidden():
        raise AssertionError("A rejected declaration must not allocate a reference")

    declared = trainer_resource_requirements(SimpleNamespace(loss=loss))["resident_models"]
    with pytest.raises(ValueError, match="differ from ordinary trainer construction"):  # undeclared, or unbuildable
        setup_resident_owners(loss, object(), forbidden, declared=[] if declared else [{"owner": "ema_reference"}])
