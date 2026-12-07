"""Full-state recovery must preserve sparse Adam state and the next update."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from nemotron_rl.checkpoint_restore import install_text_checkpoint_restore
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner

from prime_rl.configs.trainer import CheckpointConfig
from prime_rl.trainer.ckpt import AppState, CheckpointManager
from prime_rl.trainer.runs import Progress


@pytest.fixture
def checkpoint_manager(tmp_path):
    original = CheckpointManager.load_from_path
    try:
        install_text_checkpoint_restore()
        yield CheckpointManager(tmp_path, CheckpointConfig())
    finally:
        CheckpointManager.load_from_path = original


def model_and_optimizer(model_type="qwen3_5"):
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type=model_type)
    model.model = torch.nn.Module()
    model.model.visual = torch.nn.Linear(2, 2)
    model.model.language_model = torch.nn.Linear(2, 2)
    return model, torch.optim.AdamW(model.parameters(), lr=0.01)


def update(model, optimizer, vision=False):
    optimizer.zero_grad(set_to_none=True)
    layer = model.model.visual if vision else model.model.language_model
    layer(torch.tensor([[1.0, -2.0]])).square().sum().backward()
    optimizer.step()


@pytest.mark.parametrize(
    ("model_type", "train_vision"),
    [("qwen3_5", False), ("qwen3_5", True), ("nemotron_h", True), ("nemotron_h", False)],
    ids=["qwen-text-only", "qwen-full-state", "non-qwen-full-state", "non-qwen-lazy-state"],
)
def test_installed_restore_preserves_state_and_next_updates(tmp_path, checkpoint_manager, model_type, train_vision):
    torch.manual_seed(42)
    model, optimizer = model_and_optimizer(model_type)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    progress = Progress(step=7, total_tokens=11, total_samples=13)
    update(model, optimizer)
    scheduler.step()
    if train_vision:
        update(model, optimizer, vision=True)
        scheduler.step()
    saved = copy.deepcopy(optimizer.state_dict())
    path = tmp_path / "checkpoint"
    checkpoint_manager.save_to_path(path, model, [optimizer], scheduler, progress)
    restored, resumed_optimizer = model_and_optimizer(model_type)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=1, gamma=0.5)
    resumed_progress = Progress()
    checkpoint_manager.load_from_path(path, restored, [resumed_optimizer], resumed_scheduler, resumed_progress)
    assert all(p.requires_grad for p in restored.parameters())
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
    actual = resumed_optimizer.state_dict()
    assert actual["param_groups"] == saved["param_groups"]
    torch.testing.assert_close(actual["state"], saved["state"], atol=0, rtol=0)
    assert resumed_scheduler.state_dict() == scheduler.state_dict()
    assert resumed_progress == progress
    for vision in (False, True):
        update(model, optimizer, vision)
        scheduler.step()
        update(restored, resumed_optimizer, vision)
        resumed_scheduler.step()
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(
            resumed_optimizer.state_dict()["state"], optimizer.state_dict()["state"], atol=0, rtol=0
        )
        assert resumed_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
        assert resumed_scheduler.state_dict() == scheduler.state_dict()


def test_legacy_text_checkpoint_without_planner_mappings_needs_vision_template(tmp_path, monkeypatch):
    class NoMappingsPlanner(DefaultSavePlanner):
        def create_global_plan(self, plans):
            plans, metadata = super().create_global_plan(plans)
            return plans, replace(metadata, planner_data=None)

    model, optimizer = model_and_optimizer()
    update(model, optimizer)
    dcp.save({"app": AppState(model, [optimizer], None, None)}, checkpoint_id=tmp_path, planner=NoMappingsPlanner())
    manager = CheckpointManager(tmp_path, CheckpointConfig())
    restored, target = model_and_optimizer()
    with pytest.raises(CheckpointException, match="Missing key.*model.visual"):
        manager.load_from_path(tmp_path, restored, [target], None, None)
    monkeypatch.setattr(CheckpointManager, "load_from_path", CheckpointManager.load_from_path)
    install_text_checkpoint_restore()
    restored, target = model_and_optimizer()
    manager.load_from_path(tmp_path, restored, [target], None, None)
    assert all(parameter.requires_grad for parameter in restored.parameters())
    torch.testing.assert_close(target.state_dict(), optimizer.state_dict(), atol=0, rtol=0)
    update(restored, target, vision=True)
    update(model, optimizer, vision=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize(
    ("model_type", "parameter", "slot", "train_vision"),
    [
        ("qwen3_5", "model.language_model.weight", "exp_avg", False),
        ("qwen3_5", "model.language_model.weight", None, False),
        ("qwen3_5", "model.visual.weight", "exp_avg", True),
    ],
    ids=["partial-text", "missing-text", "partial-vision"],
)
def test_installed_restore_rejects_missing_trained_state(
    tmp_path, checkpoint_manager, model_type, parameter, slot, train_vision
):
    model, optimizer = model_and_optimizer(model_type)
    update(model, optimizer)
    if train_vision:
        # The bias never receives a gradient. Its absent slots suppress the
        # destination bias while the corrupt weight is being validated.
        model.model.visual.bias.requires_grad_(False)
        update(model, optimizer, vision=True)
        assert model.model.visual.bias not in optimizer.state
    saved = AppState(model, [optimizer], None, None).state_dict()
    if slot is None:
        del saved["optimizers"]["state"][parameter]
    else:
        del saved["optimizers"]["state"][parameter][slot]
    dcp.save({"app": saved}, checkpoint_id=tmp_path)
    restored, resumed_optimizer = model_and_optimizer(model_type)
    if slot is None:
        error, message = ValueError, f"Missing dense text Adam checkpoint state for {parameter}"
    else:
        error, message = ValueError, f"Missing or incompatible Adam checkpoint {slot} for {parameter}"
    with pytest.raises(error, match=message):
        checkpoint_manager.load_from_path(tmp_path, restored, [resumed_optimizer], None, None)
    assert all(p.requires_grad for p in restored.parameters())


def test_encoded_checkpoint_rejects_missing_trained_parameter(tmp_path, checkpoint_manager):
    model, optimizer = model_and_optimizer("nemotron_h")
    update(model, optimizer)
    update(model, optimizer, vision=True)
    saved = AppState(model, [optimizer], None, None, managed_checkpoint=True).state_dict()
    # Remove all saved moments while preserving the independent slot inventory.
    parameter_index = str(list(dict(model.named_parameters())).index("model.visual.weight"))
    del saved["optimizers"]["0"]["state"][parameter_index]
    dcp.save({"app": saved}, checkpoint_id=tmp_path)
    restored, resumed_optimizer = model_and_optimizer("nemotron_h")
    with pytest.raises(CheckpointException, match=f"Missing key.*app.optimizers.0.state.{parameter_index}"):
        checkpoint_manager.load_from_path(tmp_path, restored, [resumed_optimizer], None, None)


def test_encoded_qwen_text_checkpoint_preserves_vision_flags(tmp_path, checkpoint_manager):
    model, optimizer = model_and_optimizer()
    update(model, optimizer)
    saved = AppState(model, [optimizer], None, None, managed_checkpoint=True).state_dict()
    dcp.save({"app": saved}, checkpoint_id=tmp_path)
    restored, resumed_optimizer = model_and_optimizer()
    checkpoint_manager.load_from_path(tmp_path, restored, [resumed_optimizer], None, None)
    assert all(parameter.requires_grad for parameter in restored.parameters())
    torch.testing.assert_close(resumed_optimizer.state_dict(), optimizer.state_dict(), atol=0, rtol=0)


def test_legacy_cold_qwen_checkpoint_preserves_empty_adam(tmp_path, checkpoint_manager):
    model, optimizer = model_and_optimizer()
    # The historical FQN format represents a never-stepped optimizer with its
    # parameter groups and no slots. Building a native template can take a step.
    saved = AppState(model, [optimizer], None, Progress(step=0)).state_dict()
    saved["optimizers"]["state"] = {}
    dcp.save({"app": saved}, checkpoint_id=tmp_path)
    restored, resumed_optimizer = model_and_optimizer()
    with resumed_optimizer.register_step_pre_hook(lambda *_: pytest.fail("Restore ran Adam.step")):
        checkpoint_manager.load_from_path(tmp_path, restored, [resumed_optimizer], None, Progress())
    assert not resumed_optimizer.state
    torch.testing.assert_close(restored.state_dict(), saved["model"], atol=0, rtol=0)
