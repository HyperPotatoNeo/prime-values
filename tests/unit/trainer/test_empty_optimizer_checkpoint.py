"""A completed-cut snapshot cannot manufacture a first optimizer update."""

import copy
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner

from prime_rl.configs.trainer import CheckpointConfig
from prime_rl.trainer.ckpt import AppState, CheckpointManager
from prime_rl.trainer.rl.ema import EMAReference
from prime_rl.trainer.runs import Progress
from prime_rl.utils.elastic_execution.storage import read_json
from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle


class NoStepAdamW(torch.optim.AdamW):
    def step(self, *args, **kwargs):
        raise AssertionError("Checkpointing must not execute optimizer.step")


class NoUpdateEMA(EMAReference):
    def update(self, *args, **kwargs):
        raise AssertionError("Checkpointing must not update the EMA reference")


class CounterOwner:
    def __init__(self, updates):
        self.updates = updates

    def state_dict(self):
        return {"updates": self.updates}

    def load_state_dict(self, state):
        self.updates = state["updates"]


class NoMappingsPlanner(DefaultSavePlanner):
    def create_global_plan(self, plans):
        plans, metadata = super().create_global_plan(plans)
        return plans, replace(metadata, planner_data=None)


@pytest.mark.parametrize("kind", ["cosine", "linear"])
def test_reset_optimizer_keeps_live_scheduler_rate(tmp_path, checkpoint_world, kind):
    from prime_rl.configs.trainer import CosineSchedulerConfig, LinearSchedulerConfig
    from prime_rl.trainer.scheduler import setup_scheduler

    model = torch.nn.Linear(2, 2)
    cfg = (
        CosineSchedulerConfig(warmup_steps=2)
        if kind == "cosine"
        else LinearSchedulerConfig(warmup_steps=2, decay_steps=4)
    )
    source = torch.optim.AdamW(model.parameters(), lr=0.03)
    schedule = setup_scheduler(source, cfg, 12, 0.03)
    for _ in range(5):
        model(torch.ones(1, 2)).sum().backward()
        source.step()
        source.zero_grad()
        schedule.step()
    manager = CheckpointManager(tmp_path, CheckpointConfig(skip_optimizer=True))
    path = manager.get_ckpt_path(5)
    manager.save_to_path(path, model, [source], schedule, Progress(step=5))
    target = torch.optim.AdamW(model.parameters(), lr=0.03)
    resumed = setup_scheduler(target, cfg, 12, 0.03)
    manager.load_from_path(path, model, [target], resumed, Progress())
    assert len(target.state) == 0
    for _ in range(6):
        assert target.param_groups[0]["lr"] == source.param_groups[0]["lr"]
        source.step()
        target.step()
        schedule.step()
        resumed.step()


def test_ordinary_resume_preserves_lazily_initialized_adamw_state(tmp_path, checkpoint_world):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, amsgrad=True)
    model.weight.square().sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    manager = CheckpointManager(tmp_path, CheckpointConfig(interval=None))
    path = manager.get_ckpt_path(1)
    manager.save_to_path(path, model, [optimizer], None, Progress(step=1))
    restored = torch.nn.Linear(2, 2)
    target = torch.optim.AdamW(restored.parameters(), lr=0.1)
    with target.register_step_pre_hook(lambda *_: pytest.fail("Resume executed an optimizer step")):
        manager.load_from_path(path, restored, [target], None, Progress())
    assert restored.bias not in target.state
    torch.testing.assert_close(target.state_dict(), optimizer.state_dict(), rtol=0, atol=0)

    # The previously inactive bias receives its first gradient on the next update.
    for module, opt in ((model, optimizer), (restored, target)):
        module(torch.ones(1, 2)).sum().backward()
        opt.step()
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(target.state_dict(), optimizer.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("corruption", ["missing", "wrong_shape"])
def test_partial_adam_checkpoint_rejects_damaged_initialized_moment(tmp_path, checkpoint_world, corruption):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model.weight.sum().backward()
    optimizer.step()
    slots = optimizer.state[model.weight]
    if corruption == "missing":
        del slots["exp_avg_sq"]
    else:
        slots["exp_avg_sq"] = torch.zeros(())
    manager = CheckpointManager(tmp_path, CheckpointConfig(interval=None))
    path = manager.get_ckpt_path(1)
    manager.save_to_path(path, model, [optimizer], None, Progress(step=1))

    restored = torch.nn.Linear(2, 2)
    before = copy.deepcopy(restored.state_dict())
    target = torch.optim.AdamW(restored.parameters())
    with pytest.raises(ValueError, match="exp_avg_sq"):
        manager.load_from_path(path, restored, [target], None, None)
    assert not target.state
    torch.testing.assert_close(restored.state_dict(), before, rtol=0, atol=0)


@pytest.mark.parametrize("encoded", [False, True])
def test_optional_dcp_mappings_preserve_legacy_resume_but_not_encoded_owner_bypass(tmp_path, checkpoint_world, encoded):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    progress = Progress(step=7, total_tokens=17, total_samples=5)
    path = tmp_path / "checkpoint"
    dcp.save(
        {"app": AppState(model, [optimizer], None, progress, managed_checkpoint=encoded)},
        checkpoint_id=path,
        planner=NoMappingsPlanner(),
    )
    metadata = dcp.FileSystemReader(path).read_metadata()
    assert metadata.planner_data is None
    assert ("app.optimizer_codec" in metadata.state_dict_metadata) is encoded

    restored = torch.nn.Linear(2, 2)
    before = copy.deepcopy(restored.state_dict())
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.02)
    restored_progress = Progress(step=0)
    consumer = CheckpointManager(tmp_path / "consumer", CheckpointConfig(interval=None))
    if encoded:
        with pytest.raises(ValueError, match="complete owner mappings"):
            consumer.load_from_path(path, restored, [restored_optimizer], None, restored_progress)
        torch.testing.assert_close(restored.state_dict(), before, atol=0, rtol=0)
        assert not restored_optimizer.state and restored_progress.step == 0
    else:
        consumer.load_from_path(path, restored, [restored_optimizer], None, restored_progress)
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(restored_optimizer.state_dict(), optimizer.state_dict(), atol=0, rtol=0)
        assert restored_progress == progress


@pytest.fixture
def checkpoint_world(tmp_path):
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    assert dist.get_world_size() == 1
    yield
    if owned:
        dist.destroy_process_group()


def execution(tmp_path, *, step, generation=0, checkpoint=None):
    return TrainerLifecycle(
        TrainerContext(
            {
                "schema_version": 1,
                "run_uid": "run",
                "attempt_uid": "attempt",
                "term": 1,
                "generation": generation,
                "slot_uid": "head",
                "pod_uid": "pod",
                "incarnation": f"trainer-{generation}",
                "role": "trainer",
                "restored_step": step,
                "control_dir": str(tmp_path / "control"),
                "scratch_dir": str(tmp_path / f"scratch-{generation}"),
                "canonical_dir": str(tmp_path / "canonical"),
                "checkpoint_dir": str(tmp_path / "checkpoints"),
                "resume_checkpoint": None if checkpoint is None else str(checkpoint),
            }
        ),
        rank=0,
        world_size=1,
    )


@pytest.mark.parametrize("committed_inventory", [False, True], ids=["legacy", "declared"])
def test_portable_resume_cannot_drop_an_owner_after_sidecar_loss(tmp_path, checkpoint_world, committed_inventory):
    from prime_rl.trainer.state import StateRegistry

    model = torch.nn.Linear(2, 2)
    registry = StateRegistry()
    registry.register("loss", CounterOwner(17))
    path = tmp_path / "checkpoint"
    optimizers = [NoStepAdamW(model.parameters())]
    if committed_inventory:
        manager = CheckpointManager(tmp_path / "ordinary", CheckpointConfig(interval=None))
        manager.bind_state_registry(registry)
        manager.portable_registry = registry
        manager.save_to_path(path, model, optimizers, None, Progress(step=4))
        (path / "state-owners.json").unlink()  # Crash after the DCP commit, before sidecar publication.
    else:
        # Earlier portable writers stored the owner declaration only in the sidecar.
        state = AppState(model, optimizers, None, Progress(step=4), registry.states, managed_checkpoint=True)
        dcp.save({"app": state}, checkpoint_id=path)

    restored = torch.nn.Linear(2, 2)
    before = copy.deepcopy(restored.state_dict())
    optimizer = NoStepAdamW(restored.parameters())
    consumer = CheckpointManager(tmp_path / "consumer", CheckpointConfig(interval=None))
    progress = Progress()
    diagnostic = (
        "requires its committed checkpoint-owner sidecar" if committed_inventory else "complete normal trainer owners"
    )
    with pytest.raises(ValueError, match=diagnostic):
        consumer.load_from_path(path, restored, [optimizer], None, progress)
    assert progress == Progress() and not optimizer.state
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    loss = CounterOwner(0)
    consumer.additional_state["loss"] = loss
    if committed_inventory:
        with pytest.raises(ValueError, match=diagnostic):
            consumer.load_from_path(path, restored, [optimizer], None, progress)
        assert loss.updates == 0 and progress == Progress() and not optimizer.state
        return
    consumer.load_from_path(path, restored, [optimizer], None, progress)
    assert loss.updates == 17 and progress.step == 4
    assert not optimizer.state
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[name], atol=0, rtol=0)


@pytest.mark.parametrize("step", [0, 40])
@pytest.mark.parametrize("optimizer_type", [torch.optim.AdamW, NoStepAdamW])
def test_fresh_optimizer_live_save_and_empty_restore_never_step(tmp_path, checkpoint_world, step, optimizer_type):
    model = torch.nn.Linear(2, 2)
    optimizer = optimizer_type(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3)
    progress = Progress(step=step + 1, total_tokens=17, total_samples=5)
    ema = NoUpdateEMA(torch.nn.Linear(2, 2), model, 0.9)
    ema.updates, ema.last_publication = 7, step
    lifecycle = execution(tmp_path, step=step)
    lifecycle.registry.register("ema_reference", ema)
    model_before = copy.deepcopy(model.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    scheduler_before = copy.deepcopy(scheduler.state_dict())
    reference_before = copy.deepcopy(ema.state_dict())
    original_step = optimizer.step

    checkpoint = lifecycle.save_full(model, optimizer, scheduler, progress, "park")

    assert optimizer.state_dict() == optimizer_before
    assert scheduler.state_dict() == scheduler_before
    assert optimizer.step is original_step
    assert all(parameter.grad is None for parameter in model.parameters())
    assert progress.step == step + 1
    assert read_json(checkpoint / "elastic_manifest.json")["optimizer_state_empty"] == [True]
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, model_before[name], atol=0, rtol=0)
    assert (ema.updates, ema.last_publication) == (7, step)

    restored = torch.nn.Linear(2, 2)
    restored_optimizer = optimizer_type(restored.parameters(), lr=0.01)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=3)
    restored_progress = Progress()
    restored_reference = NoUpdateEMA(torch.nn.Linear(2, 2), restored, 0.9)
    successor = execution(tmp_path, step=step, generation=1, checkpoint=checkpoint)
    successor.registry.register("ema_reference", restored_reference)
    successor.restore(restored, restored_optimizer, restored_scheduler, restored_progress)

    assert not restored_optimizer.state
    assert restored_optimizer.state_dict() == optimizer_before
    assert restored_scheduler.state_dict() == scheduler_before
    assert restored_progress == progress
    assert all(parameter.grad is None for parameter in restored.parameters())
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, model_before[name], atol=0, rtol=0)
    for name, tensor in restored_reference.state_dict()["model"].items():
        torch.testing.assert_close(tensor, reference_before["model"][name], atol=0, rtol=0)
    assert (restored_reference.updates, restored_reference.last_publication) == (7, step)

    # The ordinary exported-owner path independently reads the same DCP metadata.
    fixed_model = torch.nn.Linear(2, 2)
    fixed_optimizer = optimizer_type(fixed_model.parameters(), lr=0.01)
    fixed_scheduler = torch.optim.lr_scheduler.StepLR(fixed_optimizer, step_size=3)
    fixed_reference = NoUpdateEMA(torch.nn.Linear(2, 2), fixed_model, 0.9)
    fixed = execution(tmp_path, step=step)
    fixed.registry.register("ema_reference", fixed_reference)
    manager = CheckpointManager(tmp_path / "ordinary", CheckpointConfig(interval=None))
    manager.bind_state_registry(fixed.registry)
    manager.portable_registry = fixed.registry
    fixed_progress = Progress()
    manager.load_from_path(checkpoint / "dcp", fixed_model, [fixed_optimizer], fixed_scheduler, fixed_progress)
    assert fixed_progress.step == step
    assert fixed_optimizer.state_dict() == optimizer_before
    for name, tensor in fixed_model.state_dict().items():
        torch.testing.assert_close(tensor, model_before[name], atol=0, rtol=0)
    # A normal consumer can save again before another training update, including
    # at shutdown. Neither initial save nor a portable re-save may initialize Adam.
    steps = []
    hook = fixed_optimizer.register_step_pre_hook(lambda *args: steps.append(True))
    try:
        manager.save_to_path(
            tmp_path / "ordinary-resaved", fixed_model, [fixed_optimizer], fixed_scheduler, fixed_progress
        )
    finally:
        hook.remove()
    assert steps == []
    assert fixed_optimizer.state_dict() == optimizer_before
    assert fixed_scheduler.state_dict() == scheduler_before
    assert fixed_progress.step == step
    for name, tensor in fixed_model.state_dict().items():
        torch.testing.assert_close(tensor, model_before[name], atol=0, rtol=0)


def test_sparse_offloaded_resume_reads_into_cpu_shards(tmp_path, checkpoint_world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    from prime_rl.trainer.optim import CPUOffloadOptimizer

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    mesh = init_device_mesh(device, (1,))

    def sharded_model():
        model = torch.nn.Linear(2, 2, device=device)
        for name, parameter in list(model.named_parameters()):
            shard = distribute_tensor(parameter.detach(), mesh, [Shard(0)], src_data_rank=None)
            setattr(model, name, torch.nn.Parameter(shard))
        return model

    model = sharded_model()
    source = torch.optim.AdamW(model.parameters(), lr=0.03, capturable=cuda, foreach=False)
    model.weight.grad = torch.ones_like(model.weight)
    source.step()
    manager = CheckpointManager(tmp_path, CheckpointConfig(interval=None))
    path = tmp_path / "checkpoint"
    manager.save_to_path(path, model, [source], None, None)

    restored = sharded_model()
    base = torch.optim.AdamW(restored.parameters())
    target = CPUOffloadOptimizer(base, pin_memory=cuda)
    with base.register_step_pre_hook(lambda *_: pytest.fail("Resume executed an optimizer step")):
        manager.load_from_path(path, restored, [target], None, None)
    assert target._initialized
    assert restored.bias not in target.state
    moment = target.state[restored.weight]["exp_avg"]
    assert moment.placements == restored.weight.placements and moment.device == restored.weight.device
    shard = moment.to_local()
    assert shard.device.type == "cpu" and shard.is_pinned() == cuda
    assert shard.data_ptr() != restored.weight.to_local().data_ptr()
    # CPU-only CI can take the same update directly on the already-resident
    # base optimizer. A CUDA run also exercises both directions of offload.
    for module, optimizer in ((model, source), (restored, target if cuda else base)):
        for parameter in module.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    assert target.state[restored.bias]["step"].item() == 1
    for parameter, original in zip(restored.parameters(), model.parameters(), strict=True):
        for field in ("exp_avg", "exp_avg_sq"):
            actual = target.state[parameter][field].to_local()
            assert actual.device.type == "cpu" and actual.is_pinned() == cuda
            torch.testing.assert_close(actual, source.state[original][field].to_local().cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("encoded,skip_optimizer", [(False, False), (True, False), (True, True)])
def test_portable_cpu_offload_preserves_legacy_loader_and_rejects_managed_encoding(
    tmp_path, checkpoint_world, encoded, skip_optimizer
):
    from torch.distributed.checkpoint import save

    from prime_rl.trainer.ckpt import AppState
    from prime_rl.trainer.optim import CPUOffloadOptimizer
    from prime_rl.trainer.state import StateRegistry

    model = torch.nn.Linear(2, 2)
    base = torch.optim.AdamW(model.parameters(), lr=0.03)
    model(torch.ones(1, 2)).sum().backward()
    base.step()
    base.zero_grad(set_to_none=True)
    expected = copy.deepcopy(base.state_dict())
    # States already exist; a new wrapper permits a real CPU checkpoint read
    # without staging an already-offloaded GPU training optimizer onto CUDA.
    source = base if encoded else CPUOffloadOptimizer(base, pin_memory=False)
    path = tmp_path / "checkpoint"
    save({"app": AppState(model, [source], None, None, managed_checkpoint=encoded)}, checkpoint_id=path)
    target_model = torch.nn.Linear(2, 2)
    before = copy.deepcopy(target_model.state_dict())
    target = CPUOffloadOptimizer(torch.optim.AdamW(target_model.parameters(), lr=0.03), pin_memory=False)
    manager = CheckpointManager(tmp_path / "ordinary", CheckpointConfig(interval=None, skip_optimizer=skip_optimizer))
    manager.portable_registry = StateRegistry()
    if encoded and not skip_optimizer:
        with pytest.raises(ValueError, match="parameter-resident"):
            manager.load_from_path(path, target_model, [target], None, None)
        assert target.state == {}
        for name, value in target_model.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        return
    manager.load_from_path(path, target_model, [target], None, None)
    actual = target.base_optimizer.state_dict()
    if skip_optimizer:
        assert actual["state"] == {}
        for name, value in target_model.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name], atol=0, rtol=0)
        return
    assert actual["param_groups"] == expected["param_groups"]
    assert actual["state"].keys() == expected["state"].keys()
    for key, state in expected["state"].items():
        assert actual["state"][key].keys() == state.keys()
        for field, value in state.items():
            torch.testing.assert_close(actual["state"][key][field], value, atol=0, rtol=0)
    for name, value in target_model.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[name], atol=0, rtol=0)


@pytest.mark.parametrize("nested", [False, True])
def test_native_empty_state_containers_use_header_inventory(tmp_path, checkpoint_world, nested):
    from prime_rl.trainer.ckpt import checkpoint_optimizer_state_empty

    model = torch.nn.Linear(2, 2)
    source = torch.optim.SGD(model.parameters(), lr=0.03)
    source.state[model.weight] = {"window": {}} if nested else {}
    expected = copy.deepcopy(source.state_dict())
    progress = Progress(step=1)
    checkpoint = execution(tmp_path, step=0).save_full(model, source, None, progress, "empty-containers")
    assert read_json(checkpoint / "elastic_manifest.json")["optimizer_state_empty"] == [False]
    assert checkpoint_optimizer_state_empty(checkpoint / "dcp") is False
    restored = torch.nn.Linear(2, 2)
    target = torch.optim.SGD(restored.parameters(), lr=0.03)
    execution(tmp_path, step=0, generation=1, checkpoint=checkpoint).restore(restored, target, None, Progress())
    assert target.state_dict() == expected
    assert all(parameter.grad is None for parameter in restored.parameters())


def test_live_restore_rejects_offload_before_mutating_state(tmp_path, checkpoint_world):
    from prime_rl.trainer.optim import CPUOffloadOptimizer

    model = torch.nn.Linear(2, 2)
    checkpoint = execution(tmp_path, step=0).save_full(
        model, torch.optim.AdamW(model.parameters()), None, Progress(step=1), "offload"
    )
    restored = torch.nn.Linear(2, 2)
    before = copy.deepcopy(restored.state_dict())
    target = CPUOffloadOptimizer(torch.optim.AdamW(restored.parameters()), pin_memory=False)
    progress = Progress(step=0)
    with pytest.raises(ValueError, match="parameter-resident"):
        execution(tmp_path, step=0, generation=1, checkpoint=checkpoint).restore(restored, target, None, progress)
    assert progress.step == 0
    assert target.state == {}
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
