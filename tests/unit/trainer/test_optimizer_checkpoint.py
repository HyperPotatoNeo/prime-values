"""Checkpoint I/O must not execute an optimization update."""

import copy

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import load, save
from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_state_dict

from prime_rl.trainer.optimizer_checkpoint import OptimizerCheckpoint, snapshot


class CountingAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        self.updates, self.deny_update = 0, False
        super().__init__(*args, **kwargs)

    def step(self, *args, **kwargs):
        assert not self.deny_update
        self.updates += 1
        return super().step(*args, **kwargs)


@pytest.fixture
def checkpoint_world(tmp_path):
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    yield
    if owned:
        dist.destroy_process_group()


def equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert actual.dtype == expected.dtype
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            equal(a, b)
    else:
        assert actual == expected


def test_raw_consumer_state_bound_excludes_generated_owner_sidecar(tmp_path, checkpoint_world):
    from internal.elastic_run.fixed_export import _read_full_dcp
    from prime_rl.trainer.checkpoint_owners import OWNER_FILE
    from prime_rl.trainer.ckpt import AppState
    from prime_rl.trainer.runs import Progress
    from prime_rl.utils.elastic_execution.storage import atomic_json

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    checkpoint = tmp_path / "checkpoint"
    save(
        {"app": AppState(model, [optimizer], scheduler, Progress(), managed_checkpoint=True)},
        checkpoint_id=checkpoint,
    )
    payload_bytes = sum(path.stat().st_size for path in checkpoint.rglob("*") if path.is_file())
    atomic_json(checkpoint / OWNER_FILE, {"schema_version": 1, "inventory": [], "state_layouts": {}})
    raw, required = _read_full_dcp(checkpoint, payload_bytes * 4)
    assert required == payload_bytes * 4
    torch.testing.assert_close(raw["model"]["weight"], model.weight, rtol=0, atol=0)


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("kind", ["adamw", "sgd", "momentum_sgd"])
def test_native_roundtrip_has_no_update_or_gradient_mutation(tmp_path, checkpoint_world, initialized, kind):
    model = torch.nn.Linear(2, 2)
    factory = CountingAdamW if kind == "adamw" else torch.optim.SGD
    kwargs = {"lr": 0.03, **({"momentum": 0.9} if kind == "momentum_sgd" else {})}
    optimizer = factory(model.parameters(), **kwargs)
    if initialized:
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if kind == "adamw":
        optimizer.deny_update = True
    before = copy.deepcopy(optimizer.state_dict())
    payload, header = snapshot(model, [optimizer])
    save(
        {"app": {"model": get_model_state_dict(model), "optimizers": payload, "optimizer_codec": header}},
        checkpoint_id=tmp_path / "checkpoint",
    )
    equal(optimizer.state_dict(), before)
    assert all(parameter.grad is None for parameter in model.parameters())
    restored = torch.nn.Linear(2, 2)
    target = factory(restored.parameters(), **kwargs)
    if kind == "adamw":
        target.deny_update = True
    codec = OptimizerCheckpoint.read(tmp_path / "checkpoint", restored, [target])
    request = {"app": {"optimizers": codec.state_dict(), "optimizer_codec": codec.header}}
    load(request, checkpoint_id=tmp_path / "checkpoint")
    codec.apply(request["app"]["optimizers"])
    equal(target.state_dict(), before)
    assert all(parameter.grad is None for parameter in restored.parameters())
    if kind == "adamw":
        assert (optimizer.updates, target.updates) == (int(initialized), 0)


def test_raw_portable_consumer_reconstructs_empty_optimizer_containers(tmp_path, checkpoint_world):
    from internal.elastic_run.fixed_export import _read_full_dcp

    model = torch.nn.Linear(2, 2)
    source = CountingAdamW(model.parameters(), lr=0.03)
    source.deny_update = True
    payload, header = snapshot(model, [source])
    path = tmp_path / "checkpoint"
    save(
        {"app": {"model": get_model_state_dict(model), "optimizers": payload, "optimizer_codec": header}},
        checkpoint_id=path,
    )

    raw, _ = _read_full_dcp(path, 1 << 20)

    assert raw["optimizers"]["0"]["state"] == {}
    target = CountingAdamW(model.parameters(), lr=0.03)
    target.deny_update = True
    codec = OptimizerCheckpoint.read(path, model, [target])
    codec.apply(raw["optimizers"])
    equal(target.state_dict(), source.state_dict())
    assert (source.updates, target.updates) == (0, 0)
    target.register_state_dict_post_hook(lambda optimizer, state: {**state, "global_step": 17})
    with pytest.raises(ValueError, match="top-level state"):
        codec.state_dict()
    with pytest.raises(ValueError, match="top-level state"):
        OptimizerCheckpoint.read(path, model, [target])


def test_mixed_optimizer_list_and_legacy_restore_no_step(tmp_path, checkpoint_world):
    model = torch.nn.Linear(2, 2)
    initialized = CountingAdamW([model.weight], lr=0.03)
    model(torch.ones(1, 2)).sum().backward()
    initialized.step()
    initialized.zero_grad(set_to_none=True)
    empty = CountingAdamW([model.bias], lr=0.04)
    expected = [copy.deepcopy(optimizer.state_dict()) for optimizer in (initialized, empty)]
    payload, header = snapshot(model, [initialized, empty])
    save({"app": {"optimizers": payload, "optimizer_codec": header}}, checkpoint_id=tmp_path / "native")
    targets = [CountingAdamW([model.weight]), CountingAdamW([model.bias])]
    for optimizer in targets:
        optimizer.deny_update = True
    codec = OptimizerCheckpoint.read(tmp_path / "native", model, targets)
    request = {"app": {"optimizers": codec.state_dict(), "optimizer_codec": codec.header}}
    load(request, checkpoint_id=tmp_path / "native")
    codec.apply(request["app"]["optimizers"])
    for actual, desired in zip(targets, expected, strict=True):
        equal(actual.state_dict(), desired)
        assert actual.updates == 0
    # The ordinary source encoding remains readable without calling the helper
    # on the fresh destination optimizer.
    _, ordinary = get_state_dict(model, initialized)
    save({"app": {"optimizers": ordinary}}, checkpoint_id=tmp_path / "legacy")
    fresh = CountingAdamW([model.weight], lr=0.03)
    fresh.deny_update = True
    codec = OptimizerCheckpoint.read(tmp_path / "legacy", model, [fresh])
    request = {"app": {"optimizers": codec.state_dict()}}
    load(request, checkpoint_id=tmp_path / "legacy")
    codec.apply(request["app"]["optimizers"])
    equal(fresh.state_dict(), expected[0])
    assert fresh.updates == 0


def test_precision_or_unknown_state_layout_rejected_without_mutation():
    parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    model = torch.nn.Module()
    model.register_parameter("weight", parameter)
    optimizer = torch.optim.SGD([parameter], lr=0.03)
    optimizer.state[parameter] = {"momentum_buffer": torch.ones(2, dtype=torch.float32)}
    before = parameter.detach().clone()
    with pytest.raises(ValueError, match="precision/device"):
        snapshot(model, [optimizer])
    torch.testing.assert_close(parameter, before, atol=0, rtol=0)
    parameter = torch.nn.Parameter(torch.ones(2))
    before = parameter.detach().clone()
    model = torch.nn.Module()
    model.register_parameter("weight", parameter)
    optimizer = torch.optim.SGD([parameter], lr=0.03)
    optimizer.state[parameter] = {"factored": torch.ones(3)}
    with pytest.raises(ValueError, match="layout adapter"):
        snapshot(model, [optimizer])
    optimizer.state.clear()
    optimizer.register_state_dict_post_hook(lambda optimizer, state: {**state, "global_step": 17})
    with pytest.raises(ValueError, match="top-level state"):
        snapshot(model, [optimizer])
    assert optimizer.state_dict()["global_step"] == 17
    torch.testing.assert_close(parameter, before, atol=0, rtol=0)


def test_dtensor_slots_and_compiled_names_use_native_parameter_order(tmp_path, checkpoint_world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    mesh = init_device_mesh("cpu", (1,))
    parameter = torch.nn.Parameter(
        distribute_tensor(torch.arange(4, dtype=torch.float32).reshape(2, 2), mesh, [Shard(0)])
    )
    source = CountingAdamW([parameter], lr=0.03)
    parameter.sum().backward()
    source.step()
    source.zero_grad(set_to_none=True)
    source.deny_update = True
    expected = copy.deepcopy(source.state_dict())
    model = torch.nn.Module()
    model.register_parameter("weight", parameter)
    payload, header = snapshot(model, [source])
    save({"app": {"optimizers": payload, "optimizer_codec": header}}, checkpoint_id=tmp_path / "dtensor")
    restored = torch.nn.Parameter(distribute_tensor(torch.zeros(2, 2), mesh, [Shard(0)]))
    target = CountingAdamW([restored])
    target.deny_update = True
    restored_model = torch.nn.Module()
    restored_model.register_parameter("weight", restored)
    codec = OptimizerCheckpoint.read(tmp_path / "dtensor", restored_model, [target])
    request = {"app": {"optimizers": codec.state_dict(), "optimizer_codec": codec.header}}
    load(request, checkpoint_id=tmp_path / "dtensor")
    codec.apply(request["app"]["optimizers"])
    for key, value in target.state[restored].items():
        if hasattr(value, "placements"):
            assert value.placements == restored.placements and value.device_mesh == restored.device_mesh
            torch.testing.assert_close(value.to_local(), expected["state"][0][key].to_local(), atol=0, rtol=0)
    assert target.updates == 0
    # In-place Module.compile preserves Parameter identities; names of wrapper
    # modules are irrelevant to this optimizer encoding.
    model = torch.compile(torch.nn.Linear(2, 2), backend="eager")
    optimizer = CountingAdamW(model.parameters())
    optimizer.deny_update = True
    payload, header = snapshot(model, [optimizer])
    path = tmp_path / "compiled"
    save(
        {"app": {"model": get_model_state_dict(model), "optimizers": payload, "optimizer_codec": header}},
        checkpoint_id=path,
    )
    plain = torch.nn.Linear(2, 2)
    plain_optimizer = CountingAdamW(plain.parameters())
    plain_optimizer.deny_update = True
    codec = OptimizerCheckpoint.read(path, plain, [plain_optimizer])
    request = {
        "app": {"model": get_model_state_dict(plain), "optimizers": codec.state_dict(), "optimizer_codec": codec.header}
    }
    load(request, checkpoint_id=path)
    codec.apply(request["app"]["optimizers"])
    equal(get_model_state_dict(plain), get_model_state_dict(model))
    assert plain_optimizer.updates == 0


def test_equal_shape_parameter_reorder_is_rejected_before_mutation(tmp_path, checkpoint_world):
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(2, 2)), torch.nn.Parameter(torch.zeros(2, 2))])
    source = torch.optim.SGD(model.parameters(), lr=0.03)
    payload, header = snapshot(model, [source])
    save({"app": {"optimizers": payload, "optimizer_codec": header}}, checkpoint_id=tmp_path / "checkpoint")
    target = torch.optim.SGD(list(reversed(list(model.parameters()))), lr=0.04)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match="order/geometry"):
        OptimizerCheckpoint.read(tmp_path / "checkpoint", model, [target])
    equal(target.state_dict(), before)


def test_muon_native_state_and_group_step_roundtrip(tmp_path, checkpoint_world):
    dion = pytest.importorskip("dion")
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (1,))
    model = torch.nn.Linear(2, 2)

    def optimizer():
        return dion.Muon(
            [
                {"params": [model.weight], "algorithm": "muon"},
                {"params": [model.bias], "algorithm": "adamw"},
            ],
            fsdp_mesh_dim=0,
            world_mesh=mesh,
            distributed_mesh=mesh,
            use_triton=False,
        )

    source = optimizer()
    for initialized in (False, True):
        if initialized:
            model(torch.ones(1, 2)).sum().backward()
            source.step()
            source.zero_grad(set_to_none=True)
        before = copy.deepcopy(source.state_dict())
        updates = []
        handle = source.register_step_pre_hook(lambda *args: updates.append("step"))
        try:
            payload, header = snapshot(model, [source])
        finally:
            handle.remove()
        path = tmp_path / str(initialized)
        save({"app": {"optimizers": payload, "optimizer_codec": header}}, checkpoint_id=path)
        target = optimizer()
        target.register_step_pre_hook(lambda *args: updates.append("target-step"))
        codec = OptimizerCheckpoint.read(path, model, [target])
        request = {"app": {"optimizers": codec.state_dict(), "optimizer_codec": codec.header}}
        load(request, checkpoint_id=path)
        codec.apply(request["app"]["optimizers"])
        equal(target.state_dict(), before)
        assert updates == []
        assert [group["step"] for group in target.param_groups] == [int(initialized), int(initialized)]


def test_legacy_fqn_rejects_same_shape_reordering_and_accepts_checkpoint_wrapper(tmp_path, checkpoint_world):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(2, 2)), torch.nn.Parameter(torch.zeros(2, 2))])
    source = CountingAdamW(model.parameters())
    sum(parameter.sum() for parameter in model).backward()
    source.step()
    source.zero_grad(set_to_none=True)
    _, state = get_state_dict(model, source)
    save({"app": {"optimizers": state}}, checkpoint_id=tmp_path / "reorder")
    target = CountingAdamW(list(reversed(list(model.parameters()))))
    target.deny_update = True
    with pytest.raises(ValueError, match="FQN"):
        OptimizerCheckpoint.read(tmp_path / "reorder", model, [target])
    assert target.state == {}
    wrapped = torch.nn.Sequential(checkpoint_wrapper(torch.nn.Linear(2, 2)))
    source = CountingAdamW(wrapped.parameters())
    wrapped(torch.ones(1, 2)).sum().backward()
    source.step()
    source.zero_grad(set_to_none=True)
    expected = copy.deepcopy(source.state_dict())
    _, state = get_state_dict(wrapped, source)
    save({"app": {"optimizers": state}}, checkpoint_id=tmp_path / "wrapped")
    target = CountingAdamW(wrapped.parameters())
    target.deny_update = True
    codec = OptimizerCheckpoint.read(tmp_path / "wrapped", wrapped, [target])
    request = {"app": {"optimizers": codec.state_dict()}}
    load(request, checkpoint_id=tmp_path / "wrapped")
    codec.apply(request["app"]["optimizers"])
    equal(target.state_dict(), expected)
    assert target.updates == 0


@pytest.mark.parametrize("fused,capturable", [(False, False), (True, False), (False, True)])
def test_legacy_scalar_step_uses_saved_group_device_policy(tmp_path, checkpoint_world, fused, capturable):
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.ones(())))
    source = CountingAdamW(model.parameters())
    model.weight.sum().backward()
    source.step()
    source.zero_grad(set_to_none=True)
    source.param_groups[0].update(fused=fused, capturable=capturable)
    _, state = get_state_dict(model, source)
    save({"app": {"optimizers": state}}, checkpoint_id=tmp_path / "checkpoint")
    target_model = torch.nn.Module()
    target_model.register_parameter("weight", torch.nn.Parameter(torch.empty((), device="meta")))
    target = CountingAdamW(target_model.parameters())
    target.deny_update = True
    codec = OptimizerCheckpoint.read(tmp_path / "checkpoint", target_model, [target])
    expected_device = "meta" if fused or capturable else "cpu"
    step = codec.payload["state"]["weight"]["step"]
    assert step.device.type == expected_device and step.dtype == torch.float32
    assert target.state == {} and target.updates == 0


@pytest.mark.parametrize("value", ["muon", (torch.ones(2, 2),), [(torch.ones(2, 2),)]])
def test_unsafe_opaque_parameter_state_rejected_before_write_or_full_load(tmp_path, checkpoint_world, value):
    model = torch.nn.Linear(2, 2, bias=False)
    source = torch.optim.SGD(model.parameters(), lr=0.03)
    source.state[model.weight] = {"custom": value}
    with pytest.raises(ValueError, match="iterable state|opaque DCP"):
        snapshot(model, [source])
    _, legacy = get_state_dict(model, source)
    save({"app": {"optimizers": legacy}}, checkpoint_id=tmp_path / "checkpoint")
    target = torch.optim.SGD(model.parameters(), lr=0.03)
    before = model.weight.detach().clone()
    with pytest.raises(ValueError, match="iterable state|opaque DCP"):
        OptimizerCheckpoint.read(tmp_path / "checkpoint", model, [target])
    assert target.state == {}
    torch.testing.assert_close(model.weight, before, atol=0, rtol=0)


def test_tensor_list_remains_a_typed_reshardable_checkpoint(tmp_path, checkpoint_world):
    model = torch.nn.Linear(2, 2, bias=False)
    source = torch.optim.SGD(model.parameters(), lr=0.03)
    source.state[model.weight] = {"window": [torch.ones_like(model.weight)]}
    payload, header = snapshot(model, [source])
    save({"app": {"optimizers": payload, "optimizer_codec": header}}, checkpoint_id=tmp_path / "checkpoint")
    target = torch.optim.SGD(model.parameters(), lr=0.03)
    codec = OptimizerCheckpoint.read(tmp_path / "checkpoint", model, [target])
    request = {"app": {"optimizers": codec.state_dict(), "optimizer_codec": codec.header}}
    load(request, checkpoint_id=tmp_path / "checkpoint")
    codec.apply(request["app"]["optimizers"])
    equal(target.state_dict(), source.state_dict())


def test_native_semantic_names_reject_registration_and_optimizer_order_change(tmp_path, checkpoint_world):
    def build(order):
        model = torch.nn.Module()
        for name in order:
            model.register_parameter(name, torch.nn.Parameter(torch.ones(2)))
        return model

    source = build(["a", "b"])
    optimizer = torch.optim.SGD(source.parameters(), lr=0.03, momentum=0.9)
    (3 * source.a.sum() + 7 * source.b.sum()).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    payload, header = snapshot(source, [optimizer])
    save(
        {"app": {"model": get_model_state_dict(source), "optimizers": payload, "optimizer_codec": header}},
        checkpoint_id=tmp_path / "checkpoint",
    )
    target = build(["b", "a"])
    target_optimizer = torch.optim.SGD(target.parameters(), lr=0.03, momentum=0.9)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match="order/geometry"):
        OptimizerCheckpoint.read(tmp_path / "checkpoint", target, [target_optimizer])
    assert target_optimizer.state == {}
    equal(target.state_dict(), before)


def test_legacy_mixed_tensor_primitive_list_keeps_exact_dcp_leaf_paths(tmp_path, checkpoint_world):
    model = torch.nn.Linear(2, 2, bias=False)
    source = torch.optim.SGD(model.parameters(), lr=0.03)
    source.state[model.weight] = {"window": [torch.ones_like(model.weight), 17]}
    _, state = get_state_dict(model, source)
    save({"app": {"optimizers": state}}, checkpoint_id=tmp_path / "checkpoint")
    target = torch.optim.SGD(model.parameters(), lr=0.03)
    codec = OptimizerCheckpoint.read(tmp_path / "checkpoint", model, [target])
    request = {"app": {"optimizers": codec.state_dict()}}
    load(request, checkpoint_id=tmp_path / "checkpoint")
    codec.apply(request["app"]["optimizers"])
    equal(target.state_dict(), source.state_dict())


@pytest.mark.parametrize("fused,capturable", [(False, False), (True, False), (False, True)])
def test_native_scalar_state_follows_public_loader_device_policy(tmp_path, checkpoint_world, fused, capturable):
    source = torch.nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.AdamW(source.parameters(), lr=0.03, fused=fused, capturable=capturable)
    optimizer.state[source.weight] = {"step": torch.tensor(7.0), "counter": torch.tensor(11.0)}
    payload, header = snapshot(source, [optimizer])
    save({"app": {"optimizers": payload, "optimizer_codec": header}}, checkpoint_id=tmp_path / "checkpoint")
    # Meta exercises destination-relative template placement without a GPU or
    # copying source bytes. Scalar precision remains exactly the saved dtype.
    target = torch.nn.Linear(2, 2, bias=False, device="meta")
    restored = torch.optim.AdamW(target.parameters(), lr=0.03, fused=fused, capturable=capturable)
    codec = OptimizerCheckpoint.read(tmp_path / "checkpoint", target, [restored])
    state = codec.payload["0"]["state"]["0"]
    assert state["step"].device.type == ("meta" if fused or capturable else "cpu")
    assert state["counter"].device.type == "meta"
    assert state["step"].dtype == state["counter"].dtype == torch.float32


def test_group_scalar_tensor_keeps_cpu_device_with_scalar_parameter(tmp_path, checkpoint_world):
    source = torch.nn.Module()
    source.register_parameter("weight", torch.nn.Parameter(torch.ones(())))
    optimizer = torch.optim.SGD(source.parameters(), lr=torch.tensor(0.03))
    payload, header = snapshot(source, [optimizer])
    save({"app": {"optimizers": payload, "optimizer_codec": header}}, checkpoint_id=tmp_path / "checkpoint")
    target = torch.nn.Module()
    target.register_parameter("weight", torch.nn.Parameter(torch.empty((), device="meta")))
    restored = torch.optim.SGD(target.parameters(), lr=torch.tensor(0.03))
    codec = OptimizerCheckpoint.read(tmp_path / "checkpoint", target, [restored])
    assert codec.payload["0"]["param_groups"][0]["lr"].device.type == "cpu"
