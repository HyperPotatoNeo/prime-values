"""The elastic worker's receive, failure classification and communicator teardown (CPU only)."""

import inspect
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from prime_rl.inference.vllm.worker import elastic, weight_transfer
from prime_rl.inference.vllm.worker import nccl as wire
from prime_rl.inference.vllm.worker.filesystem import FileSystemWeightUpdateWorker


class Communicator:
    """The pinned PyNcclCommunicator surface the worker relies on."""

    def __init__(self, disabled=False):
        self.available, self.disabled, self.aborts = not disabled, disabled, 0
        self.device = torch.device("cpu")

    def destroy(self):
        if self.available and not self.disabled:
            self.aborts += 1
            self.available, self.disabled = False, True


def until(predicate, timeout=5.0):
    bound = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < bound, "condition was not reached"
        time.sleep(0.01)


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    worker = elastic.ElasticWeightUpdateWorker()
    worker.device = torch.device("cuda", 0)
    worker.model_runner = SimpleNamespace(model=torch.nn.Linear(2, 2), model_config=object())
    worker.vllm_config = object()
    loaded, finalized = [], []

    def loader(model, state_iter, model_config, vllm_config):
        loaded.append("begin")
        loaded.extend(key for key, _ in state_iter)

    def finalize(model, model_config, vllm_config, device):
        finalized.append(device)

    monkeypatch.setattr(weight_transfer, "load_weights_checkpoint_layerwise", loader)
    monkeypatch.setattr(elastic, "_finalize", finalize)
    monkeypatch.setattr(wire, "receive_integer", lambda communicator: 2)

    def hold(namespace="ns", **kwargs):
        communicator = Communicator(**kwargs)
        worker.transfer_current = worker.transfer_pending = {
            "namespace": namespace,
            "status": "JOINED",
            "communicator": communicator,
        }
        return communicator

    return SimpleNamespace(worker=worker, loaded=loaded, finalized=finalized, hold=hold, monkeypatch=monkeypatch)


def test_worker_matches_the_pinned_vllm_surface():
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.model_executor.model_loader.reload import finalize_layerwise_reload, initialize_layerwise_reload
    from vllm.v1.worker.gpu_worker import Worker

    assert "ncclCommAbort" in inspect.getsource(PyNcclCommunicator.destroy)
    # The worker's guards assume a destroyed communicator turns broadcast into a silent no-op.
    assert "disabled" in inspect.getsource(PyNcclCommunicator.broadcast)
    assert len(inspect.signature(initialize_layerwise_reload).parameters) >= 1
    assert len(inspect.signature(finalize_layerwise_reload).parameters) >= 2
    names = set(vars(elastic.ElasticWeightUpdateWorker)) | set(vars(FileSystemWeightUpdateWorker))
    assert [name for name in sorted(names) if not name.startswith("__") and hasattr(Worker, name)] == []


def test_complete_receive_keeps_the_epoch_for_reuse(rig):
    communicator = rig.hold()
    rig.monkeypatch.setattr(wire, "receive_state_dict", lambda c: iter([("w", torch.zeros(2, 2))]))
    assert rig.worker.update_weights_from_transfer("ns", 5.0) == "ok"
    assert rig.loaded == ["begin", "w", "w"] and rig.finalized == []
    assert communicator.aborts == 0 and rig.worker.transfer_current["communicator"] is communicator


@pytest.mark.parametrize("held", ["nothing", "another_epoch", "disabled"])
def test_without_a_usable_communicator_the_model_is_untouched(rig, held):
    if held != "nothing":
        rig.hold("other" if held == "another_epoch" else "ns", disabled=held == "disabled")
    assert rig.worker.update_weights_from_transfer("ns", 5.0).startswith("failed")
    assert rig.loaded == [] and rig.finalized == []


def test_trainer_silent_before_the_first_tensor_is_a_clean_failure(rig):
    communicator = rig.hold()

    def silent(c):
        until(lambda: c.disabled)
        return 10  # the placeholder a disabled communicator leaves behind

    rig.monkeypatch.setattr(wire, "receive_integer", silent)
    assert rig.worker.update_weights_from_transfer("ns", 0.2).startswith("failed: nothing reached the model")
    assert rig.loaded == [] and rig.finalized == [] and communicator.aborts == 1


def test_sender_abort_mid_stream_is_finalized_on_the_real_device_and_spends_the_epoch(rig):
    communicator = rig.hold()

    def broken(c):
        yield "first", torch.zeros(2, 2)
        raise RuntimeError("NCCL remote error")

    rig.monkeypatch.setattr(wire, "receive_state_dict", broken)
    assert rig.worker.update_weights_from_transfer("ns", 5.0).startswith("failed: RuntimeError")
    assert rig.loaded == ["begin", "first"] and rig.finalized == [torch.device("cpu")]
    assert communicator.aborts == 1 and rig.worker.transfer_current["communicator"] is None
    assert rig.worker.update_weights_from_transfer("ns", 5.0).startswith("failed: this worker holds no usable")
    assert rig.loaded == ["begin", "first"]


@pytest.mark.parametrize("damage", ["finalize_refuses", "meta_tensor_left"])
def test_unrestorable_half_reload_is_quarantined(rig, damage):
    rig.hold()

    def broken(c):
        yield "first", torch.zeros(2, 2)
        raise RuntimeError("NCCL remote error")

    def finalize(model, model_config, vllm_config, device):
        if damage == "finalize_refuses":
            raise ValueError("Only some weights loaded")
        model.weight = torch.nn.Parameter(torch.empty(2, 2, device="meta"))

    rig.monkeypatch.setattr(wire, "receive_state_dict", broken)
    rig.monkeypatch.setattr(elastic, "_finalize", finalize)
    assert rig.worker.update_weights_from_transfer("ns", 5.0).startswith("quarantined")


def test_stall_inside_a_reload_is_quarantined_and_garbage_never_reaches_the_loader(rig):
    communicator = rig.hold()

    def stalled(c):
        yield "first", torch.zeros(2, 2)
        until(lambda: c.disabled)
        yield "garbage", torch.empty(2, 2)

    rig.monkeypatch.setattr(wire, "receive_state_dict", stalled)
    assert rig.worker.update_weights_from_transfer("ns", 0.2).startswith("quarantined: no receive progress")
    assert rig.loaded == ["begin", "first"] and rig.finalized == [] and communicator.aborts == 1


def test_epochs_promote_in_order_and_are_released_through_destroy(rig, monkeypatch):
    import prime_rl.utils.nccl as nccl_utils
    from prime_rl.utils.elastic_execution import transfer

    formed, gates = {}, {name: threading.Event() for name in ("one", "two", "three", "dead")}

    def join(descriptor, unit_uid, local_rank, device, *, timeout=None):
        name = descriptor["namespace"]
        assert gates[name].wait(5)
        formed[name] = Communicator(disabled=name == "dead")
        return formed[name]

    monkeypatch.setattr(transfer, "join_communicator", join)
    monkeypatch.setattr(nccl_utils, "disable_nccl_p2p_if_unavailable", lambda: None)
    worker = rig.worker

    def descriptor(name):
        return {
            "namespace": name,
            "formation_timeout": 5.0,
            "deadline": time.time() + 30,
            "members": [{"unit_uid": "unit", "ranks": 1, "rank_offset": 2}],
        }

    gates["one"].set()
    assert worker.transfer_join(descriptor("one"), "unit") == 3
    until(lambda: worker.transfer_join_status("one") == "JOINED")
    worker.transfer_join(descriptor("two"), "unit")
    worker.transfer_join(descriptor("three"), "unit")  # supersedes "two" while it forms
    gates["two"].set()
    until(lambda: "two" in formed and formed["two"].aborts == 1)
    assert worker.transfer_join_status("two").startswith("FAILED")
    assert formed["one"].aborts == 0  # the promoted epoch serves until its successor has formed
    gates["three"].set()
    until(lambda: worker.transfer_join_status("three") == "JOINED")
    assert formed["one"].aborts == 1 and formed["three"].aborts == 0
    assert worker.transfer_current["communicator"] is formed["three"]
    gates["dead"].set()
    worker.transfer_join(descriptor("dead"), "unit")
    until(lambda: worker.transfer_join_status("dead").startswith("FAILED"))
    assert worker.transfer_current["communicator"] is formed["three"]


@pytest.mark.parametrize("case", ["complete", "early_return", "rejected", "missing", "quantized"])
def test_checkpoint_reload_finishes_wire_and_checks_resident_parameters(case, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from vllm.config import LoadConfig

    from prime_rl.inference.vllm.worker import weight_transfer

    consumed = []
    finalized = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))
            self.tied = self.weight
            self.bias = torch.nn.Parameter(torch.zeros(2))

        def load_weights(self, weights):
            loaded = set()
            for name, _ in weights:
                loaded.add(name)
                if case == "rejected":
                    raise ValueError("rejected first checkpoint weight")
                if case == "early_return":
                    break
            return loaded

    model = Model()

    def stream():
        for name in ("weight", "bias", "tied"):
            if name == "bias" and case in ("missing", "quantized"):
                continue
            consumed.append(name)
            yield name, getattr(model, name)

    monkeypatch.setattr(weight_transfer, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(weight_transfer, "initialize_layerwise_reload", lambda _: None)
    monkeypatch.setattr(weight_transfer, "finalize_layerwise_reload", lambda *_: finalized.append(True))
    model_config = SimpleNamespace(quantization="fp8" if case == "quantized" else None)
    expected_error = {
        "rejected": "rejected first checkpoint weight",
        "early_return": "consuming policy weight 'bias'",
        "missing": "not initialized.*bias",
    }
    with pytest.raises(ValueError, match=expected_error[case]) if case in expected_error else nullcontext():
        weight_transfer.load_weights_checkpoint_layerwise(
            model, stream(), model_config, SimpleNamespace(load_config=LoadConfig())
        )
    assert finalized == [True] and consumed[-1] == "tied"


def test_bound_loader_keeps_its_signature_and_arguments_during_reload():
    from functools import partial
    from inspect import signature

    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info, record_metadata_for_reloading

    from prime_rl.inference.vllm.worker.weight_transfer import _prepare_layerwise_loaders

    model = torch.nn.Linear(2, 1, bias=False)

    def copy_rank(param, loaded_weight, *, rank):
        param.data.copy_(loaded_weight[rank])

    bound = partial(copy_rank, rank=1)
    model.weight.weight_loader = bound
    record_metadata_for_reloading(model)
    before = signature(bound)
    _prepare_layerwise_loaders(model)
    recorded = get_layerwise_info(model).restore_metadata[0]["weight"].weight_loader
    assert recorded.__name__ == "copy_rank" and signature(recorded) == before
    recorded(model.weight, torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]]))
    assert torch.equal(model.weight, torch.tensor([[3.0, 4.0]]))


def test_gpt_oss_reload_uses_rank_local_sinks_and_ordered_expert_views(monkeypatch):
    from vllm import distributed
    from vllm.model_executor.models.gpt_oss import GptOssForCausalLM

    monkeypatch.setattr(distributed, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    dest = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    dest.weight_loader = lambda param, weight: param.copy_(weight)
    model = SimpleNamespace(
        config=SimpleNamespace(num_local_experts=3),
        hf_to_vllm_mapper=GptOssForCausalLM.hf_to_vllm_mapper,
        get_parameter=lambda name: {"model.layers.0.attn.sinks": dest}[name],
        named_modules=lambda: [],
    )
    experts = torch.arange(18).reshape(3, 2, 3)
    plain = ("lm_head.weight", torch.ones(1))
    sinks = set()
    result = list(
        weight_transfer._gpt_oss_reload_weights(
            model,
            [
                ("model.layers.0.self_attn.sinks", torch.arange(4)),
                ("model.layers.0.mlp.experts.gate_up_proj", experts),
                plain,
            ],
            sinks,
        )
    )
    assert dest.tolist() == [2, 3] and sinks == {"model.layers.0.attn.sinks"}
    assert result[-1] == plain
    for index, (name, tensor) in enumerate(result[:-1]):
        assert name == f"model.layers.0.mlp.experts.{index}.gate_up_proj"
        assert tensor.data_ptr() == experts[index].data_ptr()
    with pytest.raises(ValueError, match="Unexpected expert count"):
        list(
            weight_transfer._gpt_oss_reload_weights(
                model, [("model.layers.0.mlp.experts.down_proj", experts[:2])], set()
            )
        )
