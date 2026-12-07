# NCCL weight wire on CPU: bit-exact mixed-dtype buckets, receiver bucket lifetime, complete layer coverage,
# FS-identical DTensor transfer dtype and fp32 rule on canonical names, full-key format decision, the fork's fp32
# rule names, and vLLM 0.32's raw unique-id rendezvous.
import functools
import json
import logging
import pickle
import threading
import types
import weakref

import pytest
import torch

pytest.importorskip("vllm")

from torch import nn
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from transformers import AutoConfig, AutoModelForImageTextToText, Qwen3_5Config

import prime_rl.inference.vllm.worker.nccl as receiver_mod  # noqa: E402
import prime_rl.trainer.rl.broadcast.nccl as sender_mod  # noqa: E402
from prime_rl.trainer.conversion_utils import get_max_layer_num  # noqa: E402
from prime_rl.trainer.models import _CUSTOM_CAUSAL_LM_MAPPING, _CUSTOM_VLM_MAPPING, PreTrainedModelPrimeRL
from prime_rl.trainer.serving_weights import checkpoint_state_dict
from prime_rl.trainer.weights import gather_weights_on_master
from prime_rl.utils import nccl as wire  # noqa: E402

PREFIX = "model.layers."


class Link:
    def __init__(self):
        self.frames = []


class SenderComm:
    device = torch.device("cpu")

    def __init__(self, link):
        self.link = link

    def broadcast(self, tensor, src):
        assert src == 0 and tensor.is_contiguous()
        self.link.frames.append(tensor.clone())


class ReceiverComm:
    device = torch.device("cpu")

    def __init__(self, link):
        self.link = link
        self.buffers = []

    def broadcast(self, tensor, src):
        frame = self.link.frames.pop(0)
        assert (src, frame.dtype, frame.shape) == (0, tensor.dtype, tensor.shape)
        tensor.copy_(frame)
        self.buffers.append(weakref.ref(tensor))


REAL_TO_DEVICE = sender_mod._to_device


@pytest.fixture(autouse=True)
def cpu_boundary(monkeypatch):
    """Keep the loopback on CPU by stubbing the sender's one host->device boundary, not torch globally.

    Records (dtype, numel, pinned) per framing tensor; on a CPU host any other .cuda()/pin_memory() in the sender
    fails.
    """
    staged = []

    def to_device(host, communicator):
        assert host.device.type == "cpu" and host.is_contiguous()
        staged.append((host.dtype, host.numel(), bool(getattr(communicator, "pinned_framing", False))))
        return host

    monkeypatch.setattr(sender_mod, "_to_device", to_device)
    return staged


def set_budget(monkeypatch, max_bytes):
    bucketed = functools.partial(wire.iter_tensor_buckets, max_bytes=max_bytes)
    monkeypatch.setattr(sender_mod, "iter_tensor_buckets", bucketed)
    monkeypatch.setattr(receiver_mod, "iter_tensor_buckets", bucketed)


def send(state_dict):
    link = Link()
    sender_mod.broadcast_state_dict(state_dict, SenderComm(link))
    return link


def same(a, b):
    return (a.dtype, a.shape) == (b.dtype, b.shape) and torch.equal(
        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
    )


def test_mixed_dtype_buckets_roundtrip_bit_exact(monkeypatch):
    set_budget(monkeypatch, 64)
    g = torch.Generator().manual_seed(0)
    unicode_key = "\u00fcn\u00efcode key.with spaces"
    state_dict = {
        "embed": torch.randn(7, 5, generator=g).to(torch.bfloat16),
        "big": torch.randn(48, generator=g).to(torch.bfloat16),  # over budget: travels alone
        "empty": torch.empty(0, 4, dtype=torch.bfloat16),  # zero-size bucket: no data frame
        "scale_t": torch.randn(3, 4, generator=g).t(),  # non-contiguous fp32
        "norm": torch.tensor(1.5),
        unicode_key: torch.randn(2, generator=g),
        "ids": torch.arange(6).view(2, 3),
        "w8": torch.randn(4, 4, generator=g).to(torch.float8_e4m3fn),
    }
    link = send(state_dict)
    assert [frame.numel() for frame in link.frames[2:]] == [35, 48, 15, 6, 16]
    received = list(receiver_mod.receive_state_dict(ReceiverComm(link)))
    assert not link.frames
    by_dtype = {}
    for key, value in state_dict.items():
        by_dtype.setdefault(value.dtype, []).append(key)
    assert [key for key, _ in received] == [key for keys in by_dtype.values() for key in keys]
    for key, tensor in received:
        assert same(tensor, state_dict[key]), key
    storage = {key: tensor.untyped_storage().data_ptr() for key, tensor in received}
    assert storage["embed"] != storage["big"]
    assert storage["scale_t"] == storage["norm"] == storage[unicode_key]
    empty = send({})
    assert len(empty.frames) == 2 and list(receiver_mod.receive_state_dict(ReceiverComm(empty))) == []


def test_receiver_holds_one_bucket_at_a_time(monkeypatch):
    set_budget(monkeypatch, 64)
    state_dict = {key: torch.randn(32).to(torch.bfloat16) for key in "abcd"}  # 64 B each: one bucket per tensor
    comm = ReceiverComm(send(state_dict))
    for key, tensor in receiver_mod.receive_state_dict(comm):
        assert same(tensor, state_dict[key]), key
        live = [buf for buf in (ref() for ref in comm.buffers) if buf is not None and buf.dtype == torch.bfloat16]
        assert len(live) == 1, key
        del live


def test_metadata_is_plain_json_and_rejects_other_payloads():
    metadata = {
        torch.bfloat16: [("w", torch.Size([2, 3]), 6), ("s", torch.Size([]), 1)],
        torch.int64: [("ids", torch.Size([0, 5]), 0)],
    }
    data = wire.encode_tensor_metadata(metadata)
    assert json.loads(data) == [["bfloat16", [["w", [2, 3]], ["s", []]]], ["int64", [["ids", [0, 5]]]]]
    assert wire.decode_tensor_metadata(data) == metadata
    with pytest.raises(ValueError):
        wire.decode_tensor_metadata(json.dumps([["Tensor", []]]).encode())
    with pytest.raises(ValueError):
        wire.decode_tensor_metadata(pickle.dumps(metadata))


@pytest.mark.parametrize(
    ("stray", "layer"), [("model.layers.x.c", -1), ("model.layers.stray", -1), ("model.layers.01.c", 1)]
)
def test_layer_filter_emits_every_key_exactly_once(stray, layer):
    keys = ["model.embed_tokens.weight", "model.layers.0.a", "model.layers.1.b", stray, "lm_head.weight"]
    state_dict = {key: torch.zeros(1) for key in keys}
    layers = list(sender_mod.filter_state_dict_by_layers(state_dict, get_max_layer_num(state_dict, PREFIX), PREFIX))
    assert [index for index, _ in layers] == [-1, 0, 1]
    assert sorted(key for _, part in layers for key in part) == sorted(keys)
    assert stray in dict(layers)[layer]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(5, 4)
        self.model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(3)])
        self.model.layers.register_buffer("stray", torch.arange(3))  # under the layer prefix, in no layer
        self.lm_head = torch.nn.Linear(4, 5, bias=False)


def make_sender(link):
    sender = sender_mod.NCCLWeightBroadcastSender.__new__(sender_mod.NCCLWeightBroadcastSender)
    sender.logger = logging.getLogger(__name__)
    sender.world = types.SimpleNamespace(is_master=True)
    sender.dtype = torch.bfloat16
    sender.quantize_in_weight_transfer = False
    sender.communicator = SenderComm(link)
    return sender


def test_sender_stream_delivers_every_weight_once(monkeypatch, cpu_boundary):
    monkeypatch.setattr(sender_mod, "get_layer_prefix", lambda config: PREFIX)
    monkeypatch.setattr(
        sender_mod, "preprocess_layer_checkpoint", lambda model, state_dict, layer_idx, **kwargs: state_dict
    )
    model = Tiny()
    link = Link()
    make_sender(link).broadcast_weights(model, step=3)
    framing = [(dtype, pinned) for dtype, _, pinned in cpu_boundary]
    assert framing == [(torch.long, False)] + [(torch.long, False), (torch.uint8, False)] * 4  # never pinned
    receiver = receiver_mod.NCCLWeightBroadcastReceiver.__new__(receiver_mod.NCCLWeightBroadcastReceiver)
    receiver.communicator = ReceiverComm(link)
    received = list(receiver.receive_state_dict())
    assert not link.frames
    expected = model.state_dict()
    assert sorted(key for key, _ in received) == sorted(expected)
    for key, tensor in received:
        assert same(tensor, expected[key]), key


def test_dtensors_travel_at_transfer_dtype_like_filesystem_export(free_port):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{free_port}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        weight = torch.randn(4, 3)
        out = sender_mod.resolve_dtensors(
            Tiny(), {"w": distribute_tensor(weight, mesh, [Shard(0)]), "buf": torch.ones(2)}, torch.bfloat16
        )
        assert not isinstance(out["w"], DTensor)
        assert same(out["w"], weight.to(torch.bfloat16)) and same(out["buf"], torch.ones(2))
    finally:
        dist.destroy_process_group()


def test_unique_id_rendezvous_exchanges_raw_bytes(free_port):
    from vllm.distributed.device_communicators.pynccl_wrapper import ncclUniqueId
    from vllm.distributed.utils import StatelessProcessGroup

    uid = ncclUniqueId()
    for i in range(len(uid.internal)):
        uid.internal[i] = (i * 7 + 3) % 256 - 128
    results = {}

    def run(rank):
        try:
            store = StatelessProcessGroup.create(
                host="127.0.0.1", port=free_port, rank=rank, world_size=2, store_timeout=30
            ).store
            results[f"store{rank}"] = store
            group = wire.UniqueIdProcessGroup(rank=rank, world_size=2, store=store)
            # vLLM 0.32 non-zero ranks pass an empty ncclUniqueId, not None.
            results[rank] = group.broadcast_obj(uid if rank == 0 else ncclUniqueId(), src=0)
        except BaseException as error:  # surfaced below
            results[rank] = error

    threads = [threading.Thread(target=run, args=(rank,), daemon=True) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not any(thread.is_alive() for thread in threads)
    assert results[0] is uid, results
    assert isinstance(results[1], ncclUniqueId) and bytes(results[1]) == bytes(uid), results
    assert results["store0"].get("nccl_unique_id/0") == bytes(uid)


def test_elastic_vllm_trainer_publishes_its_nccl_build_in_the_epoch_store(monkeypatch):
    from vllm.distributed.device_communicators import pynccl
    from vllm.distributed.device_communicators.pynccl_wrapper import ncclUniqueId

    from prime_rl.utils import nccl_compat
    from prime_rl.utils.elastic_execution.transfer import form_communicator

    store = torch.distributed.HashStore()
    epoch_store = torch.distributed.PrefixStore("serving-epoch/", store)
    epoch_store.add("arrived/1", 1)
    uid = ncclUniqueId()

    def construct(group, device):
        group.broadcast_obj(uid, src=0)
        return group

    monkeypatch.setattr(pynccl, "PyNcclCommunicator", construct)
    monkeypatch.setattr(nccl_compat, "local_nccl_version", lambda library: "2.32.3")
    group = form_communicator(store, "serving-epoch", 0, 2, "cpu", timeout=2)
    assert group.rank == 0 and group.world_size == 2
    assert epoch_store.get(nccl_compat.NCCL_VERSION_KEY) == b"2.32.3"
    assert epoch_store.get("nccl_unique_id/0") == bytes(uid)


# Shared fp32 serving rule: the FS fallback, the FS cooperative gather and NCCL deliver identical bytes.


class Fp32Tiny(torch.nn.Module):
    """Two sharded layers. The rule claims each A_log (as upstream's SSM rules do) and a plain bf16 buffer."""

    @classmethod
    def keep_in_fp32_for_weight_transfer(cls, name):
        return name.endswith(("mixer.A_log", "mixer.claimed"))

    def __init__(self, mesh):
        from torch.distributed.tensor import Shard, distribute_tensor

        super().__init__()
        self.config = types.SimpleNamespace()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(5, 4)
        self.model.layers = torch.nn.ModuleList()
        for i in range(2):
            mixer = torch.nn.Module()
            # 1 + 2**-10 and -3 - 2**-9 (and their doubles) round away in bf16; 2.0 and 0.5 are exact in both.
            mixer.A_log = torch.nn.Parameter(torch.tensor([1 + 2**-10, -3 - 2**-9, 2.0, 0.5]) * (i + 1))
            mixer.weight = torch.nn.Parameter(torch.randn(4, 3))
            mixer.register_buffer("claimed", torch.tensor([1.5, -0.25], dtype=torch.bfloat16))  # plain: never cast
            mixer.register_buffer("stat", torch.tensor([1 + 2**-10]))  # plain fp32: never downcast
            layer = torch.nn.Module()
            layer.mixer = mixer
            self.model.layers.append(layer)
        self.lm_head = torch.nn.Linear(4, 5, bias=False)
        for module in list(self.modules()):
            for name, param in list(module.named_parameters(recurse=False)):
                sharded = distribute_tensor(param.detach(), mesh, [Shard(0)])
                module.register_parameter(name, torch.nn.Parameter(sharded))


@pytest.fixture
def gloo_mesh(free_port):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{free_port}", rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def full_state(model):
    from torch.distributed.tensor import DTensor

    return {
        key: (value.full_tensor() if isinstance(value, DTensor) else value).clone()
        for key, value in model.state_dict().items()
    }


def nccl_export(model, monkeypatch):
    monkeypatch.setattr(sender_mod, "get_layer_prefix", lambda config: PREFIX)
    monkeypatch.setattr(
        sender_mod, "preprocess_layer_checkpoint", lambda model, state_dict, layer_idx, **kwargs: state_dict
    )
    link = Link()
    make_sender(link).broadcast_weights(model, step=1)
    assert link.frames[0].item() == 3  # two layers and the non-layer weights, found under canonical names
    receiver = receiver_mod.NCCLWeightBroadcastReceiver.__new__(receiver_mod.NCCLWeightBroadcastReceiver)
    receiver.communicator = ReceiverComm(link)
    received = dict(receiver.receive_state_dict())
    assert not link.frames
    return received


@pytest.mark.parametrize("compiled", [False, True])
def test_serving_exports_agree_on_fp32_rule(monkeypatch, gloo_mesh, compiled):
    from prime_rl.trainer.rl.broadcast import cooperative
    from prime_rl.trainer.weights import gather_weights_on_master

    model = Fp32Tiny(gloo_mesh)
    params = {name for name, _ in model.named_parameters()}
    expected = {}
    for name, value in full_state(model).items():
        if name.endswith("mixer.A_log"):
            assert not torch.equal(value.to(torch.bfloat16).float(), value)  # bf16 would round these
            expected[name] = value
        else:
            expected[name] = value.to(torch.bfloat16) if name in params else value
    if compiled:
        # A compiled layer inside a compiled decoder: keys read model._orig_mod.layers.1._orig_mod.mixer.A_log.
        model.model.layers[1] = torch.compile(model.model.layers[1])
        model.model = torch.compile(model.model)
        assert any("_orig_mod" in key for key in model.state_dict())

    names = {key: cooperative.resolve_fqn(model, key) for key in model.state_dict()}
    owned, error = cooperative.gather_owned_weights(
        model, cooperative.ExportPlan(dict.fromkeys(names.values(), 0), names, False)
    )
    assert error is None
    exports = {
        "filesystem fallback": gather_weights_on_master(model, is_master=True, for_serving=True),
        "filesystem cooperative": owned,
        "nccl": nccl_export(model, monkeypatch),
    }
    for path, state in exports.items():
        assert state.keys() == expected.keys(), path
        for name, value in state.items():
            assert same(value, expected[name]), (path, name)


def test_checkpoint_gathers_ignore_the_serving_rule(gloo_mesh):
    from prime_rl.trainer.weights import gather_weights_on_master

    model = Fp32Tiny(gloo_mesh)
    source = full_state(model)
    a_log = "model.layers.0.mixer.A_log"
    assert same(gather_weights_on_master(model, is_master=True)[a_log], source[a_log].to(torch.bfloat16))
    for for_serving in (False, True):
        native = gather_weights_on_master(model, is_master=True, dtype=None, for_serving=for_serving)
        assert native.keys() == source.keys()
        assert all(same(native[key], source[key]) for key in source), for_serving


class PrimeTiny(Tiny):
    """Dense layers 0 and 1 and an MoE layer 2: only the full key set shows the prime format."""

    def __init__(self):
        super().__init__()
        self.model.layers[2].mlp = torch.nn.Module()
        self.model.layers[2].mlp.experts = torch.nn.Module()
        self.model.layers[2].mlp.experts.w1 = torch.nn.Parameter(torch.zeros(2, 4, 4))
        self.converted = []

    @classmethod
    def is_prime_state_dict(cls, state_dict):
        return any("mlp.experts.w1" in key for key in state_dict)

    def convert_layer_to_hf(self, state_dict, layer_idx):
        self.converted.append(layer_idx)
        return state_dict


def test_prime_model_dense_layers_are_never_reverse_converted(monkeypatch):
    import transformers.core_model_loading as loading

    def refuse(model, state_dict):
        raise AssertionError(f"HF reverse conversion applied to a prime model: {sorted(state_dict)}")

    monkeypatch.setattr(loading, "revert_weight_conversion", refuse)
    monkeypatch.setattr(sender_mod, "PreTrainedModelPrimeRL", PrimeTiny)
    monkeypatch.setattr(sender_mod, "get_layer_prefix", lambda config: PREFIX)
    model = PrimeTiny()
    make_sender(Link()).broadcast_weights(model, step=1)
    assert model.converted == [-1, 0, 1, 2]


_MODELS = "prime_rl.trainer.models."
_QWEN = _MODELS + "qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM"
_NEMOTRON = _MODELS + "nemotron_h.modeling_nemotron_h.NemotronHPreTrainedModel"
_QL = "model.language_model.layers.3."


@pytest.mark.parametrize(
    ("model_class", "layer_idx", "claimed", "unclaimed"),
    [
        pytest.param(
            _QWEN,
            3,
            {_QL + "linear_attn.A_log": _QL + "linear_attn.A_log"},
            [_QL + "linear_attn.dt_bias", _QL + "linear_attn.norm.weight"],
            id="qwen3_5_moe",
        ),
        pytest.param(
            _MODELS + "glm4_moe.modeling_glm4_moe.Glm4MoePreTrainedModel",
            1,
            {"model.layers.1.mlp.expert_bias": "model.layers.1.mlp.gate.e_score_correction_bias"},
            ["model.layers.1.input_layernorm.weight"],
            id="glm4_moe",
        ),
        pytest.param(
            _MODELS + "glm_moe_dsa.modeling_glm_moe_dsa.GlmMoeDsaPreTrainedModel",
            1,
            {"model.layers.1.mlp.expert_bias": "model.layers.1.mlp.gate.e_score_correction_bias"},
            ["model.layers.1.input_layernorm.weight"],
            id="glm_moe_dsa",
        ),
        pytest.param(
            _NEMOTRON,
            2,
            {
                "model.layers.2.mamba.A_log": "backbone.layers.2.mixer.A_log",
                "model.layers.2.mamba.D": "backbone.layers.2.mixer.D",
            },
            ["model.layers.2.mamba.dt_bias", "model.layers.2.norm.weight"],
            id="nemotron_h-mamba",
        ),
        pytest.param(
            _NEMOTRON,
            5,
            {
                "model.layers.5.mlp.router.e_score_correction_bias": "backbone.layers.5.mixer.gate.e_score_correction_bias"
            },
            ["model.layers.5.mlp.router.gate", "model.layers.5.mlp.experts.w1", "model.layers.5.mlp.experts.w2"],
            id="nemotron_h-moe",
        ),
    ],
)
def test_fork_fp32_rules_name_the_served_fp32_weights(model_class, layer_idx, claimed, unclaimed):
    import importlib

    module, name = model_class.rsplit(".", 1)
    cls = getattr(importlib.import_module(module), name)
    assert all(cls.keep_in_fp32_for_weight_transfer(key) for key in claimed)
    assert not any(cls.keep_in_fp32_for_weight_transfer(key) for key in unclaimed)
    state = {key: torch.zeros(2, 3, 3) for key in [*claimed, *unclaimed]}
    tensors = {key: state[key] for key in claimed}
    converted = cls.convert_layer_to_hf(state, layer_idx)
    for key, served in claimed.items():
        assert [hf for hf, value in converted.items() if value is tensors[key]] == [served], key


# Framing boundary and send-failure draining: the stock vLLM path never pins; a send failure keeps every rank gathering.


def test_framing_boundary_pins_only_for_opted_in_communicators(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *args, **kwargs: calls.append("pin") or self)
    monkeypatch.setattr(
        torch.Tensor, "cuda", lambda self, *args, **kwargs: calls.append(("cuda", kwargs.get("non_blocking"))) or self
    )
    host = torch.tensor([7])
    assert REAL_TO_DEVICE(host, SenderComm(Link())) is host
    assert calls == [("cuda", None)]  # stock vLLM path: one pageable .cuda(), no pinned host allocation
    calls.clear()
    assert REAL_TO_DEVICE(host, types.SimpleNamespace(pinned_framing=True)) is host
    assert calls == ["pin", ("cuda", True)]


def test_fixed_sglang_sender_aborts_and_drains_a_lost_peer(monkeypatch):
    from prime_rl.utils.policy_nccl import PolicyCommunicator

    abort = threading.Event()
    comm = object.__new__(PolicyCommunicator)
    comm.payload_timeout, comm.abort_grace = 0.04, 1.0
    comm.broadcast = lambda tensor, src: None
    comm.destroy = abort.set
    sender = make_sender(Link())
    sender.communicator = comm

    class Pending:
        def record(self):
            pass

        def query(self):
            return abort.is_set()

        def synchronize(self):
            assert abort.wait(2.0), "fixed sender blocked without aborting its lost peer"

    def send(model, guard, **kwargs):
        assert guard.pinned_framing
        guard.broadcast(torch.tensor([5]), 0)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Event", Pending)
    monkeypatch.setattr(sender_mod, "stream_policy", send)
    with pytest.raises(TimeoutError, match="Fixed policy publication"):
        sender.broadcast_weights(None, step=2)
    assert abort.is_set()


def test_guard_starts_abort_when_the_first_native_enqueue_never_returns(monkeypatch):
    from prime_rl.trainer.rl.broadcast.guard import GuardedPolicySend

    abort_started = threading.Event()

    def blocked_send(tensor, src):
        assert abort_started.wait(2.0), "a blocked first submission has no CUDA event to time out"

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda: types.SimpleNamespace(record=lambda: None, query=lambda: True, synchronize=lambda: None),
    )
    guard = GuardedPolicySend(types.SimpleNamespace(broadcast=blocked_send), 0.04, 1.0)
    monkeypatch.setattr(guard, "abort", lambda reason: abort_started.set())
    with guard:
        guard.broadcast(torch.tensor([5]), src=0)
    assert abort_started.is_set()


class FailingComm(SenderComm):
    def __init__(self, link, fail_at):
        super().__init__(link)
        self.fail_at, self.calls = fail_at, 0

    def broadcast(self, tensor, src):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("peer lost")
        super().broadcast(tensor, src)


def test_send_failure_keeps_gathering_like_peer_ranks(monkeypatch):
    monkeypatch.setattr(sender_mod, "get_layer_prefix", lambda config: PREFIX)
    monkeypatch.setattr(
        sender_mod, "preprocess_layer_checkpoint", lambda model, state_dict, layer_idx, **kwargs: state_dict
    )
    gathered = []
    resolve = sender_mod.resolve_dtensors

    def counting(model, state_dict, *args, **kwargs):
        gathered.append(sorted(state_dict))
        return resolve(model, state_dict, *args, **kwargs)

    monkeypatch.setattr(sender_mod, "resolve_dtensors", counting)
    model = Tiny()
    assert sender_mod.stream_policy(model, None, dtype=torch.bfloat16) is None  # a non-master rank
    peer = list(gathered)
    gathered.clear()
    assert len(peer) == 4
    link = Link()
    comm = FailingComm(link, fail_at=4)  # count, layer -1's size and bytes, then its first data bucket
    error = sender_mod.stream_policy(model, comm, dtype=torch.bfloat16)
    assert isinstance(error, RuntimeError) and str(error) == "peer lost"
    assert gathered == peer  # the failed sender still joined every layer gather its peers ran
    assert comm.calls == 4 and len(link.frames) == 3  # nothing enqueued after the failure
    gathered.clear()
    sender = make_sender(Link())
    sender.communicator = FailingComm(Link(), fail_at=2)
    with pytest.raises(RuntimeError, match="peer lost"):
        sender.broadcast_weights(model, step=1)
    assert gathered == peer  # the fixed sender raises only after the full stream


def test_cross_layer_hf_conversion_uses_the_complete_policy(monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM, core_model_loading

    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
    )
    names = [f"model.layers.{idx}.input_layernorm.weight" for idx in range(2)]

    def merge_layers(model, weights):
        state = dict(weights)
        state["merged_layernorms"] = torch.stack([state.pop(k) for k in names])
        return state

    monkeypatch.setattr(sender_mod, "hf_conversion_only_renames", lambda _: False)
    monkeypatch.setattr(core_model_loading, "revert_weight_conversion", merge_layers)
    expected = merge_layers(model, model.state_dict())
    link = Link()
    make_sender(link).broadcast_weights(model, step=1)
    receiver = receiver_mod.NCCLWeightBroadcastReceiver.__new__(receiver_mod.NCCLWeightBroadcastReceiver)
    receiver.communicator = ReceiverComm(link)
    received = list(receiver.receive_state_dict())
    assert len(received) == len(expected) and not link.frames
    assert all(same(value, expected[name]) for name, value in received)


def _small_registry_config(cls):
    # Keep the model's layer types, routing, checkpoint names and sharing. Reduce only the sizes.
    values = dict(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        max_position_embeddings=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_local_experts=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        top_k=2,
        num_shared_experts=1,
        n_shared_experts=1,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        first_k_dense_replace=1,
        num_dense_layers=1,
        n_group=1,
        topk_group=1,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        index_n_heads=2,
        index_head_dim=64,
        index_topk=8,
        index_topk_pattern=None,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        mamba_expand=2,
        mamba_num_heads=8,
        mamba_head_dim=32,
        ssm_state_size=32,
        mamba_n_groups=1,
        mamba_chunk_size=32,
        layers_block_type=["mamba", "moe", "attention"],
        rotary_dim=16,
        tie_word_embeddings=True,
        pad_token_id=0,
    )
    defaults = cls()
    args = {key: value for key, value in values.items() if key in vars(defaults) or key in cls.attribute_map}
    if cls.model_type == "nemotron_h":
        args.update(mamba_expand=2, mamba_n_groups=1, mamba_num_heads=8, mamba_head_dim=32)
    if cls.model_type.startswith("qwen3_5"):
        args["layer_types"] = ["linear_attention", "full_attention", "linear_attention"]
    args["pad_token_id"] = 0
    cfg = cls(**args)
    cfg._attn_implementation = "eager" if cls.model_type == "gpt_oss" else "sdpa"
    return cfg


def _tiny_composite(cls, tied):
    outer = cls()
    text = _small_registry_config(type(outer.text_config)).to_dict()
    text["tie_word_embeddings"] = tied
    vision = dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=text["hidden_size"])
    return cls(text_config=text, vision_config=vision, tie_word_embeddings=tied)


REGISTRY_CASES = [(cls.model_type, cls, model) for cls, model in _CUSTOM_CAUSAL_LM_MAPPING._extra_content.items()]
REGISTRY_CASES += [(name, type(AutoConfig.for_model(name)), model) for name, model in _CUSTOM_VLM_MAPPING.items()]
REGISTRY_CASES += [(f"dense-composite-{tied}", Qwen3_5Config, AutoModelForImageTextToText) for tied in (False, True)]


@pytest.mark.parametrize("label,cfg_cls,model_cls", REGISTRY_CASES, ids=[case[0] for case in REGISTRY_CASES])
def test_registered_model_exports(label, cfg_cls, model_cls, gloo_mesh, cpu_boundary):
    torch.manual_seed(193)
    cfg = (
        _tiny_composite(cfg_cls, label != "dense-composite-False")
        if label in _CUSTOM_VLM_MAPPING or cfg_cls is Qwen3_5Config
        else _small_registry_config(cfg_cls)
    )
    if model_cls is AutoModelForImageTextToText:
        model = model_cls.from_config(cfg, attn_implementation="eager")
    else:
        model = model_cls(cfg)
    # Give each weight a distinct pattern, preserving ties; use FSDP-like DTensors for all parameters.
    shared = {}
    for parent in model.modules():
        for name, param in list(parent.named_parameters(recurse=False)):
            if id(param) not in shared:
                data = torch.randn_like(param) if param.is_floating_point() else param.detach()
                placement = Shard(0) if data.ndim and data.shape[0] else Replicate()
                shared[id(param)] = nn.Parameter(distribute_tensor(data, gloo_mesh, [placement]), requires_grad=False)
            parent._parameters[name] = shared[id(param)]

    state = gather_weights_on_master(model, is_master=True, for_serving=True)
    reference = checkpoint_state_dict(
        model, state, isinstance(model, PreTrainedModelPrimeRL) and model.is_prime_state_dict(state)
    )
    link = Link()
    error = sender_mod.stream_policy(model, SenderComm(link), dtype=torch.bfloat16)
    assert error is None
    receiver = receiver_mod.NCCLWeightBroadcastReceiver.__new__(receiver_mod.NCCLWeightBroadcastReceiver)
    receiver.communicator = ReceiverComm(link)
    items = list(receiver.receive_state_dict())
    assert not link.frames
    assert len(items) == len(reference)
    assert {key for key, _ in items} == reference.keys()
    for key, value in items:
        assert same(value, reference[key]), key
        if key.endswith(".linear_attn.A_log"):
            assert value.dtype == torch.float32
