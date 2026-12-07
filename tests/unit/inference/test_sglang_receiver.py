"""CPU tests for prime_rl.inference.sglang.receiver (run inside the SGLang image)."""

import collections
import json
import os
import threading
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from torch import nn

receiver = pytest.importorskip("prime_rl.inference.sglang.receiver")

from prime_rl.utils.weight_wire import decode_tensor_metadata, encode_tensor_metadata, iter_tensor_buckets  # noqa: E402

BF16 = torch.bfloat16
FP32 = torch.float32
HIDDEN, Q_ROWS, KV_ROWS, INTER, VOCAB, HEADS = 4, 4, 2, 6, 10, 2


def test_lost_epoch_listener_stops_its_supervised_rank(monkeypatch):
    from prime_rl.inference.sglang import elastic_receiver

    exits = []
    monkeypatch.setattr(elastic_receiver.os, "_exit", exits.append)
    store = torch.distributed.HashStore()
    store.set("join/1", "unreadable")
    elastic_receiver.RankTransfers(None, 0, 1, "cpu", store).listen()
    assert exits == [1]


def test_elastic_rank_prepares_without_cuda_and_activates_at_the_scheduler_boundary(monkeypatch):
    from prime_rl.inference.sglang import elastic_receiver

    release = threading.Event()
    entered = [threading.Event(), threading.Event()]
    store = torch.distributed.HashStore()
    rank = elastic_receiver.RankTransfers(None, 0, 1, "cpu", store)
    calls = []

    def prepare(descriptor, *_args, **_kwargs):
        index = int(descriptor["namespace"])
        if index < 2:
            entered[index].set()
            assert release.wait(5)

        def activate(*, timeout):
            assert timeout > 0
            calls.append(("activate", index))
            return SimpleNamespace(close=lambda: calls.append(("close", index)))

        return SimpleNamespace(activate=activate)

    def request(index):
        return {
            "unit_uid": "unit",
            "descriptor": {
                "namespace": str(index),
                "members": [{"unit_uid": "unit", "ranks": 1, "rank_offset": 3}],
                "formation_timeout": 4,
                "deadline": time.time() + 5,
            },
        }

    monkeypatch.setattr(receiver, "prepare_join", prepare)
    monkeypatch.setattr(elastic_receiver, "_rank_transfers", rank)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(("drain", device)))
    try:
        for index in range(2):
            rank.start_join(request(index), index + 1)
            assert entered[index].wait(2)
        rank.start_join(request(2), 3)
        assert "pending" in json.loads(store.get("prepared/3/0"))["error"]
    finally:
        release.set()
    store.wait(["prepared/1/0", "prepared/2/0"], timedelta(seconds=4))
    assert not rank._prepared and not calls

    for number in (4, 5):
        rank.start_join(request(number), number)
        store.wait([f"prepared/{number}/0"], timedelta(seconds=4))
        assert json.loads(store.get(f"prepared/{number}/0")) == {"rank": 4}
        accepted = iter((True, number == 4, True))

        def vote(error):
            assert error is None
            return SimpleNamespace(success=next(accepted))

        elastic_receiver.activate(number, vote)
    assert rank._namespace == "4"  # A dissenting TP peer keeps the previous communicator installed.
    assert calls == [("drain", "cpu"), ("activate", 4), ("drain", "cpu"), ("activate", 5), ("close", 5)]

    rank.start_join(request(6), 6)
    store.wait(["prepared/6/0"], timedelta(seconds=4))
    acknowledgements = []

    def accept(error):
        assert error is None
        acknowledgements.append(calls[-1])
        return SimpleNamespace(success=True)

    elastic_receiver.activate(6, accept)
    assert acknowledgements == [("drain", "cpu"), ("activate", 6), ("close", 4)]
    assert rank._namespace == "6"


# ---------------------------------------------------------------------------
# Wire helpers
# ---------------------------------------------------------------------------


class ScriptedComm:
    """Stands in for PyNcclCommunicator: replays trainer frames and checks each receive matches."""

    def __init__(self, frames=()):
        self.frames = collections.deque(frames)
        self.device = torch.device("cpu")
        self.disabled = True  # SGLang leaves a new communicator disabled
        self.calls = []

    def broadcast(self, tensor, src):
        assert src == 0
        assert not self.disabled, "a disabled SGLang communicator would silently skip this broadcast"
        frame = self.frames.popleft()
        assert (frame.dtype, frame.numel()) == (tensor.dtype, tensor.numel())
        tensor.copy_(frame.reshape(tensor.shape))
        self.calls.append((tensor.dtype, tensor.numel()))


def trainer_frames(state_dicts):
    """Frames in the order the trainer broadcasts them under the existing wire contract."""
    frames = [torch.tensor([len(state_dicts)], dtype=torch.long)]
    for state_dict in state_dicts:
        metadata = {}
        for key, tensor in state_dict.items():
            metadata.setdefault(tensor.dtype, []).append((key, tensor.shape, tensor.numel()))
        encoded = encode_tensor_metadata(metadata)
        frames.append(torch.tensor([len(encoded)], dtype=torch.long))
        frames.append(torch.tensor(list(encoded), dtype=torch.uint8))
        for dtype, infos in metadata.items():
            for bucket in iter_tensor_buckets(infos, dtype):
                flat = torch.cat([state_dict[key].reshape(-1) for key, _, _ in bucket])
                if flat.numel():
                    frames.append(flat)
    return frames


def legacy_receive(comm):
    """The vLLM receiver loop from pv-receiver.py without vLLM, for wire-equivalence checks."""
    count = torch.tensor([10], dtype=torch.long).to(comm.device)
    comm.broadcast(count, src=0)
    for _ in range(int(count.item())):
        size_tensor = torch.tensor([10], dtype=torch.long).to(comm.device)
        comm.broadcast(size_tensor, src=0)
        state_tensor = torch.empty(int(size_tensor.item()), dtype=torch.uint8).to(comm.device)
        comm.broadcast(state_tensor, src=0)
        metadata = decode_tensor_metadata(bytes(state_tensor.cpu().numpy()))
        for dtype, infos in metadata.items():
            for bucket in iter_tensor_buckets(infos, dtype):
                total = sum(numel for _, _, numel in bucket)
                concatenated = torch.empty(total, dtype=dtype, device=comm.device)
                if total:
                    comm.broadcast(concatenated, src=0)
                offset = 0
                for key, shape, numel in bucket:
                    yield key, concatenated[offset : offset + numel].view(shape)
                    offset += numel


# ---------------------------------------------------------------------------
# Tiny Qwen3.5 stand-in
# ---------------------------------------------------------------------------


def _param(*shape, dtype=BF16):
    return nn.Parameter(torch.zeros(*shape, dtype=dtype), requires_grad=False)


def _holder(**attributes):
    module = nn.Module()
    for name, value in attributes.items():
        setattr(module, name, value)
    return module


STACKED = [
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
]
SHARD_ROWS = {
    "q": (0, Q_ROWS),
    "k": (Q_ROWS, Q_ROWS + KV_ROWS),
    "v": (Q_ROWS + KV_ROWS, Q_ROWS + 2 * KV_ROWS),
    0: (0, INTER),
    1: (INTER, 2 * INTER),
}


class Qwen3_5ForConditionalGeneration(nn.Module):
    """Follows the native Qwen3.5 loader's name mapping, return value and tied-head behaviour."""

    def __init__(self, tie=True, write_tied_head=True):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=tie)
        self.write_tied_head = write_tied_head
        layer = _holder(
            qkv_proj=_holder(weight=_param(Q_ROWS + 2 * KV_ROWS, HIDDEN)),
            mlp=_holder(
                gate_up_proj=_holder(weight=_param(2 * INTER, HIDDEN)),
                down_proj=_holder(weight=_param(HIDDEN, INTER)),
            ),
            linear_attn=_holder(A_log=_param(HEADS, dtype=FP32)),
        )
        self.model = _holder(
            embed_tokens=_holder(weight=_param(VOCAB, HIDDEN)),
            layers=nn.ModuleList([layer]),
            norm=_holder(weight=_param(HIDDEN)),
        )
        self.lm_head = _holder(weight=_param(VOCAB, HIDDEN))

    def load_weights(self, weights):
        params = dict(self.named_parameters(remove_duplicate=False))
        loaded = set()
        for name, weight in weights:
            if "mtp" in name:
                continue
            name = name.replace(".self_attn", "")
            if self.config.tie_word_embeddings and self.write_tied_head and name == "model.embed_tokens.weight":
                params["lm_head.weight"].copy_(weight)
            for param_name, shard_name, shard_id in STACKED:
                if shard_name in name:
                    name = name.replace(shard_name, param_name)
                    if name in params:
                        start, end = SHARD_ROWS[shard_id]
                        params[name][start:end].copy_(weight)
                        loaded.add(name)
                    break
            else:
                if name in params:
                    params[name].copy_(weight)
                    loaded.add(name)
        return loaded


class Qwen3_5ForCausalLM(Qwen3_5ForConditionalGeneration):
    pass


class Qwen3_5MoeForCausalLM(Qwen3_5ForConditionalGeneration):
    pass


def checkpoint(seed):
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape, dtype=BF16):
        return torch.randn(*shape, generator=generator).to(dtype)

    return {
        "model.embed_tokens.weight": rand(VOCAB, HIDDEN),
        "model.norm.weight": rand(HIDDEN),
        "model.layers.0.self_attn.q_proj.weight": rand(Q_ROWS, HIDDEN),
        "model.layers.0.self_attn.k_proj.weight": rand(KV_ROWS, HIDDEN),
        "model.layers.0.self_attn.v_proj.weight": rand(KV_ROWS, HIDDEN),
        "model.layers.0.mlp.gate_proj.weight": rand(INTER, HIDDEN),
        "model.layers.0.mlp.up_proj.weight": rand(INTER, HIDDEN),
        "model.layers.0.mlp.down_proj.weight": rand(HIDDEN, INTER),
        "model.layers.0.linear_attn.A_log": rand(HEADS, dtype=FP32),
    }


def blocks(ckpt):
    """Split like the trainer: non-layer tensors, then one state dict per layer."""
    return [
        {key: value for key, value in ckpt.items() if ".layers." not in key},
        {key: value for key, value in ckpt.items() if ".layers." in key},
    ]


def assert_resident(model, ckpt):
    params = dict(model.named_parameters())
    layer = "model.layers.0."
    expected = {
        "model.embed_tokens.weight": ckpt["model.embed_tokens.weight"],
        "lm_head.weight": ckpt.get("lm_head.weight", ckpt["model.embed_tokens.weight"]),
        "model.norm.weight": ckpt["model.norm.weight"],
        layer + "qkv_proj.weight": torch.cat([ckpt[layer + f"self_attn.{s}_proj.weight"] for s in "qkv"]),
        layer + "mlp.gate_up_proj.weight": torch.cat(
            [ckpt[layer + "mlp.gate_proj.weight"], ckpt[layer + "mlp.up_proj.weight"]]
        ),
        layer + "mlp.down_proj.weight": ckpt[layer + "mlp.down_proj.weight"],
        layer + "linear_attn.A_log": ckpt[layer + "linear_attn.A_log"],
    }
    for name, value in expected.items():
        assert torch.equal(params[name], value), name
    assert params[layer + "linear_attn.A_log"].dtype == FP32


def write_group_file(path, **overrides):
    data = {"host": "127.0.0.1", "port": 29501, "rank_offset": 0, "inference_world_size": 1, "timeout": 30, "tp": 1}
    data.update(overrides)
    path.write_text(json.dumps(data))
    os.chmod(path, 0o600)
    return path


@pytest.fixture(autouse=True)
def fresh_receiver():
    receiver._reset_for_tests()
    yield
    receiver._reset_for_tests()


@pytest.fixture
def start(monkeypatch, tmp_path):
    """Initialize the receiver against a scripted communicator instead of a real NCCL group."""

    def _start(model, comm=None, tp_rank=0, tp_size=1, payload=(), **group):
        comm = comm if comm is not None else ScriptedComm()
        joined = {}

        def fake_create(config, rank, device):
            joined.update(config=config, rank=rank, device=device)
            return comm, None

        group = {"tp": tp_size, "inference_world_size": tp_size, **group}
        monkeypatch.setenv(receiver.GROUP_FILE_ENV, str(write_group_file(tmp_path / "group.json", **group)))
        monkeypatch.setattr(receiver, "_tp_rank_and_size", lambda: (tp_rank, tp_size))
        monkeypatch.setattr(receiver, "_local_device", lambda: torch.device("cpu"))
        monkeypatch.setattr(receiver, "create_receiver_communicator", fake_create)
        receiver.initialize(model, list(payload))
        return comm, joined

    return _start


def assert_poisoned(model):
    with pytest.raises(receiver.ReceiverError, match="unusable"):
        receiver.apply(model, [])


# ---------------------------------------------------------------------------
# Wire format
# ---------------------------------------------------------------------------


def test_stream_is_wire_identical_to_legacy_receiver():
    state_dicts = blocks(checkpoint(0)) + [{}]
    legacy_comm = ScriptedComm(trainer_frames(state_dicts))
    legacy_comm.disabled = False
    legacy = [(key, tensor.clone()) for key, tensor in legacy_receive(legacy_comm)]

    comm = ScriptedComm(trainer_frames(state_dicts))
    with receiver.nccl_enabled(comm):
        received = [(key, tensor.clone()) for bucket in receiver.receive_weight_buckets(comm) for key, tensor in bucket]

    assert comm.calls == legacy_comm.calls
    assert not comm.frames and not legacy_comm.frames
    assert [key for key, _ in received] == [key for key, _ in legacy]
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(received, legacy))
    assert comm.disabled


def test_disabled_communicator_is_never_silently_skipped():
    comm = ScriptedComm([torch.tensor([0])])
    with pytest.raises(receiver.ReceiverError, match="disabled"):
        receiver._receive_int64(comm)


class DictStore:
    def __init__(self, data):
        self.data = data

    def get(self, key):
        return self.data[key]

    def check(self, keys):
        return all(key in self.data for key in keys)


def test_unique_id_group_reads_raw_bytes(monkeypatch):
    monkeypatch.setattr(receiver, "local_nccl_version", lambda _: "2.32.3")
    raw = bytes(range(128))
    group = receiver.UniqueIdReceiverGroup(
        rank=1, world_size=2, store=DictStore({"nccl_unique_id/0": raw, receiver.NCCL_VERSION_KEY: b"2.32.3"})
    )
    assert bytes(group.broadcast_obj(None, src=0)) == raw
    with pytest.raises(NotImplementedError):
        group.recv_obj(0)


def test_unique_id_group_rejects_wrong_length():
    group = receiver.UniqueIdReceiverGroup(rank=1, world_size=2, store=DictStore({"nccl_unique_id/0": b"x" * 127}))
    with pytest.raises(receiver.WireError):
        group.broadcast_obj(None, src=0)


# ---------------------------------------------------------------------------
# Group file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"tp": 3}, "exceeds"),
        ({"port": True}, "port"),
        ({"timeout": 0}, "timeout"),
        ({"rank_offset": 1}, "exceeds"),
        ({"extra": 1}, "unexpected"),
        ({"host": ""}, "host"),
    ],
)
def test_group_file_rejects_invalid_fields(tmp_path, overrides, match):
    path = write_group_file(tmp_path / "group.json", **overrides)
    with pytest.raises(receiver.ReceiverError, match=match):
        receiver.read_group_config(str(path))


def test_group_file_must_be_private(tmp_path):
    path = write_group_file(tmp_path / "group.json")
    os.chmod(path, 0o644)
    with pytest.raises(receiver.ReceiverError, match="private"):
        receiver.read_group_config(str(path))


def test_group_file_rejects_symlink_relative_and_unset(tmp_path, monkeypatch):
    link = tmp_path / "link.json"
    os.symlink(write_group_file(tmp_path / "group.json"), link)
    with pytest.raises(receiver.ReceiverError, match="cannot open"):
        receiver.read_group_config(str(link))
    with pytest.raises(receiver.ReceiverError, match="absolute"):
        receiver.read_group_config("group.json")
    monkeypatch.delenv(receiver.GROUP_FILE_ENV, raising=False)
    with pytest.raises(receiver.ReceiverError, match="not set"):
        receiver.read_group_config()


# ---------------------------------------------------------------------------
# initialize
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_rank", range(8))
def test_initialize_maps_tp_rank_into_trainer_group(start, tp_rank):
    model = Qwen3_5ForConditionalGeneration()
    comm, joined = start(model, tp_rank=tp_rank, tp_size=8, rank_offset=8, inference_world_size=16)
    assert joined["rank"] == 9 + tp_rank
    assert joined["config"].nccl_world_size == 17
    ckpt = checkpoint(8)
    comm.frames.extend(trainer_frames(blocks(ckpt)))
    receiver.apply(model, [])
    assert not comm.frames
    assert_resident(model, ckpt)


def test_initialize_rejects_tp_mismatch_and_poisons(start):
    model = Qwen3_5ForConditionalGeneration()
    with pytest.raises(receiver.PolicyError, match="TP size"):
        start(model, tp_size=2, tp=1)
    with pytest.raises(receiver.ReceiverError, match="unusable"):
        receiver.initialize(model, [])


def test_initialize_rejects_http_tensors(start):
    with pytest.raises(receiver.PolicyError, match="takes no tensors"):
        start(Qwen3_5ForConditionalGeneration(), payload=[("x", torch.zeros(1))])


@pytest.mark.parametrize("model_class", [Qwen3_5MoeForCausalLM, Qwen3_5ForCausalLM])
def test_initialize_rejects_unsupported_models(start, model_class):
    with pytest.raises(receiver.PolicyError, match="unsupported model"):
        start(model_class())


def test_initialize_rejects_unexpected_resident_dtype(start):
    model = Qwen3_5ForConditionalGeneration()
    model.model.norm.weight = _param(HIDDEN, dtype=torch.float16)
    with pytest.raises(receiver.PolicyError, match="resident dtypes"):
        start(model)


def test_initialize_only_once(start):
    model = Qwen3_5ForConditionalGeneration()
    start(model)
    with pytest.raises(receiver.ReceiverError, match="already initialized"):
        receiver.initialize(model, [])


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------


def test_apply_requires_initialize():
    with pytest.raises(receiver.ReceiverError, match="not initialized"):
        receiver.apply(Qwen3_5ForConditionalGeneration(), [])


def test_untied_head_must_be_sent(start):
    model = Qwen3_5ForConditionalGeneration(tie=False)
    comm, _ = start(model)
    ckpt = checkpoint(5)
    ckpt["lm_head.weight"] = torch.randn(VOCAB, HIDDEN).to(BF16)
    comm.frames.extend(trainer_frames(blocks(ckpt)))
    receiver.apply(model, [])
    assert_resident(model, ckpt)

    del ckpt["lm_head.weight"]
    comm.frames.extend(trainer_frames(blocks(ckpt)))
    with pytest.raises(receiver.PolicyError, match="did not cover"):
        receiver.apply(model, [])


def test_tied_head_must_match_embedding(start):
    model = Qwen3_5ForConditionalGeneration(write_tied_head=False)
    comm, _ = start(model)
    comm.frames.extend(trainer_frames(blocks(checkpoint(6))))
    with pytest.raises(receiver.PolicyError, match="tied"):
        receiver.apply(model, [])
    assert_poisoned(model)


def test_missing_fused_shard_fails_closed(start):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    ckpt = checkpoint(7)
    del ckpt["model.layers.0.self_attn.k_proj.weight"]
    comm.frames.extend(trainer_frames(blocks(ckpt)))
    with pytest.raises(receiver.PolicyError, match="k_proj"):
        receiver.apply(model, [])
    assert not comm.frames
    assert_poisoned(model)


def test_missing_plain_parameter_fails_closed(start):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    ckpt = checkpoint(8)
    del ckpt["model.layers.0.mlp.down_proj.weight"]
    comm.frames.extend(trainer_frames(blocks(ckpt)))
    with pytest.raises(receiver.PolicyError, match="did not cover"):
        receiver.apply(model, [])
    assert_poisoned(model)


def test_checkpoint_bf16_a_log_matches_native_cold_cast(start):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    state = checkpoint(9)
    key = "model.layers.0.linear_attn.A_log"
    state[key] = state[key].bfloat16()
    comm.frames.extend(trainer_frames(blocks(state)))
    receiver.apply(model, [])
    assert not comm.frames
    torch.testing.assert_close(model.model.layers[0].linear_attn.A_log, state[key].float(), rtol=0, atol=0)


def test_unaccepted_key_rejected_and_drained(start):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    ckpt = checkpoint(10)
    ckpt["model.layers.0.mystery.weight"] = torch.zeros(3, dtype=BF16)
    comm.frames.extend(trainer_frames(blocks(ckpt)))
    with pytest.raises(receiver.PolicyError, match="did not accept"):
        receiver.apply(model, [])
    assert not comm.frames


def test_out_of_policy_key_rejected(start):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    ckpt = checkpoint(11)
    ckpt["model.visual.blocks.0.weight"] = torch.zeros(3, dtype=BF16)
    comm.frames.extend(trainer_frames(blocks(ckpt)))
    with pytest.raises(receiver.PolicyError, match="did not accept"):
        receiver.apply(model, [])
    assert not comm.frames


def test_duplicate_key_rejected(start):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    ckpt = checkpoint(12)
    comm.frames.extend(trainer_frames(blocks(ckpt) + [{"model.norm.weight": ckpt["model.norm.weight"]}]))
    with pytest.raises(receiver.PolicyError, match="sent twice"):
        receiver.apply(model, [])
    assert not comm.frames


@pytest.mark.parametrize(
    "frames",
    [
        [torch.tensor([-1])],
        [torch.tensor([1]), torch.tensor([3]), torch.tensor(list(b"{x}"), dtype=torch.uint8)],
        [torch.tensor([1]), torch.tensor([receiver.MAX_METADATA_BYTES + 1])],
    ],
)
def test_malformed_stream_is_wire_error(start, frames):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    comm.frames.extend(frames)
    with pytest.raises(receiver.WireError):
        receiver.apply(model, [])
    assert comm.disabled
    assert_poisoned(model)


def test_apply_rejects_a_different_model_instance(start):
    model = Qwen3_5ForConditionalGeneration()
    start(model)
    with pytest.raises(receiver.PolicyError, match="different model"):
        receiver.apply(Qwen3_5ForConditionalGeneration(), [])
    assert_poisoned(model)


def test_grouped_updates_still_detect_a_silently_skipped_fused_shard(start):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    comm.frames.extend(trainer_frames(blocks(checkpoint(101))))
    receiver.apply(model, [])
    native_load = model.load_weights

    def skip_key(weights):
        rows = list(weights)
        return native_load([(k, t) for k, t in rows if ".k_proj." not in k])

    model.load_weights = skip_key
    comm.frames.extend(trainer_frames(blocks(checkpoint(102))))
    with pytest.raises(receiver.PolicyError, match="expected destinations"):
        receiver.apply(model, [])
    assert not comm.frames
    assert_poisoned(model)


def test_two_distinct_updates_preserve_weights_and_allow_calibrated_batching(start):
    model = Qwen3_5ForConditionalGeneration()
    comm, _ = start(model)
    original = model.load_weights
    widths = []

    def count(weights):
        weights = list(weights)
        widths.append(len(weights))
        return original(weights)

    model.load_weights = count
    for seed in (8, 9):
        widths.clear()
        ckpt = checkpoint(seed)
        comm.frames.extend(trainer_frames(blocks(ckpt)))
        receiver.apply(model, [])
        assert not comm.frames
        assert comm.disabled
        assert_resident(model, ckpt)
        assert (max(widths) > 1) == (seed == 9)


@pytest.mark.parametrize("version", [None, b"", b"2.29.0"])
def test_receiver_rejects_missing_or_incompatible_trainer_nccl(version, monkeypatch):
    monkeypatch.setattr(receiver, "local_nccl_version", lambda _: "2.32.3")
    store = DictStore({} if version is None else {receiver.NCCL_VERSION_KEY: version})
    with pytest.raises(receiver.ReceiverError, match="NCCL"):
        receiver.check_trainer_nccl_version(store)
