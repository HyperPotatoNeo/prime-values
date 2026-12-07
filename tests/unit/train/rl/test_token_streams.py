"""Rank files written from TokenStream batches must equal those written from natively decoded lists."""

import copy
import random
import re
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import msgspec
import numpy as np
import pytest

from prime_rl.trainer import batch as packer
from prime_rl.transport import fast_batch_decode, filesystem, token_streams
from prime_rl.transport.provenance import encode_policy_versions
from prime_rl.transport.token_streams import (
    BOOL,
    FLOAT,
    INT,
    TokenStream,
    decode_stream_batch,
    encode_hook,
    position_streams,
)
from prime_rl.transport.types import EncodedTensor, RoutedExperts, TrainingBatch, TrainingSample

ENC = msgspec.msgpack.Encoder()
STREAM_ENC = msgspec.msgpack.Encoder(enc_hook=encode_hook)
NATIVE = msgspec.msgpack.Decoder(TrainingBatch)
SPECIAL = [
    0.0,
    -0.0,
    float("inf"),
    -float("inf"),
    struct.unpack(">d", bytes.fromhex("7ff8000000000abc"))[0],
    struct.unpack(">d", bytes.fromhex("fff0000000000001"))[0],
    5e-324,
    1.0,
    -0.384387,
]
UINT_EDGES = [0, 127, 128, 255, 256, 65535, 65536, 151_643, 2**32 - 1]
BIN_COST = lambda lens: sum(n * n for n in lens) + sum(lens)  # noqa: E731


@pytest.fixture(autouse=True)
def every_batch_is_large(monkeypatch):
    monkeypatch.setattr(fast_batch_decode, "MIN_BATCH_BYTES", 0)


def _floats(r: random.Random, n: int, mode: int) -> list[float]:
    if mode == 0:
        return [r.choice(SPECIAL)] * n
    if mode == 1:
        k = r.randrange(n + 1)
        return [0.0] * k + [r.choice(SPECIAL)] * (n - k)
    return [r.choice(SPECIAL) if r.random() < 0.1 else -r.random() * 5 for _ in range(n)]


def _sample(r: random.Random, n: int) -> TrainingSample:
    ids = [r.choice(UINT_EDGES) if r.random() < 0.2 else r.randrange(152_000) for _ in range(n)]
    mask = [r.random() < 0.7 for _ in range(n)]
    kw = {}
    if r.random() < 0.85:
        kw["advantages"] = _floats(r, n, r.randrange(3))
    elif r.random() < 0.6:
        mask = [False] * n  # legal without advantages; otherwise both paths raise the same error
    for name in ("ref_logprobs", "rl_weights", "ce_weights", "ref_kl_weights"):
        if r.random() < 0.2:
            kw[name] = _floats(r, n, r.randrange(3))
    if r.random() < 0.3:
        kw["token_policy_versions"] = encode_policy_versions(np.array([r.randrange(-1, 5) for _ in range(n)]))
    return TrainingSample(
        token_ids=ids,
        mask=mask,
        logprobs=_floats(r, n, 2),
        temperatures=_floats(r, n, r.randrange(2)),
        env_name=r.choice(["a", "b", "env", ""]),
        **kw,
    )


def _both(samples: list[TrainingSample]) -> tuple[bytes, list[TrainingSample], list[TrainingSample]]:
    """The canonical payload and its stream-decoded and natively decoded examples."""
    data = ENC.encode(TrainingBatch(samples, 7))
    streamed = decode_stream_batch(data)
    assert streamed is not None and all(type(s.token_ids) is TokenStream for s in streamed.examples)
    return data, streamed.examples, NATIVE.decode(data).examples


def _rank_files(grid, ranks: int, tmp_path: Path) -> dict[str, bytes]:
    out = tmp_path / str(len(list(tmp_path.iterdir())))
    filesystem.FileSystemMicroBatchSender(out, ranks, 7).send(grid)
    return {f.name: f.read_bytes() for f in sorted((out / "rollouts" / "step_7").glob("rank_*.bin"))}


def _pack(examples, ranks, tmp_path, idxs=None, **kw):
    lora = kw.pop("lora", 0)
    try:
        grid = packer.prepare_batch(
            rollouts=examples, num_train_workers=ranks, idxs=[lora] * len(examples) if idxs is None else idxs, **kw
        )
    except Exception as exc:  # both paths must fail identically
        return type(exc), str(exc)
    for lane in grid:
        for micro_batch in lane:
            micro_batch.run_id, micro_batch.run_step = "run_default", 7
    return _rank_files(grid, ranks, tmp_path)


def _pack_kw(r: random.Random) -> dict:
    seq_len = r.choice([64, 128, 300, 1000])  # shorter lengths truncate samples
    kw = dict(
        seq_len=seq_len,
        pad_to_multiple_of=r.choice([1, 1, 2, 8]),
        num_loras=r.choice([1, 3]),
        bin_cost=BIN_COST,
        pack_sequences=r.random() < 0.8,
        pack_max_tokens=r.choice([None, seq_len, 2 * seq_len]),
    )
    kw["lora"] = r.randrange(kw["num_loras"])
    return kw


def test_stream_layout_matches_schema():
    for raw_cls, cls in ((token_streams._StreamSample, TrainingSample), (token_streams._StreamBatch, TrainingBatch)):
        assert raw_cls.__struct_fields__ == cls.__struct_fields__
        assert raw_cls.__struct_config__.array_like and raw_cls.__struct_config__.omit_defaults


# Science parity at the production boundary: rank-file bytes.


@pytest.mark.parametrize("seed", range(120))
def test_rank_files_match_native_lists(seed, tmp_path):
    r = random.Random(seed)
    lengths = [r.choice([1, 2, 15, 16, 17, r.randrange(1, 300)]) for _ in range(r.randrange(1, 24))]
    data = ENC.encode(TrainingBatch([_sample(r, n) for n in lengths], 7))
    streamed, native = decode_stream_batch(data), NATIVE.decode(data)
    assert streamed is not None and all(type(s.token_ids) is TokenStream for s in streamed.examples)
    assert STREAM_ENC.encode(streamed) == data
    # Same draw order as the historical test, so every seed packs the same inputs as before.
    seq_len = r.choice([64, 128, 300, 1000])  # shorter lengths truncate samples
    ranks = r.choice([1, 2, 3, 16])
    kw = dict(
        seq_len=seq_len,
        pad_to_multiple_of=r.choice([1, 1, 2, 8]),
        num_loras=r.choice([1, 3]),
        bin_cost=BIN_COST,
        pack_sequences=r.random() < 0.8,
        pack_max_tokens=r.choice([None, seq_len, 2 * seq_len]),
    )
    kw["lora"] = r.randrange(kw["num_loras"])
    assert _pack(streamed.examples, ranks, tmp_path, **dict(kw)) == _pack(native.examples, ranks, tmp_path, **kw)
    # Packing only reads the received batch: its views still re-encode to the received bytes.
    assert STREAM_ENC.encode(streamed) == data


@pytest.mark.parametrize("seed", range(30))
def test_mixed_stream_and_list_batches_match_native_lists(seed, tmp_path):
    """A batch with streams in some samples only still packs the same values."""
    r = random.Random(1000 + seed)
    lengths = [r.choice([1, 17, r.randrange(1, 300)]) for _ in range(r.randrange(2, 12))]
    _, streamed, native = _both([_sample(r, n) for n in lengths])
    mixed = [s if r.random() < 0.5 else n for s, n in zip(streamed, native)]
    mixed[0] = r.choice([streamed[0], native[0]])  # either path chooses the position table
    ranks = r.choice([1, 2, 3])
    kw = _pack_kw(r)
    assert _pack(mixed, ranks, tmp_path, **dict(kw)) == _pack(native, ranks, tmp_path, **kw)


@pytest.mark.parametrize("streams", [True, False], ids=["streams", "lists"])
def test_only_zipped_rollouts_are_read(streams, tmp_path):
    """``prepare_batch`` zips ``idxs`` with ``rollouts``; neither path looks at the unzipped tail."""
    r = random.Random(5)
    _, streamed, native = _both([_sample(r, n) for n in (40, 7, 90, 500)])
    examples = streamed if streams else native
    kw = dict(seq_len=128, num_loras=1, bin_cost=BIN_COST, pad_to_multiple_of=8)
    expected = _pack(native[:3], 2, tmp_path, idxs=[0] * 3, **kw)
    assert isinstance(expected, dict)
    # Tail beyond idxs: never prepared, never measured, never dereferenced.
    assert _pack(examples[:3] + [object()], 2, tmp_path, idxs=[0] * 3, **kw) == expected
    # idxs beyond rollouts: zip stops at the rollouts.
    assert _pack(examples[:3], 2, tmp_path, idxs=[0] * 5, **kw) == expected
    # Nothing to prepare at all.
    assert _pack(examples, 2, tmp_path, idxs=[], **kw) == _pack([], 2, tmp_path, idxs=[], **kw)


# Position tables: per prepare_batch call, sized to the zipped samples, lazily grown for lists.


def _spy_position_streams(monkeypatch) -> list[tuple[int, bytes]]:
    """Record (longest, table bytes) for each table ``prepare_batch`` builds."""
    calls = []

    def spy(longest):
        positions = position_streams(longest)
        table = positions(longest)._parts[0].obj if longest else None
        calls.append((longest, table))
        return positions

    monkeypatch.setattr(packer, "position_streams", spy)
    return calls


def _view_owners(grid) -> set[int]:
    return {
        id(part.obj)
        for lane in grid
        for micro_batch in lane
        for part in micro_batch.position_ids._parts
        if isinstance(part, memoryview)
    }


def test_each_prepare_batch_call_owns_one_position_table(monkeypatch):
    calls = _spy_position_streams(monkeypatch)
    r = random.Random(11)
    lengths = (40, 300, 7, 90)
    data, streamed, native = _both([_sample(r, n) for n in lengths] + [_sample(r, 900)])
    kw = dict(num_train_workers=2, num_loras=1, bin_cost=BIN_COST, pad_to_multiple_of=8)

    # The 900-token tail is not zipped, so it does not size the table.
    first = packer.prepare_batch(streamed, seq_len=1000, idxs=[0] * 4, **kw)
    second = packer.prepare_batch(streamed, seq_len=64, idxs=[0] * 4, **kw)
    assert [longest for longest, _ in calls] == [300, 64]  # min(seq_len, longest zipped sample)
    (_, table1), (_, table2) = calls
    assert len(table1) == len(ENC.encode(list(range(300)))) and len(table2) == len(ENC.encode(list(range(64))))
    # Every packed position view of a call refers to that call's table and none to the other's.
    assert id(table1) in _view_owners(first) and id(table2) not in _view_owners(first)
    assert id(table2) in _view_owners(second) and id(table1) not in _view_owners(second)
    # Padding extended the packed streams, not the received batch or either table.
    assert STREAM_ENC.encode(TrainingBatch(streamed, 7)) == data
    assert table1 == ENC.encode(list(range(300))) and table2 == ENC.encode(list(range(64)))

    # A plain list batch never builds a stream table.
    calls.clear()
    packer.prepare_batch(native, seq_len=1000, idxs=[0] * 4, **kw)
    assert calls == []


def test_position_streams_are_exact_bounded_and_independent():
    longest = 70_000
    positions = position_streams(longest)
    for n in (0, 1, 127, 128, 129, 255, 256, 257, 65535, 65536, 65537, longest, 5):
        assert STREAM_ENC.encode(positions(n)) == ENC.encode(list(range(n)))
        assert len(positions(n)) == n
    for n in (-1, longest + 1):
        with pytest.raises(ValueError, match="exceed"):
            positions(n)
    with pytest.raises(ValueError):
        position_streams(0)(1)
    assert STREAM_ENC.encode(position_streams(0)(0)) == ENC.encode([])

    # Each call returns its own stream; extending one leaves the table and other streams alone.
    a, b = positions(300), positions(300)
    a.extend([1, 2])
    assert STREAM_ENC.encode(b) == ENC.encode(list(range(300)))
    assert STREAM_ENC.encode(positions(301)) == ENC.encode(list(range(301)))
    assert STREAM_ENC.encode(a) == ENC.encode(list(range(300)) + [1, 2])


class _Long:
    """A per-token list claiming a long length; truncation reads only its prefix, iteration fails."""

    def __init__(self, value):
        self.value = value

    def __len__(self):
        return 10_000  # prepare_sample still builds env_names at the raw length before truncating

    def __getitem__(self, index):
        assert isinstance(index, slice) and index.start is None and index.step is None and index.stop <= 1000
        return [self.value] * index.stop


def test_list_positions_are_built_lazily_from_truncated_lengths(monkeypatch):
    """List batches size positions from each prepared sample's emitted length, never its raw length."""
    requested = []
    batch_positions = packer._batch_positions

    def spy(rollouts, seq_len, count):
        positions = batch_positions(rollouts, seq_len, count)
        return lambda n: (requested.append(n), positions(n))[1]

    monkeypatch.setattr(packer, "_batch_positions", spy)
    seq_len = 96
    long = TrainingSample(
        token_ids=_Long(3),
        mask=_Long(True),
        logprobs=_Long(-0.5),
        temperatures=_Long(1.0),
        env_name="env",
        advantages=_Long(0.25),
    )
    short = TrainingSample(list(range(10)), [True] * 10, [-0.1] * 10, [0.7] * 10, "env", advantages=[1.0] * 10)
    truncated = TrainingSample(
        [3] * seq_len, [True] * seq_len, [-0.5] * seq_len, [1.0] * seq_len, "env", advantages=[0.25] * seq_len
    )
    kw = dict(seq_len=seq_len, num_train_workers=1, idxs=[0, 0], num_loras=1, bin_cost=BIN_COST)
    got = packer.prepare_batch([long, short], **kw)
    assert requested == [seq_len, 10]
    assert ENC.encode(got) == ENC.encode(packer.prepare_batch([truncated, short], **kw))


# Decoding: only canonical msgspec encodings become streams; everything else decodes natively.


def _hand_sample(**raw_fields) -> bytes:
    """A one-sample batch whose fields are given as raw msgpack bytes where provided."""
    n = 20
    fields = {
        "token_ids": list(range(250, 250 + n)),
        "mask": [i % 2 == 0 for i in range(n)],
        "logprobs": [-0.5] * n,
        "temperatures": [1.0] * n,
        "env_name": "env",
    }
    fields.update({k: msgspec.Raw(v) for k, v in raw_fields.items()})
    order = TrainingSample.__struct_fields__[: max(TrainingSample.__struct_fields__.index(k) for k in fields) + 1]
    sample = [fields.get(name) for name in order]
    return ENC.encode([[sample], 3])


def _with_elements(elements: list[bytes]) -> bytes:
    return token_streams.array_header(len(elements)) + b"".join(elements)


ACCEPTED = {
    "uint edges": dict(token_ids=ENC.encode(UINT_EDGES * 3)),
    "empty lists": dict(token_ids=b"\x90", mask=b"\x90", logprobs=b"\x90", temperatures=b"\x90"),
    "nil optional stream": dict(advantages=b"\xc0"),
    "special float bits": dict(
        token_ids=ENC.encode(list(range(27))),
        mask=ENC.encode([True] * 27),
        logprobs=ENC.encode(SPECIAL * 3),
        temperatures=ENC.encode([0.5] * 27),
        advantages=ENC.encode(SPECIAL[::-1] * 3),
    ),
}
FALLBACK = {
    "padded uint16": dict(token_ids=_with_elements([b"\xcd\x00\x05"] + [b"\x01"] * 19)),
    "padded uint8": dict(token_ids=_with_elements([b"\xcc\x05"] + [b"\x01"] * 19)),
    "signed form of positive": dict(token_ids=_with_elements([b"\xd0\x05"] + [b"\x01"] * 19)),
    "padded uint32": dict(token_ids=_with_elements([b"\xce\x00\x00\xff\xff"] + [b"\x01"] * 19)),
    "uint64": dict(token_ids=_with_elements([b"\xcf" + (2**32).to_bytes(8, "big")] + [b"\x01"] * 19)),
    "negative id": dict(token_ids=_with_elements([b"\xff"] + [b"\x01"] * 19)),
    "float id": dict(token_ids=_with_elements([b"\xcb" + struct.pack(">d", 1.0)] + [b"\x01"] * 19)),
    "bool id": dict(token_ids=_with_elements([b"\xc3"] + [b"\x01"] * 19)),
    "int in float stream": dict(logprobs=_with_elements([b"\x00"] + [b"\xcb" + bytes(8)] * 19)),
    "float32 in float stream": dict(logprobs=_with_elements([b"\xca" + bytes(4)] + [b"\xcb" + bytes(8)] * 19)),
    "int in bool stream": dict(mask=_with_elements([b"\x01"] + [b"\xc2"] * 19)),
    "long header for short list": dict(temperatures=b"\xdd\x00\x00\x00\x14" + (b"\xcb" + bytes(8)) * 20),
    "nil required stream": dict(mask=b"\xc0"),
    "string stream": dict(mask=ENC.encode("not a list")),
    "token types": dict(mm_token_type_ids=ENC.encode([0] * 20)),
    "routed experts": dict(routed_experts=ENC.encode(RoutedExperts(data=bytes(20), shape=[20, 1, 1], dtype="uint8"))),
    "multimodal": dict(mm_kwargs=ENC.encode({"pixel_values": EncodedTensor("float32", [1], bytes(4))})),
}


@pytest.mark.parametrize("raw", ACCEPTED.values(), ids=ACCEPTED.keys())
def test_canonical_encodings_are_streamed_exactly(raw):
    data = _hand_sample(**raw)
    streamed = decode_stream_batch(data)
    assert streamed is not None
    assert STREAM_ENC.encode(streamed) == ENC.encode(NATIVE.decode(data))
    via_decoder = fast_batch_decode.TrainingBatchDecoder(token_streams=True).decode(data)
    assert STREAM_ENC.encode(via_decoder) == ENC.encode(NATIVE.decode(data))


@pytest.mark.parametrize("raw", FALLBACK.values(), ids=FALLBACK.keys())
def test_other_encodings_fall_back_to_standard_decoding(raw):
    data = _hand_sample(**raw)
    assert decode_stream_batch(data) is None
    decoder = fast_batch_decode.TrainingBatchDecoder(token_streams=True)
    try:
        expected = ENC.encode(NATIVE.decode(data))
    except msgspec.DecodeError as exc:
        with pytest.raises(type(exc), match=re.escape(str(exc))):
            decoder.decode(data)
    else:
        got = decoder.decode(data)
        assert ENC.encode(got) == expected
        assert not any(isinstance(v, TokenStream) for s in got.examples for v in msgspec.structs.astuple(s))
    # One ineligible batch turns streams off for this decoder.
    assert decoder._try_streams is False
    later = decoder.decode(_hand_sample())
    assert type(later.examples[0].token_ids) is list


def test_small_batches_and_default_decoders_use_lists(monkeypatch):
    data = _hand_sample()
    assert type(fast_batch_decode.TrainingBatchDecoder().decode(data).examples[0].token_ids) is list
    decoder = fast_batch_decode.TrainingBatchDecoder(token_streams=True)
    monkeypatch.setattr(fast_batch_decode, "MIN_BATCH_BYTES", len(data) + 1)
    assert type(decoder.decode(data).examples[0].token_ids) is list
    assert decoder._try_streams is True  # a small batch is not an ineligible one
    monkeypatch.setattr(fast_batch_decode, "MIN_BATCH_BYTES", len(data))
    assert type(decoder.decode(data).examples[0].token_ids) is TokenStream


@pytest.mark.parametrize("kind,values", [(INT, UINT_EDGES * 2), (BOOL, [True, False] * 9), (FLOAT, SPECIAL * 2)])
def test_streams_behave_like_their_lists(kind, values):
    stream = TokenStream.from_values(kind, values)
    assert len(stream) == len(values)
    for stop in (0, 1, 7, len(values), len(values) + 3):
        assert ENC.encode(stream[:stop].tolist()) == ENC.encode(values[:stop])
    assert type(stream[2:9:2]) is list and ENC.encode(stream[2:9:2]) == ENC.encode(values[2:9:2])
    assert type(stream[1:5]) is list and ENC.encode(stream[1:5]) == ENC.encode(values[1:5])
    assert ENC.encode(stream[3]) == ENC.encode(values[3])
    assert ENC.encode(list(stream)) == ENC.encode(values)
    assert STREAM_ENC.encode(stream) == ENC.encode(values)
    # Reflexive like a list compared with itself, even holding NaN (whose fresh decoded copies differ).
    assert stream == stream and not stream != stream
    clone = copy.deepcopy(stream)
    clone.extend([values[0]])
    assert len(stream) == len(values) and len(clone) == len(values) + 1
    # A list holding other element types keeps exact bytes; slicing then decodes instead of cutting bytes.
    mixed = TokenStream.from_values(kind, values)
    mixed.extend([0, 1])
    assert STREAM_ENC.encode(mixed[: len(values) + 1]) == ENC.encode((values + [0, 1])[: len(values) + 1])


# Who decodes streams: only SinglePacker with exactly the filesystem receiver and rank-file sender.


def _manager(tmp_path: Path, max_runs: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        max_runs=max_runs,
        output_dir=tmp_path,
        elastic_lifecycle=None,
        used_idxs=[0],
        ready_to_update=[False] * max_runs,
        progress=[SimpleNamespace(step=0) for _ in range(max_runs)],
        idx_2_id={0: "run_default"},
        get_run_dir=lambda idx: tmp_path / "run_default",
        discover_runs=lambda: None,
        register_forgotten_hook=lambda hook: None,
    )


@pytest.fixture
def manager(tmp_path, monkeypatch):
    from prime_rl.trainer.rl import packer as packer_module

    monkeypatch.setattr(packer_module.BasePacker, "_watchdog_loop", lambda self: None)
    manager = _manager(tmp_path)
    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    monkeypatch.setattr(filesystem, "get_multi_run_manager", lambda: manager)
    monkeypatch.setattr(packer_module, "get_multi_run_manager", lambda: manager)
    return manager


def _decodes_streams(receiver) -> bool:
    return receiver._batch_decoders.default_factory()._try_streams


def _write_batch(receiver, batch: TrainingBatch) -> None:
    path = receiver._get_batch_path(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ENC.encode(batch))


def test_public_receiver_decodes_lists_unless_its_owner_opts_in(manager):
    batch = TrainingBatch([_sample(random.Random(2), 50)], 0)
    plain = filesystem.FileSystemTrainingBatchReceiver()
    assert not _decodes_streams(plain)
    _write_batch(plain, batch)
    (got,) = plain.receive()
    # The receiver stamps run_idx; the examples are the received payload.
    assert type(got.examples[0].token_ids) is list and ENC.encode(got.examples) == ENC.encode(batch.examples)

    manager.progress[0].step = 0
    owner = filesystem.FileSystemTrainingBatchReceiver()
    owner.keep_token_streams()
    (got,) = owner.receive()
    assert type(got.examples[0].token_ids) is TokenStream
    assert STREAM_ENC.encode(got.examples) == ENC.encode(batch.examples)
    with pytest.raises(AssertionError, match="precede the first receive"):
        owner.keep_token_streams()
    owner.reset_run(0)  # a replacement run keeps the owner's choice
    assert _decodes_streams(owner)


def _on_packer_sleep(monkeypatch, callback):
    from prime_rl.trainer.rl import packer as packer_module

    # Only drive this synchronous pack() call. Other tests may have live packer watchdogs.
    owner = threading.current_thread()

    def sleep(seconds):
        return callback(seconds) if threading.current_thread() is owner else time.sleep(seconds)

    monkeypatch.setattr(packer_module, "time", SimpleNamespace(sleep=sleep, monotonic=time.monotonic))


@pytest.mark.parametrize("elastic", [False, True])
def test_single_packer_waits_on_miss_and_preserves_elastic_ready_delay(manager, monkeypatch, elastic):
    from prime_rl.configs.shared import FileSystemTransportConfig
    from prime_rl.trainer.rl import packer as packer_module

    if elastic:
        manager.elastic_lifecycle = SimpleNamespace(stop_requested=lambda: False, batch_identity=lambda *args: {})
    single = packer_module.SinglePacker(1, 256, 1, FileSystemTransportConfig(), sum)
    batch = TrainingBatch([_sample(random.Random(3), 8)], 0)
    sleeps = []

    def publish_on_first_sleep(seconds):
        if not sleeps:
            _write_batch(single.receiver, batch)
        sleeps.append(seconds)

    _on_packer_sleep(monkeypatch, publish_on_first_sleep)
    assert single.pack(wait=False) is None and not sleeps
    single.pack()
    assert sleeps == ([0.2, 0.2] if elastic else [0.2])
    assert manager.ready_to_update == [True] and manager.progress[0].step == 1


def test_single_filesystem_packer_writes_streamed_rank_files_exactly(manager, tmp_path):
    from prime_rl.configs.shared import FileSystemTransportConfig
    from prime_rl.trainer.rl import packer as packer_module

    single = packer_module.SinglePacker(2, 256, 1, FileSystemTransportConfig(), lambda lens: sum(lens))
    assert _decodes_streams(single.receiver)

    grids = []
    send = single.sender.send
    single.sender.send = lambda grid: (grids.append(grid), send(grid))[1]
    r = random.Random(3)
    batch = TrainingBatch([_sample(r, n) for n in (40, 200, 7, 90)], 0)
    _write_batch(single.receiver, batch)
    single.pack()
    # The streamed path really ran end to end.
    assert all(type(mb.input_ids) is TokenStream for lane in grids[0] for mb in lane)

    step = tmp_path / "rollouts" / "step_0"
    written = {f.name: f.read_bytes() for f in sorted(step.glob("rank_*.bin"))}
    expected = packer.prepare_batch(
        NATIVE.decode(ENC.encode(batch)).examples, 256, 2, [0] * 4, 1, lambda lens: sum(lens)
    )
    for lane in expected:
        for micro_batch in lane:
            micro_batch.run_id, micro_batch.run_step = "run_default", 0
    reference = tmp_path / "reference"
    reference.mkdir()
    assert written == _rank_files(expected, 2, reference)
    # The trainer side reads them as ordinary lists equal to the native packing.
    received = filesystem.FileSystemMicroBatchReceiver(tmp_path, 1, 0).receive()
    assert ENC.encode(received) == ENC.encode(filesystem.decode_rank_file(written["rank_1.bin"]))


class _CustomReceiver(filesystem.FileSystemTrainingBatchReceiver):
    pass


class _CustomSender(filesystem.FileSystemMicroBatchSender):
    pass


def _zmq_stub(cls_name: str):
    from prime_rl.transport import zmq as zmq_transport

    cls = getattr(zmq_transport, cls_name)
    return cls.__new__(cls)  # no sockets; lacks keep_token_streams, so opting it in would raise


PAIRS = {
    "custom receiver": (_CustomReceiver, filesystem.FileSystemMicroBatchSender),
    "custom sender": (filesystem.FileSystemTrainingBatchReceiver, _CustomSender),
    "zmq sender": (filesystem.FileSystemTrainingBatchReceiver, "ZMQMicroBatchSender"),
    "zmq receiver": ("ZMQTrainingBatchReceiver", filesystem.FileSystemMicroBatchSender),
    "zmq pair": ("ZMQTrainingBatchReceiver", "ZMQMicroBatchSender"),
}


@pytest.mark.parametrize("receiver_cls,sender_cls", PAIRS.values(), ids=PAIRS.keys())
def test_single_packer_keeps_lists_and_ready_delay_for_any_other_transport(
    manager, tmp_path, monkeypatch, receiver_cls, sender_cls
):
    from prime_rl.configs.shared import FileSystemTransportConfig
    from prime_rl.trainer.rl import packer as packer_module

    def receiver(config):
        return _zmq_stub(receiver_cls) if isinstance(receiver_cls, str) else receiver_cls()

    def sender(output_dir, world, step, config):
        return _zmq_stub(sender_cls) if isinstance(sender_cls, str) else sender_cls(output_dir, world, step)

    monkeypatch.setattr(packer_module, "setup_training_batch_receiver", receiver)
    monkeypatch.setattr(packer_module, "setup_micro_batch_sender", sender)
    single = packer_module.SinglePacker(2, 256, 1, FileSystemTransportConfig(), lambda lens: sum(lens))
    if isinstance(single.receiver, filesystem.FileSystemTrainingBatchReceiver):
        assert not _decodes_streams(single.receiver)

    sleeps = []
    batch = TrainingBatch([_sample(random.Random(3), 8)], step=0, run_idx=0)
    monkeypatch.setattr(single.receiver, "receive", lambda: [batch])
    monkeypatch.setattr(single.sender, "send", lambda grid: None)
    _on_packer_sleep(monkeypatch, sleeps.append)
    single.pack(wait=False)
    assert sleeps == [0.2]


@pytest.mark.parametrize("kind", ["multi", "single subclass"])
def test_other_packers_on_the_filesystem_pair_keep_lists(manager, kind):
    """MultiPacker buffers across steps and subclasses may override pack(): neither may hold views."""
    from prime_rl.configs.shared import FileSystemTransportConfig
    from prime_rl.trainer.rl import packer as packer_module

    class SubPacker(packer_module.SinglePacker):  # inherits SinglePacker.__init__ unchanged
        pass

    cls = packer_module.MultiPacker if kind == "multi" else SubPacker
    built = cls(2, 256, 1, FileSystemTransportConfig(), lambda lens: sum(lens))
    assert type(built.receiver) is filesystem.FileSystemTrainingBatchReceiver
    assert type(built.sender) is filesystem.FileSystemMicroBatchSender
    assert not _decodes_streams(built.receiver)


def test_sender_rejects_unsupported_objects_like_msgspec(tmp_path):
    """The stream hook re-raises msgspec's own TypeError for anything else in a micro batch."""

    class Opaque:
        pass

    _, streamed, _ = _both([_sample(random.Random(9), 30)])
    grid = packer.prepare_batch(streamed, seq_len=64, num_train_workers=1, idxs=[0], num_loras=1, bin_cost=BIN_COST)
    grid[0][0].lora_num_tokens = [Opaque()]
    with pytest.raises(TypeError) as native:
        ENC.encode(Opaque())
    sender = filesystem.FileSystemMicroBatchSender(tmp_path, 1, 7)
    with pytest.raises(TypeError, match=f"^{re.escape(str(native.value))}$"):
        sender.send(grid)
