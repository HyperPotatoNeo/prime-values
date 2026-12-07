import struct
from types import SimpleNamespace

import msgspec
import pytest

from prime_rl.transport import fast_batch_decode, filesystem
from prime_rl.transport.fast_batch_decode import MIN_STREAM_TOKENS, TrainingBatchDecoder
from prime_rl.transport.types import EncodedTensor, TrainingBatch, TrainingSample

ENC = msgspec.msgpack.Encoder()
REF = msgspec.msgpack.Decoder(TrainingBatch)
N = 96
assert N >= MIN_STREAM_TOKENS
NAN_A = struct.unpack(">d", bytes.fromhex("7ff8000000000001"))[0]
NAN_B = struct.unpack(">d", bytes.fromhex("fff8000000000abc"))[0]
IRREGULAR = [i / N for i in range(N)]


@pytest.fixture(autouse=True)
def every_batch_is_large(monkeypatch):
    monkeypatch.setattr(fast_batch_decode, "MIN_BATCH_BYTES", 0)


class _Wire(TrainingSample):
    """Writes hand-made float stream bytes at their real positions."""

    temperatures: msgspec.Raw
    advantages: msgspec.Raw = None


def sample(n=N, temperatures=None, advantages=None, cls=TrainingSample, **kw):
    return cls(
        token_ids=list(range(n)),
        mask=[i % 3 != 0 for i in range(n)],
        logprobs=[-i / 7 for i in range(n)],
        temperatures=[0.7] * n if temperatures is None else temperatures,
        env_name="env",
        advantages=advantages,
        **kw,
    )


def wire(examples):
    return ENC.encode(TrainingBatch(examples=examples, step=3))


def raw_wire(**streams):
    return wire([sample(cls=_Wire, **{k: msgspec.Raw(v) for k, v in streams.items()})])


def nested(temperatures=ENC.encode([0.7] * N), env_name=ENC.encode("env")):
    """Hand-built ``[[sample], step]`` payload with raw temperatures and env_name."""
    s = sample()
    return ENC.encode([[[s.token_ids, s.mask, s.logprobs, msgspec.Raw(temperatures), msgspec.Raw(env_name)]], 3])


PRIMER = wire([sample()])


def fast(data):
    """Decode ``data`` on the optimized path by priming a fresh decoder with a repetitive batch."""
    decoder = TrainingBatchDecoder()
    decoder.decode(PRIMER)
    return decoder.decode(data)


def bits(xs):
    return struct.pack(f">{len(xs)}d", *xs)


def shares_floats(xs):
    return len({id(x) for x in xs}) <= 2


def assert_parity(data):
    got, ref = fast(data), REF.decode(data)
    assert type(got) is TrainingBatch and all(type(s) is TrainingSample for s in got.examples)
    assert ENC.encode(got) == ENC.encode(ref)
    for g, r in zip(got.examples, ref.examples, strict=True):
        for name in ("temperatures", "advantages"):
            gv, rv = getattr(g, name), getattr(r, name)
            assert (gv is None) == (rv is None)
            if gv is not None:
                assert type(gv) is list and all(type(x) is float for x in gv)
                assert bits(gv) == bits(rv)
    return got


def assert_same_error(data):
    with pytest.raises(Exception) as ref_err:
        REF.decode(data)
    with pytest.raises(Exception) as got_err:
        fast(data)
    assert type(got_err.value) is type(ref_err.value)
    assert str(got_err.value) == str(ref_err.value)
    assert got_err.value.__context__ is None


def layout(struct_type):
    return [(f.name, f.encode_name, f.required, f.default) for f in msgspec.structs.fields(struct_type)]


def test_raw_layout_matches_schema():
    field_types = {field.name: field.type for field in msgspec.structs.fields(TrainingSample)}
    assert field_types["temperatures"] == list[float]
    assert field_types["advantages"] == (list[float] | None)
    assert layout(fast_batch_decode._RawSample) == layout(TrainingSample)
    assert layout(fast_batch_decode._RawBatch) == layout(TrainingBatch)
    assert REF.decode(nested()) == REF.decode(PRIMER)


def test_selects_path_from_previous_large_batch(monkeypatch):
    repetitive = wire([sample(advantages=[1.0] * N) for _ in range(4)])
    dense = wire([sample(temperatures=IRREGULAR, advantages=IRREGULAR) for _ in range(4)])
    tiny = wire([sample()])
    monkeypatch.setattr(fast_batch_decode, "MIN_BATCH_BYTES", len(tiny) + 1)
    decoder = TrainingBatchDecoder()

    def optimized(data):
        batch = decoder.decode(data)
        assert ENC.encode(batch) == data
        return shares_floats(batch.examples[0].temperatures)

    assert not optimized(repetitive)  # first large batch: native
    assert optimized(repetitive)
    assert not optimized(dense)
    assert not optimized(repetitive)  # learned dense: native
    assert optimized(repetitive)  # recovered
    assert not optimized(tiny)  # small batches: native, without resetting what was learned
    assert optimized(repetitive)


@pytest.mark.parametrize(
    "stream",
    [
        [0.7] * N,
        [0.0] * 40 + [1.25] * (N - 40),
        [2.0] + [-3.5] * (N - 1),
        [0.0] * 50 + [-0.0] * (N - 50),
        [NAN_A] * 30 + [NAN_B] * (N - 30),
    ],
    ids=["constant", "two-runs", "second-run-at-1", "signed-zero", "nan-payloads"],
)
def test_at_most_two_runs_share_floats_with_exact_bits(stream):
    data = wire([sample(temperatures=stream, advantages=stream)])
    got = assert_parity(data)
    assert ENC.encode(got) == data
    runs = len({struct.pack(">d", x) for x in stream})
    s = got.examples[0]
    for xs in (s.temperatures, s.advantages):
        assert len({id(x) for x in xs}) == runs
    assert s.temperatures is not s.advantages


@pytest.mark.parametrize(
    "stream",
    [
        [0.5] * 30 + [0.6] * 30 + [0.5] * (N - 60),
        [NAN_A] * 10 + [NAN_B] * 10 + [NAN_A] * (N - 20),
        IRREGULAR,
    ],
    ids=["three-runs", "three-nan-runs", "irregular"],
)
def test_more_than_two_runs_use_standard_decoding(stream):
    got = assert_parity(wire([sample(temperatures=stream, advantages=stream)])).examples[0]
    assert not shares_floats(got.temperatures) and not shares_floats(got.advantages)


def test_omitted_and_nil_advantages_decode_to_none():
    tpv = EncodedTensor(dtype="int64", shape=[0], data=b"")
    omitted, nil = assert_parity(wire([sample(), sample(token_policy_versions=tpv)])).examples
    assert omitted.advantages is None and nil.advantages is None and nil.token_policy_versions == tpv


def test_short_streams_use_standard_decoding():
    n = MIN_STREAM_TOKENS - 1
    got = assert_parity(wire([sample(n=n, advantages=[1.0] * n)])).examples[0]
    assert not shares_floats(got.temperatures) and not shares_floats(got.advantages)


def _records(marker, payload, count=N):
    return b"\xdc" + count.to_bytes(2, "big") + (marker + payload) * count


@pytest.mark.parametrize(
    "raw",
    [
        _records(b"\xca", struct.pack(">f", 0.5)),
        _records(b"\xcf", (5).to_bytes(8, "big")),
        _records(b"\xcb", struct.pack(">d", 0.5))[: 3 + 9 * (N // 2)]
        + b"\xcf"
        + (7).to_bytes(8, "big")
        + (b"\xcb" + struct.pack(">d", 0.5)) * (N // 2 - 1),
        b"\xdd" + N.to_bytes(4, "big") + (b"\xcb" + struct.pack(">d", 0.7)) * N,
        _records(b"\xcb", struct.pack(">d", 0.7), N + 1),
        b"\x90",
    ],
    ids=["float32", "uint64", "mixed-markers", "array32-header", "longer-than-tokens", "empty"],
)
def test_other_valid_encodings_match_standard_decoding(raw):
    msgspec.msgpack.decode(raw)
    assert_parity(raw_wire(temperatures=raw, advantages=raw))


@pytest.mark.parametrize(
    "data",
    [
        nested(temperatures=b"\xa3abc"),
        nested(temperatures=b"\xc0"),
        nested(temperatures=_records(b"\xa1", b"x")),
        nested(env_name=b"\xa2\xff\xfe"),
        nested(temperatures=b"\xa3abc", env_name=b"\xa1\xff"),
        nested(temperatures=b"\x91" * 200_000 + b"\xc0"),
        wire([sample(advantages=[1.0] * N)])[:-5],
    ],
    ids=["str", "nil", "str-elements", "malformed-utf8", "invalid-temps-before-malformed-utf8", "deep", "truncated"],
)
def test_invalid_payloads_raise_standard_error(data):
    assert_same_error(data)


def test_filesystem_decoder_learns_per_run_and_resets(tmp_path, monkeypatch):
    manager = SimpleNamespace(
        used_idxs=[0, 1],
        ready_to_update=[False, False],
        progress=[SimpleNamespace(step=0), SimpleNamespace(step=0)],
        get_run_dir=lambda idx: tmp_path / str(idx),
    )
    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    monkeypatch.setattr(filesystem, "get_multi_run_manager", lambda: manager)
    receiver = filesystem.FileSystemTrainingBatchReceiver()
    for step in range(3):
        for idx, values in enumerate(([0.7] * N, IRREGULAR)):
            path = receiver._get_batch_path(idx)
            path.parent.mkdir(parents=True)
            path.write_bytes(ENC.encode(TrainingBatch([sample(temperatures=values, advantages=values)], step)))
        repetitive, dense = receiver.receive()
        repeated = repetitive.examples[0].temperatures
        assert (repeated[0] is repeated[1]) == (step == 1)
        assert dense.examples[0].temperatures == IRREGULAR
        if step == 1:
            receiver.reset_run(0)
            manager.progress[0].step = 2
