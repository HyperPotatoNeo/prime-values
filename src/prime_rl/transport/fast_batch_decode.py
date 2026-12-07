"""Filesystem ``TrainingBatch`` decoder that shares floats across repetitive per-token streams.

``temperatures`` and ``advantages`` usually hold one or two distinct values per sample. The optimized
path reads them as ``msgspec.Raw`` and expands a canonical float64 array of ``len(token_ids)`` records
with at most two runs of identical bits into a list sharing one float object per run. Every other
encoding is decoded by msgspec, and any failure is retried with the standard decoder, so the result or
exception always equals that of ``msgspec.msgpack.Decoder(TrainingBatch).decode``.

Dense irregular streams gain nothing from the extra pass, so ``TrainingBatchDecoder`` picks the path
for each large batch from a fixed-size sample of the previous large batch. A decoder constructed with
``token_streams`` (see ``token_streams.py``) instead keeps per-token lists as verified msgspec encodings;
ineligible batches fall back to the paths above.
"""

import struct
from itertools import repeat

import msgspec
import numpy as np

from prime_rl.transport.token_streams import decode_stream_batch
from prime_rl.transport.types import TrainingBatch, TrainingSample

MIN_BATCH_BYTES = 1 << 20
MIN_STREAM_TOKENS = 64
_SAMPLE_ROWS = 3
_SAMPLE_TOKENS = 5

_native = msgspec.msgpack.Decoder(TrainingBatch)
_floats = msgspec.msgpack.Decoder(list[float])
_optional_floats = msgspec.msgpack.Decoder(list[float] | None)
_f64 = struct.Struct(">d")


# Same wire layout as the real types (asserted in tests), with both float streams left undecoded.
class _RawSample(TrainingSample):
    temperatures: msgspec.Raw
    advantages: msgspec.Raw = None  # an explicit nil arrives as Raw(b"\xc0")


class _RawBatch(TrainingBatch):
    examples: list[_RawSample]


_raw_batch = msgspec.msgpack.Decoder(_RawBatch)


def _two_run_floats(buf: memoryview, n: int) -> list[float] | None:
    """Expand a canonical float64 array of n records holding at most two runs; None for anything else."""
    if n < MIN_STREAM_TOKENS:
        return None
    if buf[0] == 0xDC:
        h = 3
    elif buf[0] == 0xDD:
        h = 5
    else:
        return None
    if len(buf) != h + 9 * n or int.from_bytes(buf[1:h], "big") != n:
        return None

    # Bit equality does not depend on byte order, so native uint64 compares signed zeros and NaN payloads exactly.
    bits = np.ndarray((n,), np.uint64, buf, h + 1, (9,))
    second = bits[1]
    if second != bits[0] and second != bits[-1]:
        return None
    markers = np.ndarray((n,), np.uint8, buf, h, (9,))
    if (markers != 0xCB).any():
        return None

    changes = bits[1:] != bits[:-1]
    k = int(changes.argmax()) + 1
    head = _f64.unpack_from(buf, h + 1)[0]
    if not changes[k - 1]:
        return [head] * n
    if changes[k:].any():
        return None
    values = [head] * k
    values.extend(repeat(_f64.unpack_from(buf, h + 1 + 9 * k)[0], n - k))
    return values


def _stream(raw: msgspec.Raw | None, n: int, decoder: msgspec.msgpack.Decoder) -> list[float] | None:
    if raw is None:
        return None
    buf = memoryview(raw)
    values = _two_run_floats(buf, n)
    return values if values is not None else decoder.decode(buf)


def _expand(data: bytes) -> TrainingBatch:
    raw = _raw_batch.decode(data)
    examples = []
    for raw_sample in raw.examples:
        n = len(raw_sample.token_ids)
        fields = msgspec.structs.asdict(raw_sample)
        fields["temperatures"] = _stream(raw_sample.temperatures, n, _floats)
        fields["advantages"] = _stream(raw_sample.advantages, n, _optional_floats)
        examples.append(TrainingSample(**fields))
    fields = msgspec.structs.asdict(raw)
    fields["examples"] = examples
    return TrainingBatch(**fields)


def _decode_optimized(data: bytes) -> TrainingBatch:
    try:
        return _expand(data)
    except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
        pass
    # Retry the whole batch outside the handler: the standard decoder reports the first error in
    # payload order, and its exception carries no chained context from the optimized attempt.
    return _native.decode(data)


def _spread(size: int, count: int) -> range | list[int]:
    if size <= count:
        return range(size)
    return [i * (size - 1) // (count - 1) for i in range(count)]


def _looks_like_few_runs(values: list[float] | None) -> bool:
    if values is None or len(values) < MIN_STREAM_TOKENS:
        return False
    probes = [values[i] for i in _spread(len(values), _SAMPLE_TOKENS)]
    return sum(a != b for a, b in zip(probes, probes[1:])) <= 1


def _has_repeated_streams(batch: TrainingBatch) -> bool:
    """Probe a few evenly spaced rows and tokens for long one- or two-run float streams."""
    examples = batch.examples
    return any(
        _looks_like_few_runs(examples[i].temperatures) or _looks_like_few_runs(examples[i].advantages)
        for i in _spread(len(examples), _SAMPLE_ROWS)
    )


class TrainingBatchDecoder:
    """Per-receiver ``TrainingBatch`` decoder with the same results and errors as msgspec's.

    Batches under ``MIN_BATCH_BYTES`` always use msgspec directly. A large batch takes the optimized
    path only when the previous large batch looked repetitive, so the first large batch is decoded
    natively, dense inputs return to msgspec after one batch, and repetitive inputs switch back later.
    The probe only affects speed; the optimized path still validates every stream exactly.
    """

    def __init__(self, *, token_streams: bool = False) -> None:
        """With ``token_streams``, large eligible batches hold ``TokenStream`` views of their bytes. After one
        ineligible batch this decoder stops trying, so unsupported inputs pay once."""
        self._expect_repeats = False
        self._try_streams = token_streams

    def decode(self, data: bytes) -> TrainingBatch:
        if len(data) < MIN_BATCH_BYTES:
            return _native.decode(data)
        if self._try_streams:
            batch = decode_stream_batch(data)
            if batch is not None:
                return batch
            self._try_streams = False
        batch = _decode_optimized(data) if self._expect_repeats else _native.decode(data)
        self._expect_repeats = _has_repeated_streams(batch)
        return batch
