"""Per-token lists carried as canonical msgpack bytes from the filesystem receiver to rank files.

Packing schedules samples by their lengths, and a rank file stores each packed per-token list as the
concatenation of its samples' msgpack element encodings. ``TokenStream`` keeps those encodings, as
views into the received canonical batch, instead of one Python object per token: packing appends
references and writing a rank file copies bytes. Only the encodings msgspec itself writes are kept
(shortest array headers and integers, ``0xcb`` floats, ``0xc2``/``0xc3`` booleans), so emitting the
bytes again equals decoding and re-encoding the values bit for bit, including signed zeros and NaN
payloads. A batch with any other encoding, multimodal data, routed experts or token types is decoded
the standard way, as is every batch under ``MIN_BATCH_BYTES`` in ``fast_batch_decode``.

Every view keeps its whole received batch alive, so streams are only produced for ``SinglePacker`` with
the plain filesystem receiver and rank-file writer, which writes each batch out before receiving the
next. Lengths are exact, prefix slices (truncation) stay byte views, and iteration, comparison and
other indexing decode the bytes with msgspec into plain values.
"""

import re
from collections.abc import Callable

import msgspec
import numpy as np

from prime_rl.transport.types import TrainingBatch, TrainingSample

INT, BOOL, FLOAT = "int", "bool", "float"
_WIDTH = {BOOL: 1, FLOAT: 9}

_encoder = msgspec.msgpack.Encoder()

# Shortest encodings of non-negative integers below 2**32, as msgspec writes them. msgpack element
# lengths follow from their first byte, so a full match splits the body exactly as msgspec does.
_CANONICAL_UINTS = re.compile(
    rb"(?:\xcd[\x01-\xff].|[\x00-\x7f]|\xcc[\x80-\xff]|\xce(?:[\x01-\xff].|\x00[\x01-\xff])..)*+",
    re.DOTALL,
)


def array_header(n: int) -> bytes:
    """The msgpack array header msgspec writes for ``n`` elements."""
    if n < 16:
        return bytes((0x90 | n,))
    if n < 1 << 16:
        return b"\xdc" + n.to_bytes(2, "big")
    return b"\xdd" + n.to_bytes(4, "big")


def _element_bytes(values: list) -> memoryview:
    data = _encoder.encode(values)
    return memoryview(data)[len(array_header(len(values))) :]


class TokenStream:
    """Read-only list stand-in whose elements are stored as concatenated canonical msgpack encodings."""

    __slots__ = ("kind", "_parts", "_len", "_fixed")

    def __init__(self, kind: str, parts: list | None = None, length: int = 0, fixed: bool = True):
        self.kind = kind
        self._parts = [] if parts is None else parts
        self._len = length
        # Every element of a bool/float stream has that kind's single-width encoding.
        self._fixed = fixed

    @classmethod
    def from_values(cls, kind: str, values) -> "TokenStream":
        stream = cls(kind)
        stream.extend(values)
        return stream

    def __len__(self) -> int:
        return self._len

    def extend(self, values) -> None:
        """Append another stream's encodings, or the msgspec encodings of a list's values."""
        if isinstance(values, TokenStream):
            self._parts.extend(values._parts)
            self._len += values._len
            self._fixed = self._fixed and values._fixed and values.kind == self.kind
            return
        values = values if isinstance(values, list) else list(values)
        if not values:
            return
        body = _element_bytes(values)
        self._parts.append(body)
        self._len += len(values)
        width = _WIDTH.get(self.kind)
        if width is not None and len(body) != width * len(values):
            self._fixed = False

    def raw(self) -> msgspec.Raw:
        """Exactly the bytes msgspec writes for ``self.tolist()``."""
        return msgspec.Raw(b"".join([array_header(self._len), *self._parts]))

    def tolist(self) -> list:
        return msgspec.msgpack.decode(self.raw())

    def copy(self) -> "TokenStream":
        return TokenStream(self.kind, list(self._parts), self._len, self._fixed)

    def __copy__(self) -> "TokenStream":
        return self.copy()

    def __deepcopy__(self, memo) -> "TokenStream":
        return self.copy()

    def __getitem__(self, index):
        """Prefix slices, which truncation uses, stay streams; anything else is decoded to plain values."""
        if isinstance(index, slice):
            start, stop, step = index.indices(self._len)
            if start == 0 and step == 1:
                return self._prefix(stop)
        return self.tolist()[index]

    def _prefix(self, stop: int) -> "TokenStream":
        if stop >= self._len:
            return self.copy()
        width = _WIDTH.get(self.kind)
        if width is None or not self._fixed:
            return TokenStream.from_values(self.kind, self.tolist()[:stop])
        parts, need = [], stop * width
        for part in self._parts:
            if need <= 0:
                break
            piece = part if len(part) <= need else memoryview(part)[:need]
            parts.append(piece)
            need -= len(piece)
        return TokenStream(self.kind, parts, stop, True)

    def __iter__(self):
        return iter(self.tolist())

    def __eq__(self, other):
        if self is other:
            return True
        if isinstance(other, TokenStream):
            other = other.tolist()
        if not isinstance(other, list):
            return NotImplemented
        return self.tolist() == other

    __hash__ = None

    def __repr__(self) -> str:
        return f"TokenStream({self.kind}, len={self._len})"


def encode_hook(obj):
    """``enc_hook`` writing streams as the bytes msgspec writes for their values."""
    if isinstance(obj, TokenStream):
        return obj.raw()
    return msgspec.Raw(_encoder.encode(obj))


def _uint_bytes(n: int) -> int:
    """Total canonical encoding size of ``range(n)`` for ``n <= 2**32``."""
    return n + max(0, n - 128) + max(0, n - 256) + 2 * max(0, n - (1 << 16))


def position_streams(longest: int) -> Callable[[int], TokenStream]:
    """A function returning ``list(range(n))`` as a stream for ``n <= longest``.

    All its streams are views of one encoding of ``range(longest)``, which is freed with the function
    and the last of them. ``prepare_batch`` makes one per call, so nothing is shared between calls.
    """
    table = _element_bytes(list(range(longest)))

    def positions(n: int) -> TokenStream:
        if not 0 <= n <= longest:
            raise ValueError(f"position_ids of length {n} exceed this table's {longest}")
        return TokenStream(INT, [table[: _uint_bytes(n)]] if n else [], n)

    return positions


# Same wire layout as TrainingSample (asserted in tests), with the per-token lists left undecoded.
# Optional fields use a None default because an explicit nil arrives as Raw(b"\xc0").
class _StreamSample(TrainingSample):
    token_ids: msgspec.Raw
    mask: msgspec.Raw
    logprobs: msgspec.Raw
    temperatures: msgspec.Raw
    ref_logprobs: msgspec.Raw = None
    rl_weights: msgspec.Raw = None
    ce_weights: msgspec.Raw = None
    ref_kl_weights: msgspec.Raw = None
    advantages: msgspec.Raw = None


class _StreamBatch(TrainingBatch):
    examples: list[_StreamSample]


_stream_batch = msgspec.msgpack.Decoder(_StreamBatch)
_OPTIONAL_FLOATS = ("ref_logprobs", "rl_weights", "ce_weights", "ref_kl_weights", "advantages")


class _Ineligible(Exception):
    pass


def _stream(raw: msgspec.Raw, kind: str) -> TokenStream:
    buf = memoryview(raw)
    tag = buf[0]
    if 0x90 <= tag <= 0x9F:
        n, h = tag & 0x0F, 1
    elif tag == 0xDC:
        n, h = int.from_bytes(buf[1:3], "big"), 3
    elif tag == 0xDD:
        n, h = int.from_bytes(buf[1:5], "big"), 5
    else:
        raise _Ineligible
    # msgspec split exactly one array off the payload, so the body holds n whole elements.
    if buf[:h] != array_header(n):
        raise _Ineligible
    body = buf[h:]
    if kind == INT:
        if _CANONICAL_UINTS.fullmatch(body) is None:
            raise _Ineligible
    else:
        width = _WIDTH[kind]
        if len(body) != width * n:
            raise _Ineligible
        if n:
            tags = np.frombuffer(body, np.uint8)
            if kind == FLOAT:
                bad = (tags[::9] != 0xCB).any()
            else:
                bad = ((tags | 1) != 0xC3).any()
            if bad:
                raise _Ineligible
    return TokenStream(kind, [body] if n else [], n)


def _optional_stream(raw: msgspec.Raw | None) -> TokenStream | None:
    if raw is None or (len(raw) == 1 and memoryview(raw)[0] == 0xC0):
        return None
    return _stream(raw, FLOAT)


def _sample(raw: _StreamSample) -> TrainingSample:
    if raw.mm_kwargs is not None or raw.routed_experts is not None or raw.mm_token_type_ids is not None:
        raise _Ineligible
    fields = msgspec.structs.asdict(raw)
    fields["token_ids"] = _stream(raw.token_ids, INT)
    fields["mask"] = _stream(raw.mask, BOOL)
    fields["logprobs"] = _stream(raw.logprobs, FLOAT)
    fields["temperatures"] = _stream(raw.temperatures, FLOAT)
    for name in _OPTIONAL_FLOATS:
        fields[name] = _optional_stream(fields[name])
    return TrainingSample(**fields)


def decode_stream_batch(data: bytes) -> TrainingBatch | None:
    """A batch whose per-token lists are ``TokenStream`` views of ``data``, or None to decode it the standard way.

    Every value is checked to be of its field's type in msgspec's own encoding, so any accepted
    payload decodes natively to lists equal to ``stream.tolist()``.
    """
    try:
        raw = _stream_batch.decode(data)
        examples = [_sample(sample) for sample in raw.examples]
    except (msgspec.DecodeError, UnicodeDecodeError, RecursionError, _Ineligible):
        return None
    fields = msgspec.structs.asdict(raw)
    fields["examples"] = examples
    return TrainingBatch(**fields)
