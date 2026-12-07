"""Choose text siblings for bounded binary execution in a single policy update.

This changes placement only. The ordinary packer materializes every individual
sample, performs all stream fills and schedules equal numbers of rows per rank.
"""

import re
from bisect import bisect_left, insort

import msgspec
import numpy as np

from prime_rl.transport.token_streams import TokenStream, array_header
from prime_rl.transport.types import MicroBatch


def worthwhile_prefix(shared: int, occurrences: int) -> bool:
    return shared >= 512 and shared * 100 >= occurrences


def _plain_values(values):
    return values.tolist() if isinstance(values, TokenStream) else values


def _has_rl_targets(sample: MicroBatch) -> bool:
    # Canonical boolean TokenStreams use one MessagePack byte per element.
    # Reading that contiguous representation avoids iterating millions of Python tokens.
    mask = sample.loss_mask
    if isinstance(mask, TokenStream):
        body = np.frombuffer(mask.raw(), dtype=np.uint8, offset=len(array_header(len(mask))))
        if len(body) == len(mask) and np.all((body == 0xC2) | (body == 0xC3)):
            active = body == 0xC3
        else:
            active = np.asarray(mask.tolist(), dtype=np.bool_)
    else:
        active = np.asarray(mask, dtype=np.bool_)
    if sample.rl_weights is None:
        return bool(active.any())
    return bool((active & (np.asarray(_plain_values(sample.rl_weights)) != 0)).any())


def _order_sensitive_or_unsupported(sample: MicroBatch) -> bool:
    # A sequence's first target would be scored by the preceding sequence's last prediction.
    # Reordering is only safe when all these boundary targets are masked.
    return (
        len(sample.sequence_lengths) != 1
        or not len(sample.input_ids)
        or sample.loss_mask[:1][0]
        or any(
            value is not None
            for value in (
                sample.mm_kwargs,
                sample.mm_token_type_ids,
                sample.routed_experts,
                sample.ref_logprobs,
                sample.ce_weights,
                sample.ref_kl_weights,
            )
        )
    )


# MessagePack integers are prefix-free. Matching encoded bodies avoids decoding a
# 100M-token batch into Python integers just to discover its sibling groups.
_INTEGER = rb"(?:[\x00-\x7f\xe0-\xff]|[\xcc\xd0].|[\xcd\xd1]..|[\xce\xd2].{4}|[\xcf\xd3].{8})"
_ELEMENT = re.compile(_INTEGER, re.DOTALL)
_COMPLETE_PREFIX = re.compile(_INTEGER + rb"*+", re.DOTALL)


def _wire_key(values) -> bytes:
    raw = values.raw() if isinstance(values, TokenStream) else msgspec.msgpack.encode(values)
    return bytes(memoryview(raw)[len(array_header(len(values))) :])


def judge_sibling_groups(samples, cap, budget):
    """Group only exact, complete masked judge prompts within the existing physical row limit."""
    if not any(s.judge_loss_weights is not None for _, s in samples):
        return []
    if any(_order_sensitive_or_unsupported(s) for _, s in samples):
        return []
    buckets = {}
    for index, (adapter, sample) in enumerate(samples):
        if not sample.judge_loss_weights or sample.judge_loss_weights[0] is None:
            continue
        mask = np.asarray(_plain_values(sample.loss_mask), dtype=np.bool_)
        prompt = int(mask.argmax())
        if prompt < 512:
            continue
        key = (adapter, sample.run_id, sample.run_step, prompt, _wire_key(sample.input_ids[:prompt]))
        buckets.setdefault(key, []).append(index)
    groups = []
    for (_, _, _, prompt, _), members in buckets.items():
        shared = prompt - prompt % budget.geometry.fork_alignment
        group = []
        lengths = []
        for index in sorted(members, key=lambda i: len(samples[i][1].input_ids), reverse=True):
            length = len(samples[index][1].input_ids)
            candidate = (*lengths, length)
            if group and (sum(candidate) > cap or not budget.accepts(candidate, shared)):
                if len(group) > 1:
                    groups.append((group, shared))
                group, lengths = [], []
            group.append(index)
            lengths.append(length)
        if len(group) > 1:
            groups.append((group, shared))
    return sorted(groups, key=lambda item: (len(item[0]) - 1) * item[1], reverse=True)


def _shared(left: bytes, right: bytes, left_length: int, right_length: int) -> int:
    n = min(len(left), len(right))
    a = np.frombuffer(left, dtype=np.uint8, count=n)
    b = np.frombuffer(right, dtype=np.uint8, count=n)
    diff = a != b
    pos = int(diff.argmax())
    if not diff[pos]:
        return min(left_length, right_length)
    if pos < 512:
        return 0
    # A mismatch may occur inside the encoded payload of a token. Count only
    # complete common elements. Both scans run in native code.
    end = _COMPLETE_PREFIX.match(left, 0, pos).end()
    return _ELEMENT.subn(b"", left[:end])[1]


def prefix_blocks(samples: list[tuple[int, MicroBatch]], cap: int, *, shared_tokens) -> list[tuple[int, int, int]]:
    """Return (left, right, shared length) for disjoint co-packable sample pairs in savings order.

    For each trajectory consider its nearest feasible neighbours in lexicographic token order.
    The best shared prefix among all length-feasible peers occurs at one of these neighbours.
    Select disjoint edges greedily by descending shared length. Other samples remain singletons.
    """
    if len(samples) < 2 or cap < 1024:
        return []
    identity = {(idx, s.run_id, s.run_step) for idx, s in samples}
    if len(identity) != 1 or any(_order_sensitive_or_unsupported(s) for _, s in samples):
        return []
    lengths = [len(s.input_ids) for _, s in samples]
    eligible = [i for i, (_, s) in enumerate(samples) if lengths[i] >= 512 and _has_rl_targets(s)]
    if len(eligible) < 2:
        return []
    smallest = min(lengths[i] for i in eligible)
    eligible = [i for i in eligible if lengths[i] + smallest <= cap]
    if len(eligible) < 2:
        return []
    tokens = {i: _wire_key(samples[i][1].input_ids) for i in eligible}
    ordered = sorted(eligible, key=tokens.__getitem__)
    position = {i: j for j, i in enumerate(ordered)}
    by_size = sorted(eligible, key=lengths.__getitem__)
    # As the required item gets shorter, more peers fit under the unchanged physical cap.
    # Search over sample indices here; no Python loop traverses per-token fields.
    available = []
    cursor = 0
    edges = {}
    for i in reversed(by_size):
        room = cap - lengths[i]
        while cursor < len(by_size) and lengths[by_size[cursor]] <= room:
            insort(available, position[by_size[cursor]])
            cursor += 1
        here = position[i]
        slot = bisect_left(available, here)
        following = slot + int(slot < len(available) and available[slot] == here)
        neighbours = []
        if slot:
            neighbours.append(ordered[available[slot - 1]])
        if following < len(available):
            neighbours.append(ordered[available[following]])
        for j in neighbours:
            pair = (min(i, j), max(i, j))
            if pair in edges:
                continue
            n = _shared(tokens[i], tokens[j], lengths[i], lengths[j])
            edges[pair] = shared_tokens(lengths[i], lengths[j], n)
    candidates = sorted(
        (
            (-n, -lengths[i] - lengths[j], i, j)
            for (i, j), n in edges.items()
            if worthwhile_prefix(n, lengths[i] + lengths[j])
        )
    )
    used = set()
    blocks = []
    for negative_shared, _, i, j in candidates:
        if i not in used and j not in used:
            used.update((i, j))
            blocks.append((i, j, -negative_shared))
    return blocks
