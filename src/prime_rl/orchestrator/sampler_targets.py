"""Attach the accepted response's sampler evidence to its physical target positions."""

import base64

import numpy as np

from prime_rl.orchestrator.sampler_evidence import TRACE_EVIDENCE
from prime_rl.transport.types import SamplerHead


def _head(payload: dict, rows: int, width: int) -> tuple[bytes, bytes]:
    if not isinstance(payload, dict) or payload.get("shape") != [rows, width] or width < 1:
        raise ValueError("Recorded sampler head does not match the sampled targets and configured width")
    ids = base64.b64decode(payload["ids"], validate=True)
    logprobs = base64.b64decode(payload["logprobs"], validate=True)
    if len(ids) != rows * width * 4 or len(logprobs) != len(ids):
        raise ValueError("Recorded sampler head byte length does not match its shape")
    return ids, logprobs


def clip_projected_head(trace, index: int, original_rows: int, retained_rows: int) -> None:
    entry = trace.info.get(TRACE_EVIDENCE, {}).get(str(index), {})
    payload = entry.get("sampler_head")
    if payload is None or original_rows == retained_rows:
        return
    width = payload["shape"][1]
    ids, logprobs = _head(payload, original_rows, width)
    stop = retained_rows * width * 4
    entry["sampler_head"] = {
        "shape": [retained_rows, width],
        "ids": base64.b64encode(ids[:stop]).decode("ascii"),
        "logprobs": base64.b64encode(logprobs[:stop]).decode("ascii"),
    }


def read_node_evidence(trace, width: int | None, replay: bool):
    """Decode once per physical node, even when several branches share that node."""
    entries = trace.info.get(TRACE_EVIDENCE, {})
    decoded = {}
    for index, node in enumerate(trace.nodes):
        rows = sum(node.mask)
        if not node.sampled or not rows:
            continue
        entry = entries.get(str(index), {})
        key = None
        if replay:
            from prime_rl.utils.replay_files import validate_key

            if not isinstance(entry.get("replay_key"), str):
                raise ValueError(f"Sampled node {index} lacks a Sampler Replay record")
            key = validate_key(entry["replay_key"])
        spans = []
        if width is not None:
            ids, logps = _head(entry.get("sampler_head"), rows, width)
            candidates = np.frombuffer(ids, dtype="<i4").reshape(rows, width)
            values = np.frombuffer(logps, dtype="<f4").reshape(rows, width)
            if (
                (candidates < 0).any()
                or not np.isfinite(values).all()
                or (values > 0).any()
                or (np.diff(values, axis=1) > 0).any()
                or (np.diff(np.sort(candidates, axis=1), axis=1) == 0).any()
                or (np.exp(values).sum(axis=1) > 1.0001).any()
            ):
                raise ValueError(f"Invalid behavior distribution in sampler head for node {index}")
            actions = np.asarray(node.token_ids)[node.mask]
            behavior = np.asarray(node.logprobs)
            matches = candidates == actions[:, None]
            row, col = matches.nonzero()
            outside = ~matches.any(axis=1)
            if (
                not np.allclose(values[row, col], behavior[row], rtol=1e-6, atol=1e-6)
                or (behavior[outside] > values[outside, -1] + 1e-6).any()
            ):
                raise ValueError(f"Sampler head disagrees with the generated token's likelihood at node {index}")
            # Rendering may insert scaffold. Only sampled token positions have a measured head.
            boundaries = np.flatnonzero(np.diff([False, *node.mask, False])).reshape(-1, 2)
            offset = 0
            for start, end in boundaries:
                stop = offset + int(end - start) * width * 4
                spans.append(SamplerHead(int(start), width, ids[offset:stop], logps[offset:stop]))
                offset = stop
        decoded[id(node)] = (spans, key)
    return decoded


def attach_evidence(sample, branch, decoded) -> None:
    heads = []
    keys = []
    offset = 0
    for node in branch.nodes:
        if id(node) in decoded:
            spans, key = decoded[id(node)]
            heads.extend(SamplerHead(s.start + offset, s.width, s.ids, s.logprobs) for s in spans)
            if key is not None:
                keys.append(key)
        offset += len(node.token_ids)
    if len(keys) > 1:
        raise ValueError("Sampler Replay requires one generating request per packed sequence")
    sample.sampler_heads = heads or None
    sample.replay_key = keys[0] if keys else None
