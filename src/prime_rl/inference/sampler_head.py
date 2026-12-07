"""A compact head of the actual sampler distribution, normalized over its full vocabulary."""

import base64
import math

import numpy as np


def validate_full_support(params) -> None:
    if (
        not math.isfinite(params.temperature)
        or params.temperature <= 0
        or params.top_p != 1
        or params.top_k not in (0, -1)
        or params.min_p != 0
        or params.min_tokens != 0
        or params.repetition_penalty != 1
        or params.frequency_penalty != 0
        or params.presence_penalty != 0
    ):
        raise ValueError("Sampler evidence requires positive temperature and unfiltered, unpenalized sampling")


def pack_sampler_head(ids: np.ndarray, logprobs: np.ndarray) -> dict:
    """Both inputs are preallocated little-endian row-major arrays in descending rank order."""
    if not np.isfinite(logprobs).all() or (logprobs > 0).any() or (np.diff(logprobs, axis=1) > 0).any():
        raise ValueError("Invalid sampler top-k log probabilities")
    return {
        "shape": list(ids.shape),
        "ids": base64.b64encode(ids.tobytes()).decode("ascii"),
        "logprobs": base64.b64encode(logprobs.tobytes()).decode("ascii"),
    }


def vllm_sampler_head(output, k: int) -> dict:
    """vLLM inserts the sampled token first, even when it lies outside its ranked head."""
    if output.logprobs is None or len(output.logprobs) != len(output.token_ids):
        raise ValueError("Sampler head must align with every generated token")
    ids = np.empty((len(output.token_ids), k), dtype="<i4")
    logprobs = np.empty_like(ids, dtype="<f4")
    ranks = set(range(1, k + 1))
    for index, (sampled_id, row) in enumerate(zip(output.token_ids, output.logprobs, strict=True)):
        if row is None or sampled_id not in row:
            raise ValueError("Sampler head is missing the sampled token")
        # In the K+1 case the sampled token is the extra entry, even for tied logits.
        head = [(token, entry) for token, entry in row.items() if len(row) == k or token != sampled_id]
        if len(head) != k or {entry.rank for _, entry in head} != ranks:
            raise ValueError("Sampler did not return every ranked top-k entry")
        for token, entry in head:
            ids[index, entry.rank - 1] = token
            logprobs[index, entry.rank - 1] = entry.logprob
    return pack_sampler_head(ids, logprobs)
