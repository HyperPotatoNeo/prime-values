"""Token-count normalization shared by the policy trainer and numerical probes."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist


def count_loss_tokens(micro_batches: Iterable[Mapping[str, torch.Tensor | None]]) -> tuple[int, int, int]:
    rl_count = ce_count = ref_count = 0
    for batch in micro_batches:
        mask = batch["loss_mask"]
        assert mask is not None
        rl_weights = batch["rl_weights"]
        rl_count += int((mask & (rl_weights != 0)).sum()) if rl_weights is not None else int(mask.sum())
        if batch["ce_weights"] is not None:
            ce_count += int((batch["ce_weights"] != 0).sum())
        if batch["ref_kl_weights"] is not None:
            ref_count += int((batch["ref_kl_weights"] != 0).sum())
    return rl_count, ce_count, ref_count


def global_loss_scales(
    micro_batches: Iterable[Mapping[str, torch.Tensor | None]],
    *,
    device: torch.device | str,
    group: dist.ProcessGroup | None = None,
) -> tuple[int, int, int]:
    rl, ce, ref = _reduce_counts(count_loss_tokens(micro_batches), device, group)
    return max(rl, 1), max(ce, 1), max(ref, 1)


def _reduce_counts(counts: tuple[int, ...], device: torch.device | str, group: dist.ProcessGroup | None) -> list[int]:
    result = torch.tensor(counts, dtype=torch.int64, device=device)
    dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result.tolist()


def global_policy_batch_counts(
    micro_batches: Sequence[Mapping[str, Any]],
    *,
    device: torch.device | str,
    group: dist.ProcessGroup | None,
    cp_size: int,
) -> tuple[tuple[int, int, int], int, int]:
    """Return objective scales and physical work, sharing the existing count reduction.

    Each CP process holds full pre-shard lengths. Count that physical work once per
    DP worker; preserve the original replicated CP normalization for the objective.
    """
    tokens = sum(batch["loss_mask"].numel() for batch in micro_batches)
    token_pairs = sum(length * length for batch in micro_batches for length in batch["sequence_lengths"])
    rl, ce, ref, slots, pairs = _reduce_counts((*count_loss_tokens(micro_batches), tokens, token_pairs), device, group)
    return (max(rl, 1), max(ce, 1), max(ref, 1)), slots // cp_size, pairs // cp_size
