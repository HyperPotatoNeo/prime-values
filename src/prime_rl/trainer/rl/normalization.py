"""Token-count normalization shared by the policy trainer and numerical probes."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist

OBJECTIVE_METRIC_SCOPE = {
    "loss/update_objective": "sum of component-normalized microbatch losses over dp_cp",
    "loss_denominators": "dp_cp eligible observations clamped to at least one; includes CP copies",
}

# What the update objective and the scales reduced here mean. A run that compares completed
# updates across layouts records these beside the numbers of ``comparable_update``.
UPDATE_OBJECTIVE_DEFINITIONS = {
    "objective_definition": "sum of normal RL/CE/ref_KL losses divided by their own global scales",
    "denominator_definition": {
        "group": "dp_cp",
        "minimum": 1,
        "cp_observations": "replicated full-sequence masks",
        "rl": "loss_mask and nonzero rl_weights; absent rl_weights means loss_mask",
        "ce": "nonzero ce_weights; absent ce_weights means zero eligible observations",
        "ref_kl": "nonzero ref_kl_weights; absent ref_kl_weights means zero eligible observations",
    },
}


SPARSE_OBJECTIVE_DEFINITIONS = {
    "objective_definition": "actor RL mean + weighted judge RL mean + CE and ref_KL means",
    "denominator_definition": {
        **UPDATE_OBJECTIVE_DEFINITIONS["denominator_definition"],
        "rl": "eligible RL tokens in actor sequences",
        "judge": "eligible RL tokens in tagged judge sequences; absent streams contribute zero",
        "raw_counts": "loss/{actor,judge}_rl_tokens include CP copies and can be zero",
    },
}


def _rl_members(batch: Mapping[str, Any]) -> torch.Tensor:
    mask = batch["loss_mask"]
    weights = batch["rl_weights"]
    return mask if weights is None else mask & (weights != 0)


def count_loss_tokens(micro_batches: Iterable[Mapping[str, torch.Tensor | None]]) -> tuple[int, int, int]:
    rl_count = ce_count = ref_count = 0
    for batch in micro_batches:
        rl_count += int(_rl_members(batch).sum())
        if batch["ce_weights"] is not None:
            ce_count += int((batch["ce_weights"] != 0).sum())
        if batch["ref_kl_weights"] is not None:
            ref_count += int((batch["ref_kl_weights"] != 0).sum())
    return rl_count, ce_count, ref_count


def count_judge_tokens(micro_batches: Sequence[Mapping[str, Any]]) -> int:
    """Count only tagged sequences, on their logical post-pack CPU masks."""
    count = 0
    for batch in micro_batches:
        judge_weights = batch.get("judge_loss_weights")
        if judge_weights is None:
            continue
        sequences = _rl_members(batch).reshape(-1).split(batch["sequence_lengths"])
        for tokens, weight in zip(sequences, judge_weights, strict=True):
            if weight is not None:
                members = int(tokens.sum())
                if not members:
                    raise ValueError("A packed judge suffix must contain eligible RL tokens")
                count += members
    return count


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
    """Combined RL/CE/ref_KL scales and physical work for existing single-stream callers."""
    (actors, judges, ce, ref), slots, pairs = global_policy_stream_counts(
        micro_batches, device=device, group=group, cp_size=cp_size
    )
    return (max(actors + judges, 1), max(ce, 1), max(ref, 1)), slots, pairs


def global_policy_stream_counts(
    micro_batches: Sequence[Mapping[str, Any]],
    *,
    device: torch.device | str,
    group: dist.ProcessGroup | None,
    cp_size: int,
) -> tuple[tuple[int, int, int, int], int, int]:
    """Raw (actor, judge, CE, ref_KL) membership and physical work in one dp_cp reduction.

    Full logical masks on every CP replica are intentional: the gathered model scores and
    objective have those same replicas. Physical work counts each DP shard only once.
    """
    total, ce, ref = count_loss_tokens(micro_batches)
    judges = count_judge_tokens(micro_batches)
    tokens = sum(batch["loss_mask"].numel() for batch in micro_batches)
    pairs = sum(length * length for batch in micro_batches for length in batch["sequence_lengths"])
    actor, judge, ce, ref, slots, pairs = _reduce_counts(
        (total - judges, judges, ce, ref, tokens, pairs), device, group
    )
    return (actor, judge, ce, ref), slots // cp_size, pairs // cp_size


def comparable_update(
    update_objective: float, rl_scale: int, ce_scale: int, ref_kl_scale: int
) -> dict[str, float | int]:
    """One update's layout-comparable numbers, under the names its tensor statistics use.

    ``update_objective`` is the all-rank sum of the microbatch losses already normalized by the
    scales of ``global_loss_scales``. Nothing is reduced or converted here.
    """
    return {
        "loss/update_objective": update_objective,
        "loss/rl_denominator": rl_scale,
        "loss/ce_denominator": ce_scale,
        "loss/ref_kl_denominator": ref_kl_scale,
    }
