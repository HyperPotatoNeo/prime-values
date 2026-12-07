"""Vocabulary-head rows consumed by the RL policy loss and token metrics."""

from __future__ import annotations

import torch
from torch import Tensor

from prime_rl.configs.trainer import DefaultLossConfig, IPOLossConfig, ReinforceLossConfig, SamplerReplayLossConfig
from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear
from prime_rl.trainer.rl.loss import shift_tensor_left


def dense_prediction_reason(
    *,
    lm_head: object,
    loss_config: object,
    token_export: bool,
    stable_packing: bool,
) -> str | None:
    """Return why every prediction must be computed, or None when rows may be selected."""
    if not isinstance(lm_head, FusedOutputLinear):
        return f"the LM head ({type(lm_head).__name__}) is not the chunked fused head"
    if token_export:
        return "token export writes trainer logprobs and entropy for every token"
    if not isinstance(loss_config, (DefaultLossConfig, IPOLossConfig, ReinforceLossConfig, SamplerReplayLossConfig)):
        return "custom loss functions may read trainer logprobs outside the loss mask"
    if stable_packing:
        return "stable Qwen3.5 packing has only been parity-qualified with the dense head"
    return None


def consumed_token_mask(loss_mask: Tensor, ce_weights: Tensor | None, ref_kl_weights: Tensor | None) -> Tensor:
    """Tokens (unshifted axis) whose trainer logprob or entropy is read by a loss or metric."""
    consumed = loss_mask.to(torch.bool)
    if ce_weights is not None:
        consumed = consumed | (ce_weights != 0)
    if ref_kl_weights is not None:
        consumed = consumed | (ref_kl_weights != 0)
    return consumed


def policy_prediction_rows(
    loss_mask: Tensor,
    ce_weights: Tensor | None,
    ref_kl_weights: Tensor | None,
    *,
    cp_rank: int = 0,
    cp_size: int = 1,
    device: torch.device | str | None = None,
) -> Tensor | None:
    """Select on CPU before moving indices to the policy device, avoiding a GPU synchronization."""
    streams = [t for t in (loss_mask, ce_weights, ref_kl_weights) if t is not None]
    if any(t.device.type != "cpu" for t in streams):
        return None
    if any(t.shape != loss_mask.shape for t in streams) or loss_mask.dim() != 2:
        raise ValueError("Prediction-row streams must share one [batch, seq] shape")

    consumed = consumed_token_mask(loss_mask, ce_weights, ref_kl_weights)
    # Row i predicts token i + 1; the last row predicts nothing and stays False.
    needed = shift_tensor_left(consumed)
    if cp_size > 1:
        from prime_rl.utils.cp import shard_for_cp

        needed = shard_for_cp(needed, cp_rank=cp_rank, cp_world_size=cp_size)
    needed = needed.reshape(-1)

    rows = needed.nonzero().squeeze(1)
    # At near-full density, gathering and scattering can cost more than the saved projections.
    skipped = needed.numel() - rows.numel()
    if skipped <= 1 or skipped * 8 < needed.numel():
        return None
    if device is None or torch.device(device).type == "cpu":
        return rows
    return rows.pin_memory().to(device, non_blocking=True)
