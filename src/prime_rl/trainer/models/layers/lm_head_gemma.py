from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from prime_rl.trainer.models.layers.lm_head import (
    FusedOutputLinear,
    PrimeLmOutput,
    _patch_model_forward,
)
from prime_rl.utils.logger import get_logger


class GemmaFusedOutputLinear(FusedOutputLinear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        chunk_size: int,
        softcap: float,
        *,
        fp32_logits: bool = True,
        fp32_grad_accumulation: bool = True,
    ):
        super().__init__(
            in_features,
            out_features,
            chunk_size,
            fp32_logits=fp32_logits,
            fp32_grad_accumulation=fp32_grad_accumulation,
        )
        self.softcap = softcap


class GemmaVanillaOutputLinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int, softcap: float):
        super().__init__(in_features, out_features, bias=False)
        self.softcap = softcap

    def forward(
        self, hidden_states: torch.Tensor, labels: torch.Tensor | None = None, temperature: Tensor | None = None
    ) -> PrimeLmOutput:
        logits = super().forward(hidden_states)
        logits = self.softcap * torch.tanh(logits / self.softcap)
        return PrimeLmOutput(logits=logits)


def inject_gemma_lm_head(
    model: nn.Module,
    chunk_size: int | None,
    softcap: float,
    *,
    fp32_logits: bool = True,
    fp32_grad_accumulation: bool = True,
) -> None:
    logger = get_logger()
    logger.info(f"Injecting Gemma LM head with {chunk_size=}, {softcap=}, {fp32_logits=}, {fp32_grad_accumulation=}")

    old_lm_head = model.lm_head
    if chunk_size is not None:
        model.lm_head = GemmaFusedOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
            chunk_size=chunk_size,
            softcap=softcap,
            fp32_logits=fp32_logits,
            fp32_grad_accumulation=fp32_grad_accumulation,
        )
    else:
        model.lm_head = GemmaVanillaOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
            softcap=softcap,
        )
    model.lm_head.weight = old_lm_head.weight
    del old_lm_head

    _patch_model_forward(model)
