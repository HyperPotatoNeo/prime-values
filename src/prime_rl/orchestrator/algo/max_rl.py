from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.reward_resolution import resolved_reward_group

if TYPE_CHECKING:
    from prime_rl.orchestrator.types import Rollout


def mean_normalized_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Center a non-negative reward group and divide by its mean.

    Preserve the caller's dtype. Empty and zero-mean groups have no signal;
    no epsilon floor or subsequent variance normalization is applied.
    """
    if rewards.numel() == 0:
        return torch.zeros_like(rewards)
    mean = rewards.mean()
    return torch.zeros_like(rewards) if mean <= 0 else (rewards - mean) / mean


class MaxRLAlgorithm(Algorithm):
    """Maximum-likelihood RL (arXiv:2602.02710): the GRPO pipeline with
    mean-normalized advantages — ``(reward − group mean) / group mean`` instead
    of plain centering. Normalizing by the mean instead of the standard
    deviation gives low-pass-rate examples ~1/p weight. For N IID on-policy
    binary outcomes, before filtering/clipping/token weighting, the centered
    score estimator is unbiased for the order-(N-1) log-success truncation.
    N=1 has zero signal; N=2 recovers the expected-reward gradient; the limit
    as N grows is the log-success gradient.

    Assumes non-negative (canonically binary) rewards; a group with mean reward
    <= 0 carries no signal and gets zero advantages (the zero-advantage filter
    drops it, matching the paper's no-success convention)."""

    async def score_group(self, group: list[Rollout]) -> None:
        group = resolved_reward_group(group, required=self.config.require_resolved_reward)
        if not group:
            return
        rewards = torch.tensor([rollout.reward for rollout in group], dtype=torch.float32)
        advantages = mean_normalized_advantages(rewards)
        for rollout, advantage in zip(group, advantages.tolist(), strict=True):
            rollout.assign_advantages(advantage)
