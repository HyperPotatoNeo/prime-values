from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.advantage import group_advantages
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.reward_resolution import resolved_reward_group
from prime_rl.orchestrator.algo.tether import TetherRuntime

if TYPE_CHECKING:
    from prime_rl.configs.value import ValueFunctionConfig
    from prime_rl.orchestrator.types import Rollout
    from prime_rl.utils.client import InferencePool
    from prime_rl.value.client import ValueEvaluatorClient
    from prime_rl.value.trajectory import ValueRewards


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; assign configured group/value credit; action tokens
    feed the ``rl`` loss."""

    def __init__(
        self,
        config: GRPOAlgoConfig,
        policy_pool: InferencePool,
        *,
        value_evaluator: ValueEvaluatorClient | None = None,
        value_config: ValueFunctionConfig | None = None,
        policy_seq_len: int | None = None,
    ):
        super().__init__(
            config,
            policy_pool,
            value_evaluator=value_evaluator,
            value_config=value_config,
        )
        self.length_penalty = config.length_penalty
        self.baseline = config.baseline
        self.require_resolved_reward = config.require_resolved_reward
        self.value_rewards_need_group = config.require_resolved_reward
        self.baseline_runtime: TetherRuntime | None = None
        if self.baseline.type == "tether":
            if value_config is None or value_config.model is None:
                raise ValueError(f"{self.baseline.type} baseline requires a resolved value config")
            actor_seq_len = policy_seq_len or value_config.model.seq_len
            adaptive = self.baseline.adaptive_config
            adaptive_batch_size = None if adaptive is None else adaptive.batch_size or value_config.batch_size
            self.baseline_runtime = TetherRuntime(
                self.baseline,
                gamma=value_config.gamma,
                gae_lambda=value_config.gae_lambda,
                value_seq_len=value_config.model.seq_len,
                policy_seq_len=actor_seq_len,
                adaptive_batch_size=adaptive_batch_size,
                adaptive_min_value_version=value_config.warmup_updates,
            )

    @property
    def minimum_group_size(self) -> int:
        return 2 if self.baseline.effective_group == "leave_one_out" else 1

    def value_rewards(self, group: list[Rollout]) -> list[ValueRewards]:
        if not self.require_resolved_reward:
            return super().value_rewards(group)
        eligible = {id(r) for r in resolved_reward_group(group, required=True)}
        return [float(r.reward) if id(r) in eligible else () for r in group]

    async def score_group(self, group: list[Rollout]) -> None:
        group = resolved_reward_group(group, required=self.require_resolved_reward)
        if not group:
            return
        raw_rewards = [float(rollout.reward) for rollout in group]
        rewards = torch.tensor(raw_rewards, dtype=torch.float32)
        length_penalty = self.length_penalty
        shaped_rewards = rewards
        if length_penalty is not None:
            output = torch.tensor([rollout.num_output_tokens for rollout in group], dtype=rewards.dtype)
            total = torch.tensor([rollout.num_total_tokens for rollout in group], dtype=rewards.dtype)
            turns = torch.tensor([rollout.num_turns for rollout in group], dtype=rewards.dtype)
            input = total - output
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            penalty = rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty

        baseline = self.baseline
        if baseline.type in {"mean", "leave_one_out"}:
            advantages = group_advantages(shaped_rewards.tolist(), baseline.type)
            for rollout, advantage in zip(group, advantages, strict=True):
                rollout.assign_advantages(advantage)
            return

        if baseline.type == "value":
            for rollout in group:
                trajectory = rollout.value_trajectory
                if trajectory is not None and isinstance(trajectory.reward, tuple):
                    for sample, owned in zip(rollout.samples, trajectory.credit_masks(), strict=True):
                        if any(keep and not eligible for keep, eligible in zip(sample.mask, owned, strict=True)):
                            weights = sample.rl_weights if sample.rl_weights is not None else sample.mask
                            sample.rl_weights = [
                                float(weight) if eligible else 0.0
                                for weight, eligible in zip(weights, owned, strict=True)
                            ]
                    if not trajectory.reward:
                        rollout.assign_advantages(0.0)
                        continue
                if rollout.value_advantages is None:
                    raise RuntimeError("value evaluator did not attach GAE advantages")
                rollout.assign_advantages([value for branch in rollout.value_advantages for value in branch])
            return

        if baseline.type == "tether":
            if any(r.value_trajectory is not None and isinstance(r.value_trajectory.reward, tuple) for r in group):
                raise ValueError("TETHER needs a scalar reward for its group baseline")
            assert isinstance(self.baseline_runtime, TetherRuntime)
            self.baseline_runtime.score_group(group)
            return

        raise TypeError(f"unsupported GRPO baseline {type(baseline).__name__}")

    def metrics(self) -> dict[str, float]:
        return self.baseline_runtime.metrics() if self.baseline_runtime is not None else {}

    def metric_keys(self) -> list[str]:
        return self.baseline_runtime.metric_keys() if self.baseline_runtime is not None else []

    def state_dict(self) -> dict[str, Any]:
        if self.baseline_runtime is None:
            return {}
        state = self.baseline_runtime.state_dict()
        return {self.baseline.type: state} if state else {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.baseline_runtime is None:
            if state:
                raise ValueError("checkpoint contains baseline state for a stateless GRPO algorithm")
            return
        expected = self.baseline.type
        if set(state) != {expected} or not isinstance(state[expected], dict):
            raise ValueError(f"GRPO checkpoint must contain exactly the {expected!r} baseline state")
        self.baseline_runtime.load_state_dict(state[expected])
