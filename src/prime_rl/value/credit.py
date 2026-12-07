"""Token-aligned critic credit, independent of policy filtering and transport."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import chain, repeat
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prime_rl.configs.value import ValueFunctionConfig
    from prime_rl.orchestrator.trajectories import TrainableSpan, TrainingLayout
    from prime_rl.orchestrator.value_context import TokenPrefix
    from prime_rl.value.trajectory import ValueTrajectory


# The actor and critic consume FP32 advantages, rewards and targets.
FLOAT32_MAX = float.fromhex("0x1.fffffep127")


def compute_gae(
    *,
    reward: float,
    values: list[float],
    mask: list[bool],
    gamma: float,
    gae_lambda: float,
    value_target_lambda: float,
) -> tuple[list[float], list[float]]:
    """Policy GAE and independently parameterized TD(lambda) value targets."""
    if len(values) != len(mask):
        raise ValueError(f"value/mask length mismatch: {len(values)} != {len(mask)}")
    action_indices = [index for index, trainable in enumerate(mask) if trainable]
    return _action_gae(values, action_indices, reward, gamma, gae_lambda, value_target_lambda)


def _action_gae(
    values: list[float],
    action_indices: Sequence[int],
    reward: float | tuple[tuple[int, float], ...],
    gamma: float,
    gae_lambda: float,
    value_target_lambda: float,
) -> tuple[list[float], list[float]]:
    advantages = [0.0] * len(values)
    returns = [0.0] * len(values)
    next_policy_gae = 0.0
    next_target_advantage = 0.0
    next_value = 0.0
    nonterminal = 0.0
    reverse_rewards: Iterable[float]
    if isinstance(reward, tuple):
        events = dict(reward)
        reverse_rewards = (events.get(i, 0.0) for i in reversed(range(len(action_indices))))
    else:
        reverse_rewards = chain((reward,), repeat(0.0))
    for index, immediate_reward in zip(reversed(action_indices), reverse_rewards, strict=False):
        value = values[index]
        delta = immediate_reward + gamma * next_value * nonterminal - value
        next_policy_gae = delta + gamma * gae_lambda * nonterminal * next_policy_gae
        next_target_advantage = delta + gamma * value_target_lambda * nonterminal * next_target_advantage
        advantages[index] = next_policy_gae
        returns[index] = next_target_advantage + value
        next_value = value
        nonterminal = 1.0
    return advantages, returns


def value_input(token_ids: Sequence[int], prefix: TokenPrefix | None, seq_len: int) -> list[int]:
    tokens = list(token_ids)
    return prefix.apply(tokens) if prefix is not None else tokens[:seq_len]


def sequential_value_layout(
    trajectory: ValueTrajectory,
    config: ValueFunctionConfig,
    *,
    uses_policy_gae: bool,
    branch_semantics: str | None,
) -> TrainingLayout | None:
    if isinstance(trajectory.reward, tuple):
        # In this mode each stream explicitly declares the action timeline.
        assert config.model is not None
        visible = config.model.seq_len - (len(trajectory.prefix.token_ids) if trajectory.prefix else 0)
        for stream in trajectory.reward:
            for span in stream.spans:
                if span.sample_start + span.length > visible:
                    raise ValueError(
                        f"reward stream requires every credited action to be visible to the critic: {span}"
                    )
        return None
    needs_stitching = (
        config.gamma < 1.0 or config.value_target_lambda < 1.0 or (uses_policy_gae and config.gae_lambda < 1.0)
    )
    if len(trajectory.samples) <= 1 or not needs_stitching:
        return None
    if branch_semantics != "sequential":
        raise ValueError(
            "temporal value credit over multiple branches requires "
            "algo.branch_semantics='sequential'; "
            f"env={trajectory.env_name!r}, group={trajectory.group_id}, "
            f"branches={len(trajectory.samples)}, gamma={config.gamma}, "
            f"gae_lambda={config.gae_lambda}, value_target_lambda={config.value_target_lambda}"
        )
    layout = trajectory.training_layout
    assert layout is not None
    assert config.model is not None
    if trajectory.prefix is not None:
        return layout
    visible_lengths = [min(len(sample.token_ids), config.model.seq_len) for sample in trajectory.samples]
    for span in layout.trainable_spans:
        end = span.sample_start + span.length
        visible_length = visible_lengths[span.sample_index]
        if end > visible_length:
            raise ValueError(
                "sequential temporal credit requires every trainable token to be visible "
                f"to the critic; sample {span.sample_index} span [{span.sample_start}, {end}) "
                f"exceeds visible length {visible_length}"
            )
    return layout


def _scatter_stream_credit(
    spans: Sequence[TrainableSpan],
    reward: float | tuple[tuple[int, float], ...],
    predictions: list[list[float]],
    advantages: list[list[float]],
    returns: list[list[float]],
    config: ValueFunctionConfig,
) -> None:
    values = []
    for span in spans:
        end = span.sample_start + span.length
        branch = predictions[span.sample_index]
        if end > len(branch):
            raise ValueError(
                f"temporal value credit requires every credited action to be visible to the critic: {span}"
            )
        values.extend(branch[span.sample_start : end])
    flat_advantages, flat_returns = _action_gae(
        values, range(len(values)), reward, config.gamma, config.gae_lambda, config.value_target_lambda
    )
    if isinstance(reward, tuple) and not all(
        -FLOAT32_MAX <= value <= FLOAT32_MAX for value in chain(flat_advantages, flat_returns)
    ):
        raise ValueError("reward stream produced an advantage or critic target outside the finite float32 range")
    offset = 0
    for span in spans:
        stop = offset + span.length
        positions = slice(span.sample_start, span.sample_start + span.length)
        advantages[span.sample_index][positions] = flat_advantages[offset:stop]
        returns[span.sample_index][positions] = flat_returns[offset:stop]
        offset = stop


def compute_value_result(
    trajectory: ValueTrajectory,
    predictions: list[list[float]],
    config: ValueFunctionConfig,
    *,
    layout: TrainingLayout | None,
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    assert config.model is not None
    if len(predictions) != len(trajectory.samples):
        raise ValueError(
            f"value evaluator returned {len(predictions)} branches for rollout with {len(trajectory.samples)} samples"
        )
    projected_predictions: list[list[float]] = []
    for sample, values in zip(trajectory.samples, predictions, strict=True):
        input_tokens = value_input(sample.token_ids, trajectory.prefix, config.model.seq_len)
        if len(values) != len(input_tokens):
            if trajectory.prefix is None:
                raise ValueError(
                    f"value evaluator returned {len(values)} tokens for truncated value input of {len(input_tokens)}"
                )
            raise ValueError(
                f"value evaluator returned {len(values)} tokens for conditioned value input of {len(input_tokens)}"
            )
        projected = trajectory.prefix.project(values) if trajectory.prefix is not None else values
        projected_predictions.append(projected)

    if isinstance(trajectory.reward, tuple) or layout is not None:
        advantages = [[0.0] * len(sample.token_ids) for sample in trajectory.samples]
        returns = [[0.0] * len(sample.token_ids) for sample in trajectory.samples]
        if isinstance(trajectory.reward, tuple):
            for stream in trajectory.reward:
                _scatter_stream_credit(stream.spans, stream.rewards, projected_predictions, advantages, returns, config)
        else:
            assert layout is not None
            _scatter_stream_credit(
                layout.trainable_spans, trajectory.reward, projected_predictions, advantages, returns, config
            )
    else:
        advantages = []
        returns = []
        for sample, projected in zip(trajectory.samples, projected_predictions, strict=True):
            value_length = len(projected)
            sample_advantages, sample_returns = compute_gae(
                reward=trajectory.reward,
                values=projected,
                mask=list(sample.mask[:value_length]),
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
                value_target_lambda=config.value_target_lambda,
            )
            padding = len(sample.token_ids) - value_length
            advantages.append(sample_advantages + [0.0] * padding)
            returns.append(sample_returns + [0.0] * padding)
    value_predictions = [
        values + [0.0] * (len(sample.token_ids) - len(values))
        for sample, values in zip(trajectory.samples, projected_predictions, strict=True)
    ]
    return value_predictions, advantages, returns
