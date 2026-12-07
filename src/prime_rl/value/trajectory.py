"""Value-owned inputs copied from the canonical policy materialization."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from prime_rl.orchestrator.trajectories import TrainableSpan, TrainingLayout
from prime_rl.orchestrator.value_context import TokenPrefix
from prime_rl.value.credit import FLOAT32_MAX

if TYPE_CHECKING:
    from prime_rl.transport import TrainingSample


@dataclass(frozen=True)
class RewardStream:
    """One independent episode on an ordered subset of uniquely sampled actions.

    Rewards follow their zero-based action index. Omitted events are zero.
    Multiple events at one action add. Other streams do not advance this clock.
    """

    spans: tuple[TrainableSpan, ...]
    rewards: tuple[tuple[int, float], ...]

    def __post_init__(self) -> None:
        if not self.spans:
            raise ValueError("a reward stream requires at least one sampled action")
        length = 0
        previous_end = (-1, 0)
        for span in self.spans:
            if min(span.node_index, span.node_start, span.sample_index, span.sample_start) < 0 or span.length <= 0:
                raise ValueError("invalid reward stream span coordinates")
            if (span.node_index, span.node_start) < previous_end:
                raise ValueError("reward stream spans must follow generation order without overlap")
            previous_end = (span.node_index, span.node_start + span.length)
            length += span.length

        events: dict[int, list[float]] = {}
        for index, reward in self.rewards:
            if type(index) is not int or not 0 <= index < length:
                raise ValueError(f"reward event index {index!r} is outside the stream of {length} actions")
            if not -FLOAT32_MAX <= reward <= FLOAT32_MAX:
                raise ValueError("reward stream events must be in the finite float32 range")
            events.setdefault(index, []).append(reward)
        combined = tuple((i, math.fsum(rewards)) for i, rewards in sorted(events.items()))
        if any(abs(value) > FLOAT32_MAX for _, value in combined):
            raise ValueError("combined reward stream events exceed the finite float32 range")
        object.__setattr__(self, "spans", tuple(self.spans))
        object.__setattr__(self, "rewards", combined)

    @classmethod
    def terminal(cls, spans: Iterable[TrainableSpan], reward: float) -> RewardStream:
        """Place a single reward after the last action of this stream."""
        owned = tuple(spans)
        return cls(owned, ((sum(span.length for span in owned) - 1, reward),))


ValueRewards = float | tuple[RewardStream, ...]


@dataclass(frozen=True)
class ValueTrajectorySample:
    token_ids: tuple[int, ...]
    mask: tuple[bool, ...]
    sampled_mask: tuple[bool, ...]


@dataclass(frozen=True)
class ValueTrajectory:
    samples: tuple[ValueTrajectorySample, ...]
    training_layout: TrainingLayout | None
    reward: ValueRewards
    prefix: TokenPrefix | None
    env_name: str
    group_id: str
    policy_version: int

    def __post_init__(self) -> None:
        if not isinstance(self.reward, tuple) or not self.reward:
            return
        if self.training_layout is None:
            raise ValueError("explicit reward streams require a materialized training layout")
        # A stream may own a subrange of a canonical span, but never a context
        # token, a duplicate prefix copy, or an action owned by another stream.
        layout_spans = self.training_layout.trainable_spans
        starts = [(span.node_index, span.node_start) for span in layout_spans]
        spans = sorted(
            (span for stream in self.reward for span in stream.spans),
            key=lambda span: (span.node_index, span.node_start),
        )
        previous_end = (-1, 0)
        for span in spans:
            start = (span.node_index, span.node_start)
            if start < previous_end:
                raise ValueError("reward streams cannot share an action")
            previous_end = (span.node_index, span.node_start + span.length)
            index = bisect_right(starts, start) - 1
            owner = layout_spans[index] if index >= 0 else None
            sample = self.samples[span.sample_index] if span.sample_index < len(self.samples) else None
            if (
                owner is None
                or sample is None
                or span.sample_start + span.length > len(sample.mask)
                or not all(sample.mask[span.sample_start : span.sample_start + span.length])
                or owner.node_index != span.node_index
                or owner.sample_index != span.sample_index
                or span.node_start + span.length > owner.node_start + owner.length
                or span.sample_start - owner.sample_start != span.node_start - owner.node_start
            ):
                raise ValueError(f"reward stream span {span} is outside its uniquely trainable actions")

    def credit_masks(self) -> tuple[Sequence[bool], ...]:
        """Critic supervision in sample coordinates, independent of policy filtering."""
        if not isinstance(self.reward, tuple):
            return tuple(sample.mask for sample in self.samples)
        masks = tuple([False] * len(sample.mask) for sample in self.samples)
        for stream in self.reward:
            for span in stream.spans:
                masks[span.sample_index][span.sample_start : span.sample_start + span.length] = [True] * span.length
        return masks


def snapshot_value_trajectory(
    samples: Sequence[TrainingSample],
    *,
    sampled_masks: Sequence[Sequence[bool]],
    layout: TrainingLayout | None,
    reward: ValueRewards,
    prefix: TokenPrefix | None = None,
    env_name: str = "",
    group_id: str = "",
    policy_version: int = 0,
) -> ValueTrajectory:
    owned = []
    for sample, sampled_mask in zip(samples, sampled_masks, strict=True):
        if not len(sample.token_ids) == len(sample.mask) == len(sampled_mask):
            raise ValueError("value trajectory token and mask streams must align")
        if any(trainable and not sampled for trainable, sampled in zip(sample.mask, sampled_mask, strict=True)):
            raise ValueError("value trajectory train mask must follow native sampled provenance")
        owned.append(
            ValueTrajectorySample(
                token_ids=tuple(sample.token_ids),
                mask=tuple(sample.mask),
                sampled_mask=tuple(sampled_mask),
            )
        )
    return ValueTrajectory(
        samples=tuple(owned),
        training_layout=layout,
        reward=reward if isinstance(reward, tuple) else float(reward),
        prefix=prefix,
        env_name=env_name,
        group_id=str(group_id),
        policy_version=policy_version,
    )
