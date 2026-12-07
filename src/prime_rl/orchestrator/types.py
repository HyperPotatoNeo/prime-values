"""Shared dataclasses for the orchestrator. Data carriers only; no behavior."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generic, Literal, Protocol

import verifiers.v1 as vf
from pydantic import ConfigDict, Field, computed_field
from verifiers.v1.task import DataT

from prime_rl.orchestrator.trajectories import TrainingLayout
from prime_rl.orchestrator.value_context import TokenPrefix
from prime_rl.transport import TrainingSample
from prime_rl.value.trajectory import ValueTrajectory

if TYPE_CHECKING:
    from prime_rl.orchestrator.metrics import EvalRollouts, TrainRollouts


@dataclass
class Policy:
    """Mutable shared view of the policy. Passed by reference so observers
    see new versions immediately."""

    version: int = 0
    model_name: str = ""


@dataclass
class Progress:
    """Persistent counters; ``step`` is the trainer-aligned step (1-indexed)."""

    step: int = 1
    total_tokens: int = 0
    total_samples: int = 0
    total_problems: int = 0


RolloutKind = Literal["train", "eval"]


@dataclass
class InflightRollout:
    """Per-task scheduling state in the dispatcher; one entry per in-flight
    ``run_rollout`` / ``run_group`` task."""

    kind: RolloutKind
    env_name: str
    group_id: uuid.UUID
    policy_version: int
    rollout_count: int
    client_config: vf.ClientConfig | None = None
    off_policy_steps: int = 0
    eval_step: int | None = None
    first_slot: int = 0


@dataclass
class GroupState:
    """Per-group dispatcher state: what's left to schedule + the pinned
    client (for prefix-cache hits)."""

    kind: RolloutKind
    env_name: str
    task_idx: int
    rollouts_to_schedule: int
    target_rollouts: int
    task_data: dict | None = None
    emitted: int = 0
    eval_step: int | None = None
    pinned_client: vf.ClientConfig | None = None
    policy_version_at_start: int = 0
    slot_metrics: dict[str, float] = field(default_factory=dict)


class Rollout(vf.Trace[DataT], Generic[DataT]):
    """A completed rollout: the env's typed ``vf.Trace`` *is* the rollout — prime-rl's
    orchestration metadata lives on it directly (set by the dispatcher once the rollout
    returns), so there's no wrapper. Train vs eval is the ``kind`` discriminator. All metadata
    fields are ``exclude=True``, so dumping a Rollout yields the canonical trace
    with preserved episode provenance in ``info``; orchestration-only fields are excluded.

    It is also the single currency the scoring hooks receive: a hook reads the trace
    directly (``rollout.reward``, ``rollout.nodes``, ``rollout.num_turns``) and writes
    credit through :meth:`assign_advantages` (scalar broadcast or per-token), which
    spreads over the samples' trainable (mask-True) tokens."""

    model_config = ConfigDict(arbitrary_types_allowed=True)  # ``samples`` holds msgspec structs

    kind: RolloutKind = Field(default="train", exclude=True)
    env_name: str = Field(default="", exclude=True)
    group_id: uuid.UUID = Field(default_factory=uuid.uuid4, exclude=True)
    policy_version: int = Field(default=0, exclude=True)
    off_policy_steps: int = Field(default=0, exclude=True)
    samples: list[TrainingSample] = Field(default_factory=list, exclude=True)
    # Rows with observation targets and no owned policy action. They ship with
    # the policy batch and do not enter the actor or critic credit trajectory.
    observation_samples: tuple[TrainingSample, ...] = Field(default=(), exclude=True)
    # Learner-owned dispositions for the independently filtered shared-policy streams.
    duel_stream_drops: dict[str, str] = Field(default_factory=dict, exclude=True)
    # Original zero-based actor positions retained in a learner-selected Duel graph.
    duel_actor_positions: tuple[int, ...] | None = Field(default=None, exclude=True)
    # Shallow normalized v1 graph for value peer prompts after learner turn selection.
    duel_value_peer_graph: dict | None = Field(default=None, exclude=True)
    credit_audit_slot: int | None = Field(default=None, exclude=True)
    credit_expectation: dict | None = Field(default=None, exclude=True)
    training_layout: TrainingLayout | None = Field(default=None, exclude=True)
    source_physical_trace: vf.WireTrace | None = Field(default=None, exclude=True)
    """Original producer trace when this rollout has an explicit training projection.
    Its full messages and provider usage describe generation; token arrays on this
    Rollout describe training. Never serialized as a second trace.
    """
    # Per-token rl advantage stream, full-length-N (= len(token_ids)) per
    # sample, concatenated across the rollout's samples in order; 0.0 on
    # non-trainable positions. None = no credit assigned (advantage-based
    # filters skip it; the wire ships no advantage stream).
    advantages: list[float] | None = Field(default=None, exclude=True)
    # Value-plane fields are nested per TrainingSample. They never ship to the
    # policy trainer; TrainSink publishes them on the independent value wire.
    value_predictions: list[list[float]] | None = Field(default=None, exclude=True)
    value_advantages: list[list[float]] | None = Field(default=None, exclude=True)
    value_returns: list[list[float]] | None = Field(default=None, exclude=True)
    value_version: int | None = Field(default=None, exclude=True)
    value_prefix: TokenPrefix | None = Field(default=None, exclude=True)
    value_trajectory: ValueTrajectory | None = Field(default=None, exclude=True)
    is_filtered: bool = Field(default=False, exclude=True)
    filter_results: dict[str, bool] = Field(default_factory=dict, exclude=True)
    eval_step: int | None = Field(default=None, exclude=True)

    @property
    def trainable(self) -> bool:
        return self.agent.trainable

    @property
    def agent_name(self) -> str:
        return self.agent.name

    @property
    def error(self) -> vf.Error | None:
        return self.last_error

    @property
    def is_truncated(self) -> bool:
        # Keep historical framework-limit flags alongside the native length marker.
        if self.stop_condition in {"context_length", "harness_timeout"}:
            return True
        return super().is_truncated if self.duel_actor_positions is None else self.source_physical_trace.is_truncated

    @property
    def generation_trace(self):
        """Use the complete physical game for observations after learner turn selection."""
        return self.source_physical_trace if self.duel_actor_positions is not None else self

    @computed_field
    @property
    def num_total_tokens(self) -> int:
        """Preserve PrimeRL's branch accounting for generation metrics and ordinary batching."""
        return sum(branch.num_total_tokens for branch in self.generation_trace.branches)

    @computed_field
    @property
    def num_output_tokens(self) -> int:
        return (
            super().num_output_tokens
            if self.duel_actor_positions is None
            else self.source_physical_trace.num_output_tokens
        )

    @property
    def num_turns(self) -> int:
        return super().num_turns if self.duel_actor_positions is None else self.source_physical_trace.num_turns

    @property
    def num_branches(self) -> int:
        return super().num_branches if self.duel_actor_positions is None else self.source_physical_trace.num_branches

    @computed_field
    @property
    def num_input_tokens(self) -> int:
        return self.num_total_tokens - self.num_output_tokens

    def assign_advantages(self, values: float | list[float]) -> None:
        """Write the rl advantage stream: a scalar broadcast over the
        rollout's trainable (mask-True) tokens (0.0 elsewhere), or a per-token
        list already aligned full-length to the samples' concatenated
        ``token_ids``. A rollout never assigned ships no advantage stream."""
        total = sum(len(sample.token_ids) for sample in self.samples)
        if isinstance(values, (int, float)):
            self.advantages = [
                float(values) if trainable else 0.0 for sample in self.samples for trainable in sample.mask
            ]
            return
        if len(values) != total:
            raise ValueError(
                f"per-token advantages must align with the rollout's tokens: "
                f"got {len(values)}, expected {total} (env '{self.env_name}')."
            )
        self.advantages = [float(v) for v in values]

    def scalar_advantage(self) -> float | None:
        """Scalar view of the per-token advantage stream for monitoring: the
        mean over assigned (non-zero) positions — exact for the uniform GRPO
        case, 0.0 for a zero-advantage group, None when no credit was assigned."""
        if not self.advantages:
            return None
        nonzero = [a for a in self.advantages if a != 0.0]
        return sum(nonzero) / len(nonzero) if nonzero else 0.0

    @property
    def is_trainable(self) -> bool:
        """Whether the rollout carries a training signal — a nonzero advantage on some token. A
        uniform-reward GRPO group (all-zero advantages) or an unscored rollout has no gradient."""
        return bool(self.advantages) and any(a != 0.0 for a in self.advantages)


@dataclass
class TrainBatch:
    """``rollouts`` is an arrival window (errored + filtered included; its
    ``.effective`` / ``.metrics`` views drive logging). ``samples`` is the trainer-bound payload (the
    shipped cohort's post-filter survivors) — an empty list means nothing ships, which would stall the
    trainer. Trainable counts derive from ``rollouts`` (``r.is_trainable``) and token totals from
    ``samples``, so neither is carried as a field. ``shipped_value_version_min``
    is computed from that exact shipped cohort, not from the arrival window.
    ``empty_batch_made_progress`` distinguishes bounded accounting flushes that
    advanced the queued batch from genuine no-progress empty batches. The orchestrator
    accumulates their observations into the next shipped step; they are not lost metrics."""

    rollouts: TrainRollouts
    samples: list[TrainingSample]
    shipped_value_version_min: int | None
    empty_batch_made_progress: bool = False
    training_reward_sources: dict[str, dict[str, int]] | None = None
    credit_episodes: list[dict] | None = None


@dataclass
class EvalBatch:
    """One env's eval epoch. ``rollouts`` is the full returned cohort (errored included); its
    ``.effective`` / ``.metrics`` views drive logging."""

    env_name: str
    step: int
    rollouts: EvalRollouts


class VersionObserver(Protocol):
    """Notified around each policy update; walked by the watcher.

    ``on_version_pending`` fires *before* the inference engines are paused for
    the weight update; ``on_new_version`` fires *after* the new weights are live
    and ``Policy`` has been mutated."""

    async def on_version_pending(self, step: int) -> None: ...

    async def on_new_version(self, step: int) -> None: ...
