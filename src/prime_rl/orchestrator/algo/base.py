"""The per-env algorithm runtime: the :class:`Algorithm` base class.

Each named class in this package *is* one training algorithm, one module per
algorithm: it owns the algorithm's two scoring hooks directly —
``score_rollout`` (per arrival) and ``score_group`` (per group) — and declares
which loss component its action tokens feed (``action_loss_type``). Reading a
module top to bottom reads the algorithm; writing your own is subclassing
:class:`Algorithm` and overriding the hooks its signal needs. Shared rollout-credit
math (group baselines and GAE) lives as plain functions in
``advantage.py``;
duplication of orchestration between similar algorithms (e.g. OPD and OPSD) is
accepted so each module stays self-contained.

The two hooks are one scope-and-timing ladder — the wider scope is unlocked by
a later barrier, so the two axes coincide. Both are ``async`` (either may do
I/O); a hook that only does advantage math never awaits:

- ``score_rollout(rollout)`` — one rollout, on arrival: rollout-local signals
  (raw reward, process rewards, echo's observation weighting) *and* per-rollout
  I/O against another model — an inference pool the algorithm connected in
  ``setup()`` (a frozen teacher) or the live policy (opsd's self-distillation),
  queried with bounded concurrency. No siblings.
- ``score_group(group)`` — the cohort, on group completion, *before* filtering
  (filters read the streams): group-relative credit (GRPO/MaxRL baselines).

How rollouts are *produced* is not the algorithm's concern: that is the env's
:class:`~prime_rl.orchestrator.sampler.Sampler`, and sample construction
(interleaving, with observation-token provenance via structural node
attribution) is pure pipeline.

The pipeline (train sink) drives each algorithm through its non-virtual
:meth:`Algorithm.finalize_rollout` / :meth:`Algorithm.finalize_group` methods
and reads the class declarations; it never branches on algorithm config fields
or model roles — liveness of a reference is the only runtime distinction.
prime-rl hosts exactly one model — the trainable policy, whose pool every
algorithm is handed (``self.policy_pool``): use it for anything that scores
against the live model (opsd's self-distillation teacher, an LLM judge, ...).
Every *frozen* model an algorithm needs is an external endpoint it *connects to*
(never launches) and owns, in :meth:`Algorithm.setup`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, cast

from prime_rl.configs.algorithm import ActionLossType, AlgoConfig, DuelRLAlgoConfig, FrozenModelConfig, GRPOAlgoConfig
from prime_rl.configs.value import ValueFunctionConfig
from prime_rl.orchestrator.algo.routing import stamp_advantages, stamp_loss_routing
from prime_rl.orchestrator.trajectories import TrainingLayout, iter_trainable_branches, materialize_training_data
from prime_rl.orchestrator.value_context import TokenPrefix
from prime_rl.utils.logger import get_logger
from prime_rl.value.credit import compute_value_result, sequential_value_layout, value_input
from prime_rl.value.trajectory import ValueRewards, ValueTrajectory, snapshot_value_trajectory

if TYPE_CHECKING:
    from renderers import RendererConfig

    from prime_rl.orchestrator.types import Rollout
    from prime_rl.utils.client import InferencePool
    from prime_rl.value.client import ValueEvaluatorClient


def validate_tokenizer_compatibility(policy_name: str, other_name: str) -> None:
    """Physical IDs (including added tokens) must denote the same tokens in both models."""
    if policy_name == other_name:
        return
    from renderers.base import load_tokenizer

    policy = load_tokenizer(policy_name)
    other = load_tokenizer(other_name)

    def decoder(tokenizer):
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError("cannot verify token-ID decoder compatibility for distinct slow-tokenizer artifacts")
        return backend.decoder.__getstate__() if backend.decoder is not None else None

    def special_roles(tokenizer):
        return {k: frozenset(v) if isinstance(v, list) else v for k, v in tokenizer.special_tokens_map.items()}

    if (
        decoder(policy) != decoder(other)
        or policy.get_vocab() != other.get_vocab()
        or special_roles(policy) != special_roles(other)
        or policy.added_tokens_decoder != other.added_tokens_decoder
    ):
        raise ValueError(f"tokenizer {other_name!r} is incompatible with policy token IDs from {policy_name!r}")


async def connect_frozen_pool(
    config: FrozenModelConfig, *, policy_pool: InferencePool, renderer_config: RendererConfig | None = None
) -> InferencePool:
    """Connect a client pool to an inline frozen model and wait for it to be
    ready. The endpoint is externally hosted — prime-rl connects and waits,
    never launches.

    When ``renderer_config`` is set, the pool's train client is the renderer
    (token-in/out) client — required when the frozen model *generates* rollouts
    (sft), so the rollout carries tokens. Left as plain chat-completions
    otherwise (opd/opsd read teacher logprobs via prefill, where the train
    client type is moot)."""
    from prime_rl.utils.client import FrozenRouteError, FrozenRouteGuard, setup_inference_pool

    if policy_pool is None or not policy_pool.tokenizer_name:
        raise ValueError("tokenwise distillation requires the policy tokenizer identity")
    guard = None
    # A configured LoRA alias is the mutable route even before its first publication.
    if config.name == (getattr(policy_pool, "lora_name", None) or policy_pool.model_name):
        if (config.is_elastic and config.router_url) or getattr(policy_pool, "router_url", None):
            raise FrozenRouteError(
                "same-named frozen and live models require direct endpoints, so use a distinct model name with DNS routing"
            )
        guard = FrozenRouteGuard(config.name, policy_pool)
        if not config.is_elastic:
            guard.check_urls(config.base_url)
    teacher_name = config.tokenizer_name or config.name
    await asyncio.to_thread(validate_tokenizer_compatibility, policy_pool.tokenizer_name, teacher_name)
    get_logger().info(f"Initializing frozen model pool (model={config.name}, base_url={', '.join(config.base_url)})")
    if renderer_config is not None:
        pool = await setup_inference_pool(
            config,
            model_name=config.name,
            train_client_type="renderer",
            renderer_config=renderer_config,
            tokenizer_name=teacher_name,
        )
    else:
        pool = await setup_inference_pool(config, model_name=config.name)
    try:
        await pool.wait_for_ready(config.name)
        if guard is not None:
            if config.is_elastic:
                guard.check_urls(client.base_url for client in pool.train_clients)
            pool.frozen_route_guard = guard
    except BaseException:
        await pool.stop()
        raise
    return pool


class Algorithm:
    """Base class for one env's training algorithm — the runtime of the
    algorithm config's per-token training signal (its sibling :class:`Sampler`
    interprets the ``sampling`` half).

    Everything on this class is yours to override; the pipeline drives the
    compilation through the non-virtual :meth:`finalize_rollout` /
    :meth:`finalize_group` methods and never calls anything else. The surface is:

    - declarations — which loss component the action tokens feed
      (``action_loss_type``);
    - lifecycle — :meth:`setup` connects client pools to the frozen models
      the algorithm declares, resolving each reference via :meth:`connect`;
    - the two scoring hooks, each ``async`` and given the :class:`Rollout`
      directly — read the trace, write credit via
      :meth:`Rollout.assign_advantages`. They are
      async so either stage may do I/O — e.g. a process-reward model or a
      teacher at arrival, or a judge at group time whose signal a pre-batch
      filter then reads; a hook that only does advantage math simply never
      awaits.

      - :meth:`score_rollout` — one rollout, on arrival: rollout-local credit,
        observation ce weights, or per-token results from a model the algorithm
        connected in :meth:`setup` (e.g. teacher reference logprobs). Default:
        nothing.
      - :meth:`score_group` — the cohort, *before* filtering (filters read the
        streams): group-relative credit. Default: nothing — rollouts keep
        ``advantages=None``, so advantage-based filters skip them.

    Rollout-local model I/O lives in :meth:`score_rollout` and runs at arrival,
    *before* pre-batch filters. Group-conditioned value evaluation waits for
    :meth:`finalize_group`, when every sibling trajectory is available. Both
    paths therefore pay compute on rollouts that may later be filtered.

    Constructed with the algorithm config it interprets plus the live policy
    pool (``self.policy_pool`` — always available, never closed by the
    algorithm). An algorithm that needs to tokenize (e.g. opsd's demonstration
    hint) builds its own renderer in :meth:`setup` from its config; the policy's
    renderer is not threaded in."""

    action_loss_type: ClassVar[ActionLossType] = "rl"
    requires_value_layout: ClassVar[bool] = False
    value_rewards_need_group = False

    @property
    def minimum_group_size(self) -> int:
        """Smallest surviving rollout group this algorithm can score."""
        return 1

    def __init__(
        self,
        config: AlgoConfig,
        policy_pool: InferencePool,
        *,
        value_evaluator: ValueEvaluatorClient | None = None,
        value_config: ValueFunctionConfig | None = None,
    ):
        self.config = config
        self.policy_pool = policy_pool
        self.connected_pools: list[InferencePool] = []  # frozen pools connected in setup(); closed at shutdown
        self.value_evaluator = value_evaluator
        self.value_config = value_config
        if (value_evaluator is None) != (value_config is None):
            raise ValueError("value evaluator and value config must be provided together")

    async def setup(self) -> None:
        """Connect client pools to the algorithm's frozen models — override
        and resolve each reference via :meth:`connect`. The base has nothing
        to connect."""

    def metrics(self) -> dict[str, float]:
        """Current algorithm-local metrics, without an environment prefix."""
        return {}

    def metric_keys(self) -> list[str]:
        """Stable metric names, including keys not yet present in ``metrics``."""
        return list(self.metrics())

    def state_dict(self) -> dict[str, Any]:
        """Small orchestrator-owned state persisted with policy checkpoints."""
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore orchestrator-owned state, rejecting it for stateless algorithms."""
        if state:
            raise ValueError(f"{type(self).__name__} is stateless but the checkpoint contains algorithm state")

    async def connect(self, reference: FrozenModelConfig) -> InferencePool:
        """Connect a client pool to a frozen model endpoint and track it in
        ``connected_pools`` — the host closes what the algorithm opened, at
        shutdown. The live policy is never connected here; opsd receives the
        policy pool directly."""
        pool = await connect_frozen_pool(reference, policy_pool=self.policy_pool)
        self.connected_pools.append(pool)
        return pool

    async def score_rollout(self, rollout: Rollout) -> None:
        """Arrival phase, one rollout, before its group is complete: write
        rollout-local credit (``rollout.assign_advantages``), observation ce
        weights (echo), or per-token results from a model — an inference pool
        connected in :meth:`setup`, or the live policy (opsd). No siblings, no
        group stats."""

    async def score_group(self, group: list[Rollout]) -> None:
        """Group phase, the finalized cohort, before filtering: write
        group-relative credit."""

    def value_rewards(self, group: list[Rollout]) -> list[ValueRewards]:
        """Supply one terminal payoff or independent streams of action rewards per rollout.

        The default runs after arrival-time scoring. Algorithms that need sibling
        outcomes set `value_rewards_need_group` and receive the finalized group.
        An empty stream tuple has no eligible critic targets.
        """
        return [float(rollout.reward) for rollout in group]

    def _attach_value_rewards(self, group: list[Rollout]) -> None:
        trajectories = [self._value_trajectory(r) for r in group]
        rewards = self.value_rewards(group)
        updated = [replace(trajectory, reward=reward) for trajectory, reward in zip(trajectories, rewards, strict=True)]
        for rollout, trajectory in zip(group, updated, strict=True):
            rollout.value_trajectory = trajectory

    async def finalize_rollout(self, rollout: Rollout) -> None:
        """Arrival phase (non-virtual): rollout-local scoring as each rollout is
        tokenized."""
        if rollout.samples:
            if self.value_evaluator is not None:
                self._value_trajectory(rollout)  # Freeze physical ownership before policy scoring.
            await self.score_rollout(rollout)
            if self.value_evaluator is not None and not self.value_rewards_need_group:
                self._attach_value_rewards([rollout])
                assert self.value_config is not None and rollout.value_trajectory is not None
                if (
                    self.value_config.privileged_context != "group_leave_one_out"
                    and rollout.value_trajectory.reward != ()
                ):
                    await self._evaluate_value(rollout)

    async def finalize_group(
        self,
        rollouts: list[Rollout],
        *,
        build_value_prefixes: Callable[[list[Rollout], list[int]], list[TokenPrefix]] | None = None,
    ) -> None:
        """Group phase (non-virtual): group-relative scoring, then stamp each
        sample's wire fields (the advantage stream + loss routing). After this
        the records are frozen — groups die at stamping."""
        if self.value_evaluator is not None:
            assert self.value_config is not None
            group_conditioned = self.value_config.privileged_context == "group_leave_one_out"
            if self.value_rewards_need_group:
                self._attach_value_rewards(rollouts)
            if group_conditioned or self.value_rewards_need_group:
                recipients = [i for i, r in enumerate(rollouts) if self._value_trajectory(r).reward != ()]
                eligible = [rollouts[i] for i in recipients]
                if group_conditioned and eligible:
                    if build_value_prefixes is not None:
                        prefixes = await asyncio.to_thread(build_value_prefixes, rollouts, recipients)
                        # Finish every render and length check before attaching any prefix.
                        conditioned = [
                            replace(self._value_trajectory(r), prefix=prefix)
                            for r, prefix in zip(eligible, prefixes, strict=True)
                        ]
                        for rollout, trajectory in zip(eligible, conditioned, strict=True):
                            rollout.value_trajectory = trajectory
                            rollout.value_prefix = trajectory.prefix
                    elif any(r.value_prefix is None for r in eligible):
                        raise RuntimeError(
                            "group_leave_one_out value context was not attached before group finalization"
                        )
                    await self._evaluate_value_group(eligible)
                elif eligible:
                    # Independent requests retain the ordinary per-rollout token budget.
                    async with asyncio.TaskGroup() as requests:
                        for rollout in eligible:
                            requests.create_task(self._evaluate_value(rollout))
        await self.score_group(rollouts)
        for rollout in rollouts:
            stamp_advantages(rollout)
            for sample in rollout.samples:
                stamp_loss_routing(sample, self.action_loss_type)

    async def _evaluate_value_group(self, rollouts: list[Rollout]) -> None:
        assert self.value_evaluator is not None
        assert self.value_config is not None
        trajectories = [self._value_trajectory(rollout) for rollout in rollouts]
        layouts = [self._sequential_value_layout(rollout) for rollout in rollouts]
        token_ids = [
            self._value_input(sample.token_ids, trajectory.prefix)
            for trajectory in trajectories
            for sample in trajectory.samples
        ]
        response = await self.value_evaluator.evaluate(token_ids)
        if len(response.values) != len(token_ids):
            raise ValueError(
                f"value evaluator returned {len(response.values)} branches for group request with {len(token_ids)}"
            )

        updates = []
        offset = 0
        for rollout, trajectory, layout in zip(rollouts, trajectories, layouts, strict=True):
            count = len(trajectory.samples)
            updates.append(
                self._compute_value_result(
                    rollout,
                    response.values[offset : offset + count],
                    layout=layout,
                )
            )
            offset += count
        for rollout, (predictions, advantages, returns) in zip(rollouts, updates, strict=True):
            rollout.value_predictions = predictions
            rollout.value_advantages = advantages
            rollout.value_returns = returns
            rollout.value_version = response.version

    async def _evaluate_value(self, rollout: Rollout) -> None:
        assert self.value_evaluator is not None
        layout = self._sequential_value_layout(rollout)
        trajectory = self._value_trajectory(rollout)
        response = await self.value_evaluator.evaluate(
            [self._value_input(sample.token_ids, trajectory.prefix) for sample in trajectory.samples]
        )
        self._assign_value_result(rollout, response.values, response.version, layout=layout)

    def _value_trajectory(self, rollout: Rollout) -> ValueTrajectory:
        trajectory = getattr(rollout, "value_trajectory", None)
        if trajectory is None:
            # Direct algorithm callers may supply samples without passing through the sink.
            if self.requires_value_layout and rollout.training_layout is None:
                physical = materialize_training_data(rollout, capture_layout=True)
                if len(physical.samples) != len(rollout.samples) or any(
                    given.token_ids != expected.token_ids or given.mask != expected.mask
                    for given, expected in zip(rollout.samples, physical.samples)
                ):
                    raise ValueError("value reward streams require the original physical training samples")
                rollout.training_layout = physical.layout
            branches = list(iter_trainable_branches(rollout))
            sampled_masks = (
                [branch.sampled_mask for branch, _ in branches]
                if branches
                else [sample.mask for sample in rollout.samples]
            )
            trajectory = snapshot_value_trajectory(
                rollout.samples,
                sampled_masks=sampled_masks,
                layout=rollout.training_layout,
                reward=rollout.reward,
                prefix=rollout.value_prefix,
                env_name=rollout.env_name,
                group_id=str(rollout.group_id),
                policy_version=rollout.policy_version,
            )
            rollout.value_trajectory = trajectory
        return trajectory

    def _value_input(self, token_ids: list[int], prefix: TokenPrefix | None = None) -> list[int]:
        assert self.value_config is not None and self.value_config.model is not None
        return value_input(token_ids, prefix, self.value_config.model.seq_len)

    def _sequential_value_layout(self, rollout: Rollout) -> TrainingLayout | None:
        assert self.value_config is not None
        config = cast(GRPOAlgoConfig | DuelRLAlgoConfig, self.config)
        return sequential_value_layout(
            self._value_trajectory(rollout),
            self.value_config,
            uses_policy_gae=config.baseline.uses_policy_gae,
            branch_semantics=getattr(config, "branch_semantics", None),
        )

    def _assign_value_result(
        self,
        rollout: Rollout,
        predictions: list[list[float]],
        version: int,
        *,
        layout: TrainingLayout | None = None,
    ) -> None:
        value_predictions, advantages, returns = self._compute_value_result(
            rollout,
            predictions,
            layout=layout,
        )
        rollout.value_predictions = value_predictions
        rollout.value_advantages = advantages
        rollout.value_returns = returns
        rollout.value_version = version

    def _compute_value_result(
        self,
        rollout: Rollout,
        predictions: list[list[float]],
        *,
        layout: TrainingLayout | None = None,
    ) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
        assert self.value_config is not None
        if layout is None:
            layout = self._sequential_value_layout(rollout)
        return compute_value_result(self._value_trajectory(rollout), predictions, self.value_config, layout=layout)
