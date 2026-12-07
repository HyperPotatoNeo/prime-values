"""TrainSink: three-level rollout sink for the training side.

1. ``process_rollout`` — eager per-rollout tokenization (overlaps with
   dispatcher producing more rollouts), then the env algorithm's
   ``finalize_rollout`` (rollout-local scoring + any reference I/O). Errored
   rollouts skip this.
2. ``process_group`` — removes errored or sampleless rollouts, validates the
   surviving cohort, hands it to the env algorithm's ``finalize_group``
   (advantages + per-sample wire stamping), then runs pre-batch filters.
3. ``process_batch`` — applies post-batch filter annotations and assembles
   the trainer-bound ``TrainingSample`` list. Returns a ``TrainBatch``.

``add()`` returns ``TrainBatch | None``. I/O concerns (ship to trainer,
save_rollouts, monitor.log) live on the orchestrator.
"""

from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.value import ClassificationValueLossConfig
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.filters import RolloutFilter, apply_filters
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.proof_metrics import stamp_completed_proof_group, training_reward_sources
from prime_rl.orchestrator.trajectories import materialize_training_data
from prime_rl.orchestrator.types import Rollout, TrainBatch
from prime_rl.orchestrator.value_context import TokenPrefix, group_leave_one_out_prompts, value_context_renderer
from prime_rl.orchestrator.wire_compat import canonical_duel_fields
from prime_rl.transport import TrainingSample
from prime_rl.utils.async_utils import cancel_scoring_tasks, wait_for_scoring
from prime_rl.utils.logger import get_logger
from prime_rl.value.trajectory import snapshot_value_trajectory
from prime_rl.value.transport import ValueRolloutPublisher
from prime_rl.value.types import ValueTrainingRollout, ValueTrainingSample

if TYPE_CHECKING:
    from renderers.base import Renderer

    from prime_rl.duel.credit_audit import DuelCreditAudit


class PendingReplay:
    """Replay records owned by this orchestrator until their batch reaches the sender."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        # The dispatcher registers groups before issuing requests. Keep the exact decision
        # across interrupted settlement so shutdown can safely repeat the same publication.
        self.groups: dict[uuid.UUID, list[str]] = {}
        self.unshipped: set[str] = set()

    async def settle(self, group: uuid.UUID, keep: list[str]) -> None:
        from prime_rl.utils.replay_files import settle_group

        self.groups[group] = keep
        await asyncio.to_thread(settle_group, self.directory, group, keep)
        self.unshipped.update(keep)
        del self.groups[group]

    async def retire(self, keys: list[str]) -> None:
        from prime_rl.utils.replay_files import retire_records

        if keys:
            await asyncio.to_thread(retire_records, self.directory, keys)
            self.unshipped.difference_update(keys)

    def close(self) -> None:
        from prime_rl.utils.replay_files import retire_records, settle_group

        # Dispatcher has stopped. Queued, cancelled and incomplete groups can no longer
        # ship. Other orchestrators and previously published batches have different owners.
        for group, keep in self.groups.items():
            settle_group(self.directory, group, keep)
            self.unshipped.update(keep)
        self.groups.clear()
        retire_records(self.directory, self.unshipped)
        self.unshipped.clear()


def _shared_judge(rollout) -> bool:
    return getattr(rollout, "info", {}).get("prime_rl_duel_rl", {}).get("version") == 3


def _retained_samples(rollout):
    drops = getattr(rollout, "duel_stream_drops", None)
    if not drops:
        return rollout.samples
    return [s for s in rollout.samples if ("judge" if s.judge_loss_weight is not None else "actor") not in drops]


def _batch_tokens(rollout):
    if _shared_judge(rollout) or getattr(rollout, "duel_actor_positions", None) is not None:
        return sum(len(s.token_ids) for s in _retained_samples(rollout))
    return rollout.num_total_tokens


def replay_keys(samples: list[TrainingSample]) -> list[str]:
    return [sample.replay_key for sample in samples if sample.replay_key is not None]


class TrainSink:
    """Three-level train sink. Constructed once, fed via ``add(rollout)``."""

    credit_audit: DuelCreditAudit | None = None
    replay: PendingReplay | None = None

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        tokenizer,
        renderer: Renderer,
        train_envs: TrainEnvs,
        mm_token_type_ids_mapping: dict[int, int] | None,
        batch_size: int | None,
        token_batch_size: int | None,
        pre_filters: list[RolloutFilter],
        post_filters: list[RolloutFilter],
        value_publisher: ValueRolloutPublisher | None = None,
        credit_audit: DuelCreditAudit | None = None,
    ) -> None:
        assert (batch_size is None) != (token_batch_size is None), (
            "Exactly one of batch_size / token_batch_size must be set"
        )
        self.credit_audit = credit_audit
        if config.sampler_replay_directory is not None:
            self.replay = PendingReplay(config.sampler_replay_directory)
        self.value_config = config.value_function
        self.tokenizer = tokenizer
        self.renderer = renderer
        self.train_envs = train_envs
        self.mm_token_type_ids_mapping = mm_token_type_ids_mapping
        self.batch_size = batch_size
        self.token_batch_size = token_batch_size
        assert config.max_inflight_rollouts is not None
        self._empty_batch_rollout_limit = config.max_inflight_rollouts
        self._last_empty_batch_progress = 0
        self.pre_filters = pre_filters
        self.post_filters = post_filters
        self._value_publisher = value_publisher
        self._value_seq_len: int | None = None
        self._value_loss = config.value_function.loss if config.value_function is not None else None
        self._value_privileged_context = (
            config.value_function.privileged_context if config.value_function is not None else "task"
        )
        self._next_value_rollout_id = 0
        if value_publisher is not None:
            assert config.value_function is not None
            assert config.value_function.model is not None
            self._value_seq_len = config.value_function.model.seq_len

        # Keyed by the dispatcher's group UUID. ``(env_name, task_idx)``
        # isn't unique — the same task can be re-sampled while an
        # earlier group is still in flight
        self.pending_rollouts: TrainRollouts = TrainRollouts()
        self.pending_groups: dict[tuple[str, uuid.UUID], list[Rollout]] = defaultdict(list)
        self.pending_batch: list[Rollout] = []
        # Running token total of ``pending_batch`` (token-batched runs), kept in
        # sync on append/pop so the readiness check never re-walks the uncached
        # ``Trace.num_total_tokens`` graph property per arrival.
        self.pending_tokens: int = 0
        self.scoring_tasks: dict[int, asyncio.Task] = {}

        # Reset by the orchestrator after each ship via ``reset_pre_filter_stats``
        self.pre_filter_seen = 0
        self.pre_filter_dropped = 0
        self.pre_filter_dropped_by_name: dict[str, int] = {}

    def group_size_for(self, env_name: str) -> int:
        return self.train_envs.get(env_name).config.group_size

    def in_progress_groups(self) -> list[list[Rollout]]:
        """Per-rollout groups currently accumulating in ``pending_groups`` —
        i.e. groups that haven't hit ``group_size`` yet, so the pipeline log
        can reflect partial-group progress. Skips group-scoring envs (whose
        rollouts only make sense as a unit — the user expects per-group
        fill, not per-rollout, for those)."""
        out: list[list[Rollout]] = []
        for rollouts in self.pending_groups.values():
            if not rollouts:
                continue
            env_name = rollouts[0].env_name
            if self.train_envs.get(env_name).requires_group_scoring:
                continue
            out.append(rollouts)
        return out

    def batch_progress(self) -> tuple[int, int, str]:
        """``(current, target, unit)`` for the train batch — counts only
        ``pending_batch`` (survivors of finalized groups, queued for the
        trainer), so it's an honest 0→target fill. Partial-group arrivals are
        reported separately by ``buffered_count()``."""
        if self.batch_size is not None:
            return len(self.pending_batch), self.batch_size, "rollouts"
        assert self.token_batch_size is not None
        return self.pending_tokens, self.token_batch_size, "tokens"

    def buffered_count(self) -> int:
        """Rollouts that have arrived but sit in not-yet-complete groups
        (non-group-scoring envs) — buffered in the sink ahead of the batch."""
        return sum(len(group) for group in self.in_progress_groups())

    def pending_batch_by_env(self) -> dict[str, int]:
        """Per-env breakdown of ``batch_progress()`` (``pending_batch`` only);
        values sum to the aggregate."""
        counts: dict[str, int] = defaultdict(int)
        for r in self.pending_batch:
            counts[r.env_name] += 1
        return dict(counts)

    async def add(self, rollout: Rollout) -> TrainBatch | None:
        """Process one arrival; finalize the group on the ``group_size``-th
        arrival; return a ``TrainBatch`` if the batch threshold is met."""
        await self.process_rollout(rollout)
        env_name = rollout.env_name
        self.pending_rollouts.append(rollout)
        group_key = (env_name, rollout.group_id)
        self.pending_groups[group_key].append(rollout)
        group_completed = False
        if len(self.pending_groups[group_key]) >= self.group_size_for(env_name):
            await self.process_group(group_key)
            group_completed = True
        ready = (
            len(self.pending_batch) >= self.batch_size
            if self.batch_size is not None
            else self.pending_tokens >= (self.token_batch_size or 0)
        )
        if ready:
            if self.replay is None:
                return self.process_batch()
            discarded = []
            batch = self.process_batch(discarded)
            await self.replay.retire(discarded)
            return batch
        if group_completed:
            settled = self._pop_settled_rollouts(minimum=self._empty_batch_rollout_limit)
            if settled:
                progress = self._queued_batch_progress()
                made_progress = progress > self._last_empty_batch_progress
                self._last_empty_batch_progress = progress
                return TrainBatch(
                    rollouts=settled,
                    samples=[],
                    shipped_value_version_min=None,
                    empty_batch_made_progress=made_progress,
                )
        return None

    def _queued_batch_progress(self) -> int:
        return len(self.pending_batch) if self.batch_size is not None else self.pending_tokens

    def _pop_settled_rollouts(self, *, minimum: int = 1) -> TrainRollouts:
        """Pop finalized arrivals that are no longer eligible for a future batch."""
        retained_ids = {id(rollout) for rollout in self.pending_batch}
        retained_ids.update(id(rollout) for group in self.pending_groups.values() for rollout in group)
        settled = TrainRollouts([rollout for rollout in self.pending_rollouts if id(rollout) not in retained_ids])
        if len(settled) < minimum:
            return TrainRollouts()
        self.pending_rollouts = TrainRollouts(
            [rollout for rollout in self.pending_rollouts if id(rollout) in retained_ids]
        )
        return settled

    async def process_rollout(self, rollout: Rollout) -> None:
        """Build training samples from the rollout's Trace (one per branch), walking the
        message graph. Training is renderer-only across all modes (RL/OPD student, SFT teacher),
        so every node already carries its tokens. Errored rollouts are dropped at the group
        level, so skip them here."""
        if rollout.has_error or not rollout.trainable:
            return
        env = self.train_envs.get(rollout.env_name)
        algorithm = env.algorithm
        info = canonical_duel_fields(getattr(rollout, "info", {}))
        if ("prime_rl_duel_rl" in info) != (getattr(getattr(algorithm, "config", None), "type", None) == "duel_rl"):
            raise ValueError("duel_rl trajectories require duel_rl and its explicit role contract")
        config = getattr(algorithm, "config", None)
        value_enabled = algorithm.value_evaluator is not None
        if getattr(config, "trainable_turns", None) is not None:
            from prime_rl.duel.trajectory import select_training_turns

            select_training_turns(rollout, config.trainable_turns, value_enabled=value_enabled)
        if "prime_rl_reward" in info and not (
            getattr(config, "type", None) in ("grpo", "max_rl")
            and getattr(config, "require_resolved_reward", False) is True
        ):
            raise ValueError("prime_rl_reward trajectories require GRPO or MaxRL with require_resolved_reward=true")
        if value_enabled and _shared_judge(rollout):
            raise ValueError("shared-policy judge episodes require the actor group baseline")
        task_prompt = getattr(rollout.task.data, "value_function_prompt", None) if value_enabled else None
        if value_enabled and self._value_privileged_context == "group_leave_one_out" and task_prompt is not None:
            raise ValueError(
                "task value_function_prompt cannot be combined with "
                "value_function.privileged_context='group_leave_one_out' "
                f"(env={rollout.env_name!r}, task={rollout.task.data.idx})"
            )
        options = getattr(env, "sampling_args", {}).get("extra_body", {}).get("extra_args") or {}
        materialization = await asyncio.to_thread(
            materialize_training_data,
            rollout,
            env_name=rollout.env_name,
            mm_token_type_ids_mapping=self.mm_token_type_ids_mapping,
            action_loss_type=algorithm.action_loss_type,
            capture_sampled_masks=value_enabled,
            capture_policy_versions=env.sampler.samples_from_live_policy,
            capture_layout=self.credit_audit is not None
            or (value_enabled and getattr(algorithm, "requires_value_layout", False)),
            score_centering_top_k=options.get("score_centering_top_k"),
            sampler_replay=options.get("sampler_replay", False),
        )
        samples = materialization.samples
        value_prefix = self._build_value_prefix(
            rollout,
            samples,
            prompt=task_prompt if self._value_privileged_context == "task" else None,
            enabled=value_enabled,
        )
        rollout.samples = samples
        rollout.training_layout = materialization.layout
        rollout.value_prefix = value_prefix
        if value_enabled:
            rollout.value_trajectory = snapshot_value_trajectory(
                samples,
                sampled_masks=materialization.sampled_masks,
                layout=materialization.layout,
                reward=float(rollout.reward),
                prefix=value_prefix,
                env_name=rollout.env_name,
                group_id=str(rollout.group_id),
                policy_version=rollout.policy_version,
            )
        # Arrival phase: rollout-local scoring (raw reward, echo observation
        # weighting, opd/opsd reference logprobs) runs as soon as the rollout is
        # tokenized — before its group is complete.
        self.scoring_tasks[id(rollout)] = asyncio.create_task(
            algorithm.finalize_rollout(rollout),
            name=f"score-{rollout.env_name}-{rollout.group_id}",
        )

    async def process_group(self, group_key: tuple[str, uuid.UUID]) -> None:
        if self.replay is None:
            await self._finalize_group(group_key, None)
            return
        keep = []
        await self._finalize_group(group_key, keep)
        await self.replay.settle(group_key[1], keep)

    async def _finalize_group(self, group_key: tuple[str, uuid.UUID], keep: list[str] | None) -> None:
        """Finalize one group: remove unusable rollouts, enforce the algorithm's
        minimum cohort, assign credit, queue critic data, and run pre-filters."""
        group = self.pending_groups.pop(group_key, [])
        if not group:
            return
        stamp_completed_proof_group(group)
        env_name = group[0].env_name
        task_idx = group[0].task.data.idx
        num_errored = sum(r.has_error for r in group)
        # A real game ending before a selected turn is still an observed group member.
        survivors = [
            r for r in group if not r.has_error and (r.samples or getattr(r, "duel_actor_positions", None) == ())
        ]
        num_without_samples = len(group) - len(survivors) - num_errored
        if self.credit_audit is not None:
            for r in group:
                if r.has_error or (not r.samples and getattr(r, "duel_actor_positions", None) != ()):
                    self.credit_audit.drop_unmaterialized(r)
        scoring_tasks = [self.scoring_tasks[id(rollout)] for rollout in group if id(rollout) in self.scoring_tasks]
        await wait_for_scoring(scoring_tasks)
        # On failure the original error reaches the supervisor immediately. Keep
        # its siblings owned until the supervisor's bounded teardown joins them.
        for rollout in group:
            self.scoring_tasks.pop(id(rollout), None)

        # Group-scoring envs: any unusable rollout makes survivors' rewards
        # unsafe because their rewards were computed relative to the full group.
        env = self.train_envs.get(env_name)
        source_outcomes = (
            self.credit_audit.group_outcomes(group_key[1], survivors, env.algorithm.config)
            if self.credit_audit is not None
            else None
        )
        shared_judge = bool(survivors) and all(_shared_judge(r) for r in survivors)
        partial = (num_errored > 0 or num_without_samples > 0) and env.requires_group_scoring
        if shared_judge and (partial or len(survivors) < env.algorithm.minimum_group_size):
            # A missing outer peer invalidates relative actor grades in a group-scored task.
            # Same-prefix judge siblings all belong to this one surviving opening.
            reason = "partial_group_score" if partial else "insufficient_siblings"
            for rollout in survivors:
                rollout.duel_stream_drops["actor"] = reason
        if partial and not shared_judge:
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (errored={num_errored}, no_samples={num_without_samples}) | "
                "dropped: group-scored partial"
            )
            if self.credit_audit is not None:
                for r in survivors:
                    self.credit_audit.drop(r, "partial_group_score")
            return
        if not survivors:
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (errored={num_errored}, no_samples={num_without_samples}) | "
                "dropped: no trainable survivors"
            )
            return
        group_value_context = (
            self._value_privileged_context == "group_leave_one_out" and env.algorithm.value_evaluator is not None
        )
        if group_value_context:
            expected = self.group_size_for(env_name)
            if len(group) != expected:
                raise RuntimeError(
                    "group_leave_one_out value context reached an invalid group barrier "
                    f"(env={env_name!r}, task={task_idx}, rollouts={len(group)}, expected={expected})"
                )
            if len(survivors) != expected:
                get_logger().debug(
                    f"Finished group | env={env_name} task_idx={task_idx} | "
                    f"rollouts={len(group)} (survivors={len(survivors)}, required={expected}) | "
                    "dropped: privileged context requires the complete group"
                )
                if self.credit_audit is not None:
                    for r in survivors:
                        self.credit_audit.drop(r, "partial_value_context")
                return
        if not shared_judge and len(survivors) < env.algorithm.minimum_group_size:
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (survivors={len(survivors)}, "
                f"required={env.algorithm.minimum_group_size}) | dropped: insufficient siblings"
            )
            if self.credit_audit is not None:
                for r in survivors:
                    self.credit_audit.drop(r, "insufficient_siblings")
            return

        # The algorithm resolves credit eligibility before requesting any peer
        # prompts. Every survivor remains available as another recipient's peer.
        if group_value_context:
            if any(rollout.value_trajectory is None for rollout in survivors):
                raise RuntimeError("value trajectory was not captured before group finalization")
            await env.algorithm.finalize_group(survivors, build_value_prefixes=self._build_group_value_prefixes)
        else:
            await env.algorithm.finalize_group(survivors)
        if self.credit_audit is not None:
            self.credit_audit.expect(survivors, source_outcomes, env.algorithm.config, self.value_config)
        self._publish_value_rollouts(survivors)

        if self.credit_audit is not None:
            expected_drops = self.credit_audit.apply_filters(survivors, self.pre_filters)
        elif self.pre_filters:
            apply_filters(self.pre_filters, survivors)
        filtered_by_name: dict[str, int] = {}
        num_filtered = 0
        for r in survivors:
            self.pre_filter_seen += 1
            info = canonical_duel_fields(getattr(r, "info", {}))
            if info.get("prime_rl_reward_exclude", False):
                r.is_filtered = True
            dropped = r.is_filtered or info.get("prime_rl_duel_rl_exclude", False)
            if self.credit_audit is not None:
                reason = expected_drops[id(r)]
                self.credit_audit.check_filter(r, reason, dropped)
                if dropped:
                    self.credit_audit.drop(r, reason or "unexpected_pre_filter")
            if dropped:
                self.pre_filter_dropped += 1
                num_filtered += 1
                for name, hit in r.filter_results.items():
                    if hit:
                        self.pre_filter_dropped_by_name[name] = self.pre_filter_dropped_by_name.get(name, 0) + 1
                        filtered_by_name[name] = filtered_by_name.get(name, 0) + 1
                continue
            # Reset annotations so the post-batch filter pass starts clean
            r.filter_results = {}
            r.is_filtered = False
            self.pending_batch.append(r)
            if keep is not None:
                keep.extend(replay_keys(_retained_samples(r)))
            if self.token_batch_size is not None:
                self.pending_tokens += _batch_tokens(r)

        # Per-group summary. One line per finalized group; per-filter
        # detection breakdown lives at debug level in ``apply_filters``
        rewards = [r.reward for r in survivors]
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
        filter_str = ", ".join(f"{n}={c}" for n, c in filtered_by_name.items()) if filtered_by_name else "—"
        get_logger().debug(
            f"Finished group | env={env_name} task_idx={task_idx} | "
            f"rollouts={len(group)} (errored={num_errored}, no_samples={num_without_samples}, "
            f"filtered={num_filtered}) | "
            f"reward={avg_reward:.4f} | filters: {filter_str}"
        )

    def _build_value_prefix(
        self,
        rollout: Rollout,
        samples: list[TrainingSample],
        *,
        prompt: str | None,
        enabled: bool,
    ) -> TokenPrefix | None:
        if not enabled or self._value_seq_len is None or not samples:
            return None
        if prompt is None:
            return None
        if not isinstance(prompt, str):
            raise TypeError(
                f"value context prompt must be a string (env={rollout.env_name!r}, task={rollout.task.data.idx})"
            )
        if not prompt.strip():
            raise ValueError(
                "value context prompt must contain non-whitespace text "
                f"(env={rollout.env_name!r}, task={rollout.task.data.idx})"
            )

        rendered = value_context_renderer(self.renderer).render_ids(
            [{"role": "system", "content": prompt}],
            add_generation_prompt=False,
        )
        prefix = TokenPrefix.from_rendered(
            rendered,
            [sample.token_ids for sample in samples],
            self.tokenizer.bos_token_id,
            context=f"env={rollout.env_name!r}, task={rollout.task.data.idx}",
        )
        for branch, sample in enumerate(samples):
            merged_length = len(sample.token_ids) + len(prefix.token_ids)
            if merged_length > self._value_seq_len:
                raise ValueError(
                    "conditioned value input exceeds value_function.model.seq_len "
                    f"(env={rollout.env_name!r}, task={rollout.task.data.idx}, branch={branch}, "
                    f"original_tokens={len(sample.token_ids)}, prefix_tokens={len(prefix.token_ids)}, "
                    f"merged_tokens={merged_length}, seq_len={self._value_seq_len}); "
                    "increase the critic sequence length, shorten the privileged context, "
                    "or reduce the policy rollout length"
                )
        return prefix

    def _build_group_value_prefixes(self, rollouts: list[Rollout], recipients: list[int]) -> list[TokenPrefix]:
        prompts = group_leave_one_out_prompts(
            rollouts,
            recipients=recipients,
            special_tokens=getattr(self.tokenizer, "all_special_tokens", ()),
        )
        prefixes = [
            self._build_value_prefix(rollouts[index], rollouts[index].samples, prompt=prompt, enabled=True)
            for index, prompt in zip(recipients, prompts, strict=True)
        ]
        if any(prefix is None for prefix in prefixes):
            raise RuntimeError("group_leave_one_out prompt unexpectedly produced no value prefix")
        return [prefix for prefix in prefixes if prefix is not None]

    def _publish_value_rollouts(self, rollouts: list[Rollout]) -> None:
        if self._value_publisher is None:
            return
        trainable_rollouts = [
            rollout
            for rollout in rollouts
            if (rollout.value_trajectory is not None and rollout.value_trajectory.samples) or rollout.samples
        ]
        trainable_rollouts = [
            r for r in trainable_rollouts if r.value_trajectory is None or r.value_trajectory.reward != ()
        ]
        if not any(rollout.value_returns is not None for rollout in trainable_rollouts):
            return
        if not all(
            rollout.value_returns is not None and rollout.value_version is not None for rollout in trainable_rollouts
        ):
            raise RuntimeError("value evaluator did not attach concrete lambda-return targets")
        if any(rollout.value_trajectory is None for rollout in trainable_rollouts):
            raise RuntimeError("value trajectory was not captured before critic publication")
        assert self._value_seq_len is not None
        prepared: list[ValueTrainingRollout] = []
        for rollout in trainable_rollouts:
            assert rollout.value_returns is not None and rollout.value_version is not None
            trajectory = rollout.value_trajectory
            assert trajectory is not None
            samples: list[ValueTrainingSample] = []
            for branch, (sample, targets, credit_mask) in enumerate(
                zip(trajectory.samples, rollout.value_returns, trajectory.credit_masks(), strict=True)
            ):
                if isinstance(trajectory.reward, tuple) and not any(credit_mask):
                    continue
                if trajectory.prefix is not None:
                    token_ids = trajectory.prefix.apply(list(sample.token_ids))
                    mask = trajectory.prefix.lift(list(credit_mask), fill=False)
                    value_targets = trajectory.prefix.lift(targets, fill=0.0)
                else:
                    value_length = min(len(sample.token_ids), self._value_seq_len)
                    token_ids = list(sample.token_ids[:value_length])
                    mask = list(credit_mask[:value_length])
                    value_targets = targets[:value_length]
                if len(value_targets) != len(token_ids):
                    raise ValueError(
                        f"value sample token and target streams must align (env={rollout.env_name!r}, "
                        f"task={rollout.task.data.idx}, branch={branch})"
                    )
                if isinstance(self._value_loss, ClassificationValueLossConfig):
                    # Check the float32 targets that will reach the critic after context insertion
                    # and truncation. Prompt, padding and other uncredited positions have no target.
                    credited = np.asarray(value_targets, dtype=np.float32)[np.asarray(mask, dtype=bool)]
                    low, high = self._value_loss.tolerated_target_range
                    invalid = ~((credited >= low) & (credited <= high))
                    if invalid.any():
                        raise ValueError(
                            f"classification value target {credited[invalid][0]} is outside "
                            f"reward_range={self._value_loss.reward_range} (env={rollout.env_name!r}, "
                            f"task={rollout.task.data.idx}, branch={branch})"
                        )
                samples.append(
                    ValueTrainingSample(
                        token_ids=token_ids,
                        mask=mask,
                        targets=value_targets,
                    )
                )
            prepared.append(
                ValueTrainingRollout(
                    samples=samples,
                    rollout_id=self._next_value_rollout_id + len(prepared),
                    policy_version=trajectory.policy_version,
                    value_version=rollout.value_version,
                )
            )
        # Validate every sibling before committing any part of the group to replay.
        for item in prepared:
            self._value_publisher.publish(item)
            self._next_value_rollout_id += 1

    def process_batch(self, discarded_replay: list[str] | None = None) -> TrainBatch:
        """Pop a cohort off ``pending_batch`` (by rollout count when
        ``batch_size`` is set, by token count when ``token_batch_size`` is
        set), apply post-batch filter annotations, and assemble the
        trainer-bound ``TrainingSample`` list. Overflow stays for the next
        batch."""
        if self.batch_size is not None:
            cohort = self.pending_batch[: self.batch_size]
            self.pending_batch = self.pending_batch[self.batch_size :]
        else:
            assert self.token_batch_size is not None
            cut = 0
            running = 0
            for i, r in enumerate(self.pending_batch):
                running += _batch_tokens(r)
                cut = i + 1
                if running >= self.token_batch_size:
                    break
            cohort = self.pending_batch[:cut]
            self.pending_batch = self.pending_batch[cut:]
            self.pending_tokens -= running

        replay_before_filter = (
            {id(r): set(replay_keys(_retained_samples(r))) for r in cohort} if discarded_replay is not None else {}
        )
        if self.credit_audit is not None:
            expected_drops = self.credit_audit.apply_filters(cohort, self.post_filters)
        elif self.post_filters:
            apply_filters(self.post_filters, cohort)

        # Samples are pre-built by ``process_rollout``; ``process_group`` already stamped the
        # advantage stream and loss routing on each sample. Filtered rollouts don't ship.
        shipped_rollouts = [
            rollout
            for rollout in cohort
            if not rollout.is_filtered
            and not canonical_duel_fields(getattr(rollout, "info", {})).get("prime_rl_duel_rl_exclude", False)
            and not getattr(rollout, "info", {}).get("prime_rl_reward_exclude", False)
        ]
        if discarded_replay is not None:
            shipped = {id(r) for r in shipped_rollouts}
            for rollout in cohort:
                kept = replay_keys(_retained_samples(rollout)) if id(rollout) in shipped else []
                discarded_replay.extend(replay_before_filter[id(rollout)].difference(kept))
        credit_episodes = None
        if self.credit_audit is not None:
            sent = {id(r) for r in shipped_rollouts}
            credit_episodes = []
            for r in cohort:
                reason = expected_drops[id(r)]
                self.credit_audit.check_filter(r, reason, id(r) not in sent)
                credit_episodes.append({**r.credit_expectation, "drop": reason})
        samples: list[TrainingSample] = []
        for rollout in shipped_rollouts:
            samples.extend(_retained_samples(rollout))
            samples.extend(getattr(rollout, "observation_samples", ()))
        value_versions = [rollout.value_version for rollout in shipped_rollouts if rollout.value_version is not None]

        # ``rollouts`` is the whole arrival window (errored + filtered + survivors); ``samples`` is
        # the shipped cohort's trainable payload. ``rollouts.effective`` / ``rollouts.metrics`` derive
        # the clean subset + metric views on demand. Successful batches consume the full arrival
        # window. Empty batches consume only finalized drops, retaining partial groups and overflow
        # survivors for the batch they may eventually join.
        if samples:
            rollouts = self.pending_rollouts
            self.pending_rollouts = TrainRollouts()
        else:
            rollouts = self._pop_settled_rollouts()
        self._last_empty_batch_progress = self._queued_batch_progress()
        return TrainBatch(
            rollouts=rollouts,
            samples=samples,
            shipped_value_version_min=min(value_versions, default=None),
            training_reward_sources=training_reward_sources(cohort, shipped_rollouts),
            credit_episodes=credit_episodes,
        )

    def reset_pre_filter_stats(self) -> None:
        self.pre_filter_seen = 0
        self.pre_filter_dropped = 0
        self.pre_filter_dropped_by_name.clear()

    async def stop(self) -> None:
        """Cancel rollout-local scoring left behind by partial groups.

        Once the final policy batch has shipped, some already-tokenized
        rollouts can still be waiting for siblings. Their scoring tasks are
        owned by this sink (not the dispatcher), so drain them explicitly
        before clients and evaluator endpoints are closed.
        """
        tasks = list(self.scoring_tasks.values())
        cancel_scoring_tasks(tasks)
        if tasks:
            await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
        self.scoring_tasks.clear()
        # A failed rollout may have returned before its own reference calls
        # finished cancelling. All rollout tasks have now exited.
        pending = [
            drain for env in self.train_envs for drain in getattr(env.algorithm, "pending_reference_cleanup", ())
        ]
        if pending:
            await asyncio.wait(pending)
        if self.replay is not None:
            await asyncio.to_thread(self.replay.close)
