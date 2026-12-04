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
from dataclasses import replace
from typing import TYPE_CHECKING

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.filters import RolloutFilter, apply_filters
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.trajectories import materialize_training_data
from prime_rl.orchestrator.types import Rollout, TrainBatch
from prime_rl.orchestrator.value_context import TokenPrefix, group_leave_one_out_prompts
from prime_rl.transport import TrainingSample
from prime_rl.utils.async_utils import safe_cancel_all
from prime_rl.utils.logger import get_logger
from prime_rl.value.trajectory import snapshot_value_trajectory
from prime_rl.value.transport import ValueRolloutPublisher
from prime_rl.value.types import ValueTrainingRollout, ValueTrainingSample

if TYPE_CHECKING:
    from renderers.base import Renderer


class TrainSink:
    """Three-level train sink. Constructed once, fed via ``add(rollout)``."""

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
    ) -> None:
        assert (batch_size is None) != (token_batch_size is None), (
            "Exactly one of batch_size / token_batch_size must be set"
        )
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
        self.pending_groups: dict[uuid.UUID, list[Rollout]] = defaultdict(list)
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
        self.pending_groups[rollout.group_id].append(rollout)
        group_completed = False
        if len(self.pending_groups[rollout.group_id]) >= self.group_size_for(env_name):
            await self.process_group(rollout.group_id)
            group_completed = True
        ready = (
            len(self.pending_batch) >= self.batch_size
            if self.batch_size is not None
            else self.pending_tokens >= (self.token_batch_size or 0)
        )
        if ready:
            return self.process_batch()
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
        value_enabled = algorithm.value_evaluator is not None
        task_prompt = getattr(rollout.task.data, "value_function_prompt", None) if value_enabled else None
        if value_enabled and self._value_privileged_context == "group_leave_one_out" and task_prompt is not None:
            raise ValueError(
                "task value_function_prompt cannot be combined with "
                "value_function.privileged_context='group_leave_one_out' "
                f"(env={rollout.env_name!r}, task={rollout.task.data.idx})"
            )
        materialization = await asyncio.to_thread(
            materialize_training_data,
            rollout,
            env_name=rollout.env_name,
            mm_token_type_ids_mapping=self.mm_token_type_ids_mapping,
            capture_sampled_masks=value_enabled,
            capture_policy_versions=env.sampler.samples_from_live_policy,
            rl_temperature=env.sampling_args["temperature"] if algorithm.action_loss_type == "rl" else None,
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

    async def process_group(self, group_id: uuid.UUID) -> None:
        """Finalize one group: remove unusable rollouts, enforce the algorithm's
        minimum cohort, assign credit, queue critic data, and run pre-filters."""
        group = self.pending_groups.pop(group_id, [])
        if not group:
            return
        env_name = group[0].env_name
        task_idx = group[0].task.data.idx
        num_errored = sum(r.has_error for r in group)
        num_without_samples = sum(not r.has_error and not r.samples for r in group)
        survivors = [r for r in group if not r.has_error and r.samples]
        scoring_tasks = [self.scoring_tasks.pop(id(rollout), None) for rollout in group]
        await asyncio.gather(*(task for task in scoring_tasks if task is not None))

        # Group-scoring envs: any unusable rollout makes survivors' rewards
        # unsafe because their rewards were computed relative to the full group.
        env = self.train_envs.get(env_name)
        if (num_errored > 0 or num_without_samples > 0) and env.requires_group_scoring:
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (errored={num_errored}, no_samples={num_without_samples}) | "
                "dropped: group-scored partial"
            )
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
                return
        if len(survivors) < env.algorithm.minimum_group_size:
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (survivors={len(survivors)}, "
                f"required={env.algorithm.minimum_group_size}) | dropped: insufficient siblings"
            )
            return

        if group_value_context:
            prefixes = await asyncio.to_thread(self._build_group_value_prefixes, survivors)
            if any(rollout.value_trajectory is None for rollout in survivors):
                raise RuntimeError("value trajectory was not captured before group finalization")
            for rollout, prefix in zip(survivors, prefixes, strict=True):
                rollout.value_prefix = prefix
                assert rollout.value_trajectory is not None
                rollout.value_trajectory = replace(rollout.value_trajectory, prefix=prefix)

        # Advantages + per-sample wire stamping (advantage stream, loss
        # routing) are the algorithm's job (finalize_group); the sink only
        # owns the grouping mechanics.
        await env.algorithm.finalize_group(survivors)
        self._publish_value_rollouts(survivors)

        # Preserve the per-call temperatures already materialized for RL actions.
        temperature = env.sampling_args["temperature"]
        for r in survivors:
            for sample in r.samples:
                if not sample.temperatures:
                    sample.temperatures = [temperature] * len(sample.token_ids)

        if self.pre_filters:
            apply_filters(self.pre_filters, survivors)
        filtered_by_name: dict[str, int] = {}
        num_filtered = 0
        for r in survivors:
            self.pre_filter_seen += 1
            if r.is_filtered:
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
            if self.token_batch_size is not None:
                self.pending_tokens += r.num_total_tokens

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

        rendered = self.renderer.render_ids(
            [{"role": "system", "content": prompt}],
            add_generation_prompt=False,
        )
        bos_token_id = self.tokenizer.bos_token_id
        branch_has_bos = [bos_token_id is not None and sample.token_ids[:1] == [bos_token_id] for sample in samples]
        if len(set(branch_has_bos)) != 1:
            raise ValueError(
                "all branches in a rollout must use the same BOS convention "
                f"(env={rollout.env_name!r}, task={rollout.task.data.idx})"
            )
        rendered_has_bos = bos_token_id is not None and rendered[:1] == [bos_token_id]
        if rendered_has_bos != branch_has_bos[0]:
            raise ValueError(
                "rendered value context and policy branches must use the same BOS convention "
                f"(env={rollout.env_name!r}, task={rollout.task.data.idx})"
            )
        prefix_token_ids = tuple(rendered[1:] if rendered_has_bos else rendered)
        if not prefix_token_ids:
            raise ValueError(
                f"value context rendered to no prefix tokens (env={rollout.env_name!r}, task={rollout.task.data.idx})"
            )
        prefix = TokenPrefix(
            token_ids=prefix_token_ids,
            insert_at=1 if rendered_has_bos else 0,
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

    def _build_group_value_prefixes(self, rollouts: list[Rollout]) -> list[TokenPrefix]:
        prompts = group_leave_one_out_prompts(
            rollouts,
            special_tokens=getattr(self.tokenizer, "all_special_tokens", ()),
        )
        prefixes = [
            self._build_value_prefix(rollout, rollout.samples, prompt=prompt, enabled=True)
            for rollout, prompt in zip(rollouts, prompts, strict=True)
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
        if not any(rollout.value_returns is not None for rollout in trainable_rollouts):
            return
        if not all(
            rollout.value_returns is not None and rollout.value_version is not None for rollout in trainable_rollouts
        ):
            raise RuntimeError("value evaluator did not attach concrete lambda-return targets")
        if any(rollout.value_trajectory is None for rollout in trainable_rollouts):
            raise RuntimeError("value trajectory was not captured before critic publication")
        assert self._value_seq_len is not None
        for rollout in trainable_rollouts:
            assert rollout.value_returns is not None and rollout.value_version is not None
            trajectory = rollout.value_trajectory
            assert trajectory is not None
            samples: list[ValueTrainingSample] = []
            for sample, targets in zip(trajectory.samples, rollout.value_returns, strict=True):
                if trajectory.prefix is not None:
                    token_ids = trajectory.prefix.apply(list(sample.token_ids))
                    mask = trajectory.prefix.lift(list(sample.mask), fill=False)
                    value_targets = trajectory.prefix.lift(targets, fill=0.0)
                else:
                    value_length = min(len(sample.token_ids), self._value_seq_len)
                    token_ids = list(sample.token_ids[:value_length])
                    mask = list(sample.mask[:value_length])
                    value_targets = targets[:value_length]
                samples.append(
                    ValueTrainingSample(
                        token_ids=token_ids,
                        mask=mask,
                        targets=value_targets,
                    )
                )
            self._value_publisher.publish(
                ValueTrainingRollout(
                    samples=samples,
                    rollout_id=self._next_value_rollout_id,
                    policy_version=trajectory.policy_version,
                    value_version=rollout.value_version,
                )
            )
            self._next_value_rollout_id += 1

    def process_batch(self) -> TrainBatch:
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
                running += r.num_total_tokens
                cut = i + 1
                if running >= self.token_batch_size:
                    break
            cohort = self.pending_batch[:cut]
            self.pending_batch = self.pending_batch[cut:]
            self.pending_tokens -= running

        if self.post_filters:
            apply_filters(self.post_filters, cohort)

        # Samples are pre-built by ``process_rollout``; ``process_group`` already stamped the
        # advantage stream and loss routing on each sample. Filtered rollouts don't ship.
        shipped_rollouts = [rollout for rollout in cohort if not rollout.is_filtered]
        samples: list[TrainingSample] = [sample for rollout in shipped_rollouts for sample in rollout.samples]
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
        self.scoring_tasks.clear()
        await safe_cancel_all(tasks)
