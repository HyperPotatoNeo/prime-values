import asyncio
import uuid
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prime_rl.configs.algorithm import GRPOAlgoConfig, MaxRLAlgoConfig
from prime_rl.configs.value import ValueFunctionConfig
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.max_rl import MaxRLAlgorithm
from prime_rl.orchestrator.filters import ZeroAdvantageFilter
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.types import Rollout
from prime_rl.orchestrator.value_context import TokenPrefix
from prime_rl.transport import TrainingSample
from prime_rl.value.trajectory import snapshot_value_trajectory


def _sample() -> TrainingSample:
    return TrainingSample(
        token_ids=[1, 2],
        mask=[False, True],
        logprobs=[0.0, -0.1],
        temperatures=[],
        env_name="test-env",
    )


def _rollout(
    *,
    has_error: bool = False,
    with_sample: bool = True,
    num_samples: int = 1,
    policy_version: int = 0,
    value_version: int = 0,
):
    samples = [_sample() for _ in range(num_samples)] if with_sample and not has_error else []
    return SimpleNamespace(
        env_name="test-env",
        task=SimpleNamespace(data=SimpleNamespace(idx=0)),
        has_error=has_error,
        trainable=True,
        samples=samples,
        reward=1.0,
        value_returns=[[0.0, 1.0] for _ in samples] if samples else None,
        value_version=value_version if samples else None,
        value_prefix=None,
        value_trajectory=snapshot_value_trajectory(
            samples,
            sampled_masks=[sample.mask for sample in samples],
            layout=None,
            reward=1.0,
            policy_version=policy_version,
        ),
        policy_version=policy_version,
        num_total_tokens=2,
        is_filtered=False,
        filter_results={},
    )


def _group_sink(
    group,
    *,
    minimum_group_size: int,
    value_publisher=None,
) -> tuple[TrainSink, SimpleNamespace]:
    algorithm = SimpleNamespace(minimum_group_size=minimum_group_size, finalize_group=AsyncMock())
    env = SimpleNamespace(
        algorithm=algorithm,
        requires_group_scoring=False,
        sampling_args={"temperature": 1.0},
    )
    sink = TrainSink.__new__(TrainSink)
    sink.pending_groups = {uuid.UUID(int=0): group}
    sink.scoring_tasks = {}
    sink.train_envs = SimpleNamespace(get=lambda _name: env)
    sink._value_publisher = value_publisher
    sink._value_loss = ValueFunctionConfig().loss
    sink._value_seq_len = 8 if value_publisher is not None else None
    sink._value_privileged_context = "task"
    sink._next_value_rollout_id = 0
    sink.pre_filters = []
    sink.pending_batch = []
    sink.token_batch_size = None
    sink.pending_tokens = 0
    sink.pre_filter_seen = 0
    sink.pre_filter_dropped = 0
    sink.pre_filter_dropped_by_name = {}
    return sink, env


def test_proof_group_is_observed_before_training_filters():
    from prime_rl.orchestrator.proof_metrics import proof_metrics

    async def run_test():
        group = [_rollout() for _ in range(8)]
        for i, r in enumerate(group):
            r.group_id = "proof-group"
            r.metrics = dict(proof_group_size=8, proof_sol_score=int(i == 0), proof_qwen_score=0, proof_rl_score=0)
            r.info = {}
        sink, _ = _group_sink(group, minimum_group_size=2)
        await sink.process_group(uuid.UUID(int=0))
        # Only the last sibling is in this reporting window, but the first
        # sibling's success must determine the completed group's pass@8.
        metrics = proof_metrics(group[-1:])
        assert metrics["sol/pass@1"] == 0
        assert metrics["sol/pass@8"] == 1
        assert metrics["rl/pass@8"] == 0
        assert [r.reward for r in group] == [1.0] * 8

    asyncio.run(run_test())


def test_reward_source_tally_uses_the_counted_batch_and_postfilter_survivors():
    counted = [_rollout() for _ in range(4)]
    overflow, failed_arrival = _rollout(), _rollout(has_error=True)
    for row in [*counted, overflow, failed_arrival]:
        row.info, row.metrics = {}, {"proof_sol_reward_selected": 1.0, "proof_rl_score": 1.0}
        row.advantages = [0.0, 0.5]
    counted[1].advantages = [0.0, 0.0]
    counted[1].metrics["duel_rl_valid_group_size"] = 1
    counted[2].metrics = {"proof_sol_reward_selected": 0.0, "proof_rl_score": 0.0}
    counted[3].metrics = {}
    sink, _ = _group_sink(counted, minimum_group_size=2)
    sink.pending_batch = [*counted, overflow]
    sink.pending_rollouts = TrainRollouts([*counted, overflow, failed_arrival])
    sink.batch_size = 4
    sink.post_filters = [ZeroAdvantageFilter(name="zero_advantage")]

    batch = sink.process_batch()
    assert len(batch.rollouts) == 6 and sink.pending_batch == [overflow]
    assert batch.samples == [counted[i].samples[0] for i in (0, 2, 3)]
    assert batch.training_reward_sources == {
        "sol": {"counted": 2, "resolved": 2, "eligible_counted": 1, "shipped": 1, "resolved_shipped": 1},
        "qwen": {"counted": 1, "resolved": 1, "eligible_counted": 1, "shipped": 1, "resolved_shipped": 1},
        "unknown": {"counted": 1, "resolved": 0, "eligible_counted": 0, "shipped": 1, "resolved_shipped": 0},
    }


@pytest.mark.parametrize(
    ("rewards", "resolved", "expected_advantages", "shipped"),
    [
        ([1.0, 0.0, 1.0], [True, True, False], [0.5, -0.5, 0.0], [0, 1]),
        ([1.0, 1.0, 0.0], [True, True, False], [0.0, 0.0, 0.0], [0, 1]),
        ([0.0, 0.0], [True, True], [0.0, 0.0], [0, 1]),
        ([1.0, 0.0], [True, False], [0.0, 0.0], []),
        ([1.0, 0.0], [False, False], [0.0, 0.0], []),
    ],
)
@pytest.mark.parametrize("max_rl", [False, True])
def test_resolved_reward_centering_and_exclusion_without_optional_filters(
    rewards, resolved, expected_advantages, shipped, max_rl
):
    async def run_test():
        group = [_rollout() for _ in rewards]
        for rollout, reward, valid in zip(group, rewards, resolved, strict=True):
            rollout.reward = reward
            rollout.info = {"prime_rl_reward": {"resolved": valid}}
            rollout.assign_advantages = Rollout.assign_advantages.__get__(rollout)
        sink, env = _group_sink(group, minimum_group_size=1)
        env.algorithm = (
            MaxRLAlgorithm(MaxRLAlgoConfig(require_resolved_reward=True), MagicMock())
            if max_rl
            else GRPOAlgorithm(GRPOAlgoConfig(require_resolved_reward=True), MagicMock())
        )
        expected = [a * 2 for a in expected_advantages] if max_rl else expected_advantages
        await sink.process_group(uuid.UUID(int=0))
        assert [r.advantages[1] for r in group] == expected
        assert [r.info["prime_rl_reward_exclude"] for r in group] == [i not in shipped for i in range(len(group))]
        assert [r.is_filtered for r in group] == [i not in shipped for i in range(len(group))]
        assert sink.pending_batch == [group[i] for i in shipped]
        # No optional filters: unresolved samples still cannot reach ANY trainer
        # loss. Retain resolved uniform groups' existing regularization behavior.
        sink.batch_size = len(group)
        sink.pending_rollouts = TrainRollouts(group)
        sink.post_filters = []
        assert sink.process_batch().samples == [group[i].samples[0] for i in shipped]

    asyncio.run(run_test())


@pytest.mark.parametrize(
    ("algorithm_type", "require_resolved_reward"), [("max_rl", False), ("echo", True), ("grpo", False)]
)
def test_reward_contract_cannot_bypass_resolution_through_another_algorithm(algorithm_type, require_resolved_reward):
    async def run_test():
        rollout = _rollout()
        rollout.info = {"prime_rl_reward": {"resolved": False}}
        sink, env = _group_sink([rollout], minimum_group_size=1)
        env.algorithm.config = SimpleNamespace(type=algorithm_type, require_resolved_reward=require_resolved_reward)
        with (
            patch("prime_rl.orchestrator.train_sink.materialize_training_data") as materialize,
            pytest.raises(ValueError, match="require GRPO or MaxRL with require_resolved_reward"),
        ):
            await sink.process_rollout(rollout)
        materialize.assert_not_called()

    asyncio.run(run_test())


def test_incomplete_leave_one_out_group_is_dropped():
    async def run_test() -> None:
        survivor = _rollout()
        sink, env = _group_sink([survivor, _rollout(has_error=True)], minimum_group_size=2)

        await sink.process_group(uuid.UUID(int=0))

        env.algorithm.finalize_group.assert_not_awaited()
        assert sink.pending_batch == []

    asyncio.run(run_test())


def test_partial_leave_one_out_group_with_two_survivors_is_scored():
    async def run_test() -> None:
        survivors = [_rollout(), _rollout()]
        sink, env = _group_sink([*survivors, _rollout(has_error=True)], minimum_group_size=2)

        await sink.process_group(uuid.UUID(int=0))

        env.algorithm.finalize_group.assert_awaited_once_with(survivors)
        assert sink.pending_batch == survivors

    asyncio.run(run_test())


def test_group_value_context_requires_the_complete_configured_group():
    async def run_test() -> None:
        survivors = [_rollout(), _rollout(), _rollout()]
        sink, env = _group_sink([*survivors, _rollout(has_error=True)], minimum_group_size=1)
        sink._value_privileged_context = "group_leave_one_out"
        sink.group_size_for = lambda _env_name: 4
        env.algorithm.value_evaluator = MagicMock()

        await sink.process_group(uuid.UUID(int=0))

        env.algorithm.finalize_group.assert_not_awaited()
        assert sink.pending_batch == []

    asyncio.run(run_test())


def _value_sink(publisher, *, seq_len: int = 8) -> TrainSink:
    sink = TrainSink.__new__(TrainSink)
    sink._value_publisher = publisher
    sink._value_loss = ValueFunctionConfig().loss
    sink._value_seq_len = seq_len
    sink._next_value_rollout_id = 0
    return sink


def _prefix_sink(*, seq_len: int = 8, bos_token_id: int | None = 1) -> TrainSink:
    sink = TrainSink.__new__(TrainSink)
    sink._value_seq_len = seq_len
    sink.renderer = MagicMock()
    sink.tokenizer = SimpleNamespace(bos_token_id=bos_token_id)
    return sink


def test_value_rollouts_are_published_individually_with_monotonic_ids():
    publisher = MagicMock()
    sink = _value_sink(publisher)
    rollouts = [
        _rollout(policy_version=2, value_version=4),
        _rollout(num_samples=2, policy_version=3, value_version=5),
    ]

    sink._publish_value_rollouts(rollouts)

    published = [call.args[0] for call in publisher.publish.call_args_list]
    assert [rollout.rollout_id for rollout in published] == [0, 1]
    assert [rollout.policy_version for rollout in published] == [2, 3]
    assert [rollout.value_version for rollout in published] == [4, 5]
    assert [len(rollout.samples) for rollout in published] == [1, 2]

    sink._publish_value_rollouts([_rollout(policy_version=8, value_version=9)])
    assert publisher.publish.call_args.args[0].rollout_id == 2


def test_value_rollouts_reject_mixed_target_state_before_publishing():
    publisher = MagicMock()
    sink = _value_sink(publisher)
    missing = _rollout()
    missing.value_returns = None

    with pytest.raises(RuntimeError, match="lambda-return targets"):
        sink._publish_value_rollouts([_rollout(), missing])
    publisher.publish.assert_not_called()


def test_value_publisher_validates_only_credited_classification_returns():
    from prime_rl.configs.value import MSEValueLossConfig

    publisher = MagicMock()
    sink = _value_sink(publisher)
    rollout = _rollout()
    rollout.value_returns = [[-40.0, -0.5]]
    with pytest.raises(ValueError, match="outside reward_range=.*env='test-env'.*branch=0"):
        sink._publish_value_rollouts([_rollout(), rollout])
    publisher.publish.assert_not_called()
    assert sink._next_value_rollout_id == 0
    rollout.value_returns = [[0.0]]
    with pytest.raises(ValueError, match="token and target streams must align"):
        sink._publish_value_rollouts([_rollout(), rollout])
    publisher.publish.assert_not_called()
    rollout.value_returns = [[-40.0, -0.5]]
    sink._value_loss = MSEValueLossConfig()
    sink._publish_value_rollouts([rollout])
    assert publisher.publish.call_args.args[0].samples[0].targets == [-40.0, -0.5]
    sink._value_loss = ValueFunctionConfig().loss
    rollout.value_returns = [[-40.0, 1.000001]]
    sink._publish_value_rollouts([rollout])
    assert publisher.publish.call_count == 2


def test_value_rollout_truncates_and_copies_sample_data():
    publisher = MagicMock()
    sink = _value_sink(publisher, seq_len=1)
    rollout = _rollout()
    sample = rollout.samples[0]
    targets = rollout.value_returns[0]

    sample.token_ids[:] = [99, 100]
    sample.mask[:] = [True, False]
    rollout.samples.clear()
    rollout.policy_version = 99

    sink._publish_value_rollouts([rollout])

    value_sample = publisher.publish.call_args.args[0].samples[0]
    assert value_sample.token_ids == [1]
    assert value_sample.mask == [False]
    assert value_sample.targets == [0.0]
    assert value_sample.token_ids is not sample.token_ids
    assert value_sample.mask is not sample.mask
    assert value_sample.targets is not targets
    assert publisher.publish.call_args.args[0].policy_version == 0


@pytest.mark.parametrize(
    ("insert_at", "expected_tokens"),
    [
        (0, [90, 91, 1, 2]),
        (1, [1, 90, 91, 2]),
    ],
)
def test_value_rollout_lifts_policy_streams_around_privileged_prefix(insert_at, expected_tokens):
    publisher = MagicMock()
    sink = _value_sink(publisher, seq_len=4)
    rollout = _rollout()
    rollout.value_prefix = TokenPrefix(token_ids=(90, 91), insert_at=insert_at)
    rollout.value_trajectory = replace(rollout.value_trajectory, prefix=rollout.value_prefix)
    policy_token_ids = list(rollout.samples[0].token_ids)
    policy_mask = list(rollout.samples[0].mask)
    policy_targets = list(rollout.value_returns[0])

    sink._publish_value_rollouts([rollout])

    value_sample = publisher.publish.call_args.args[0].samples[0]
    assert value_sample.token_ids == expected_tokens
    assert value_sample.mask == [False, False, False, True]
    assert value_sample.targets == [0.0, 0.0, 0.0, 1.0]
    assert rollout.samples[0].token_ids == policy_token_ids
    assert rollout.samples[0].mask == policy_mask
    assert rollout.value_returns[0] == policy_targets


def test_value_prefix_preflight_rejects_overflow_without_exposing_prompt():
    sink = _prefix_sink(seq_len=3)
    sink.renderer.render_ids.return_value = [1, 90, 91]
    rollout = _rollout()
    rollout.task = SimpleNamespace(data=SimpleNamespace(idx=7, value_function_prompt="private solved grid"))

    with pytest.raises(ValueError, match="merged_tokens=4") as error:
        sink._build_value_prefix(
            rollout,
            rollout.samples,
            prompt=rollout.task.data.value_function_prompt,
            enabled=True,
        )

    assert "private solved grid" not in str(error.value)
    sink.renderer.render_ids.assert_called_once_with(
        [{"role": "system", "content": "private solved grid"}],
        add_generation_prompt=False,
    )

    sink._value_seq_len = 4
    assert sink._build_value_prefix(
        rollout,
        rollout.samples,
        prompt=rollout.task.data.value_function_prompt,
        enabled=True,
    ) == TokenPrefix(
        token_ids=(90, 91),
        insert_at=1,
    )


def test_missing_or_none_value_prompt_uses_no_prefix_without_rendering():
    sink = _prefix_sink()
    rollout = _rollout()

    assert sink._build_value_prefix(rollout, rollout.samples, prompt=None, enabled=True) is None
    rollout.task.data.value_function_prompt = None
    assert sink._build_value_prefix(rollout, rollout.samples, prompt=None, enabled=True) is None
    rollout.task.data.value_function_prompt = {"ignored": "without a value function"}
    assert (
        sink._build_value_prefix(
            rollout,
            rollout.samples,
            prompt=rollout.task.data.value_function_prompt,
            enabled=False,
        )
        is None
    )
    sink.renderer.render_ids.assert_not_called()


def test_value_prefix_preflight_rejects_empty_prompt_and_mixed_bos_branches():
    sink = _prefix_sink()
    sink.renderer.render_ids.return_value = [1, 90]
    rollout = _rollout(num_samples=2)
    rollout.task = SimpleNamespace(data=SimpleNamespace(idx=7, value_function_prompt="  "))

    with pytest.raises(ValueError, match="non-whitespace"):
        sink._build_value_prefix(
            rollout,
            rollout.samples,
            prompt=rollout.task.data.value_function_prompt,
            enabled=True,
        )

    rollout.task.data.value_function_prompt = "hint"
    rollout.samples[1].token_ids[0] = 2
    with pytest.raises(ValueError, match="all branches"):
        sink._build_value_prefix(
            rollout,
            rollout.samples,
            prompt=rollout.task.data.value_function_prompt,
            enabled=True,
        )


def test_value_prefix_preflight_rejects_non_string_and_rendered_bos_mismatch():
    sink = _prefix_sink()
    rollout = _rollout()
    rollout.task = SimpleNamespace(data=SimpleNamespace(idx=7, value_function_prompt={"oracle": "private"}))

    with pytest.raises(TypeError, match="must be a string"):
        sink._build_value_prefix(
            rollout,
            rollout.samples,
            prompt=rollout.task.data.value_function_prompt,
            enabled=True,
        )
    sink.renderer.render_ids.assert_not_called()

    rollout.task.data.value_function_prompt = "hint"
    sink.renderer.render_ids.return_value = [1]
    with pytest.raises(ValueError, match="rendered to no prefix tokens"):
        sink._build_value_prefix(
            rollout,
            rollout.samples,
            prompt=rollout.task.data.value_function_prompt,
            enabled=True,
        )

    sink.renderer.render_ids.return_value = [90, 91]
    with pytest.raises(ValueError, match="same BOS convention"):
        sink._build_value_prefix(
            rollout,
            rollout.samples,
            prompt=rollout.task.data.value_function_prompt,
            enabled=True,
        )


def test_overflow_escapes_add_before_rollout_or_pending_state_mutates():
    async def run_test() -> None:
        old_samples = [_sample()]
        old_prefix = TokenPrefix(token_ids=(70,), insert_at=1)
        overflow_sample = _sample()
        overflow_sample.token_ids = [1, 2, 3]
        overflow_sample.mask = [False, True, True]
        overflow_sample.logprobs = [0.0, -0.1, -0.2]
        rollout = _rollout()
        rollout.group_id = uuid.UUID(int=1)
        rollout.task = SimpleNamespace(data=SimpleNamespace(idx=7, value_function_prompt="private oracle"))
        rollout.samples = old_samples
        old_layout = MagicMock()
        rollout.training_layout = old_layout
        rollout.value_prefix = old_prefix

        algorithm = SimpleNamespace(
            action_loss_type="rl",
            value_evaluator=SimpleNamespace(evaluate=AsyncMock()),
            finalize_rollout=AsyncMock(),
        )
        sink = TrainSink.__new__(TrainSink)
        sink.mm_token_type_ids_mapping = None
        sink.train_envs = SimpleNamespace(
            get=lambda _name: SimpleNamespace(
                algorithm=algorithm, sampler=SimpleNamespace(samples_from_live_policy=True)
            )
        )
        sink._value_seq_len = 3
        sink._value_privileged_context = "task"
        sink.renderer = MagicMock()
        sink.renderer.render_ids.return_value = [1, 90]
        sink.tokenizer = SimpleNamespace(bos_token_id=1)
        sink.scoring_tasks = {}
        sink.pending_rollouts = []
        sink.pending_groups = defaultdict(list)
        sink.pending_batch = []
        sink._value_publisher = MagicMock()

        with (
            patch(
                "prime_rl.orchestrator.train_sink.materialize_training_data",
                return_value=SimpleNamespace(samples=[overflow_sample], layout=None),
            ),
            pytest.raises(ValueError, match="conditioned value input exceeds"),
        ):
            await sink.add(rollout)

        assert rollout.samples is old_samples
        assert rollout.training_layout is old_layout
        assert rollout.value_prefix is old_prefix
        assert sink.scoring_tasks == {}
        assert sink.pending_rollouts == []
        assert sink.pending_groups == {}
        assert sink.pending_batch == []
        algorithm.finalize_rollout.assert_not_awaited()
        algorithm.value_evaluator.evaluate.assert_not_awaited()
        sink._value_publisher.publish.assert_not_called()

    asyncio.run(run_test())


def test_group_value_prefixes_are_assigned_atomically_after_preflight():
    async def run_test() -> None:
        rollouts = [_rollout(), _rollout()]
        old_prefixes = [TokenPrefix(token_ids=(70,), insert_at=1), TokenPrefix(token_ids=(71,), insert_at=1)]
        for rollout, prefix in zip(rollouts, old_prefixes, strict=True):
            rollout.value_prefix = prefix
        sink, env = _group_sink(rollouts, minimum_group_size=1)
        sink._value_privileged_context = "group_leave_one_out"
        sink._value_seq_len = 4
        sink.group_size_for = lambda _env_name: 2
        sink.renderer = MagicMock()
        sink.renderer.render_ids.side_effect = [[1, 90], [1, 91, 92, 93]]
        sink.tokenizer = SimpleNamespace(bos_token_id=1)
        evaluator = MagicMock(evaluate=AsyncMock())
        env.algorithm = Algorithm(
            GRPOAlgoConfig(),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(privileged_context="group_leave_one_out", model={"seq_len": 4}),
        )
        env.algorithm.score_group = AsyncMock()

        with (
            patch(
                "prime_rl.orchestrator.train_sink.group_leave_one_out_prompts",
                return_value=["peer one", "peer two"],
            ),
            pytest.raises(ValueError, match="conditioned value input exceeds"),
        ):
            await sink.process_group(uuid.UUID(int=0))

        assert [rollout.value_prefix for rollout in rollouts] == old_prefixes
        env.algorithm.score_group.assert_not_awaited()
        evaluator.evaluate.assert_not_awaited()
        assert sink.pending_batch == []

    asyncio.run(run_test())


def test_group_value_context_rejects_task_prompt_before_materialization():
    async def run_test() -> None:
        rollout = _rollout()
        rollout.task = SimpleNamespace(data=SimpleNamespace(idx=7, value_function_prompt="conflicting oracle"))
        algorithm = SimpleNamespace(value_evaluator=MagicMock())
        sink = TrainSink.__new__(TrainSink)
        sink.train_envs = SimpleNamespace(
            get=lambda _name: SimpleNamespace(
                algorithm=algorithm, sampler=SimpleNamespace(samples_from_live_policy=True)
            )
        )
        sink._value_privileged_context = "group_leave_one_out"

        with (
            patch("prime_rl.orchestrator.train_sink.materialize_training_data") as materialize,
            pytest.raises(ValueError, match="cannot be combined"),
        ):
            await sink.process_rollout(rollout)

        materialize.assert_not_called()

    asyncio.run(run_test())


def test_value_rollouts_are_ignored_when_all_targets_are_absent():
    publisher = MagicMock()
    sink = _value_sink(publisher)
    rollout = _rollout()
    rollout.value_returns = None

    sink._publish_value_rollouts([_rollout(with_sample=False), rollout])

    publisher.publish.assert_not_called()


def test_value_rollout_is_published_after_group_finalization():
    async def run_test() -> None:
        publisher = MagicMock()
        rollout = _rollout()
        rollout.value_returns = None
        rollout.value_version = None
        sink, env = _group_sink([rollout], minimum_group_size=1, value_publisher=publisher)

        async def attach_targets(survivors) -> None:
            survivors[0].value_returns = [[0.0, 1.0]]
            survivors[0].value_version = 7

        env.algorithm.finalize_group.side_effect = attach_targets

        await sink.process_group(uuid.UUID(int=0))

        published = publisher.publish.call_args.args[0]
        assert published.value_version == 7
        assert sink.pending_batch == [rollout]

    asyncio.run(run_test())


def test_process_batch_tracks_actual_shipped_value_versions():
    version_two = _rollout(value_version=2)
    version_three = _rollout(value_version=3)
    filtered_stale = _rollout(value_version=0)
    filtered_stale.is_filtered = True
    unresolved_stale = _rollout(value_version=0)
    unresolved_stale.info = {"prime_rl_reward_exclude": True}
    overflow_stale = _rollout(value_version=0)
    arrival_only_stale = _rollout(value_version=0)

    sink = TrainSink.__new__(TrainSink)
    sink.batch_size = 4
    sink.token_batch_size = None
    sink.pending_batch = [version_two, version_three, filtered_stale, unresolved_stale, overflow_stale]
    sink.pending_tokens = 0
    sink.pending_rollouts = TrainRollouts([arrival_only_stale])
    sink.post_filters = []

    batch = sink.process_batch()

    assert batch.shipped_value_version_min == 2
    assert batch.samples == [*version_two.samples, *version_three.samples]
    assert sink.pending_batch == [overflow_stale]

    fresh = _rollout(value_version=1)
    sink.batch_size = 2
    sink.pending_batch = [overflow_stale, fresh]
    sink.pending_rollouts = TrainRollouts()

    assert sink.process_batch().shipped_value_version_min == 0


def test_dropped_groups_emit_bounded_empty_batches_without_consuming_survivors():
    async def run_test() -> None:
        algorithm = SimpleNamespace(
            minimum_group_size=1,
            value_evaluator=None,
            finalize_group=AsyncMock(),
            finalize_rollout=AsyncMock(),
        )
        env = SimpleNamespace(
            algorithm=algorithm,
            config=SimpleNamespace(group_size=1),
            requires_group_scoring=False,
            sampling_args={"temperature": 1.0},
        )
        sink = TrainSink.__new__(TrainSink)
        sink.train_envs = SimpleNamespace(get=lambda _name: env)
        sink.pending_rollouts = TrainRollouts()
        sink.pending_groups = defaultdict(list)
        sink.pending_batch = []
        sink.pending_tokens = 0
        sink.scoring_tasks = {}
        sink.batch_size = 4
        sink.token_batch_size = None
        sink._empty_batch_rollout_limit = 1
        sink._last_empty_batch_progress = 0
        sink._value_publisher = None
        sink._value_seq_len = None
        sink._value_privileged_context = "task"
        sink._next_value_rollout_id = 0
        sink.pre_filters = []
        sink.post_filters = []
        sink.pre_filter_seen = 0
        sink.pre_filter_dropped = 0
        sink.pre_filter_dropped_by_name = {}

        survivor = _rollout()
        survivor.group_id = uuid.uuid4()
        with patch.object(sink, "process_rollout", AsyncMock()):
            assert await sink.add(survivor) is None

            dropped = [_rollout(has_error=True), _rollout(has_error=True)]
            for rollout in dropped:
                rollout.group_id = uuid.uuid4()
            progress_batch = await sink.add(dropped[0])

            assert progress_batch is not None
            assert progress_batch.samples == []
            assert list(progress_batch.rollouts) == [dropped[0]]
            assert progress_batch.empty_batch_made_progress
            assert sink.pending_batch == [survivor]
            assert list(sink.pending_rollouts) == [survivor]

            stalled_batch = await sink.add(dropped[1])

            assert stalled_batch is not None
            assert list(stalled_batch.rollouts) == [dropped[1]]
            assert not stalled_batch.empty_batch_made_progress

            additions = [_rollout() for _ in range(3)]
            for rollout in additions:
                rollout.group_id = uuid.uuid4()
            assert await sink.add(additions[0]) is None
            assert await sink.add(additions[1]) is None
            batch = await sink.add(additions[2])

        assert batch is not None
        assert batch.samples == [sample for rollout in [survivor, *additions] for sample in rollout.samples]
        assert list(batch.rollouts) == [survivor, *additions]

    asyncio.run(run_test())


def test_stop_cancels_scoring_for_incomplete_groups():
    async def run_test() -> None:
        started = asyncio.Event()

        async def score() -> None:
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(score())
        await started.wait()

        sink = TrainSink.__new__(TrainSink)
        sink.scoring_tasks = {1: task}
        sink.train_envs = [SimpleNamespace(algorithm=SimpleNamespace())]
        await sink.stop()

        assert task.cancelled()
        assert sink.scoring_tasks == {}

    asyncio.run(run_test())


@pytest.mark.parametrize("recipients", [[], [1, 3]])
def test_group_value_context_only_renders_eligible_recipients(recipients):
    async def run_test():
        rollouts = [_rollout() for _ in range(4)]
        for row in rollouts:
            row.value_version = row.value_returns = row.advantages = None
        sink, env = _group_sink(rollouts, minimum_group_size=1, value_publisher=MagicMock())
        sink._value_privileged_context = "group_leave_one_out"
        sink._value_seq_len = 4
        sink.group_size_for = lambda _: len(rollouts)
        sink.renderer = MagicMock()
        sink.renderer.render_ids.side_effect = [[1, 70 + i] for i in recipients]
        sink.tokenizer = SimpleNamespace(bos_token_id=1)
        # One group request pins a single evaluator version across all recipients.
        response = SimpleNamespace(values=[[0.0, 0.0, 0.0] for _ in recipients], version=7)
        evaluator = MagicMock(evaluate=AsyncMock(return_value=response))
        algorithm = Algorithm(
            GRPOAlgoConfig(),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(privileged_context="group_leave_one_out", model={"seq_len": 4}),
        )
        algorithm.value_rewards_need_group = True
        algorithm.value_rewards = MagicMock(return_value=[1.0 if i in recipients else () for i in range(len(rollouts))])
        env.algorithm = algorithm
        with patch("prime_rl.orchestrator.train_sink.group_leave_one_out_prompts") as prompts:
            prompts.return_value = [f"peer context {i}" for i in recipients]
            await sink.process_group(uuid.UUID(int=0))
        algorithm.value_rewards.assert_called_once_with(rollouts)
        if recipients:
            prompts.assert_called_once_with(rollouts, recipients=recipients, special_tokens=())
            evaluator.evaluate.assert_awaited_once_with([[1, 70 + i, 2] for i in recipients])
        else:
            prompts.assert_not_called()
            evaluator.evaluate.assert_not_awaited()
        assert sink.renderer.render_ids.call_count == sink._value_publisher.publish.call_count == len(recipients)
        assert [i for i, row in enumerate(rollouts) if row.value_prefix is not None] == recipients
        assert [row.value_version for row in rollouts] == [7 if i in recipients else None for i in range(len(rollouts))]

    asyncio.run(run_test())
