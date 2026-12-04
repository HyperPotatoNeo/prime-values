import asyncio
import uuid
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import verifiers.v1 as vf
from verifiers.v1.configs.agent import WireAgentConfig
from verifiers.v1.configs.client import EvalClientConfig, TrainClientConfig

from prime_rl.configs.orchestrator import TrainEnvConfig
from prime_rl.orchestrator.envs import TrainEnv
from prime_rl.orchestrator.episodes import UnsupportedEpisodeError, from_episode
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.provenance import MIN_POSITIVE_TEMPERATURE_KEY, NATIVE_VLLM_URLS_ENV
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.trajectories import materialize_training_data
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


def _two_turn_episode(temperatures, *, client=None, agent_temperature=None):
    nodes = [
        vf.MessageNode(message=vf.UserMessage(content="question"), token_ids=[1], mask=[False]),
        vf.MessageNode(
            parent=0,
            message=vf.AssistantMessage(content="first answer"),
            token_ids=[2, 3],
            sampled=True,
            mask=[False, True],
            logprobs=[-0.2],
        ),
        vf.MessageNode(parent=1, message=vf.UserMessage(content="follow up"), token_ids=[4], mask=[False]),
        vf.MessageNode(
            parent=2,
            message=vf.AssistantMessage(content="second answer"),
            token_ids=[5, 6],
            sampled=True,
            mask=[True, True],
            logprobs=[-0.3, -0.4],
        ),
    ]
    agent = WireAgentConfig(
        model="fixture",
        client=client,
        sampling=vf.SamplingConfig(temperature=agent_temperature) if agent_temperature is not None else None,
    )
    trace = vf.WireTrace(
        task=vf.TraceTask(type="fixture", data=vf.WireTaskData(idx=0, prompt="question")),
        agent=vf.AgentInfo(config=agent),
        nodes=nodes,
        calls=[
            vf.ModelCall(node=index, sampling={"temperature": temperature}, finish_reason="stop")
            for index, temperature in zip((1, 3), temperatures, strict=True)
        ],
        ok=True,
    )
    return vf.WireEpisode(task=trace.task, env=vf.EnvInfo(id="fixture"), traces=[trace], ok=True)


@pytest.mark.parametrize(
    ("temperatures", "agent_temperature", "action_temperatures"),
    [
        ((0.5, 1.5), None, (0.5, 1.5)),
        ((None, None), None, (0.8, 0.8)),
        ((None, None), 0.7, (0.7, 0.7)),
    ],
)
def test_rl_group_preserves_call_temperatures_through_rollout_materialization(
    temperatures, agent_temperature, action_temperatures
):
    episode = _two_turn_episode(temperatures, agent_temperature=agent_temperature)
    rollout = from_episode(vf.WireEpisode.model_validate_json(episode.model_dump_json()))
    rollout.group_id = uuid.UUID(int=0)
    sink, env = _group_sink([rollout], minimum_group_size=1)
    sink.mm_token_type_ids_mapping = None
    env.algorithm.action_loss_type = "rl"
    env.algorithm.value_evaluator = None
    env.algorithm.finalize_rollout = AsyncMock()
    env.sampler = SimpleNamespace(samples_from_live_policy=True)
    env.sampling_args["temperature"] = 0.8

    async def run_test():
        await sink.process_rollout(rollout)
        await sink.process_group(rollout.group_id)

    asyncio.run(run_test())
    (sample,) = sink.pending_batch[0].samples
    first, second = action_temperatures
    assert sample.token_ids == [1, 2, 3, 4, 5, 6]
    assert sample.mask == [False, False, True, False, True, True]
    assert sample.temperatures == [1.0, 1.0, first, 1.0, second, second]


@pytest.mark.parametrize(
    ("route", "expected"),
    [("native", 0.01), ("external", 0.001), ("override", 0.001), ("custom", 0.001), ("frozen", 0.001)],
)
def test_temperature_floor_only_follows_the_dispatched_native_vllm_route(monkeypatch, route, expected):
    native = "http://localhost:8000/v1"
    external = "http://remote.example:8000/v1"
    monkeypatch.setenv(NATIVE_VLLM_URLS_ENV, native)
    dispatch = TrainClientConfig(base_url=external if route == "external" else native)
    actual = TrainClientConfig(base_url=external) if route == "override" else dispatch
    if route == "custom":
        actual = EvalClientConfig(base_url=native)
    episode = _two_turn_episode((0.001, 1.0), client=actual)
    episode.traces[0].info[MIN_POSITIVE_TEMPERATURE_KEY] = 0.9
    env = TrainEnv.__new__(TrainEnv)
    env.config = TrainEnvConfig.model_construct(training_projection=None)
    env.sampler = SimpleNamespace(samples_from_live_policy=route != "frozen")
    env.run_episode = AsyncMock(return_value=episode)

    rollout = asyncio.run(env.run_rollout(dispatch, 0, "fixture", None))
    (sample,) = materialize_training_data(rollout, rl_temperature=0.8).samples
    assert sample.temperatures == [1.0, 1.0, expected, 1.0, 1.0, 1.0]


@pytest.mark.parametrize(
    "invalid", ["zero", "bad_fallback", "duplicate_call", "missing_logprob", "missing_call", "missing_temperature"]
)
def test_rl_temperature_rejects_invalid_present_metadata(invalid):
    trace = _two_turn_episode((0.5, 1.5)).traces[0]
    fallback = 0.8
    if invalid == "zero":
        trace.calls[0].sampling.temperature = 0.0
    elif invalid == "bad_fallback":
        trace.calls.clear()
        fallback = float("nan")
    elif invalid == "duplicate_call":
        trace.calls.append(trace.calls[0].model_copy())
    elif invalid == "missing_logprob":
        trace.nodes[1].logprobs.clear()
    elif invalid == "missing_call":
        trace.calls.pop()
    else:
        trace.calls[1].sampling.temperature = None
    with pytest.raises(
        UnsupportedEpisodeError,
        match="positive temperature|ambiguous sampled call|behavior logprobs|missing recorded sampling temperature",
    ):
        materialize_training_data(trace, rl_temperature=fallback)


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
                algorithm=algorithm,
                sampler=SimpleNamespace(samples_from_live_policy=True),
                sampling_args={"temperature": 1.0},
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
        env.algorithm.value_evaluator = MagicMock()

        with (
            patch(
                "prime_rl.orchestrator.train_sink.group_leave_one_out_prompts",
                return_value=["peer one", "peer two"],
            ),
            pytest.raises(ValueError, match="conditioned value input exceeds"),
        ):
            await sink.process_group(uuid.UUID(int=0))

        assert [rollout.value_prefix for rollout in rollouts] == old_prefixes
        env.algorithm.finalize_group.assert_not_awaited()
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
    overflow_stale = _rollout(value_version=0)
    arrival_only_stale = _rollout(value_version=0)

    sink = TrainSink.__new__(TrainSink)
    sink.batch_size = 3
    sink.token_batch_size = None
    sink.pending_batch = [version_two, version_three, filtered_stale, overflow_stale]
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
        await sink.stop()

        assert task.cancelled()
        assert sink.scoring_tasks == {}

    asyncio.run(run_test())
