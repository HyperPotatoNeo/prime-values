import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pydantic
import pytest
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage, ToolMessage, UserMessage

from prime_rl.configs.algorithm import (
    AdaptiveTetherConfig,
    AlgoConfig,
    FrozenModelConfig,
    TetherBaselineConfig,
)
from prime_rl.configs.value import ValueFunctionConfig
from prime_rl.orchestrator.algo import (
    EchoAlgorithm,
    GRPOAlgorithm,
    MaxRLAlgorithm,
    stamp_advantages,
    stamp_loss_routing,
)
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.opd import OPDAlgorithm
from prime_rl.orchestrator.algo.opsd import OPSDAlgorithm
from prime_rl.orchestrator.algo.tether import TetherRuntime
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.trajectories import TrainingLayout, materialize_training_data, trace_to_samples
from prime_rl.orchestrator.types import Rollout
from prime_rl.orchestrator.value_context import TokenPrefix
from prime_rl.transport.types import TrainingSample

FROZEN = {"name": "org/ref-model", "base_url": ["http://ref:8001/v1"]}

_ALGO = pydantic.TypeAdapter(AlgoConfig)


def _build(**kwargs) -> AlgoConfig:
    """Validate an algorithm config — ``algo.type`` is the discriminator (the
    bundle IS the algorithm)."""
    return _ALGO.validate_python(kwargs)


def _ref_kind(ref):
    """Collapse a resolved reference to a comparable marker."""
    return "frozen" if isinstance(ref, FrozenModelConfig) else ref


# The vetted default of each algorithm: which model it samples from and which
# loss component its action tokens feed. opd alone names a frozen ``teacher``;
# sft samples from a frozen ``sampling.source``; the rest run on the policy.
@pytest.mark.parametrize(
    ("algorithm_type", "build_kwargs", "source", "action_loss_type"),
    [
        ("grpo", {}, "policy", "rl"),
        ("max_rl", {}, "policy", "rl"),
        ("opd", {"teacher": FROZEN}, "policy", "ref_kl"),
        ("sft", {"sampling": {"source": FROZEN}}, "frozen", "ce"),
        ("opsd", {}, "policy", "ref_kl"),
        ("echo", {}, "policy", "rl"),
    ],
)
def test_type_defaults_are_the_vetted_algorithms(algorithm_type, build_kwargs, source, action_loss_type):
    algo = _build(type=algorithm_type, **build_kwargs)
    assert algo.type == algorithm_type
    assert _ref_kind(algo.sampling.source) == source
    assert algo.action_loss_type == action_loss_type


@pytest.mark.parametrize(
    ("baseline", "minimum_group_size"),
    [
        ({"type": "mean"}, 1),
        ({"type": "value"}, 1),
        ({"type": "leave_one_out"}, 2),
        ({"type": "tether"}, 2),
    ],
)
def test_grpo_declares_minimum_surviving_group_size(baseline, minimum_group_size):
    value_kwargs = (
        {
            "value_evaluator": MagicMock(),
            "value_config": ValueFunctionConfig(
                model={"seq_len": 8, "attn": "sdpa"},
                batch_size=2,
            ),
            "policy_seq_len": 8,
        }
        if baseline["type"] == "tether"
        else {}
    )
    algorithm = GRPOAlgorithm(
        _build(type="grpo", baseline=baseline),
        MagicMock(),
        **value_kwargs,
    )
    assert algorithm.minimum_group_size == minimum_group_size


def test_grpo_branch_semantics_is_an_explicit_sequential_contract():
    assert _build(type="grpo").branch_semantics is None
    assert _build(type="grpo", branch_semantics="sequential").branch_semantics == "sequential"
    assert _build(type="echo", branch_semantics="sequential").branch_semantics == "sequential"
    with pytest.raises(pydantic.ValidationError, match="branch_semantics"):
        _build(type="grpo", branch_semantics="forked")


@pytest.mark.parametrize(
    "overrides",
    [
        {"type": "echo"},
        {"baseline": {"type": "leave_one_out"}},
        {"baseline": {"type": "tether"}},
        {"length_penalty": {"num_output_tokens_weight": 0.1}},
    ],
)
def test_resolved_reward_contract_rejects_other_credit_rules(overrides):
    with pytest.raises(ValueError, match="require_resolved_reward"):
        _build(**{"type": "grpo", "require_resolved_reward": True, **overrides})


@pytest.mark.parametrize("contract", [None, {"resolved": 1}, {"resolved": "true"}])
@pytest.mark.parametrize("algorithm_type", ["grpo", "max_rl"])
def test_resolved_reward_contract_rejects_missing_or_nonboolean_status(contract, algorithm_type):
    rollout = _make_rollout([_make_sample()])
    if contract is not None:
        rollout.info["prime_rl_reward"] = contract
    algorithm = (GRPOAlgorithm if algorithm_type == "grpo" else MaxRLAlgorithm)(
        _build(type=algorithm_type, require_resolved_reward=True), MagicMock()
    )
    with pytest.raises(ValueError, match="prime_rl_reward.resolved"):
        asyncio.run(algorithm.finalize_group([rollout]))


def test_resolved_reward_contract_cannot_silently_use_ordinary_grpo():
    rollout = _make_rollout([_make_sample()])
    rollout.info["prime_rl_reward"] = {"resolved": False}
    algorithm = GRPOAlgorithm(_build(type="grpo"), MagicMock())
    with pytest.raises(ValueError, match="requires require_resolved_reward"):
        asyncio.run(algorithm.finalize_group([rollout]))


@pytest.mark.parametrize("resolved", [(True, False, True), (False, True, False)])
def test_resolved_scalar_value_uses_selected_payoffs_only_after_group_completion(resolved):
    async def run():
        predictions = [0.0, 0.1, 0.25, 0.5, 0.0, 0.75]
        evaluator = SimpleNamespace(evaluate=AsyncMock(return_value=SimpleNamespace(values=[predictions], version=4)))
        algorithm = GRPOAlgorithm(
            _build(type="grpo", baseline={"type": "value"}, require_resolved_reward=True),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(model={"seq_len": 8, "attn": "sdpa"}),
        )
        group = [_make_rollout([_make_sample()]) for _ in resolved]
        for row, selected, status in zip(group, (1.0, 1.0, 0.0), resolved, strict=True):
            row.rewards = {"r": vf.Reward(score=selected)}
            row.info["prime_rl_reward"] = {"resolved": status}
            await algorithm.finalize_rollout(row)
        evaluator.evaluate.assert_not_awaited()
        await algorithm.finalize_group(group)
        assert evaluator.evaluate.await_count == (sum(resolved) if sum(resolved) >= 2 else 0)
        for row, status in zip(group, resolved, strict=True):
            eligible = status and sum(resolved) >= 2
            assert row.info["prime_rl_reward_exclude"] is (not eligible)
            if eligible:
                mask = row.samples[0].mask
                assert row.value_returns == [[row.reward if train else 0.0 for train in mask]]
                assert row.samples[0].advantages == [
                    row.reward - value if train else 0.0 for value, train in zip(predictions, mask, strict=True)
                ]
                assert row.value_version == 4
            else:
                assert row.value_returns is None and row.value_version is None
                assert row.samples[0].advantages == [0.0] * len(predictions)

    asyncio.run(run())


def test_stateless_algorithm_rejects_checkpoint_state():
    algorithm = MaxRLAlgorithm(_build(type="max_rl"), MagicMock())
    with pytest.raises(ValueError, match="stateless"):
        algorithm.load_state_dict({"tether": {"rho": 0.5}})


def test_echo_role_table():
    # Default: tool-response bodies at alpha 0.1, every other role off.
    default = _build(type="echo")
    assert default.roles.tool.alpha == 0.1
    assert default.roles.system is None
    assert default.roles.user is None
    assert default.roles.assistant is None
    # Setting any role replaces the whole table — the tool default is gone.
    replaced = _build(type="echo", roles={"user": {"alpha": 0.5}})
    assert replaced.roles.user.alpha == 0.5
    assert replaced.roles.tool is None


def test_echo_roles_require_at_least_one():
    with pytest.raises(ValueError, match="at least one role"):
        _build(type="echo", roles={})


def test_opd_teacher_must_be_a_frozen_endpoint():
    # opd needs a teacher, and it must be frozen: a missing teacher is a
    # structural error, and "policy" can't even be set — opd.teacher is typed
    # FrozenModelConfig (the KL against the policy itself would be zero).
    with pytest.raises(ValueError, match="Field required"):
        _build(type="opd")
    with pytest.raises(ValueError, match="FrozenModelConfig"):
        _build(type="opd", teacher="policy")


def test_sft_requires_teacher():
    with pytest.raises(ValueError, match="needs a teacher to sample rollouts from"):
        _build(type="sft")


def test_rl_loss_type_incompatible_with_frozen_sampling():
    with pytest.raises(ValueError, match="sampling.source is a frozen model"):
        _build(type="grpo", sampling={"source": FROZEN})


# --------------------------------------------------------------------------
# Routing / advantage stamping over the FLAT TrainingSample data model.
#
# A sample is a single flat token sequence: ``mask`` marks the trainable
# (model-sampled) tokens; the streams (rl/ce/ref_kl/advantages) are all
# full-length-N (= len(token_ids)), 0.0 on non-trainable positions.
# --------------------------------------------------------------------------


def _make_sample(ce_weights: list[float] | None = None) -> TrainingSample:
    # 2 prompt tokens (mask False), then a 4-token completion with one
    # env-provided observation token (position 4, mask False) interleaved.
    return TrainingSample(
        token_ids=[1, 2, 3, 4, 5, 6],
        mask=[False, False, True, True, False, True],
        logprobs=[0.0, 0.0, -0.1, -0.2, 0.0, -0.3],
        temperatures=[],
        env_name="test-env",
        ce_weights=ce_weights,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model_name", "renderer", "with_system", "with_tools"),
    [
        ("NousResearch/Hermes-3-Llama-3.1-8B", {"name": "llama-3"}, False, False),
        ("NousResearch/Hermes-3-Llama-3.1-8B", {"name": "llama-3"}, True, True),
        ("NousResearch/Hermes-3-Llama-3.1-8B", {"name": "llama-3", "tools_in_user_message": False}, False, True),
        ("NousResearch/Hermes-3-Llama-3.1-8B", {"name": "auto"}, False, False),
        ("NousResearch/Hermes-3-Llama-3.1-8B", {"name": "auto"}, True, False),
        ("Qwen/Qwen3-4B-Instruct-2507", {"name": "auto"}, True, True),
        ("Qwen/Qwen3-4B-Instruct-2507", {"name": "auto"}, False, False),
    ],
)
def test_opsd_scores_conditioned_prompt_and_projects_physical_actions(model_name, renderer, with_system, with_tools):
    from verifiers.v1.clients.train import tool_to_wire

    pool = MagicMock(tokenizer_name=model_name)
    pool.score = AsyncMock(side_effect=lambda ids: [-float(i) for i in range(len(ids))])
    algorithm = OPSDAlgorithm(_build(type="opsd", template="{demonstration}", renderer=renderer), pool)
    asyncio.run(algorithm.setup())
    render = algorithm.renderer.render_ids
    user = {"role": "user", "content": "Compute two plus two."}
    system = {"role": "system", "content": "Solve math."}
    messages = [system, user] if with_system else [user]
    tools = [vf.Tool(name="calc", description="Calculate.", parameters={"type": "object"})] if with_tools else []
    wire_tools = [tool_to_wire(tool) for tool in tools] or None
    prompt = render(messages, add_generation_prompt=True, tools=wire_tools)
    hint = "Reference answer: 4"
    conditioned = [{"role": "system", "content": hint + ("\n\nSolve math." if with_system else "")}, user]
    expected = render(conditioned, add_generation_prompt=True, tools=wire_tools)

    # The recorded response text deliberately disagrees with the raw sampled
    # IDs. Include a masked-out observation and a later action in the suffix.
    suffix = [71, 72, 73, 74]
    rollout = _make_rollout([])
    rollout.nodes = [
        vf.MessageNode(
            message=m,
            tools=tools if i == 0 else [],
            token_ids=prompt[:-1] if i == len(messages) - 1 else [],
            mask=[False] * (len(prompt) - 1) if i == len(messages) - 1 else [],
            parent=i - 1 if i else None,
        )
        for i, m in enumerate(messages)
    ]
    rollout.nodes.extend(
        [
            vf.MessageNode(
                parent=len(messages) - 1,
                message=AssistantMessage(content="decoded"),
                sampled=True,
                token_ids=prompt[-1:] + suffix[:2],
                mask=[False, True, True],
                logprobs=[-0.1, -0.2],
            ),
            vf.MessageNode(
                parent=len(messages), message=UserMessage(content="more"), token_ids=suffix[2:3], mask=[False]
            ),
            vf.MessageNode(
                parent=len(messages) + 1,
                message=AssistantMessage(content="clipped"),
                sampled=True,
                token_ids=suffix[3:],
                mask=[True],
                logprobs=[-0.3],
            ),
        ]
    )
    rollout.samples = trace_to_samples(rollout)
    sample = rollout.samples[0]
    rollout.info["demonstration"] = hint
    asyncio.run(algorithm.score_rollout(rollout))
    pool.score.assert_awaited_once_with(expected + suffix)
    assert sample.token_ids == prompt + suffix
    assert [score for score, action in zip(sample.ref_logprobs, sample.mask, strict=True) if action] == [
        -float(len(expected) + i) for i in (0, 1, 3)
    ]
    if not with_system and not with_tools:
        # An older caller can provide only the physical row, including a
        # truncated final completion, with no message objects to rebuild.
        rollout.nodes = []
        rollout.task.data = rollout.task.data.model_copy(update={"prompt": user["content"]})
        pool.score.reset_mock()
        asyncio.run(algorithm.score_rollout(rollout))
        pool.score.assert_awaited_once_with(expected + suffix)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("native", "override"),
    [(True, None), (False, {"date_string": "2 May 2024"}), (False, None), (False, {})],
    ids=["native-agent-sampling", "per-call-replacement", "per-call-null", "per-call-empty"],
)
def test_opsd_renders_each_physical_root_with_its_own_call_options_and_tools(native, override):
    from renderers.base import create_renderer
    from verifiers.v1.clients.train import tool_to_wire

    pool = MagicMock(tokenizer_name="NousResearch/Hermes-3-Llama-3.1-8B")
    pool.score = AsyncMock(side_effect=lambda ids: [-float(i) for i in range(len(ids))])
    algorithm = OPSDAlgorithm(_build(type="opsd", template="{demonstration}", renderer={"name": "llama-3"}), pool)
    asyncio.run(algorithm.setup())
    rollout = _make_rollout([])
    rollout.info["demonstration"] = "Hint"
    expected_inputs = []
    inherited = {"tools_in_user_message": False, "date_string": "30 Jun 2024"}
    rollout.agent.config = vf.AgentConfig(
        client=vf.TrainClientConfig() if native else None, sampling=vf.SamplingConfig(chat_template_kwargs=inherited)
    )
    for branch in range(2):
        options = inherited if native or branch == 0 else override
        tool = vf.Tool(name=f"tool_{branch}", description="Check.", parameters={"type": "object"})
        tools = [tool_to_wire(tool)]
        render = create_renderer(
            algorithm.tokenizer, algorithm.renderer_config, chat_template_kwargs=options
        ).render_ids
        user = {"role": "user", "content": "Task"}
        prompt = render([user], add_generation_prompt=True, tools=tools)
        conditioned = render([{"role": "system", "content": "Hint"}, user], add_generation_prompt=True, tools=tools)
        sampled_id = 721 + branch
        root = len(rollout.nodes)
        rollout.nodes.extend(
            [
                vf.MessageNode(message=user, token_ids=prompt[:-1], mask=[False] * (len(prompt) - 1), tools=[tool]),
                vf.MessageNode(
                    parent=root,
                    message=AssistantMessage(content="Different text"),
                    sampled=True,
                    token_ids=[prompt[-1], sampled_id],
                    mask=[False, True],
                    logprobs=[-1.0],
                ),
            ]
        )
        rollout.tools.append(tool)
        if native:
            from verifiers.v1.dialects.chat import ChatDialect

            # The pinned client renders with the resolved agent sampling object.
            # Its filtered call record can omit the option or retain a nested
            # harness override that was superseded before sending the request.
            dialect = ChatDialect()
            body = {"extra_body": {"chat_template_kwargs": {"date_string": "stale"}}} if branch else {}
            recorded = dialect.parse_sampling(dialect.apply_overrides(body, "policy", rollout.agent.config.sampling))
            assert getattr(recorded, "chat_template_kwargs", None) != options
        else:
            recorded = vf.SamplingConfig() if branch == 0 else vf.SamplingConfig(chat_template_kwargs=override)
        rollout.calls.append(vf.ModelCall(node=root + 1, sampling=recorded))
        expected_inputs.append(conditioned + [sampled_id])

    materialized = materialize_training_data(rollout)
    rollout.samples = materialized.samples
    rollout.training_layout = materialized.layout
    replay = rollout.model_copy(deep=True)
    replay.agent.config.sampling.chat_template_kwargs = dict(reversed(inherited.items()))
    variants = 2 if not native and override else 1
    with patch("renderers.base.create_renderer", wraps=create_renderer) as build:
        for attempt in (rollout, replay):
            asyncio.run(algorithm.score_rollout(attempt))
            assert [s.ref_logprobs[-1] for s in attempt.samples] == [1.0 - len(ids) for ids in expected_inputs]
            assert build.call_count == variants
        assert list(build.call_args_list[0].kwargs["chat_template_kwargs"]) == list(inherited)
        assert [call.args[0] for call in pool.score.await_args_list] == expected_inputs * 2
        # Setup installs a fresh tokenizer, even for the same model.
        asyncio.run(algorithm.setup())
        asyncio.run(algorithm.score_rollout(replay))
        assert build.call_count == 2 * variants + 1

    # A rendered prefix that ends early silently misattributes the remaining
    # generation scaffold to the physical suffix. Reject before either score.
    rollout.nodes[-1].token_ids.insert(1, 99)
    rollout.nodes[-1].mask.insert(1, False)
    pool.score.reset_mock()
    with pytest.raises(ValueError, match="recorded generation boundary"):
        asyncio.run(algorithm.score_rollout(rollout))
    pool.score.assert_not_awaited()


class _TestRenderer:
    def render_ids(self, messages, **kwargs):
        tokens = []
        for message in messages:
            if message["role"] == "system":
                tokens.append(42)
            else:
                tokens += [1, 2]
        return tokens


def test_opsd_validates_every_branch_before_scoring():
    pool = MagicMock()
    pool.score = AsyncMock()
    algorithm = OPSDAlgorithm(_build(type="opsd"), pool)
    algorithm.renderer = _TestRenderer()
    asyncio.run(algorithm.score_rollout(_make_rollout([])))
    rollout = _make_rollout([_make_sample(), _make_sample()])
    rollout.info["demonstration"] = "Hint"
    with pytest.raises(ValueError, match="needs recorded prompt messages"):
        asyncio.run(algorithm.score_rollout(rollout))
    rollout.task.data = rollout.task.data.model_copy(update={"prompt": "Original"})
    for invalid_ids in ([], [9]):
        rollout.samples[1].token_ids = invalid_ids
        with pytest.raises(ValueError, match="recorded unsampled prompt"):
            asyncio.run(algorithm.score_rollout(rollout))
    pool.score.assert_not_awaited()


def test_opsd_rejects_a_template_that_discards_the_demonstration():
    pool = MagicMock()
    pool.score = AsyncMock()
    algorithm = OPSDAlgorithm(_build(type="opsd"), pool)
    algorithm.renderer = MagicMock()
    algorithm.renderer.render_ids.return_value = [1, 2]
    rollout = _make_rollout([_make_sample(), _make_sample()])
    rollout.task.data = rollout.task.data.model_copy(update={"prompt": "Original"})
    rollout.info["demonstration"] = "Hint"
    with pytest.raises(ValueError, match="demonstration produced no conditioned prompt change"):
        asyncio.run(algorithm.score_rollout(rollout))
    pool.score.assert_not_awaited()


@pytest.mark.parametrize("status", [400, 401, 502])
def test_opsd_preserves_backend_rejection_and_reports_conditioned_length(status):
    import httpx
    from openai import APIStatusError

    body = {"type": "native_abort", "message": "Input exceeds the maximum allowed length"} if status == 502 else {}
    response = httpx.Response(status, request=httpx.Request("POST", "http://worker/inference/v1/generate"))
    error = APIStatusError("Backend diagnostic", response=response, body=body)
    pool = MagicMock()
    pool.score = AsyncMock(side_effect=error)
    algorithm = OPSDAlgorithm(_build(type="opsd"), pool)
    algorithm.renderer = _TestRenderer()
    rollout = _make_rollout([_make_sample()])
    rollout.task.data = rollout.task.data.model_copy(update={"prompt": "Original"})
    rollout.info["demonstration"] = "Hint"
    with pytest.raises(APIStatusError) as failure:
        asyncio.run(algorithm.score_rollout(rollout))
    assert failure.value is error and error.body == body
    assert "physical_tokens=6, conditioned_tokens=7, requested_output_tokens=1" in error.__notes__[0]


def test_opsd_cancelled_encode_retains_tokenizer_and_leaves_executor_available():
    async def run_test():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        first_entered = asyncio.Event()
        release = threading.Event()
        second_entered = threading.Event()

        class Renderer(_TestRenderer):
            def render_ids(self, messages, **kwargs):
                if messages[-1]["content"] == "First" and len(messages) == 1:
                    loop.call_soon_threadsafe(first_entered.set)
                    assert release.wait(5)
                if messages[-1]["content"] == "Second":
                    second_entered.set()
                    assert release.is_set()
                return super().render_ids(messages, **kwargs)

        pool = MagicMock()
        pool.score = AsyncMock(side_effect=lambda ids: [0.0] * len(ids))
        algorithm = OPSDAlgorithm(_build(type="opsd"), pool)
        algorithm.renderer = Renderer()

        def make(prompt):
            rollout = _make_rollout([_make_sample()])
            rollout.task.data = rollout.task.data.model_copy(update={"prompt": prompt})
            rollout.info["demonstration"] = "Hint"
            return rollout

        async def score_second(started):
            started.set()
            await algorithm.score_rollout(make("Second"))

        first = asyncio.create_task(algorithm.score_rollout(make("First")))
        try:
            async with asyncio.timeout(3):
                await first_entered.wait()
                started = asyncio.Event()
                second = asyncio.create_task(score_second(started))
                await started.wait()
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                # The second rollout is waiting asynchronously. Independent
                # work can still use the other default-executor thread.
                await asyncio.to_thread(lambda: None)
                assert not second_entered.is_set()
                assert len(algorithm.pending_reference_cleanup) == 1
                pool.score.assert_not_awaited()
                release.set()
                await second
                assert second_entered.is_set()
                pool.score.assert_awaited_once()
                assert not algorithm.pending_reference_cleanup
        finally:
            release.set()

    asyncio.run(run_test())


@pytest.mark.parametrize("kind,cancel_owner", [("opd", False), ("opsd", True)])
def test_scoring_group_reports_failure_or_cancellation_before_shutdown_joins_references(kind, cancel_owner):
    async def run_test():
        pool = MagicMock()
        if kind == "opd":
            algorithm = OPDAlgorithm(_build(type="opd", teacher=FROZEN), MagicMock())
            algorithm.teacher_pool = pool
        else:
            algorithm = OPSDAlgorithm(_build(type="opsd"), pool)
            algorithm.renderer = _TestRenderer()

        started, closed, release = (asyncio.Event() for _ in range(3))

        async def score(token_ids):
            if token_ids[-1] == 6:
                await started.wait()
                if not cancel_owner:
                    raise RuntimeError("reference failed")
                await asyncio.Event().wait()
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await release.wait()
                closed.set()

        pool.score = score
        rollout = _make_rollout([_make_sample(), _make_sample()])
        rollout.samples[1].token_ids[-1] = 7
        rollout.task.data = rollout.task.data.model_copy(update={"prompt": "Original"})
        rollout.info["demonstration"] = "Example"
        peer = _make_rollout([])
        sink = TrainSink.__new__(TrainSink)
        sink.train_envs = [SimpleNamespace(algorithm=algorithm)]
        sink.pending_groups = {rollout.group_id: [rollout, peer]}
        peer_task = asyncio.create_task(asyncio.Event().wait())
        sink.scoring_tasks = {
            id(rollout): asyncio.create_task(algorithm.finalize_rollout(rollout)),
            id(peer): peer_task,
        }
        owner = asyncio.create_task(sink.process_group(rollout.group_id))
        try:
            async with asyncio.timeout(5):
                await started.wait()
                if cancel_owner:
                    owner.cancel()
                error = asyncio.CancelledError if cancel_owner else RuntimeError
                with pytest.raises(error, match=None if cancel_owner else "reference failed"):
                    await asyncio.shield(owner)
                assert owner.done() and peer_task.cancelling()
                stop = asyncio.create_task(sink.stop())
                while sink.scoring_tasks and not stop.done():
                    await asyncio.sleep(0)
                assert not stop.done() and not closed.is_set()
                stop.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await stop
                release.set()
                await sink.stop()
                assert peer_task.cancelled() and closed.is_set() and not sink.scoring_tasks
        finally:
            release.set()
            peer_task.cancel()
            owner.cancel()
            await asyncio.gather(owner, peer_task, return_exceptions=True)

    asyncio.run(run_test())


def test_stamp_loss_routing_uniform_rl():
    sample = _make_sample()
    stamp_loss_routing(sample, "rl")
    # Hot path: absent streams mean rl weight 1.0 on the loss mask
    assert sample.rl_weights is None
    assert sample.ce_weights is None
    assert sample.ref_kl_weights is None


def test_stamp_loss_routing_ref_kl_action():
    sample = _make_sample()
    stamp_loss_routing(sample, "ref_kl")
    # Action tokens (mask True) feed the ref_kl component; rl is off
    assert sample.rl_weights == [0.0] * 6
    assert sample.ref_kl_weights == [0.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    assert sample.ce_weights is None


def test_stamp_loss_routing_ce_action():
    sample = _make_sample()
    stamp_loss_routing(sample, "ce")
    assert sample.rl_weights == [0.0] * 6
    assert sample.ce_weights == [0.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    assert sample.ref_kl_weights is None


def test_stamp_loss_routing_keeps_algorithm_written_ce_stream():
    # Echo writes ce_weights directly at group time (observation at position
    # 4, outside the loss mask); rl routing must not clobber it — the rl
    # component still ships no streams (hot path).
    sample = _make_sample(ce_weights=[0.0, 0.0, 0.0, 0.0, 0.1, 0.0])
    stamp_loss_routing(sample, "rl")
    assert sample.rl_weights is None
    assert sample.ce_weights == [0.0, 0.0, 0.0, 0.0, 0.1, 0.0]
    assert sample.ref_kl_weights is None


def test_stamp_loss_routing_merges_action_weights_into_ce_stream():
    # A ce-action algorithm that also weighted observation tokens: action
    # tokens merge into the existing stream instead of replacing it.
    sample = _make_sample(ce_weights=[0.0, 0.0, 0.0, 0.0, 0.1, 0.0])
    stamp_loss_routing(sample, "ce")
    assert sample.rl_weights == [0.0] * 6
    assert sample.ce_weights == [0.0, 0.0, 1.0, 1.0, 0.1, 1.0]
    assert sample.ref_kl_weights is None


def _make_rollout(
    samples: list[TrainingSample],
    advantages: list[float] | None = None,
) -> Rollout:
    rollout = Rollout(
        agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
        ok=True,
        task=vf.TraceTask(type="fixture", data=vf.TaskData(idx=0, prompt=None)),
        nodes=[],
        rewards={},
        env_name="test-env",
    )
    rollout.samples = samples
    rollout.advantages = advantages
    return rollout


def test_stamp_advantages_full_length_stream():
    # The advantage stream is full-length-N: 0.0 on prompt + non-trainable
    # positions, the rl credit on trainable (mask True) tokens.
    rollout = _make_rollout([_make_sample()], advantages=[0.0, 0.0, 0.5, -0.5, 0.0, 1.0])
    stamp_advantages(rollout)
    assert rollout.samples[0].advantages == [0.0, 0.0, 0.5, -0.5, 0.0, 1.0]


def test_stamp_advantages_slices_across_samples():
    samples = [_make_sample(), _make_sample()]
    rollout = _make_rollout(samples, advantages=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
    stamp_advantages(rollout)
    assert rollout.samples[0].advantages == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert rollout.samples[1].advantages == [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]


def test_stamp_advantages_no_credit_ships_none():
    rollout = _make_rollout([_make_sample()])
    stamp_advantages(rollout)
    assert rollout.samples[0].advantages is None


def test_stamp_advantages_rejects_misaligned():
    rollout = _make_rollout([_make_sample()], advantages=[0.5])
    with pytest.raises(ValueError, match="align"):
        stamp_advantages(rollout)


def test_assign_advantages_scalar_broadcasts_over_mask():
    rollout = _make_rollout([_make_sample()])
    rollout.assign_advantages(1.0)
    assert rollout.advantages == [0.0, 0.0, 1.0, 1.0, 0.0, 1.0]


def test_assign_advantages_list_rejects_misaligned():
    rollout = _make_rollout([_make_sample()])
    with pytest.raises(ValueError, match="align"):
        rollout.assign_advantages([0.5])


def test_value_result_truncates_critic_input_and_preserves_policy_alignment():
    sample = _make_sample()
    rollout = _make_rollout([sample])
    algorithm = Algorithm(
        _build(type="grpo"),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(model={"seq_len": 3, "attn": "sdpa"}),
    )

    assert algorithm._value_input(sample.token_ids) == [1, 2, 3]
    algorithm._assign_value_result(rollout, [[0.1, 0.2, 0.3]], version=4)

    assert rollout.value_predictions == [[0.1, 0.2, 0.3, 0.0, 0.0, 0.0]]
    assert rollout.value_advantages is not None
    assert rollout.value_returns is not None
    assert len(rollout.value_advantages[0]) == len(sample.token_ids)
    assert len(rollout.value_returns[0]) == len(sample.token_ids)
    assert rollout.value_advantages[0][3:] == [0.0, 0.0, 0.0]
    assert rollout.value_returns[0][3:] == [0.0, 0.0, 0.0]
    assert rollout.value_version == 4


def test_value_evaluation_applies_prefix_and_projects_predictions():
    async def run_test() -> None:
        evaluator = MagicMock()
        evaluator.evaluate = AsyncMock(
            return_value=SimpleNamespace(
                values=[[0.1, 9.0, 8.0, 0.2, 0.3, 0.4, 0.5, 0.6]],
                version=3,
            )
        )
        algorithm = Algorithm(
            _build(type="grpo"),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(model={"seq_len": 8, "attn": "sdpa"}),
        )
        rollout = _make_rollout([_make_sample()])
        rollout.value_prefix = TokenPrefix(token_ids=(90, 91), insert_at=1)

        await algorithm.finalize_rollout(rollout)

        evaluator.evaluate.assert_awaited_once_with([[1, 90, 91, 2, 3, 4, 5, 6]])
        assert rollout.value_predictions == [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]
        assert rollout.value_version == 3

    asyncio.run(run_test())


def test_value_group_preserves_arrival_values_and_mixed_versions():
    async def run_test() -> None:
        evaluator = MagicMock()
        evaluator.evaluate = AsyncMock(
            side_effect=[
                SimpleNamespace(values=[[0.1, 9.0, 8.0, 0.2, 0.3, 0.4, 0.5, 0.6]], version=1),
                SimpleNamespace(values=[[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7]], version=2),
            ]
        )
        algorithm = GRPOAlgorithm(
            _build(type="grpo", baseline={"type": "value"}),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(model={"seq_len": 8, "attn": "sdpa"}),
        )
        long_sample = TrainingSample(
            token_ids=list(range(1, 11)),
            mask=[False, False, True, True, False, True, True, True, True, True],
            logprobs=[0.0, 0.0, -0.1, -0.2, 0.0, -0.3, -0.4, -0.5, -0.6, -0.7],
            temperatures=[],
            env_name="test-env",
        )
        conditioned = _make_rollout([_make_sample()])
        conditioned.value_prefix = TokenPrefix(token_ids=(90, 91), insert_at=1)
        unconditioned = _make_rollout([long_sample])
        rollouts = [conditioned, unconditioned]

        for rollout in rollouts:
            await algorithm.finalize_rollout(rollout)
        arrival_returns = [rollout.value_returns for rollout in rollouts]
        arrival_advantages = [rollout.value_advantages for rollout in rollouts]
        await algorithm.finalize_group(rollouts)

        assert evaluator.evaluate.await_count == 2
        assert [call.args[0] for call in evaluator.evaluate.await_args_list] == [
            [[1, 90, 91, 2, 3, 4, 5, 6]],
            [[1, 2, 3, 4, 5, 6, 7, 8]],
        ]
        assert rollouts[0].value_predictions == [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]
        assert rollouts[1].value_predictions == [[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 0.0, 0.0]]
        assert [rollout.value_version for rollout in rollouts] == [1, 2]
        for rollout, returns, advantages in zip(rollouts, arrival_returns, arrival_advantages, strict=True):
            assert rollout.value_returns is returns
            assert rollout.value_advantages is advantages
            assert rollout.advantages == [value for branch in advantages for value in branch]

    asyncio.run(run_test())


def test_group_leave_one_out_value_evaluation_is_one_aligned_group_request():
    async def run_test() -> None:
        evaluator = MagicMock()
        evaluator.evaluate = AsyncMock(
            return_value=SimpleNamespace(
                values=[
                    [10.0, 999.0, 20.0, 30.0],
                    [40.0, 998.0, 997.0, 50.0],
                    [60.0, 996.0, 995.0, 70.0, 80.0, 90.0],
                    [994.0, 100.0, 110.0, 120.0],
                ],
                version=11,
            )
        )
        algorithm = Algorithm(
            _build(type="grpo"),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(
                privileged_context="group_leave_one_out",
                model={"seq_len": 8, "attn": "sdpa"},
            ),
        )

        def sample(token_ids, mask):
            return TrainingSample(
                token_ids=token_ids,
                mask=mask,
                logprobs=[0.0] * len(token_ids),
                temperatures=[],
                env_name="test-env",
            )

        rollouts = [
            _make_rollout([sample([1, 2, 3], [False, True, True])]),
            _make_rollout(
                [
                    sample([1, 4], [False, True]),
                    sample([1, 5, 6, 7], [False, True, False, True]),
                ]
            ),
            _make_rollout([sample([8, 9, 10], [False, True, True])]),
        ]
        for rollout, reward in zip(rollouts, (0.3, 0.6, 0.9), strict=True):
            rollout.rewards = {"score": vf.Reward(score=reward)}
        rollouts[0].value_prefix = TokenPrefix(token_ids=(90,), insert_at=1)
        rollouts[1].value_prefix = TokenPrefix(token_ids=(91, 92), insert_at=1)
        rollouts[2].value_prefix = TokenPrefix(token_ids=(93,), insert_at=0)
        policy_streams = [
            [(list(sample.token_ids), list(sample.mask), list(sample.logprobs)) for sample in rollout.samples]
            for rollout in rollouts
        ]

        await asyncio.gather(*(algorithm.finalize_rollout(rollout) for rollout in rollouts))
        evaluator.evaluate.assert_not_awaited()

        await algorithm.finalize_group(rollouts)

        evaluator.evaluate.assert_awaited_once_with(
            [
                [1, 90, 2, 3],
                [1, 91, 92, 4],
                [1, 91, 92, 5, 6, 7],
                [93, 8, 9, 10],
            ]
        )
        assert [rollout.value_predictions for rollout in rollouts] == [
            [[10.0, 20.0, 30.0]],
            [[40.0, 50.0], [60.0, 70.0, 80.0, 90.0]],
            [[100.0, 110.0, 120.0]],
        ]
        assert [rollout.value_version for rollout in rollouts] == [11, 11, 11]
        for rollout, reward in zip(rollouts, (0.3, 0.6, 0.9), strict=True):
            assert rollout.value_returns is not None
            for sample, returns in zip(rollout.samples, rollout.value_returns, strict=True):
                assert [
                    value for value, trainable in zip(returns, sample.mask, strict=True) if trainable
                ] == pytest.approx([reward] * sum(sample.mask))
        assert [
            [(sample.token_ids, sample.mask, sample.logprobs) for sample in rollout.samples] for rollout in rollouts
        ] == policy_streams

    asyncio.run(run_test())


def test_group_value_results_are_committed_atomically():
    async def run_test() -> None:
        evaluator = MagicMock()
        evaluator.evaluate = AsyncMock(
            return_value=SimpleNamespace(
                values=[
                    [0.1, 9.0, 0.2, 0.3, 0.4, 0.5, 0.6],
                    [1.0, 8.0],
                ],
                version=5,
            )
        )
        algorithm = Algorithm(
            _build(type="grpo"),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(
                privileged_context="group_leave_one_out",
                model={"seq_len": 8, "attn": "sdpa"},
            ),
        )
        rollouts = [_make_rollout([_make_sample()]), _make_rollout([_make_sample()])]
        for rollout in rollouts:
            rollout.value_prefix = TokenPrefix(token_ids=(90,), insert_at=1)

        with pytest.raises(ValueError, match="conditioned value input"):
            await algorithm.finalize_group(rollouts)

        for rollout in rollouts:
            assert rollout.value_predictions is None
            assert rollout.value_advantages is None
            assert rollout.value_returns is None
            assert rollout.value_version is None

    asyncio.run(run_test())


def _branched_value_rollout() -> Rollout:
    # Generate A, generate sibling B, then extend A. Materialized sample order is
    # B, A2 while sequential generation order is A, B, A2.
    nodes = [
        _node(UserMessage(content="root"), parent=None, sampled=False, token_ids=[0]),
        _node(AssistantMessage(content="A"), parent=0, sampled=True, token_ids=[10]),
        _node(UserMessage(content="B context"), parent=0, sampled=False, token_ids=[20]),
        _node(AssistantMessage(content="B"), parent=2, sampled=True, token_ids=[30]),
        _node(UserMessage(content="A context"), parent=1, sampled=False, token_ids=[40]),
        _node(AssistantMessage(content="A2"), parent=4, sampled=True, token_ids=[50]),
    ]
    rollout = Rollout(
        agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
        ok=True,
        task=vf.TraceTask(type="fixture", data=vf.TaskData(idx=0, prompt=None)),
        nodes=nodes,
        rewards={"r": vf.Reward(score=1.0)},
        env_name="test-env",
    )
    materialization = materialize_training_data(rollout)
    rollout.samples = materialization.samples
    rollout.training_layout = materialization.layout
    return rollout


@pytest.mark.parametrize(
    ("gamma", "gae_lambda", "target_lambda", "expected_advantages", "expected_returns"),
    [
        (
            1.0,
            0.5,
            0.5,
            [[0.0, 0.0, 0.1], [0.0, 0.45, 0.0, 0.6]],
            [[0.0, 0.0, 0.7], [0.0, 0.65, 0.0, 1.0]],
        ),
        (
            1.0,
            0.0,
            1.0,
            [[0.0, 0.0, -0.2], [0.0, 0.4, 0.0, 0.6]],
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
        ),
        (
            0.9,
            1.0,
            1.0,
            [[0.0, 0.0, 0.3], [0.0, 0.61, 0.0, 0.6]],
            [[0.0, 0.0, 0.9], [0.0, 0.81, 0.0, 1.0]],
        ),
    ],
)
def test_sequential_branches_stitch_policy_gae_and_value_targets(
    gamma,
    gae_lambda,
    target_lambda,
    expected_advantages,
    expected_returns,
):
    rollout = _branched_value_rollout()
    algorithm = Algorithm(
        _build(type="grpo", baseline={"type": "value"}, branch_semantics="sequential"),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(
            model={"seq_len": 8, "attn": "sdpa"},
            gamma=gamma,
            gae_lambda=gae_lambda,
            value_target_lambda=target_lambda,
        ),
    )

    algorithm._assign_value_result(
        rollout,
        [[9.0, 9.0, 0.6], [9.0, 0.2, 9.0, 0.4]],
        version=4,
    )

    assert rollout.value_advantages is not None
    assert rollout.value_returns is not None
    for actual, expected in zip(rollout.value_advantages, expected_advantages, strict=True):
        assert actual == pytest.approx(expected)
    for actual, expected in zip(rollout.value_returns, expected_returns, strict=True):
        assert actual == pytest.approx(expected)
    assert rollout.value_version == 4


def test_multibranch_monte_carlo_keeps_legacy_behavior_without_declaration():
    rollout = _branched_value_rollout()
    algorithm = Algorithm(
        _build(type="grpo"),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(model={"seq_len": 8, "attn": "sdpa"}),
    )

    algorithm._assign_value_result(
        rollout,
        [[9.0, 9.0, 0.6], [9.0, 0.2, 9.0, 0.4]],
        version=4,
    )

    assert rollout.value_advantages is not None
    assert rollout.value_returns is not None
    expected_advantages = [[0.0, 0.0, 0.4], [0.0, 0.8, 0.0, 0.6]]
    expected_returns = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]]
    for actual, expected in zip(rollout.value_advantages, expected_advantages, strict=True):
        assert actual == pytest.approx(expected)
    for actual, expected in zip(rollout.value_returns, expected_returns, strict=True):
        assert actual == pytest.approx(expected)


def test_temporal_multibranch_credit_requires_declaration_before_value_io():
    async def run_test() -> None:
        evaluator = MagicMock()
        evaluator.evaluate = AsyncMock()
        algorithm = Algorithm(
            _build(type="grpo"),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(
                model={"seq_len": 8, "attn": "sdpa"},
                value_target_lambda=0.5,
            ),
        )

        with pytest.raises(ValueError, match="branch_semantics='sequential'"):
            await algorithm.finalize_rollout(_branched_value_rollout())
        evaluator.evaluate.assert_not_awaited()

    asyncio.run(run_test())


def test_tether_policy_gae_uses_sequential_branch_layout():
    rollout = _branched_value_rollout()
    algorithm = Algorithm(
        _build(
            type="grpo",
            baseline={"type": "tether"},
            branch_semantics="sequential",
        ),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(
            model={"seq_len": 8, "attn": "sdpa"},
            batch_size=2,
            gae_lambda=0.5,
        ),
    )

    algorithm._assign_value_result(
        rollout,
        [[9.0, 9.0, 0.6], [9.0, 0.2, 9.0, 0.4]],
        version=4,
    )

    assert rollout.value_advantages is not None
    expected = [[0.0, 0.0, 0.1], [0.0, 0.45, 0.0, 0.6]]
    for actual, branch_expected in zip(rollout.value_advantages, expected, strict=True):
        assert actual == pytest.approx(branch_expected)


def test_tether_runtime_uses_stitched_value_lambda_return_in_generation_order():
    success = _branched_value_rollout()
    failure = _branched_value_rollout()
    failure.rewards = {"r": vf.Reward(score=0.0)}
    value_algorithm = Algorithm(
        _build(
            type="grpo",
            baseline={"type": "tether"},
            branch_semantics="sequential",
        ),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(
            model={"seq_len": 8, "attn": "sdpa"},
            batch_size=2,
            gae_lambda=0.5,
        ),
    )
    for rollout in (success, failure):
        value_algorithm._assign_value_result(
            rollout,
            [[9.0, 9.0, 0.6], [9.0, 0.2, 9.0, 0.4]],
            version=4,
        )
    runtime = TetherRuntime(
        TetherBaselineConfig(adaptive=None, rho=0.0),
        gamma=1.0,
        gae_lambda=0.5,
        value_seq_len=8,
        policy_seq_len=8,
        adaptive_batch_size=None,
    )

    runtime.score_group([success, failure])

    assert success.advantages == pytest.approx([0.0, 0.0, 0.7, 0.0, 0.65, 0.0, 1.0])
    assert failure.advantages == pytest.approx([0.0, 0.0, -0.8, 0.0, -0.6, 0.0, -1.0])


def test_tether_lambda_one_preserves_discounted_sequential_formula():
    success = _branched_value_rollout()
    failure = _branched_value_rollout()
    failure.rewards = {"r": vf.Reward(score=0.0)}
    value_algorithm = Algorithm(
        _build(
            type="grpo",
            baseline={"type": "tether"},
            branch_semantics="sequential",
        ),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(
            model={"seq_len": 8, "attn": "sdpa"},
            batch_size=2,
            gamma=0.9,
            gae_lambda=1.0,
        ),
    )
    for rollout in (success, failure):
        value_algorithm._assign_value_result(
            rollout,
            [[9.0, 9.0, 0.6], [9.0, 0.2, 9.0, 0.4]],
            version=4,
        )
    runtime = TetherRuntime(
        TetherBaselineConfig(adaptive=None, rho=0.25),
        gamma=0.9,
        gae_lambda=1.0,
        value_seq_len=8,
        policy_seq_len=8,
        adaptive_batch_size=None,
    )

    runtime.score_group([success, failure])

    assert success.advantages == pytest.approx([0.0, 0.0, 0.75, 0.0, 0.76, 0.0, 0.9])
    assert failure.advantages == pytest.approx([0.0, 0.0, -0.9, 0.0, -0.8, 0.0, -0.85])


def test_positioned_tether_uses_branch_local_bins_after_sequential_q_stitching():
    success = _branched_value_rollout()
    failure = _branched_value_rollout()
    failure.rewards = {"r": vf.Reward(score=0.0)}
    value_algorithm = Algorithm(
        _build(
            type="grpo",
            baseline={"type": "tether"},
            branch_semantics="sequential",
        ),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(
            model={"seq_len": 8, "attn": "sdpa"},
            batch_size=2,
            gae_lambda=0.5,
        ),
    )
    for rollout in (success, failure):
        value_algorithm._assign_value_result(
            rollout,
            [[9.0, 9.0, 0.6], [9.0, 0.2, 9.0, 0.4]],
            version=4,
        )
    runtime = TetherRuntime(
        TetherBaselineConfig(
            adaptive=AdaptiveTetherConfig(position={"bin_size": 1, "max_action_tokens": 2, "min_bin_rollouts": 1})
        ),
        gamma=1.0,
        gae_lambda=0.5,
        value_seq_len=8,
        policy_seq_len=8,
        adaptive_batch_size=2,
    )
    assert runtime.positioned_adaptive is not None
    runtime.positioned_adaptive._rho = [0.0, 1.0]

    runtime.score_group([success, failure])

    assert success.advantages == pytest.approx([0.0, 0.0, 0.7, 0.0, 0.65, 0.0, 0.6])
    assert failure.advantages == pytest.approx([0.0, 0.0, -0.8, 0.0, -0.6, 0.0, -0.4])


@pytest.mark.parametrize("baseline", ["mean", "leave_one_out"])
def test_unused_policy_gae_does_not_constrain_group_baseline_branches(baseline):
    rollout = _branched_value_rollout()
    algorithm = Algorithm(
        _build(type="grpo", baseline={"type": baseline}),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(
            model={"seq_len": 8, "attn": "sdpa"},
            gae_lambda=0.5,
        ),
    )

    algorithm._assign_value_result(
        rollout,
        [[9.0, 9.0, 0.6], [9.0, 0.2, 9.0, 0.4]],
        version=4,
    )

    assert rollout.value_returns is not None
    expected_returns = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]]
    for actual, expected in zip(rollout.value_returns, expected_returns, strict=True):
        assert actual == pytest.approx(expected)


def test_sequential_credit_rejects_critic_truncation_before_value_io():
    async def run_test() -> None:
        evaluator = MagicMock()
        evaluator.evaluate = AsyncMock()
        algorithm = Algorithm(
            _build(type="grpo", baseline={"type": "value"}, branch_semantics="sequential"),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(
                model={"seq_len": 2, "attn": "sdpa"},
                gae_lambda=0.5,
            ),
        )

        with pytest.raises(ValueError, match="every trainable token to be visible"):
            await algorithm.finalize_rollout(_branched_value_rollout())
        evaluator.evaluate.assert_not_awaited()

    asyncio.run(run_test())


def _shared_prefix_value_rollout() -> Rollout:
    nodes = [
        _node(UserMessage(content="root"), parent=None, sampled=False, token_ids=[0]),
        _node(AssistantMessage(content="shared"), parent=0, sampled=True, token_ids=[10]),
        _node(UserMessage(content="A context"), parent=1, sampled=False, token_ids=[20]),
        _node(AssistantMessage(content="A"), parent=2, sampled=True, token_ids=[30]),
        _node(UserMessage(content="B context"), parent=1, sampled=False, token_ids=[40]),
        _node(AssistantMessage(content="B"), parent=4, sampled=True, token_ids=[50]),
    ]
    rollout = Rollout(
        agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
        ok=True,
        task=vf.TraceTask(type="fixture", data=vf.TaskData(idx=0, prompt=None)),
        nodes=nodes,
        rewards={"r": vf.Reward(score=1.0)},
        env_name="test-env",
    )
    materialization = materialize_training_data(rollout)
    rollout.samples = materialization.samples
    rollout.training_layout = materialization.layout
    return rollout


@pytest.mark.parametrize("mutate_policy", [False, True])
def test_positioned_tether_counts_native_shared_prefix_after_deduplication(mutate_policy):
    success = _shared_prefix_value_rollout()
    failure = _shared_prefix_value_rollout()
    failure.rewards = {"r": vf.Reward(score=0.0)}
    value_algorithm = Algorithm(
        _build(type="grpo", baseline={"type": "tether"}),
        MagicMock(),
        value_evaluator=MagicMock(),
        value_config=ValueFunctionConfig(
            model={"seq_len": 8, "attn": "sdpa"},
            batch_size=2,
        ),
    )
    for rollout in (success, failure):
        value_algorithm._assign_value_result(
            rollout,
            [[9.0, 0.7, 9.0, 0.9], [9.0, 0.7, 9.0, 0.9]],
            version=4,
        )
    if mutate_policy:
        for rollout in (success, failure):
            for sample in rollout.samples:
                sample.mask[:] = [False] * len(sample.mask)
                sample.token_ids[:] = [999] * len(sample.token_ids)
            rollout.nodes.clear()
            rollout.rewards = {"r": vf.Reward(score=50.0)}
    runtime = TetherRuntime(
        TetherBaselineConfig(
            adaptive=AdaptiveTetherConfig(position={"bin_size": 1, "max_action_tokens": 2, "min_bin_rollouts": 1})
        ),
        gamma=1.0,
        gae_lambda=1.0,
        value_seq_len=8,
        policy_seq_len=8,
        adaptive_batch_size=2,
    )
    assert runtime.positioned_adaptive is not None
    runtime.positioned_adaptive._rho = [0.0, 1.0]
    observe_group = MagicMock(wraps=runtime.positioned_adaptive.observe_group)
    runtime.positioned_adaptive.observe_group = observe_group

    runtime.score_group([success, failure])

    assert success.advantages == pytest.approx([0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1])
    assert runtime.positioned_adaptive.last_contributors == [2, 2]
    observed = observe_group.call_args.args[0]
    assert [sum(rollout.bins[index].weight for rollout in observed) for index in range(2)] == [2, 4]


def test_async_value_group_preserves_sequential_credit_and_versions():
    async def run_test() -> None:
        evaluator = MagicMock()
        evaluator.evaluate = AsyncMock(
            side_effect=[
                SimpleNamespace(values=[[9.0, 0.2, 9.0, 0.4], [9.0, 9.0, 9.0, 0.6]], version=version)
                for version in (6, 7)
            ]
        )
        algorithm = Algorithm(
            _build(type="grpo", branch_semantics="sequential"),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(
                model={"seq_len": 8, "attn": "sdpa"},
                value_target_lambda=0.5,
            ),
        )
        rollouts = [_shared_prefix_value_rollout(), _shared_prefix_value_rollout()]
        for rollout in rollouts:
            await algorithm.finalize_rollout(rollout)

        await algorithm.finalize_group(rollouts)

        assert evaluator.evaluate.await_count == 2
        assert all(call.args[0] == [[0, 10, 20, 30], [0, 10, 40, 50]] for call in evaluator.evaluate.await_args_list)
        assert [rollout.value_version for rollout in rollouts] == [6, 7]
        for rollout in rollouts:
            assert rollout.value_returns is not None
            assert rollout.value_returns[0] == pytest.approx([0.0, 0.6, 0.0, 0.8])
            assert rollout.value_returns[1] == pytest.approx([0.0, 0.0, 0.0, 1.0])

    asyncio.run(run_test())


def test_sequential_credit_preserves_branch_contexts_and_projects_value_prefix():
    async def run_test() -> None:
        evaluator = MagicMock()
        evaluator.evaluate = AsyncMock(
            return_value=SimpleNamespace(
                values=[
                    [9.0, 8.0, 9.0, 0.6],
                    [9.0, 8.0, 0.2, 9.0, 0.4],
                ],
                version=5,
            )
        )
        algorithm = Algorithm(
            _build(type="grpo", branch_semantics="sequential"),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(
                model={"seq_len": 8, "attn": "sdpa"},
                value_target_lambda=0.5,
            ),
        )
        rollout = _branched_value_rollout()
        rollout.value_prefix = TokenPrefix(token_ids=(90,), insert_at=1)

        await algorithm.finalize_rollout(rollout)

        evaluator.evaluate.assert_awaited_once_with([[0, 90, 20, 30], [0, 90, 10, 40, 50]])
        assert rollout.value_predictions == [
            [9.0, 9.0, 0.6],
            [9.0, 0.2, 9.0, 0.4],
        ]
        assert rollout.value_returns is not None
        assert rollout.value_returns[0] == pytest.approx([0.0, 0.0, 0.7])
        assert rollout.value_returns[1] == pytest.approx([0.0, 0.65, 0.0, 1.0])

    asyncio.run(run_test())


def test_value_prefix_is_rollout_local_and_excluded_from_trace_wire_data():
    rollout = _make_rollout([_make_sample()])
    rollout.value_prefix = TokenPrefix(token_ids=(90, 91), insert_at=1)
    rollout.training_layout = TrainingLayout(
        sample_branch_indices=(0,),
        sample_node_indices=((0,),),
        trainable_spans=(),
    )

    assert "value_prefix" not in rollout.model_dump()
    assert "value_prefix" not in rollout.model_dump_json()
    assert "training_layout" not in rollout.model_dump()
    assert "training_layout" not in rollout.model_dump_json()


# --------------------------------------------------------------------------
# Echo: weighted CE on env-provided observation tokens of later turns.
#
# Provenance is structural under v1 — within a branch, the non-sampled nodes
# that follow the first sampled (model) node are the env-provided observations
# (tool output, user feedback). Each such node's token span gets its message
# role's weight; the initial prompt (before the first response) is excluded.
# --------------------------------------------------------------------------


def _echo_algorithm(roles: dict | None = None, filter_fn=None) -> EchoAlgorithm:
    kwargs: dict = {"type": "echo"}
    if roles is not None:
        kwargs["roles"] = roles
    algo = EchoAlgorithm(_build(**kwargs), MagicMock())
    algo.filter_fn = filter_fn
    return algo


def _node(message, *, parent, sampled, token_ids, logprobs=None, is_content=None) -> MessageNode:
    return MessageNode(
        parent=parent,
        message=message,
        sampled=sampled,
        token_ids=token_ids,
        mask=[sampled] * len(token_ids),
        is_content=is_content if is_content is not None else [],
        logprobs=logprobs if logprobs is not None else ([0.0] * len(token_ids) if sampled else []),
    )


def _two_turn_rollout(observation_role: str = "tool") -> Rollout:
    """A single linear branch: user prompt, an assistant response, an
    env-provided observation (tool output / user feedback), then a second
    assistant response. Tokens: prompt [1,2], action [3,4], observation
    [5,6], action [7,8]."""
    if observation_role == "tool":
        obs_message = ToolMessage(tool_call_id="t", content="T")
    else:
        obs_message = UserMessage(content="feedback")
    nodes = [
        _node(UserMessage(content="U"), parent=None, sampled=False, token_ids=[1, 2]),
        _node(AssistantMessage(content="A"), parent=0, sampled=True, token_ids=[3, 4], logprobs=[-0.1, -0.2]),
        _node(obs_message, parent=1, sampled=False, token_ids=[5, 6]),
        _node(AssistantMessage(content="A2"), parent=2, sampled=True, token_ids=[7, 8], logprobs=[-0.3, -0.4]),
    ]
    rollout = Rollout(
        agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
        ok=True,
        task=vf.TraceTask(type="fixture", data=vf.TaskData(idx=0, prompt=None)),
        nodes=nodes,
        rewards={"r": vf.Reward(score=1.0)},
        env_name="test-env",
    )
    rollout.samples = trace_to_samples(rollout, env_name="test-env")
    return rollout


def test_echo_weights_observations_by_role():
    # The observation node [5,6] follows the first sampled node, so it is
    # weighted; the initial prompt [1,2] precedes it and is excluded.
    rollout = _two_turn_rollout()
    algo = _echo_algorithm()  # the default table: tool bodies at 0.1
    asyncio.run(algo.score_rollout(rollout))
    sample = rollout.samples[0]
    assert sample.token_ids == [1, 2, 3, 4, 5, 6, 7, 8]
    assert sample.mask == [False, False, True, True, False, False, True, True]
    # [3,4] step-1 action, [5,6] observation (weighted), [7,8] step-2 action
    assert sample.ce_weights == [0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0]

    # A user-feedback observation under a role table that weights users.
    rollout = _two_turn_rollout(observation_role="user")
    algo = _echo_algorithm(roles={"tool": {"alpha": 0.1}, "user": {"alpha": 0.05}})
    asyncio.run(algo.score_rollout(rollout))
    assert rollout.samples[0].ce_weights == [0.0, 0.0, 0.0, 0.0, 0.05, 0.05, 0.0, 0.0]

    # A role not in the table leaves the observation unweighted: no ce stream.
    rollout = _two_turn_rollout(observation_role="user")
    algo = _echo_algorithm()  # tool only
    asyncio.run(algo.score_rollout(rollout))
    assert rollout.samples[0].ce_weights is None


def test_echo_weights_only_content_tokens_when_is_content_present():
    # The observation node [5,6] carries per-token is_content: the first token is
    # template scaffold (False), the second is message body (True). Only the body
    # token gets the role weight — the scaffold is excluded (content granularity).
    nodes = [
        _node(UserMessage(content="U"), parent=None, sampled=False, token_ids=[1, 2]),
        _node(AssistantMessage(content="A"), parent=0, sampled=True, token_ids=[3, 4], logprobs=[-0.1, -0.2]),
        _node(
            ToolMessage(tool_call_id="t", content="T"),
            parent=1,
            sampled=False,
            token_ids=[5, 6],
            is_content=[False, True],
        ),
        _node(AssistantMessage(content="A2"), parent=2, sampled=True, token_ids=[7, 8], logprobs=[-0.3, -0.4]),
    ]
    rollout = Rollout(
        agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
        ok=True,
        task=vf.TraceTask(type="fixture", data=vf.TaskData(idx=0, prompt=None)),
        nodes=nodes,
        rewards={"r": vf.Reward(score=1.0)},
        env_name="test-env",
    )
    rollout.samples = trace_to_samples(rollout, env_name="test-env")
    algo = _echo_algorithm()  # tool bodies at 0.1
    asyncio.run(algo.score_rollout(rollout))
    # Only position 5 (the body token) is weighted; the scaffold token at position 4 is not.
    assert rollout.samples[0].ce_weights == [0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0]


def test_echo_filter_narrows_selection():
    # A per-branch keep-mask drops observation position 5 (the second tool
    # token), narrowing the role selection.
    def keep_drop_one(trace):
        # One keep-mask per trainable branch, spanning that branch's tokens.
        return [[True, True, True, True, True, False, True, True]]

    rollout = _two_turn_rollout()
    algo = _echo_algorithm(filter_fn=keep_drop_one)
    asyncio.run(algo.score_rollout(rollout))
    assert rollout.samples[0].ce_weights == [0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0]

    # Shape violations fail loudly: wrong branch count, wrong per-branch length.
    rollout = _two_turn_rollout()
    with pytest.raises(ValueError, match="per trainable branch"):
        asyncio.run(_echo_algorithm(filter_fn=lambda trace: []).score_rollout(rollout))
    rollout = _two_turn_rollout()
    with pytest.raises(ValueError, match="span the branch's tokens"):
        asyncio.run(_echo_algorithm(filter_fn=lambda trace: [[True] * 6]).score_rollout(rollout))


@pytest.mark.parametrize(
    "kind,selection,uniform,expected_tokens,expected_rl",
    [
        ("echo", "all", True, [5, 6, 15, 16], 0),
        ("echo", "all", False, [5, 6, 15, 16], 4),
        ("echo", "second", True, [15, 16], 0),
        ("echo", "legacy", True, [5, 6], 0),
        ("grpo", "all", False, [], 4),
    ],
)
def test_terminal_tools_on_shared_action_reach_wire_once(kind, selection, uniform, expected_tokens, expected_rl):
    import msgspec

    from prime_rl.orchestrator.episodes import from_episode
    from prime_rl.trainer.batch import prepare_sample
    from prime_rl.trainer.rl.data import DataLoader
    from prime_rl.trainer.rl.normalization import count_loss_tokens
    from tests.unit.orchestrator.test_sampling_contract import _arrival, _config, _sink

    async def collect():
        sink = _sink(_config(kind))
        algo = sink.train_envs.get("sink").algorithm
        if selection == "second":
            algo.filter_fn = lambda _: [[False] * 6, [True] * 6]
        elif selection == "legacy":
            algo.filter_fn = lambda _: [[True] * 6]
        for member in range(2):
            trace = _two_turn_rollout()
            trace.nodes = trace.nodes[:3]
            sibling = trace.nodes[2].model_copy(deep=True)
            sibling.token_ids = [15, 16]
            trace.nodes.append(sibling)
            trace.calls = [vf.ModelCall(node=1, sampling=vf.SamplingConfig(temperature=0.5))]
            trace.rewards = {"r": vf.Reward(score=0.0 if uniform else float(member))}
            wire = vf.WireTrace.model_validate_json(trace.model_dump_json())
            row = from_episode(vf.WireEpisode(task=wire.task, traces=[wire], ok=True))
            row.group_id = _arrival(member).group_id
            row.env_name = "sink"
            batch = await sink.add(row)
        return batch.samples

    wires = msgspec.msgpack.decode(msgspec.msgpack.encode(asyncio.run(collect())), type=list[TrainingSample])
    rows = [prepare_sample(wire, 16) for wire in wires]
    assert sum(sum(row.loss_mask) for row in rows) == 4  # two actions per episode, each owned once
    ce_tokens = [token for row in rows for token, weight in zip(row.input_ids, row.ce_weights or []) if weight]
    assert ce_tokens == expected_tokens * 2
    loader = SimpleNamespace(multi_run_manager=SimpleNamespace(max_runs=1))
    tensors = [DataLoader._micro_batch_to_tensor(loader, row) for row in rows]
    assert count_loss_tokens(tensors) == (expected_rl, len(ce_tokens), 0)
    for row in rows:
        if not any(row.loss_mask):
            assert row.temperatures == [1.0] * 6
            assert row.advantages == [0.0] * 6


def test_value_evaluation_freezes_inputs_before_awaiting_response():
    async def run_test() -> None:
        sample = TrainingSample(
            token_ids=[0, 1, 2],
            mask=[False, True, True],
            logprobs=[0.0, -0.1, -0.1],
            temperatures=[],
            env_name="test-env",
        )
        rollout = _make_rollout([sample])
        rollout.rewards = {"r": vf.Reward(score=1.0)}

        async def score_rollout(scored):
            assert scored.value_trajectory.samples[0].token_ids == (0, 1, 2)
            scored.rewards = {"r": vf.Reward(score=2.0)}

        async def evaluate(token_ids):
            assert token_ids == [[0, 1, 2]]
            sample.token_ids[:] = [10, 11, 12]
            sample.mask[:] = [False, False, False]
            rollout.rewards = {"r": vf.Reward(score=9.0)}
            return SimpleNamespace(values=[[0.0, 0.2, 0.6]], version=7)

        evaluator = SimpleNamespace(evaluate=evaluate)
        algorithm = Algorithm(
            _build(type="grpo", baseline={"type": "value"}),
            MagicMock(),
            value_evaluator=evaluator,
            value_config=ValueFunctionConfig(
                model={"seq_len": 8, "attn": "sdpa"}, gae_lambda=0.5, value_target_lambda=1.0
            ),
        )
        algorithm.score_rollout = score_rollout
        await algorithm.finalize_rollout(rollout)
        assert rollout.value_version == 7
        assert rollout.value_predictions[0] == pytest.approx([0.0, 0.2, 0.6])
        assert rollout.value_advantages[0] == pytest.approx([0.0, 1.1, 1.4])
        assert rollout.value_returns[0] == pytest.approx([0.0, 2.0, 2.0])
        assert rollout.value_trajectory.reward == 2.0
        assert rollout.value_trajectory.samples[0].token_ids == (0, 1, 2)
        assert rollout.value_trajectory.samples[0].mask == (False, True, True)

    asyncio.run(run_test())
