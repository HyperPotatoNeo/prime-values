import asyncio
import json
import sys
import uuid
from copy import deepcopy
from dataclasses import asdict
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import verifiers.v1 as vf
from nemotron_duel_rl.capacity import capacity_reason
from nemotron_duel_rl.journal import TurnJournal
from nemotron_duel_rl.make_config import candidate
from nemotron_duel_rl.protocol import DuelRLSettings, Turn, extract_visible, turn_prefix
from nemotron_duel_rl.trajectory import append_only
from nemotron_rl.rubrics import legacy_payload
from pydantic import TypeAdapter, ValidationError
from verifiers.v1.configs.agent import WireAgentConfig
from verifiers.v1.graph import MessageNode, prepare_turn
from verifiers.v1.trace import ModelCall

from prime_rl.configs.algorithm import AlgoConfig, DuelRLAlgoConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.value import ValueFunctionConfig
from prime_rl.duel.algorithm import DuelRLAlgorithm
from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.filters import setup_filters
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.trajectories import materialize_training_data
from prime_rl.value.types import ValueEvaluationResponse


def physical_trace(reward=1, resolved=True, full=False):
    nodes = [
        MessageNode(message=vf.UserMessage(content="p"), token_ids=[1, 2], mask=[False] * 2),
        MessageNode(
            parent=0,
            message=vf.AssistantMessage(content="a"),
            token_ids=[3, 4],
            sampled=True,
            mask=[True] * 2,
            logprobs=[-0.123456789, -0.2],
        ),
        MessageNode(
            message=vf.UserMessage(content="copied"),
            token_ids=[1, 2, 3, 4, 5] if full else [1, 4, 5],
            mask=[False] * (5 if full else 3),
        ),
        MessageNode(
            parent=2,
            message=vf.AssistantMessage(content="b"),
            token_ids=[6],
            sampled=True,
            mask=[True],
            logprobs=[-0.3],
        ),
    ]
    trace = vf.WireTrace(
        task=vf.TraceTask(type="test", data=vf.WireTaskData(idx=0)),
        agent=vf.AgentInfo(config=WireAgentConfig(), trainable=True),
        nodes=nodes,
        ok=True,
        calls=[ModelCall(node=1), ModelCall(node=3)],
        rewards={"score": vf.Reward(score=reward)},
        info={
            "prime_rl_duel_rl": {
                "version": 1,
                "resolved": resolved,
                "history_mode": "full" if full else "visible_only",
                "turns": [{"node": 1, "role": "proposer"}, {"node": 3, "role": "adversary"}],
            }
        },
    )
    return trace


def rollout(reward, resolved=True):
    trace = physical_trace(reward, resolved)
    r = from_episode(vf.WireEpisode(task=trace.task, traces=[trace], ok=True))
    r.samples = materialize_training_data(r).samples
    return r


@pytest.mark.parametrize("baseline", ["mean", "value"])
def test_grade_for_unspoken_adversary_cannot_admit_proposer_only_trace(baseline):
    group = []
    for weak in (0, 1):
        trace = physical_trace(0, resolved=False)
        trace.nodes = trace.nodes[:2]
        trace.calls = trace.calls[:1]
        spec = trace.info["prime_rl_duel_rl"]
        spec.update(turns=spec["turns"][:1], overflow=True, weak_score=weak)
        row = from_episode(vf.WireEpisode(task=trace.task, traces=[trace], ok=True))
        row.samples = materialize_training_data(row).samples
        group.append(row)
    evaluator = AsyncMock() if baseline == "value" else None
    algo = DuelRLAlgorithm(
        DuelRLAlgoConfig(baseline={"type": baseline}),
        None,
        value_evaluator=evaluator,
        value_config=ValueFunctionConfig(model={"seq_len": 8}) if evaluator is not None else None,
    )
    asyncio.run(algo.finalize_group(group))
    for row in group:
        assert row.info["prime_rl_duel_rl_exclude"] and not any(row.advantages)
        assert row.value_version is None and row.value_returns is None
    if evaluator is not None:
        evaluator.evaluate.assert_not_awaited()
        assert all(row.value_trajectory.reward == () for row in group)


def test_learned_no_ally_keeps_only_graded_adversary_regularization():
    group = [rollout(0, resolved=False), rollout(0, resolved=False)]
    for row, weak in zip(group, (0, 1), strict=True):
        row.info["prime_rl_duel_rl"].update(
            version=2, protocol="proposer_first_duel", requested_turns=2, weak_score=weak
        )
    evaluator = AsyncMock()
    algo = DuelRLAlgorithm(
        DuelRLAlgoConfig(train_critic=False, baseline={"type": "value"}),
        None,
        value_evaluator=evaluator,
        value_config=ValueFunctionConfig(model={"seq_len": 8}),
    )
    asyncio.run(algo.finalize_group(group))
    evaluator.evaluate.assert_not_awaited()
    for row in group:
        assert row.value_version is None and row.value_returns is None
        assert row.value_trajectory.reward == ()
        assert not any(row.advantages)
        assert row.samples[0].rl_weights == [0.0] * 4
        assert row.samples[1].rl_weights is None  # Default KL weight on the graded adversary.
        assert not row.info["prime_rl_duel_rl_exclude"]


@pytest.mark.parametrize("train_critic", [True, False])
def test_role_signed_credit_and_unresolved_exclusion(train_critic):
    group = [rollout(1), rollout(0), rollout(0, False)]
    asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(train_critic=train_critic), None).finalize_group(group))
    assert group[0].advantages == [0, 0, 0.5, 0.5, 0, 0, 0, -0.5 if train_critic else 0]
    assert group[1].advantages == [0, 0, -0.5, -0.5, 0, 0, 0, 0.5 if train_critic else 0]
    assert not any(group[2].advantages)
    assert group[2].info["prime_rl_duel_rl_exclude"]
    assert group[0].metrics["duel_rl_valid_group_size"] == 2
    assert group[0].samples[0].rl_weights is None  # ordinary regularization routing, never negated
    assert group[0].metrics["duel_rl_adversary_advantage"] == (-0.5 if train_critic else 0)
    assert group[0].metrics["duel_rl_train_critic"] == float(train_critic)


def test_direct_learned_group_captures_layout_before_role_rewards():
    class Evaluator:
        async def evaluate(self, token_ids):
            return ValueEvaluationResponse([[0.25] * len(branch) for branch in token_ids], version=7)

    group = [rollout(1), rollout(0), rollout(0, resolved=False)]
    assert all(row.training_layout is None and row.value_trajectory is None for row in group)
    algorithm = DuelRLAlgorithm(
        DuelRLAlgoConfig(baseline={"type": "value"}),
        None,
        value_evaluator=Evaluator(),
        value_config=ValueFunctionConfig(model={"name": "critic", "seq_len": 32}),
    )
    asyncio.run(algorithm.finalize_group(group))
    assert group[0].advantages == [0, 0, 0.75, 0.75, 0, 0, 0, -0.25]
    assert group[1].advantages == [0, 0, -0.25, -0.25, 0, 0, 0, 0.75]
    assert [row.value_version for row in group] == [7, 7, None]
    assert group[2].info["prime_rl_duel_rl_exclude"] and not any(group[2].advantages)


@pytest.mark.parametrize("valid", [0, 1, 2])
@pytest.mark.parametrize("train_critic", [True, False])
def test_only_insufficiently_resolved_groups_are_unconditionally_excluded(valid, train_critic):
    group = [rollout(1, i < valid) for i in range(2)]
    asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(train_critic=train_critic), None).finalize_group(group))
    assert all(not any(r.advantages) for r in group)
    assert [r.info["prime_rl_duel_rl_exclude"] for r in group] == [valid < 2, valid < 2]


@pytest.mark.parametrize("advantage_mode", ["centered", "max_rl"])
@pytest.mark.parametrize("refill", [False, True])
def test_uniform_groups_count_toward_batch_unless_prefilter_enabled(advantage_mode, refill):
    async def run_test():
        groups = [[rollout(1), rollout(1)], [rollout(1), rollout(0)], [rollout(0), rollout(1)]]
        all_rollouts = [r for group in groups for r in group]
        env = SimpleNamespace(
            algorithm=DuelRLAlgorithm(DuelRLAlgoConfig(advantage_mode=advantage_mode), None),
            requires_group_scoring=False,
            sampling_args={"temperature": 1.0},
        )
        # Use the actual default filter configuration, with explicit pre-batch
        # opt-in in the second case. No replacement-specific algorithm flag.
        pre = [f.model_copy() for f in OrchestratorConfig.model_fields["pre_batch_filters"].default]
        post = OrchestratorConfig.model_fields["post_batch_filters"].default
        if refill:
            next(f for f in pre if f.type == "zero_advantage").enforce = True
        sink = TrainSink.__new__(TrainSink)
        sink.train_envs = SimpleNamespace(get=lambda _: env)
        sink.scoring_tasks = {}
        sink.pending_groups = {uuid.UUID(int=i): group for i, group in enumerate(groups)}
        sink.pending_batch = []
        sink.pending_rollouts = TrainRollouts(all_rollouts)
        sink.batch_size = 4
        sink.token_batch_size = None
        sink.pending_tokens = 0
        sink._value_publisher = None
        sink._value_privileged_context = "task"
        sink.pre_filter_seen = sink.pre_filter_dropped = 0
        sink.pre_filter_dropped_by_name = {}
        sink.pre_filters = setup_filters(pre, vocab_size=1000, kind="pre-batch")
        sink.post_filters = setup_filters(post, vocab_size=1000, kind="post-batch")
        for group_id in list(sink.pending_groups):
            await sink.process_group(group_id)
        assert len(sink.pending_batch) == (4 if refill else 6)
        batch = sink.process_batch()
        expected = all_rollouts[2:] if refill else groups[1]
        assert batch.samples == [sample for r in expected for sample in r.samples]
        assert list(batch.rollouts) == all_rollouts  # agg/all retains loss-filtered episodes
        assert sink.pending_batch == ([] if refill else groups[2])
        assert all(not any(r.advantages) for r in groups[0])

    asyncio.run(run_test())


@pytest.mark.parametrize("mode", ["full", "visible_only", "own_thinking"])
@pytest.mark.parametrize("advantage_mode,scale", [("centered", 1), ("max_rl", 2)])
def test_critic_control_preserves_physical_samples_and_ownership(mode, advantage_mode, scale):
    group = []
    for reward in (1, 0):
        trace = physical_trace(reward, full=mode == "full")
        trace.info["prime_rl_duel_rl"]["history_mode"] = mode
        if mode == "full":
            from dataclasses import asdict

            turns = [Turn("proposer", [1, 2], [3, 4], [4], 1), Turn("adversary", [1, 2, 3, 4, 5], [6], [6], 3)]
            trace.info["duel_rl_transcript"] = [asdict(turn) for turn in turns]
        row = from_episode(vf.WireEpisode(task=trace.task, traces=[trace], ok=True))
        row.samples = materialize_training_data(row).samples
        group.append(row)
    before = [(list(s.token_ids), list(s.mask), list(s.logprobs)) for row in group for s in row.samples]
    asyncio.run(
        DuelRLAlgorithm(DuelRLAlgoConfig(train_critic=False, advantage_mode=advantage_mode), None).finalize_group(group)
    )
    assert [(s.token_ids, s.mask, s.logprobs) for row in group for s in row.samples] == before
    assert all(not row.info["prime_rl_duel_rl_exclude"] for row in group)
    assert all(sum(sum(s.mask) for s in row.samples) == 3 for row in group)
    assert [[a for s in row.samples for a, keep in zip(s.advantages, s.mask) if keep] for row in group] == [
        [0.5 * scale, 0.5 * scale, 0.0],
        [-0.5 * scale, -0.5 * scale, 0.0],
    ]
    assert all(s.rl_weights is None for row in group for s in row.samples)


def test_full_adapter_conserves_tokens_logprobs_and_ownership():
    trace = physical_trace(full=True)
    turns = [Turn("proposer", [1, 2], [3, 4], [4], 1), Turn("adversary", [1, 2, 3, 4, 5], [6], [6], 3)]
    before = materialize_training_data(trace).samples
    append_only(trace, turns)
    trace.info["prime_rl_duel_rl"]["turns"] = [{"node": t.node, "role": t.role} for t in turns]
    after = materialize_training_data(trace).samples
    assert len(after) == 1 and after[0].token_ids == [1, 2, 3, 4, 5, 6]
    assert after[0].mask == [False, False, True, True, False, True]
    assert sum(sum(s.mask) for s in before) == sum(after[0].mask) == 3
    assert [x for x, m in zip(after[0].logprobs, after[0].mask) if m] == [-0.123456789, -0.2, -0.3]


def test_broken_full_prefix_rejected():
    with pytest.raises(ValueError, match="exact physical prefix"):
        append_only(
            physical_trace(full=True),
            [Turn("proposer", [1, 2], [3, 4], [4], 1), Turn("adversary", [1, 4, 5], [6], [6], 3)],
        )


@pytest.mark.parametrize(
    "damage",
    [
        "prefix",
        "late_prefix",
        "output",
        "node",
        "role",
        "calls",
        "unowned",
        "linked_error",
        "trailing_error",
        "logprobs",
        "mask",
    ],
)
def test_full_history_replay_requires_physical_turn_ownership(damage):
    from verifiers.v1.serve.delta import dump, pack, unpack

    trace = physical_trace(full=True)
    turns = [Turn("proposer", [1, 2], [3, 4], [4], 1), Turn("adversary", [1, 2, 3, 4, 5], [6], [6], 3)]
    if damage == "prefix":
        for t in turns:
            t.prompt_ids[0] = 17  # The two transcript prefixes still agree with one another.
    elif damage == "late_prefix":
        turns[1].prompt_ids[-1] = 19
    elif damage == "output":
        turns[1].output_ids = [19]
    elif damage == "node":
        turns[1].node = 1
    elif damage == "role":
        turns[1].role = "proposer"
    elif damage == "calls":
        trace.calls.reverse()
    elif damage == "unowned":
        trace.calls.insert(1, ModelCall())
    elif damage == "linked_error":
        trace.calls[0].error = vf.Error(type="ProviderError", message="failed")
    elif damage == "trailing_error":
        trace.calls.append(ModelCall(error=vf.Error(type="ProviderError", message="failed")))
    elif damage == "logprobs":
        trace.nodes[1].logprobs.pop()
    else:
        trace.nodes[1].mask.append(False)
    trace.info["duel_rl_transcript"] = [asdict(t) for t in turns]
    wire = vf.WireEpisode.model_validate(unpack(pack(dump(vf.WireEpisode(task=trace.task, traces=[trace], ok=True)))))
    source = wire.model_dump()
    with pytest.raises(ValueError, match="physical|sampled|logprobs"):
        from_episode(wire)
    assert wire.model_dump() == source


@pytest.mark.parametrize(
    "protocol,mode,damage",
    [("proposer_adversary_duel", "own_thinking", "trailing_error"), ("proposer_first_duel", "visible_only", "order")],
)
def test_unmodified_duel_branches_require_ordered_successful_calls(protocol, mode, damage):
    trace = physical_trace()
    trace.info["prime_rl_duel_rl"].update(
        protocol=protocol, version=2 if protocol == "proposer_first_duel" else 1, history_mode=mode, requested_turns=2
    )
    failure = ModelCall(error=vf.Error(type="ProviderError", message="interrupted exchange"))
    trace.calls.insert(1, failure)
    episode = vf.WireEpisode(task=trace.task, traces=[trace], ok=True)
    assert from_episode(episode).calls == trace.calls
    if damage == "trailing_error":
        trace.calls.append(failure)
    else:
        trace.calls.reverse()
    with pytest.raises(ValueError, match="sampled"):
        from_episode(episode)


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(c) + 10 for c in text]

    def convert_tokens_to_ids(self, text):
        return {"</think>": 2, "<|im_end|>": 0}[text]


def test_three_history_modes_and_missing_close():
    t = Tokenizer()
    turns = [Turn("proposer", [], [900, 2, 700, 0], [700], 0), Turn("adversary", [], [901, 2, 701, 0], [701], 1)]
    full = turn_prefix(t, [1], turns, "proposer", "full")
    visible = turn_prefix(t, [1], turns, "proposer", "visible_only")
    own = turn_prefix(t, [1], turns, "proposer", "own_thinking")
    assert 900 in full and 901 in full
    assert 900 not in visible and 901 not in visible
    assert 900 in own and 901 not in own
    assert 700 in visible and 701 in visible
    assert extract_visible(t, [900, 700, 0]) == []
    assert extract_visible(t, [900, 2, 700, 2, 701, 0]) == [700, 2, 701]


def test_capacity_and_count_defaults():
    s = DuelRLSettings(protocol="proposer_adversary_duel")
    assert s.turn_budget == 65536 and s.trainer_context == s.inference_context == 131072
    assert DuelRLSettings(proposer_turns=3, adversary_turns=2).trainer_context == 5 * 65536
    for p, a in [(0, 0), (1, 2), (3, 1)]:
        with pytest.raises(ValidationError):
            DuelRLSettings(proposer_turns=p, adversary_turns=a)
    assert capacity_reason(s, 65537, {"qwen": 100, "sol": 100}, before_turn=True) == "inference"
    assert capacity_reason(s, 65536, {"qwen": 100, "sol": 100}, before_turn=True) is None
    assert capacity_reason(s, 0, {"qwen": 262144, "sol": 100}, before_turn=False) == "qwen"


@pytest.mark.parametrize("train_critic", [True, False])
def test_config_dispatch_and_duel_value_baseline(train_critic):
    from prime_rl.configs.rl import RLConfig

    for adversary in (0, 1):
        s = DuelRLSettings(adversary_turns=adversary)
        raw = candidate(
            "/model", "/dataset", "/journal", "/out", qwen_url="http://judge/v1", settings=s, train_critic=train_critic
        )
        c = RLConfig.model_validate(raw)
        assert c.orchestrator.algo.type == "grpo" and not c.orchestrator.algo.require_resolved_reward
        assert c.orchestrator.train.env[0].algo.type == ("duel_rl" if adversary else "grpo")
        assert c.orchestrator.model.client.headers.get("Connection") == ("close" if adversary else None)
        assert c.trainer.model.qwen3_5_stable_packing is bool(adversary)
        assert c.inference.server.salt_cache_by_weight_version is bool(adversary)
        assert c.inference.to_vllm().salt_cache_by_weight_version is bool(adversary)
        assert c.orchestrator.train.sampling.max_completion_tokens == 65536
        assert c.orchestrator.train.env[0].env.taskset.id == ("nemotron_duel_rl" if adversary else "nemotron_rl")
        if adversary:
            assert c.orchestrator.train.env[0].algo.train_critic is train_critic
            assert (
                type(c.orchestrator)
                .model_validate_json(c.orchestrator.model_dump_json())
                .train.env[0]
                .algo.train_critic
                is train_critic
            )
            archived = json.loads(c.model_dump_json())
            assert "baseline" not in archived["orchestrator"]["train"]["env"][0]["algo"]
            # A saved request can itself be used to author a fresh value run.
            raw["orchestrator"] = archived["orchestrator"]
            raw["value_function"] = {}
            for baseline in ("value", "mean"):
                if baseline == "mean":
                    raw["orchestrator"]["train"]["env"][0]["algo"]["baseline"] = {"type": baseline}
                run = RLConfig.model_validate(raw)
                assert run.trainer.model.qwen3_5_stable_packing
                assert not run.value_function.model.qwen3_5_stable_packing
                resolved = run.orchestrator
                assert resolved.train.env[0].algo.baseline.type == baseline
                assert resolved.train.env[0].algo.train_critic is train_critic
                assert resolved.train.env[0].algo.model_dump()["baseline"] == {"type": baseline}
    with pytest.raises(ValidationError):
        TypeAdapter(AlgoConfig).validate_python({"type": "duel_rl", "baseline": {"type": "tether"}})
    assert TypeAdapter(AlgoConfig).validate_python({"type": "duel_rl"}).train_critic is True


@pytest.mark.parametrize(
    "qwen_url,qwen_urls,rejected",
    [
        ("http://judge/v1", [], False),
        ("http://policy-a/v1/", [], True),
        ("http://judge/v1", ["http://judge/v1", "http://policy-b/v1/"], True),
        ("http://judge/v1", ["http://policy-a/v1"], True),
        ("http://policy-a/v1", ["http://judge/v1", "http://judge-b/v1"], False),
        ("http://judge/v1", ["http://judge/v1", "http://judge-b/v1"], False),
    ],
)
def test_config_isolates_effective_judge_replicas(qwen_url, qwen_urls, rejected):
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.rl import RLConfig

    raw = candidate("/model", "/dataset", "/journal", "/out", qwen_url=qwen_url)
    raw["orchestrator"]["model"]["client"]["base_url"] = ["http://policy-a/v1/", "http://policy-b/v1"]
    raw["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["qwen_urls"] = qwen_urls
    if rejected:
        with pytest.raises(ValidationError, match="separate frozen Qwen judge endpoint"):
            RLConfig.model_validate(raw)
    else:
        config = RLConfig.model_validate(raw)
        child = OrchestratorConfig.model_validate_json(config.orchestrator.model_dump_json())
        task = child.train.env[0].env.taskset.task
        assert (task.qwen_url, task.qwen_urls) == (qwen_url, qwen_urls)


@pytest.mark.parametrize("adversary_turns,override_env", [(0, False), (1, True)])
@pytest.mark.parametrize("task_group_size", [4, 8])
def test_config_requires_matching_proof_group_size(adversary_turns, override_env, task_group_size):
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.rl import RLConfig

    raw = candidate(
        "/model",
        "/dataset",
        "/journal",
        "/out",
        qwen_url="http://judge/v1",
        settings=DuelRLSettings(adversary_turns=adversary_turns),
    )
    orch = raw["orchestrator"]
    env = orch["train"]["env"][0]
    if override_env:
        env["group_size"] = 4
    else:
        orch["group_size"] = 4
    env["env"]["taskset"]["task"]["group_size"] = task_group_size
    if task_group_size != 4:
        with pytest.raises(ValidationError, match="task group_size must match the environment group_size"):
            RLConfig.model_validate(raw)
    else:
        config = RLConfig.model_validate(raw)
        child = OrchestratorConfig.model_validate_json(config.orchestrator.model_dump_json())
        resolved = child.train.env[0]
        assert (resolved.group_size, resolved.env.taskset.task.group_size) == (4, 4)


@pytest.mark.parametrize("scope", ["train", "eval"])
@pytest.mark.parametrize("taskset_id", ["nemotron-duel-rl", "org/NEMOTRON_DUEL_RL@v1", "org/proof-plugin@v1"])
def test_resolved_task_validates_group_and_judge_across_plugin_names(monkeypatch, taskset_id, scope):
    from nemotron_duel_rl.taskset import DuelRLTaskset

    from prime_rl.configs.rl import RLConfig

    class ExternalProofTaskset(DuelRLTaskset):
        pass

    plugin = ModuleType("proof_plugin")
    plugin.ExternalProofTaskset = ExternalProofTaskset
    plugin.__all__ = ["ExternalProofTaskset"]
    monkeypatch.setitem(sys.modules, "proof_plugin", plugin)
    raw = candidate("/model", "/dataset", "/journal", "/out", qwen_url="http://judge/v1")
    orchestrator = raw["orchestrator"]
    train = orchestrator["train"]["env"][0]
    if scope == "eval":
        orchestrator["eval"] = {"env": [{"name": "eval-proof", "env": deepcopy(train["env"]), "group_size": 8}]}
    target = orchestrator[scope]["env"][0]["env"]["taskset"]
    target["id"] = taskset_id
    resolved = RLConfig.model_validate(raw).orchestrator
    child = OrchestratorConfig.model_validate_json(resolved.model_dump_json())
    assert isinstance(vf.load_taskset(getattr(child, scope).env[0].env.taskset), DuelRLTaskset)
    target["task"]["group_size"] = 4
    with pytest.raises(ValidationError, match="task group_size"):
        RLConfig.model_validate(raw)
    target["task"]["group_size"] = 8
    target["task"]["qwen_url"] = "http://127.0.0.1:8000/v1/"
    with pytest.raises(ValidationError, match="separate frozen Qwen judge endpoint"):
        RLConfig.model_validate(raw)


def test_generated_duel_and_ordinary_harnesses_resolve_independent_credit_and_renderer(native_tokenizer):
    from nemotron_duel_rl.env import DuelEnv
    from nemotron_duel_rl.harness import DuelRLHarness
    from renderers import create_renderer
    from verifiers.v1.utils.loaders import harness_class, load_environment

    from prime_rl.configs.rl import RLConfig
    from prime_rl.orchestrator.algo import build_algorithm

    raw = candidate("/model", "/dataset", "/journal", "/out", qwen_url="http://judge/v1")
    raw["orchestrator"]["train"]["env"].append(
        {"env": {"taskset": {"id": "reverse_text"}, "agent": {"harness": {"id": "null"}}}}
    )
    resolved = RLConfig.model_validate(raw).orchestrator
    child = OrchestratorConfig.model_validate_json(resolved.model_dump_json())
    duel, ordinary = child.train.env
    assert isinstance(load_environment(duel.env), DuelEnv)
    assert harness_class(duel.env.agent.harness.id) is DuelRLHarness
    assert not getattr(harness_class(ordinary.env.agent.harness.id), "USES_DUEL_TOKEN_ENVELOPE", False)
    assert isinstance(build_algorithm(duel.algo, None), DuelRLAlgorithm)
    assert ordinary.algo.type == "grpo" and not ordinary.algo.require_resolved_reward
    assert child.renderer == duel.env.taskset.task.duel_rl.standard_renderer
    renderer = create_renderer(native_tokenizer, child.renderer)
    messages = [{"role": "user", "content": "Show that 1 + 1 = 2."}]
    assert renderer.render_ids(messages, add_generation_prompt=True)


def test_unused_judge_on_sol_only_proof_and_reserved_training_names():
    from prime_rl.configs.rl import RLConfig

    raw = candidate(
        "/model",
        "/d",
        "/j",
        "/o",
        settings=DuelRLSettings(adversary_turns=0),
        reward_judge="sol",
        qwen_url="http://localhost:8000/v1",
    )
    env = raw["orchestrator"]["train"]["env"][0]
    task = env["env"]["taskset"]["task"]
    assert not RLConfig.model_validate(raw).orchestrator.train.env[0].env.taskset.task.uses_qwen
    task["reward_judge"] = "qwen"
    with pytest.raises(ValidationError, match="separate frozen Qwen"):
        RLConfig.model_validate(raw)
    task["qwen_url"] = "http://judge/v1"
    env["name"] = "all"
    with pytest.raises(ValidationError, match="reserved"):
        RLConfig.model_validate(raw)


def test_journal_preserves_exact_probabilities_and_blocks_ambiguous_replay(tmp_path):
    trace = physical_trace()
    trace.nodes = trace.nodes[:2]
    trace.calls = trace.calls[:1]
    journal = TurnJournal(tmp_path, "test", {"model": "m"})
    turns = [Turn("proposer", [1, 2], [3, 4], [4], 1)]
    journal.begin(0, turns[0].prompt_ids)
    journal.finish(trace, turns)
    restored = physical_trace()
    restored.nodes = []
    restored.calls = []
    assert journal.restore(restored) == turns
    assert restored.nodes[1].logprobs[0] == -0.123456789
    journal.begin(1, [1, 4, 5])
    with pytest.raises(RuntimeError, match="Ambiguous"):
        journal.begin(1, [1, 4, 5])
    with pytest.raises(ValueError, match="different configuration"):
        TurnJournal(tmp_path, "test", {"model": "other"})


def test_journal_rejects_altered_transcript_tokens_before_replacing_trace(tmp_path):
    trace = physical_trace()
    journal = TurnJournal(tmp_path, "test", {"model": "m"})
    journal.finish(trace, [Turn("proposer", [1, 2], [3, 4], [4], 1), Turn("adversary", [1, 4, 5], [6], [6], 3)])
    (result,) = journal.root.glob("turn-*-result.json")
    saved = json.loads(result.read_text())
    saved["turns"][-1].update(output_ids=[7], visible_ids=[7])
    result.write_text(json.dumps(saved))

    trace.nodes = []
    trace.calls = []
    with pytest.raises(ValueError, match="journal output differs from sampled node 3"):
        journal.restore(trace)
    assert not trace.nodes and not trace.calls


def test_sample_turn_reports_a_call_without_a_terminal_branch():
    from prime_rl.duel.harness import sample_turn

    trace = physical_trace()

    async def create(**kwargs):
        trace.calls.append(ModelCall(node=0))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    ctx = SimpleNamespace(model="qwen", sampling=vf.SamplingConfig(max_tokens=8))
    with pytest.raises(ValueError, match="duel_rl call has no terminal branch for sampled node 0"):
        asyncio.run(sample_turn(client, ctx, trace, None, "proposer", [1, 2], 8))


@pytest.mark.parametrize("mode", ["full", "visible_only", "own_thinking"])
def test_native_harness_physical_history_replay_and_judging(tmp_path, native_tokenizer, mode):
    from nemotron_duel_rl.harness import DuelRLHarness, DuelRLHarnessConfig
    from nemotron_duel_rl.renderer import DuelRLRenderer, DuelRLRendererConfig
    from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask, DuelRLTaskConfig
    from verifiers.v1.clients import ModelContext, TrainClientConfig
    from verifiers.v1.clients.train import response_from_generate

    tokenizer = native_tokenizer
    settings = DuelRLSettings(
        proposer_turns=2,
        adversary_turns=2,
        history_mode=mode,
        turn_budget=512,
        trainer_context=8192,
        inference_context=8192,
    )
    config = DuelRLTaskConfig(journal_dir=tmp_path, duel_rl=settings)
    data = DuelRLData(
        idx=0, problem="Prove 1+1=2", problem_uuid="x", prompt="Prove 1+1=2", duel_rl_attempt_id="stable-sample"
    )
    task = DuelRLTask(data, config)
    trace = vf.Trace(
        task=vf.TraceTask(type="DuelRLTask", data=data), agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True)
    )
    asyncio.run(task.setup(trace, None))
    harness = DuelRLHarness(DuelRLHarnessConfig(id="nemotron_duel_rl"))
    ctx = ModelContext(
        model="qwen",
        client=TrainClientConfig(
            base_url="http://fake/v1",
            renderer={"name": "custom", "import_path": "prime_rl.duel.renderer.DuelRLRenderer"},
        ),
        sampling=vf.SamplingConfig(max_tokens=512, temperature=1, top_p=1),
    )
    renderer = DuelRLRenderer(tokenizer, DuelRLRendererConfig())
    requests = []
    from verifiers.v1.serve.delta import DeltaStreamer, EpisodeAssembly

    assembly = EpisodeAssembly()

    async def send(delta):
        assembly.apply(delta)

    streamer = DeltaStreamer(lambda: [trace], send)

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def create(self, **kwargs):
            messages = kwargs["messages"]
            requests.append(messages)
            n = len(requests)
            pending = prepare_turn(trace, [vf.UserMessage(**messages[0])])
            rendered = renderer.render(messages, add_generation_prompt=True)
            output = tokenizer.encode(f"PRIVATE{n}</think>\nVISIBLE{n}<|im_end|>", add_special_tokens=False)
            parsed = renderer.parse_response(output, prompt_ids=rendered.token_ids)
            response = response_from_generate(
                {
                    "prompt_ids": rendered.token_ids,
                    "prompt_attribution": rendered,
                    "completion_ids": output,
                    "completion_logprobs": [-0.123456789] * len(output),
                    "content": parsed.content,
                    "reasoning_content": parsed.reasoning_content,
                    "finish_reason": "stop",
                    "weight_versions": [{"start": 0, "end": len(output), "version": str(n)}],
                },
                "qwen",
            )
            node = pending.commit(response)
            trace.calls.append(ModelCall(node=node, model="qwen"))
            await streamer.flush()
            return SimpleNamespace()

    class FakeJudge:
        rubric = "mathematical rubric"
        render_payload = staticmethod(legacy_payload)

        def __init__(self):
            self.inputs = []

        async def judge(self, *args):
            self.inputs.append(args)
            return {"score": 1, "samples": 1, "status": "resolved"}

    q, sol = FakeJudge(), FakeJudge()
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tokenizer, q, sol)),
        patch("nemotron_duel_rl.harness.AsyncOpenAI", FakeClient),
    ):
        asyncio.run(harness.launch(ctx, trace, None, "http://interception/v1", "secret", {}, data))
    assert len(requests) == 4
    assert len(trace.branches) == 4  # producer remains append-only for streaming
    trace.ok = True
    asyncio.run(streamer.flush())
    wire = vf.WireTrace.model_validate({k: v for k, v in assembly.traces[trace.id].items() if k != "pending"})
    assert [b.token_ids for b in wire.branches] == [b.token_ids for b in trace.branches]
    training = from_episode(vf.WireEpisode(task=wire.task, traces=[wire], ok=True))
    assert len(training.branches) == (1 if mode == "full" else 4)
    prompt3 = json.loads(requests[2][0]["content"])["prompt_ids"]
    text = tokenizer.decode(prompt3)
    assert ("PRIVATE1" in text) == (mode in ("full", "own_thinking"))
    assert ("PRIVATE2" in text) == (mode == "full")
    assert "VISIBLE1" in text and "VISIBLE2" in text
    assert "<|im_start|>adversary\n<think>\n" in tokenizer.decode(json.loads(requests[1][0]["content"])["prompt_ids"])
    mat = materialize_training_data(trace, capture_policy_versions=True)
    assert sum(sum(s.mask) for s in mat.samples) == sum(len(t["output_ids"]) for t in trace.info["duel_rl_transcript"])
    assert [n.weight_versions[0].version for n in trace.nodes if n.sampled] == ["1", "2", "3", "4"]
    with patch("nemotron_duel_rl.taskset.judges", return_value=(tokenizer, q, sol)):
        assert asyncio.run(task.duel_rl_reward(trace)) == 1
    assert q.inputs == sol.inputs
    assert "PRIVATE" not in q.inputs[0][2]
    assert all(f"VISIBLE{n}" in q.inputs[0][2] for n in range(1, 5))
    # Same identity: restore completed calls, never sample them again.
    replay = vf.Trace(task=trace.task, agent=trace.agent)
    assert replay.id != trace.id
    asyncio.run(task.setup(replay, None))
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tokenizer, q, sol)),
        patch("nemotron_duel_rl.harness.AsyncOpenAI", FakeClient),
    ):
        asyncio.run(harness.launch(ctx, replay, None, "http://interception/v1", "secret", {}, data))
    assert len(requests) == 4
    assert [b.token_ids for b in replay.branches] == [b.token_ids for b in trace.branches]

    # Forge only the visible field of the last saved turn. Physical output,
    # sampled node, call and every subsequent prompt still agree.
    latest = sorted(tmp_path.glob("duel_rl-turns/*/turn-*-result.json"))[-1]
    saved = json.loads(latest.read_text())
    saved["turns"][-1]["visible_ids"] = [1, 2, 3]
    latest.write_text(json.dumps(saved))
    forged = vf.Trace(task=trace.task, agent=trace.agent)
    asyncio.run(task.setup(forged, None))
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tokenizer, q, sol)),
        patch("nemotron_duel_rl.harness.AsyncOpenAI") as client,
        pytest.raises(ValueError, match="Restored debate turn differs"),
    ):
        asyncio.run(harness.launch(ctx, forged, None, "http://interception/v1", "secret", {}, data))
    client.assert_not_called()


@pytest.mark.parametrize("mode", ["full", "visible_only", "own_thinking"])
@pytest.mark.parametrize("count_failure", [None, "first", "second", "scoring"])
@pytest.mark.parametrize("sol_mode", ["sync", "batch", "off"])
def test_real_interception_lifecycle_without_model_server(tmp_path, native_tokenizer, count_failure, mode, sol_mode):
    _interception_case(tmp_path, native_tokenizer, count_failure, mode, sol_mode)


def test_retried_duel_turn_through_sampling_judging_restore_and_training(tmp_path, native_tokenizer):
    _interception_case(tmp_path, native_tokenizer, None, "full", "off", retry_provider=True)


def _interception_case(tmp_path, native_tokenizer, count_failure, mode, sol_mode, *, retry_provider=False):
    """Real harness HTTP/interception/trace lifecycle; replace only model inference."""
    from nemotron_duel_rl.renderer import DuelRLRenderer, DuelRLRendererConfig
    from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask, DuelRLTaskConfig
    from openai import AsyncOpenAI
    from verifiers.v1.agent import Agent
    from verifiers.v1.clients.train import response_from_generate, serialize_completion
    from verifiers.v1.errors import ProviderError

    tok = native_tokenizer
    cfg = DuelRLTaskConfig(
        journal_dir=tmp_path,
        sol_mode=sol_mode,
        duel_rl=DuelRLSettings(
            protocol="proposer_adversary_duel",
            history_mode=mode,
            turn_budget=512,
            trainer_context=8192,
            inference_context=8192,
        ),
    )
    attempt_id = "retry-sample" if count_failure == "second" or retry_provider else None
    task = DuelRLTask(
        DuelRLData(idx=0, problem="1+1?", problem_uuid="x", prompt="1+1?", duel_rl_attempt_id=attempt_id), cfg
    )
    renderer = DuelRLRenderer(tok, DuelRLRendererConfig())
    calls = []

    async def inference(self, dialect, body, sampling, session_id=None, turn=None, headers=None):
        calls.append(body)
        if retry_provider and len(calls) == 2:
            raise ProviderError("transient second-turn failure", status_code=503)
        assert sampling.max_tokens == 512 and sampling.temperature == 1 and sampling.top_p == 1
        rendered = renderer.render(body["messages"], add_generation_prompt=True)
        output = tok.encode("PRIVATE</think>\n2<|im_end|>", add_special_tokens=False)
        parsed = renderer.parse_response(output, prompt_ids=rendered.token_ids)
        result = response_from_generate(
            {
                "prompt_ids": rendered.token_ids,
                "prompt_attribution": rendered,
                "completion_ids": output,
                "completion_logprobs": [-0.1] * len(output),
                "content": parsed.content,
                "reasoning_content": parsed.reasoning_content,
                "finish_reason": "stop",
                "weight_versions": [{"start": 0, "end": len(output), "version": str(len(calls))}],
            },
            "qwen",
        )
        result.raw = serialize_completion(result, "qwen")
        return result

    class Judge:
        rubric = "rubric"
        render_payload = staticmethod(legacy_payload)

        async def judge(self, *args):
            return dict(score=1, status="resolved", samples=1)

    from nemotron_rl.sol_batch import SolBatchJudge

    sol = {
        "batch": lambda: SolBatchJudge(role="sol", client=None, root=tmp_path, rubric="rubric"),
        "sync": Judge,
        "off": lambda: None,
    }[sol_mode]()
    agent = Agent(
        vf.AgentConfig(
            model="qwen",
            client={
                "type": "train",
                "base_url": "http://unused/v1",
                "renderer_model_name": "unused",
                "renderer": {"name": "custom", "import_path": "prime_rl.duel.renderer.DuelRLRenderer"},
            },
            sampling={"max_tokens": 512, "temperature": 1, "top_p": 1},
            harness={"id": "nemotron_duel_rl"},
            runtime={"type": "subprocess"},
            network_notice=False,
        )
    )
    from nemotron_duel_rl.capacity import JudgeCountError, admitted_judge_input_sizes

    count_calls = 0

    async def counted(*args, **kwargs):
        nonlocal count_calls
        count_calls += 1
        fail_at = {"first": 1, "second": 2, "scoring": 3}.get(count_failure)
        if count_calls == fail_at:
            raise JudgeCountError("Counting unavailable")
        return await admitted_judge_input_sizes(*args, **kwargs)

    # Disable the train client's speculative tokenizer warm; this test supplies
    # its exact pinned tokenizer above and never talks to a model server.
    def harness_client(**kwargs):
        if retry_provider:
            kwargs["max_retries"] = 1
        return AsyncOpenAI(**kwargs)

    with (
        patch("nemotron_duel_rl.harness.AsyncOpenAI", harness_client),
        patch("nemotron_duel_rl.harness.admitted_judge_input_sizes", counted),
        patch("nemotron_duel_rl.capacity.admitted_judge_input_sizes", counted),
        patch("verifiers.v1.clients.train.ElasticRendererPool.warm"),
        patch("verifiers.v1.clients.train.TrainClient.get_response", inference),
        patch("nemotron_duel_rl.harness.judges", return_value=(tok, Judge(), sol)),
        patch("nemotron_duel_rl.taskset.judges", return_value=(tok, Judge(), sol)),
    ):
        trace = asyncio.run(agent.run(task))
        initial_call_count = len(calls)
        if retry_provider:
            from nemotron_duel_rl.audit_live import _physical

            assert trace.ok and trace.reward == 1, trace.errors
            assert [c.node for c in trace.calls] == [1, None, 3]
            assert trace.calls[1].error.type == "ProviderError"
            wire = vf.WireTrace.model_validate(trace.model_dump())
            episode = vf.WireEpisode(task=wire.task, traces=[wire], ok=True)
            turns = [Turn(**t) for t in wire.info["duel_rl_transcript"]]
            _physical(episode, tok, cfg.duel_rl, turns)
            row = from_episode(episode)
            assert len(row.branches) == 1 and row.calls == wire.calls
            (sample,) = materialize_training_data(row, action_loss_type="rl").samples
            assert [t for t, keep in zip(sample.token_ids, sample.mask, strict=True) if keep] == [
                t for turn in turns for t in turn.output_ids
            ]
            replay = asyncio.run(agent.run(task))
            assert replay.ok and replay.reward == 1 and replay.calls == trace.calls
            assert len(calls) == 3
        if count_failure == "second":
            # The counter failed before a second intent was written. Restore the
            # one finished turn, then sample the remaining turn exactly once.
            replay = asyncio.run(agent.run(task))
            assert replay.ok, replay.errors
            assert replay.id != trace.id
            assert len(calls) == 2
            assert replay.branches[0].token_ids == trace.branches[0].token_ids
            sampled = [n for n in replay.nodes if n.sampled]
            assert [n.weight_versions[0].version for n in sampled] == ["1", "2"]
            assert sampled[0].logprobs == next(n for n in trace.nodes if n.sampled).logprobs
    if count_failure in ("first", "second"):
        assert not trace.ok
        assert initial_call_count == (0 if count_failure == "first" else 1)
        assert trace.info["duel_rl_count_error"] == "before_turn"
        from prime_rl.orchestrator.train_sink import TrainSink

        wire = vf.WireTrace.model_validate(trace.model_dump())
        failed = from_episode(vf.WireEpisode(task=wire.task, traces=[wire], ok=False))
        assert failed.has_error
        sink = TrainSink.__new__(TrainSink)
        asyncio.run(sink.process_rollout(failed))
        assert not failed.samples
        return
    assert trace.ok, trace.errors
    assert len(calls) == (3 if retry_provider else 2)
    if count_failure == "scoring":
        assert not trace.info["prime_rl_duel_rl"]["resolved"]
        assert trace.info["duel_rl_count_error"] == "scoring"
        wire = vf.WireTrace.model_validate(trace.model_dump())
        failed = from_episode(vf.WireEpisode(task=wire.task, traces=[wire], ok=True))
        failed.samples = materialize_training_data(failed).samples
        group = [rollout(0), rollout(1), failed]
        asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(), None).finalize_group(group))
        assert failed.info["prime_rl_duel_rl_exclude"]
        assert not any(failed.advantages)
        from prime_rl.orchestrator.metrics import TrainRollouts
        from prime_rl.orchestrator.train_sink import TrainSink

        sink = TrainSink.__new__(TrainSink)
        sink.pending_batch = list(group)
        sink.pending_rollouts = TrainRollouts(group)
        sink.pending_groups = {}
        sink.post_filters = []
        sink.batch_size = 3
        sink.token_batch_size = None
        sink.pending_tokens = 0
        sink.batch_overhead = 0
        sink.step = 0
        shipped = sink.process_batch()
        assert len(shipped.samples) == 4
        assert all(s is not excluded for s in shipped.samples for excluded in failed.samples)
        return
    assert trace.info["prime_rl_duel_rl"]["resolved"]
    if sol_mode == "batch":
        ticket = next(tmp_path.glob("*/sol/ticket.json"))
        assert "PRIVATE" not in json.loads(ticket.read_text())["request"]["input"][1]["content"]
        assert trace.metrics["proof_sol_score"] is None
        assert len(list((tmp_path / "sol-batch/pending").glob("*.json"))) == 1
    if sol_mode == "off":
        # Both turns ran, Qwen alone scored it, and no Sol ticket, count or verdict metric exists.
        assert not (tmp_path / "sol-batch").exists() and not list(tmp_path.glob("*/input-counts"))
        assert not list(tmp_path.glob("*/sol"))
        assert {k for k in trace.metrics if k.startswith(("proof_sol_", "duel_rl_sol_"))} == {"proof_sol_score"}
        assert trace.metrics["proof_sol_score"] is None and trace.metrics["duel_rl_overflow_sol"] == 0
    assert trace.reward == 1
    assert sum(sum(s.mask) for s in materialize_training_data(trace).samples) > 0


def test_signed_loss_gradients_and_regularization_direction():
    import torch

    from prime_rl.configs.trainer import DefaultLossConfig
    from prime_rl.trainer.rl.loss import LossInputs, setup_rl_loss_fn

    fn = setup_rl_loss_fn(DefaultLossConfig())
    x = torch.tensor([-0.5, -0.5], requires_grad=True)
    result = fn(
        LossInputs(
            trainer_logprobs=x,
            inference_logprobs=x.detach().clone(),
            ref_logprobs=None,
            advantages=torch.tensor([0.5, -0.5]),
            loss_mask=torch.tensor([True, True]),
        )
    )
    result.loss.backward()
    assert x.grad[0] < 0 and x.grad[1] > 0
    x = torch.tensor([-0.4, -0.4], requires_grad=True)
    result = fn(
        LossInputs(
            trainer_logprobs=x,
            inference_logprobs=torch.tensor([-0.5, -0.5]),
            ref_logprobs=None,
            advantages=torch.zeros(2),
            loss_mask=torch.tensor([True, True]),
        )
    )
    result.loss.backward()
    assert x.grad[0] == x.grad[1] and x.grad[0] > 0


def test_critic_control_removes_only_policy_gradient():
    import torch

    from prime_rl.configs.trainer import DefaultLossConfig
    from prime_rl.trainer.rl.loss import LossInputs, setup_rl_loss_fn
    from prime_rl.trainer.rl.normalization import count_loss_tokens

    mask = torch.tensor([True, True])
    count, _, _ = count_loss_tokens(
        [{"loss_mask": mask, "rl_weights": None, "ce_weights": None, "ref_kl_weights": None}]
    )
    assert count == 2  # Both action owners still contribute to the reduction.

    def gradient(critic_advantage, kl_tau):
        x = torch.tensor([-0.4, -0.4], dtype=torch.float64, requires_grad=True)
        result = setup_rl_loss_fn(DefaultLossConfig(kl_tau=kl_tau))(
            LossInputs(
                trainer_logprobs=x,
                inference_logprobs=torch.tensor([-0.5, -0.5], dtype=torch.float64),
                ref_logprobs=None,
                advantages=torch.tensor([0.5, critic_advantage], dtype=torch.float64),
                loss_mask=mask,
            )
        )
        (result.loss / count).backward()
        return x.grad

    ordinary_pg, control_pg = gradient(-0.5, 0), gradient(0, 0)
    torch.testing.assert_close(control_pg[0], ordinary_pg[0], atol=0, rtol=0)
    assert ordinary_pg[1] > 0 and control_pg[1] == 0
    control_regularized = gradient(0, 0.1)
    ordinary_regularized = gradient(-0.5, 0.1)
    torch.testing.assert_close(control_regularized[0], ordinary_regularized[0], atol=0, rtol=0)
    # d[0.1 * (logp - behavior)^2 / 2]/dlogp = +0.01 for either role.
    torch.testing.assert_close(
        control_regularized - control_pg, torch.tensor([0.01, 0.01], dtype=torch.float64), atol=1e-16, rtol=0
    )
    torch.testing.assert_close(ordinary_regularized - ordinary_pg, control_regularized - control_pg, atol=1e-16, rtol=0)


def test_full_adapter_causal_probabilities_and_gradients_match_separate_calls():
    """CPU causal model verifies conditioning/ownership, not GPU kernel numerics."""
    import torch

    trace = physical_trace(full=True)
    separate = materialize_training_data(trace).samples
    turns = [Turn("proposer", [1, 2], [3, 4], [4], 1), Turn("adversary", [1, 2, 3, 4, 5], [6], [6], 3)]
    append_only(trace, turns)
    linear = materialize_training_data(trace).samples
    torch.manual_seed(7)
    weights = torch.randn(8, 8, dtype=torch.float64, requires_grad=True)

    def loss(samples):
        terms = []
        for sample in samples:
            ids = torch.tensor(sample.token_ids)
            # Position t is conditioned on exactly tokens [0,t), never future tokens.
            sums = weights[ids].cumsum(0)
            logits = torch.cat([torch.zeros_like(sums[:1]), sums[:-1]])
            lp = logits.log_softmax(-1).gather(1, ids[:, None]).squeeze(1)
            terms.extend(lp[i] * (1 if sample.token_ids[i] in (3, 4) else -1) for i, m in enumerate(sample.mask) if m)
        return torch.stack(terms)

    a, b = loss(separate), loss(linear)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    ga = torch.autograd.grad(a.sum(), weights, retain_graph=True)[0]
    gb = torch.autograd.grad(b.sum(), weights)[0]
    torch.testing.assert_close(ga, gb, rtol=1e-12, atol=1e-12)


def test_capacity_mismatch_and_projection_rejected():
    from prime_rl.configs.rl import RLConfig

    raw = candidate("/m", "/d", "/j", "/o", qwen_url="http://judge/v1")
    raw["inference"]["model"]["max_model_len"] = 262144
    with pytest.raises(ValidationError, match="inference_context"):
        RLConfig.model_validate(raw)
    raw = candidate("/m", "/d", "/j", "/o", qwen_url="http://judge/v1")
    raw["orchestrator"]["train"]["env"][0]["training_projection"] = {"type": "single_turn", "max_seq_len": 100}
    with pytest.raises(ValidationError, match="truncate/project"):
        RLConfig.model_validate(raw)


def test_external_duel_policy_keeps_task_context():
    from prime_rl.configs.rl import RLConfig

    raw = candidate("/m", "/d", "/j", "/o", qwen_url="http://judge/v1")
    del raw["inference"]
    raw["deployment"] = {"type": "single_node", "num_train_gpus": 1, "num_infer_gpus": 0}
    raw["orchestrator"].setdefault("model", {}).setdefault("client", {})["base_url"] = ["http://policy.example/v1"]
    cfg = RLConfig.model_validate(raw)
    assert cfg.inference is None
    assert cfg.orchestrator.train.env[0].env.taskset.task.duel_rl.inference_context > 0


def test_unresolved_episode_excluded_even_without_optional_filters():
    from prime_rl.orchestrator.metrics import TrainRollouts
    from prime_rl.orchestrator.train_sink import TrainSink

    rows = [rollout(1), rollout(0), rollout(0, False)]
    asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(), None).finalize_group(rows))
    # Exercise the batch shipping guard, independently of configurable filters.
    sink = TrainSink.__new__(TrainSink)
    sink.pending_batch = list(rows)
    sink.pending_rollouts = TrainRollouts(rows)
    sink.pending_groups = {}
    sink.post_filters = []
    sink.batch_size = 3
    sink.token_batch_size = None
    sink.pending_tokens = 0
    sink.batch_overhead = 0
    sink.step = 0
    result = sink.process_batch()
    assert all(s is not sample for s in result.samples for sample in rows[2].samples)
    assert len(result.samples) == 4


def test_role_reminder_survives_thinking_projection():
    from nemotron_duel_rl.protocol import ADVERSARY_REMINDER, PROPOSER_REMINDER, encode, header

    tokenizer = Tokenizer()
    turns = [Turn("proposer", [], [900, 2, 700, 0], [700], 0), Turn("adversary", [], [901, 2, 701, 0], [701], 1)]
    reminder = encode(tokenizer, ADVERSARY_REMINDER)
    for mode in ("full", "visible_only", "own_thinking"):
        prefix = turn_prefix(tokenizer, [1], turns, "proposer", mode)
        assert sum(prefix[i : i + len(reminder)] == reminder for i in range(len(prefix))) == 1
        proposer = encode(tokenizer, PROPOSER_REMINDER)
        assert sum(prefix[i : i + len(proposer)] == proposer for i in range(len(prefix))) == 2
        assert prefix[-len(header(tokenizer, "proposer")) :] == header(tokenizer, "proposer")


def test_frozen_judge_cannot_receive_policy_weight_updates():
    from prime_rl.configs.rl import RLConfig

    raw = candidate("/model", "/dataset", "/journal", "/out", qwen_url="http://judge/v1")
    raw["orchestrator"]["model"]["client"].update(
        base_url=["http://policy-router/v1"], admin_base_url=["http://judge/v1/"]
    )
    with pytest.raises(ValidationError, match="separate frozen Qwen judge endpoint"):
        RLConfig.model_validate(raw)
