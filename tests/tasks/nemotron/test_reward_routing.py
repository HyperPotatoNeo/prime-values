"""Per-proof training source, observer delivery, and independent Duel role credit."""

import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import verifiers.v1 as vf
from nemotron_duel_rl import taskset as duel
from nemotron_duel_rl.make_config import bucket_candidate
from nemotron_duel_rl.protocol import DuelRLSettings
from nemotron_rl import replicas
from nemotron_rl import taskset as direct
from nemotron_rl.judges import SOL_ORACLE_TIMEOUT_SECONDS, Judge
from nemotron_rl.rubrics import proof_payload
from nemotron_rl.sol_batch import SolBatchJudge, observer_result

from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.duel.algorithm import DuelRLAlgorithm
from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.trajectories import materialize_training_data

from .test_duel_rl import physical_trace


@pytest.fixture(autouse=True)
def isolated_recovery_state(monkeypatch):
    # This module exercises reward routing on tiny integer traces. The real
    # renderer and both games are covered at the online reward boundary.
    game = SimpleNamespace(
        prefix=lambda turns, role, mode: [1, 2] if not turns else [1, 4, 5], visible=lambda output: output[-1:]
    )
    monkeypatch.setattr("nemotron_duel_rl.protocol.bind_protocol", lambda *args: game)
    replicas.qwen_recovery.cache_clear()
    yield
    replicas.qwen_recovery.cache_clear()


class Tokenizer:
    eos_token_id = 99

    def convert_tokens_to_ids(self, text):
        return 3 if text == "</think>" else 99

    def decode(self, ids, **kwargs):
        return {4: "original proof", 6: "attack", 8: "defense"}[ids[-1]] if ids else ""


def native_trace(identity, debate):
    trace = physical_trace()
    if not debate:
        trace.nodes = trace.nodes[:2]
        trace.calls = trace.calls[:1]
        trace.info.clear()
        return trace
    trace.nodes.extend(
        [
            trace.nodes[2].model_copy(deep=True),
            trace.nodes[3].model_copy(update={"parent": 4, "token_ids": [8]}),
        ]
    )
    trace.calls.append(trace.calls[-1].model_copy(update={"node": 5}))
    roles = ["proposer", "adversary", "ally"]
    spec = trace.info["prime_rl_duel_rl"]
    turn_nodes = [{"node": i, "role": role} for i, role in zip([1, 3, 5], roles, strict=True)]
    spec.update(version=2, protocol="proposer_first_duel", requested_turns=3, turns=turn_nodes, resolved=False)
    trace.info["duel_rl_attempt_id"] = identity
    trace.info["duel_rl_transcript"] = [
        {
            **row,
            "prompt_ids": trace.nodes[row["node"] - 1].token_ids,
            "output_ids": trace.nodes[row["node"]].token_ids,
            "visible_ids": [visible],
        }
        for row, visible in zip(turn_nodes, [4, 6, 8], strict=True)
    ]
    return trace


class Responses:
    def __init__(self, status="completed"):
        self.calls = []
        self.status = status

    async def create(self, **request):
        self.calls.append(request)
        text = '{"verdict":"correct","rationale":"ok","material_errors":[]}'
        envelope = dict(
            status=self.status,
            output=[
                dict(
                    type="message", role="assistant", status=self.status, content=[dict(type="output_text", text=text)]
                )
            ],
        )
        return SimpleNamespace(output_text=text, model_dump=lambda **_: envelope)


@pytest.mark.parametrize("effort", [None, "high"])
@pytest.mark.parametrize("probability", [0.1, 0.3, 1.0])
@pytest.mark.parametrize("debate", [False, True])
def test_registered_plugins_route_each_proof_with_oracle_semantics(tmp_path, monkeypatch, probability, debate, effort):
    raw = bucket_candidate(
        "/m",
        "/d",
        tmp_path,
        "/out",
        qwen_url="http://q/v1",
        group_size=8,
        membership="/csv",
        membership_sha256="a" * 64,
        seed=42,
        sol_reward_probability=probability,
        sol_reasoning_effort=effort,
        settings=DuelRLSettings() if debate else DuelRLSettings(adversary_turns=0),
    )
    task_table = raw["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]
    assert task_table.get("sol_reasoning_effort") == effort
    config = RLConfig.model_validate(raw).orchestrator.train.env[0].env.taskset.task
    assert isinstance(config, duel.DuelRLTaskConfig if debate else direct.ProofConfig)
    assert config.sol_reasoning_effort == (effort or "medium")
    responses = Responses()
    enqueue_secondary = AsyncMock()
    online = SimpleNamespace(responses=responses)

    def make_client(**kwargs):
        assert kwargs["timeout"] == SOL_ORACLE_TIMEOUT_SECONDS and kwargs["max_retries"] == 0
        return online

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(direct, "AsyncOpenAI", make_client)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: Tokenizer())
    module = duel if debate else direct
    module.judges.cache_clear()
    direct.online_reward_judge.cache_clear()
    _, weak, default_sol = module.judges(config.model_dump_json())
    strong = direct.online_reward_judge(type(config), config.model_dump_json()) if probability < 1 else default_sol
    assert isinstance(strong, Judge) and strong.completed_only and strong.api_failure_unresolved
    if probability < 1:
        assert isinstance(default_sol, SolBatchJudge) and default_sol.client is None and default_sol.batch_only
    weak_score = dict(status="resolved", score=0, samples=1)
    if weak:
        weak.judge = AsyncMock(return_value=weak_score)
    if debate:
        monkeypatch.setattr("nemotron_duel_rl.capacity.admitted_judge_input_sizes", AsyncMock(return_value={"qwen": 7}))
    if not debate:
        monkeypatch.setattr(direct, "enqueue_secondary_safely", enqueue_secondary)
    sources = {}
    # One group; slots share the problem, replay under new trace IDs, and keep their original choice.
    for i in range(8):
        identity = f"group-2:{i}"
        data = dict(idx=0, prompt="problem", problem="problem", problem_uuid="shared")
        task = (
            duel.DuelRLTask(duel.DuelRLData(**data, duel_rl_attempt_id=identity), config)
            if debate
            else direct.ProofTask(direct.ProofData(**data, proof_attempt_id=identity), config)
        )
        for _ in range(2):
            trace = native_trace(identity, debate)
            asyncio.run(task.setup(trace, None))
            assignment = trace.metrics["proof_sol_reward_selected"]
            assert trace.metrics["proof_group_size"] == 8
            assert trace.metrics["proof_reward_resolved"] == 0
            if debate:
                assert trace.metrics["duel_rl_sol_proof_only"] == 1
            reward = asyncio.run(task.duel_rl_reward(trace) if debate else task.qwen_reward(trace))
            assert trace.metrics["proof_sol_reward_selected"] == assignment
            assert trace.metrics["proof_reward_resolved"] == 1
            is_online = bool(assignment)
            assert trace.metrics["proof_sol_pending"] == float(not is_online)
            assert trace.metrics["proof_sol_unresolved"] == 0
            assert reward == float(is_online)
            sources.setdefault(i, is_online)
            assert sources[i] == is_online
            assert trace.info["proof_journal_id"] == identity
            if debate:
                assert trace.info["prime_rl_duel_rl"]["weak_score"] == 0
                assert trace.info["prime_rl_duel_rl"]["resolved"]
                assert trace.metrics["duel_rl_sol_proposer_win"] == (1 if is_online else None)
                assert "duel_rl_sol_ally_win" not in trace.metrics
                assert "duel_rl_sol_adversary_win" not in trace.metrics
                assert trace.metrics["duel_rl_qwen_ally_win"] == 0
                assert trace.metrics["duel_rl_qwen_adversary_win"] == 1
            else:
                assert trace.info["prime_rl_reward"] == {"resolved": True, "judge": "sol" if is_online else "qwen"}
        key = hashlib.sha256(identity.encode()).hexdigest()
        directory = tmp_path / key / "sol"
        assert (directory / "ticket.json").exists() == (not is_online)
        assert (tmp_path / "sol-batch" / "pending" / f"{key}.json").exists() == (not is_online)
        assert (directory / "result.json").exists() == is_online
        request = (
            json.loads((directory / "sample-0-attempt-0-intent.json").read_text())
            if is_online
            else json.loads((directory / "ticket.json").read_text())["request"]
        )
        assert request["input"][1]["content"] == proof_payload("problem", "original proof")
        assert request["model"] == "fixture-judge" and request["max_output_tokens"] == 65536
        # Online Oracle/mixed grades and Batch-only tickets for unselected proofs alike.
        assert request["reasoning"] == {"effort": effort or "medium"}
        if is_online and probability < 1:
            assert observer_result(directory, trace.info["sol_batch"])["score"] == 1
    assert len(responses.calls) == sum(sources.values())
    assert all(call["reasoning"] == {"effort": effort or "medium"} for call in responses.calls)
    assert {i for i, selected in sources.items() if selected} == {0.1: {0}, 0.3: {0, 2, 5}, 1.0: set(range(8))}[
        probability
    ]
    if debate:
        assert weak.judge.await_count == 16
        transcript = json.loads(weak.judge.await_args.args[-1])
        assert [row["text"] for row in transcript["debate"]] == ["attack", "defense"]
    else:
        assert enqueue_secondary.await_count == 2 * sum(sources.values())
        if weak:
            assert weak.judge.await_count == 2 * (8 - sum(sources.values()))


@pytest.mark.parametrize(
    "weak_status,provider_status",
    [("resolved", "incomplete"), ("transport_exhausted", "completed"), ("unresolved_verdict", "completed")],
)
def test_selected_proposer_and_debaters_resolve_independently(tmp_path, monkeypatch, weak_status, provider_status):
    config = duel.DuelRLTaskConfig(journal_dir=tmp_path, sol_reward_probability=1.0)
    data = duel.DuelRLData(idx=0, prompt="p", problem="problem", problem_uuid="shared")
    task = duel.DuelRLTask(data, config)
    strong = Judge(
        role="sol",
        root=tmp_path,
        client=SimpleNamespace(responses=Responses(provider_status)),
        **direct.sol_settings(config, oracle=True),
    )
    weak = SimpleNamespace(
        judge=AsyncMock(
            return_value=dict(score=1 if weak_status == "resolved" else None, status=weak_status, samples=1)
        )
    )
    monkeypatch.setattr(duel, "judges", lambda _: (Tokenizer(), weak, strong))
    monkeypatch.setattr("nemotron_duel_rl.capacity.admitted_judge_input_sizes", AsyncMock(return_value={"qwen": 7}))
    trace = native_trace("slot", True)
    score = asyncio.run(task.duel_rl_reward(trace))
    assert score == float(provider_status == "completed")
    assert trace.metrics["proof_sol_pending"] == 0
    assert trace.metrics["proof_reward_resolved"] == float(provider_status == "completed")
    assert trace.metrics["duel_rl_weak_infrastructure_error"] == float(weak_status == "transport_exhausted")
    assert config.inline_qwen_recovery().failed == (weak_status == "transport_exhausted")
    assert trace.info.get("duel_rl_weak_judge_error") == (
        "transport_exhausted" if weak_status == "transport_exhausted" else None
    )
    assert trace.metrics["proof_qwen_format_exhausted"] == float(weak_status == "unresolved_verdict")
    assert trace.metrics["proof_sol_unresolved"] == float(provider_status != "completed")
    assert trace.info["prime_rl_duel_rl"]["resolved"] == (provider_status == "completed")
    assert trace.info["prime_rl_duel_rl"]["weak_score"] == (1 if weak_status == "resolved" else None)
    assert trace.metrics["proof_rl_score"] == (1 if provider_status == "completed" else None)
    assert not (tmp_path / "sol-batch" / "pending").exists()


@pytest.mark.parametrize("identity,selected", [("group-2:0", True), ("group-2:1", False)])
@pytest.mark.parametrize("reason", ["incomplete", "overflow", "count_error", "scoring_overflow"])
def test_inadmissible_debate_never_dispatches_a_judgment(tmp_path, monkeypatch, identity, selected, reason):
    config = duel.DuelRLTaskConfig(journal_dir=tmp_path, sol_reward_probability=0.1, judge_profile="proof_review")
    data = duel.DuelRLData(
        idx=0, prompt="problem", problem="problem", problem_uuid="shared", duel_rl_attempt_id=identity
    )
    task = duel.DuelRLTask(data, config)
    weak = SimpleNamespace(judge=AsyncMock())
    batch = direct.make_sol_judge(config, oracle=False)
    monkeypatch.setattr(duel, "judges", lambda _: (Tokenizer(), weak, batch))
    trace = native_trace(identity, True)
    spec = trace.info["prime_rl_duel_rl"]
    exclusion = duel.INCOMPLETE_PROPOSER_FIRST
    if reason == "incomplete":
        trace.nodes = trace.nodes[:2]
        trace.calls = trace.calls[:1]
        spec["turns"] = spec["turns"][:1]
        trace.info["duel_rl_transcript"] = trace.info["duel_rl_transcript"][:1]
    elif reason == "overflow":
        spec["overflow"] = "inference"
    else:
        from nemotron_duel_rl.capacity import JudgeCountError

        sizes = AsyncMock(return_value={"qwen": 2**40})
        if reason == "count_error":
            sizes.side_effect = JudgeCountError("no count")
        monkeypatch.setattr("nemotron_duel_rl.capacity.admitted_judge_input_sizes", sizes)
        exclusion = "judge_count_error" if reason == "count_error" else "qwen"
    assert asyncio.run(task.duel_rl_reward(trace)) == 0
    assert not spec["resolved"] and spec["weak_score"] is None
    assert trace.metrics["proof_reward_resolved"] == 0
    assert trace.metrics["proof_sol_reward_selected"] == float(selected)
    weak.judge.assert_not_awaited()
    assert not (tmp_path / "sol-batch" / "pending").exists()
    directory = tmp_path / hashlib.sha256(identity.encode()).hexdigest() / "sol"
    if selected:
        assert not directory.exists()
    else:
        assert json.loads((directory / "excluded.json").read_text()) == {"reason": exclusion}


@pytest.mark.parametrize("mode", ["centered", "max_rl"])
def test_complementary_role_groups_keep_different_missing_judgments(mode):
    proposer = [1, None, 0, 0, None]
    weak = [0, 1, None, 0, None]
    group = []
    for i, (p, w) in enumerate(zip(proposer, weak, strict=True)):
        trace = native_trace(f"slot:{i}", True)
        trace.rewards = {"mixed": vf.Reward(score=p or 0)}
        trace.info["prime_rl_duel_rl"].update(resolved=p is not None, weak_score=w)
        row = from_episode(vf.WireEpisode(task=trace.task, traces=[trace], ok=True))
        row.samples = materialize_training_data(row).samples
        group.append(row)
    asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(advantage_mode=mode), None).finalize_group(group))
    for row, p, w in zip(group, proposer, weak, strict=True):
        assert row.info["prime_rl_duel_rl_exclude"] == (p is None and w is None)
        expected = []
        for value, mean in ((p, 1 / 3), (None if w is None else 1 - w, 2 / 3), (w, 1 / 3)):
            credit = 0 if value is None else (value - mean) / (mean if mode == "max_rl" else 1)
            expected.append(credit)
        for sample, score, credit in zip(row.samples, [p, w, w], expected, strict=True):
            live = [v for v, keep in zip(sample.advantages, sample.mask, strict=True) if keep]
            assert live == pytest.approx([credit] * len(live))
            if (p is None) != (w is None):
                assert (sample.rl_weights is None) == (score is not None)
                if score is None:
                    assert not any(sample.rl_weights)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), True])
def test_bad_probabilities_fail_closed(p):
    with pytest.raises(ValueError):
        direct.ProofConfig(sol_reward_probability=p)


@pytest.mark.parametrize("config_type", [direct.ProofConfig, duel.DuelRLTaskConfig])
def test_legacy_zero_and_explicit_judge_profile_round_trip(config_type):
    original = config_type(judge_profile="legacy")
    zero = config_type(judge_profile="legacy", sol_reward_probability=0)
    assert zero.model_dump(exclude={"sol_reward_probability"}) == original.model_dump()
    assert direct.reward_source(zero, "any-slot") == "qwen"
    custom = config_type(sol_reward_probability=0.1, sol_model="strong-model", judge_profile="legacy")
    saved = config_type.model_validate_json(custom.model_dump_json())
    assert saved.judge_profile == "legacy"
    assert saved.sol_model == "strong-model" and saved.sol_mode == "batch_only"


@pytest.mark.parametrize("config_type", [direct.ProofConfig, duel.DuelRLTaskConfig])
def test_resolved_task_pins_enabled_sol_effort(config_type):
    for settings, expected in [
        ({}, "medium"),
        ({"sol_reasoning_effort": "high"}, "high"),
        ({"sol_reasoning_effort": "low"}, "low"),
    ]:
        saved = config_type(**settings).model_dump(mode="json")
        assert saved["sol_reasoning_effort"] == expected
        assert config_type.model_validate(saved).sol_reasoning_effort == expected
    with pytest.raises(ValueError):
        config_type(sol_reasoning_effort="extreme")


def test_duel_observer_uses_selected_effort_and_off_rejects_it(tmp_path, monkeypatch):
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: Tokenizer())
    monkeypatch.setenv("OPENAI_API_KEY", "test")  # Legacy batch constructs (never calls) a client.
    for mode in ("batch_only", "batch"):
        config = duel.DuelRLTaskConfig(journal_dir=tmp_path, sol_mode=mode, sol_reasoning_effort="medium")
        duel.judges.cache_clear()
        _, _, sol = duel.judges(config.model_dump_json())
        assert isinstance(sol, SolBatchJudge) and sol.reasoning_effort == "medium"
        assert sol._ticket("id", "p", "f")[2]["request"]["reasoning"] == {"effort": "medium"}
    duel.judges.cache_clear()
    with pytest.raises(ValueError, match="reasoning effort"):
        duel.DuelRLTaskConfig(sol_mode="off", sol_reasoning_effort="medium")
    assert "sol_reasoning_effort" not in duel.DuelRLTaskConfig(sol_mode="off").model_dump()


def test_oracle_preflight_replays_only_the_same_effort(tmp_path, monkeypatch, capsys):
    from nemotron_rl.run_orchestrator import CONTROL_IDENTITY, oracle_preflight

    responses = Responses()
    client = MagicMock()
    access = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(models=SimpleNamespace(retrieve=access), responses=responses)
    monkeypatch.setattr("openai.AsyncOpenAI", lambda **kwargs: client)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    task = {"reward_judge": "sol", "journal_dir": str(tmp_path)}
    controls = []
    for effort in (None, "high", "medium", "low", "medium"):
        selection = {"sol_reasoning_effort": effort} if effort else {}
        asyncio.run(oracle_preflight({**task, **selection}))
        status = json.loads(capsys.readouterr().out)
        assert status["reasoning_effort"] == (effort or "medium")
        controls.append(status["control_identity"])
    assert controls[1] == CONTROL_IDENTITY
    assert controls[0] == controls[2] == controls[4] and len(set(controls)) == 3
    assert [call["reasoning"]["effort"] for call in responses.calls] == ["medium", "high", "low"]
    assert access.await_count == 5


@pytest.mark.parametrize("status", ["transport_exhausted", "resolved"])
def test_weak_assigned_duel_cannot_train_from_a_missing_weak_score(tmp_path, monkeypatch, status):
    config = duel.DuelRLTaskConfig(journal_dir=tmp_path, sol_reward_probability=0.1)
    slot = "group-2:1"
    data = duel.DuelRLData(idx=0, prompt="p", problem="p", problem_uuid="a", duel_rl_attempt_id=slot)
    weak = SimpleNamespace(judge=AsyncMock(return_value=dict(score=None, status=status, samples=1)))
    batch = direct.make_sol_judge(config, oracle=False)
    monkeypatch.setattr(duel, "judges", lambda _: (Tokenizer(), weak, batch))
    monkeypatch.setattr("nemotron_duel_rl.capacity.admitted_judge_input_sizes", AsyncMock(return_value={"qwen": 7}))
    trace = native_trace(slot, True)
    task = duel.DuelRLTask(data, config)
    if status == "resolved":
        with pytest.raises(ValueError, match="must be binary"):
            asyncio.run(task.duel_rl_reward(trace))
    else:
        assert asyncio.run(task.duel_rl_reward(trace)) == 0
        assert trace.metrics["duel_rl_weak_infrastructure_error"] == 1
        assert trace.metrics["proof_qwen_api_failure"] == 1 and trace.metrics["proof_sol_pending"] == 1
        assert config.inline_qwen_recovery().failed
    assert trace.info["duel_rl_reward_judge"] == "qwen"
    assert trace.info["prime_rl_duel_rl"]["weak_score"] is None
    assert trace.metrics["proof_reward_resolved"] == 0 and trace.metrics["proof_rl_score"] is None


def test_canonical_dispatch_identity_reused_or_rejected_before_judging():
    config = duel.DuelRLTaskConfig(sol_reward_probability=0.1)
    data = duel.DuelRLData(idx=0, prompt="p", problem="p", problem_uuid="a", duel_rl_attempt_id="group-2:0")
    task = duel.DuelRLTask(data, config)
    trace = native_trace("unused", True)
    del trace.info["duel_rl_attempt_id"]
    asyncio.run(task.setup(trace, None))
    assert duel.rollout_identity(data, trace) == trace.info["proof_journal_id"] == "group-2:0"
    assert trace.info["duel_rl_reward_judge"] == "sol" and trace.metrics["proof_reward_resolved"] == 0
    trace.info["duel_rl_attempt_id"] = "group-2:1"
    with pytest.raises(ValueError, match="identities disagree"):
        asyncio.run(task.duel_rl_reward(trace))


def test_routed_debater_never_inherits_a_proposer_only_verdict():
    trace = native_trace("slot", True)
    trace.info["prime_rl_duel_rl"]["resolved"] = True
    trace.metrics["duel_rl_sol_proof_only"] = 1.0
    trace.rewards = {"mixed": vf.Reward(score=1)}
    row = from_episode(vf.WireEpisode(task=trace.task, traces=[trace], ok=True))
    row.samples = materialize_training_data(row).samples
    with pytest.raises(ValueError, match="independent weak verdict"):
        asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(), None).finalize_group([row]))


@pytest.mark.asyncio
async def test_worker_probes_recovery_once_before_admitting_waiting_episodes(monkeypatch):
    probe_started, ready = asyncio.Event(), asyncio.Event()

    async def wait_for_server(*_):
        probe_started.set()
        await ready.wait()

    probe = AsyncMock(side_effect=wait_for_server)
    monkeypatch.setattr(replicas, "wait_for_inline_qwen", probe)
    config = duel.DuelRLTaskConfig(sol_reward_probability=1)
    task = duel.DuelRLTask(duel.DuelRLData(idx=0, prompt="p", problem="p", problem_uuid="a"), config)
    await task.setup(native_trace("healthy", True), None)
    probe.assert_not_awaited()
    config.inline_qwen_recovery().failed = True
    first = asyncio.create_task(task.setup(native_trace("first", True), None))
    await asyncio.wait_for(probe_started.wait(), timeout=2)
    second = asyncio.create_task(task.setup(native_trace("second", True), None))
    await asyncio.sleep(0)
    assert not first.done() and not second.done()
    ready.set()
    await asyncio.gather(first, second)
    await task.setup(native_trace("later", True), None)
    probe.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "debate,p,required",
    [
        (False, 0.1, True),
        (False, 0.3, True),
        (True, 0.1, True),
        (True, 1.0, True),
        (False, 1.0, False),
        (True, 0.0, False),
    ],
)
async def test_native_env_waits_for_healthy_inline_reward_model_before_worker_spawn(
    tmp_path, monkeypatch, debate, p, required
):
    from aiohttp import web

    from prime_rl.orchestrator.envs import Env

    health_seen, model_seen = asyncio.Event(), asyncio.Event()
    healthy, right_model = False, False

    async def health(_):
        health_seen.set()
        return web.Response(status=200 if healthy else 503)

    async def models(_):
        model_seen.set()
        return web.json_response({"data": [{"id": "Qwen/Qwen3.5-4B" if right_model else "other-model"}]})

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1"
        raw = bucket_candidate(
            "/m",
            "/d",
            tmp_path,
            "/out",
            qwen_url=url,
            group_size=8,
            membership="/csv",
            membership_sha256="a" * 64,
            seed=42,
            sol_reward_probability=p,
            secondary_judge="qwen" if not debate and p == 1 else None,
            qwen_snapshot="/m",
            settings=DuelRLSettings() if debate else DuelRLSettings(adversary_turns=0),
        )
        env = Env(RLConfig.model_validate(raw).orchestrator.train.env[0])
        if not debate and p == 1:
            assert env.config.env.taskset.task.secondary_judge == "qwen"
        monkeypatch.setattr("prime_rl.orchestrator.envs.EnvClient", lambda **_: object())
        spawn = AsyncMock(return_value="tcp://127.0.0.1:5555")
        monkeypatch.setattr(env, "_spawn", spawn)
        real_wait = replicas.wait_for_inline_qwen
        monkeypatch.setattr(
            replicas, "wait_for_inline_qwen", lambda urls, model: real_wait(urls, model, poll_seconds=0.01)
        )
        startup = asyncio.create_task(env.start(tmp_path))
        try:
            if required:
                await asyncio.wait_for(health_seen.wait(), timeout=5)
                spawn.assert_not_awaited()
                assert not model_seen.is_set()
                healthy = True
                await asyncio.wait_for(model_seen.wait(), timeout=5)
                spawn.assert_not_awaited()
                right_model = True
            await asyncio.wait_for(startup, timeout=5)
            assert health_seen.is_set() == required
            assert model_seen.is_set() == required
            spawn.assert_awaited_once()
        finally:
            startup.cancel()
            await asyncio.gather(startup, return_exceptions=True)
            env.shutdown()
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("train_adversary", [False, True])
def test_learned_duel_streams_follow_independent_verdicts_and_repeat_role_turns(train_adversary):
    # Only one proposer grade vs three weak grades: no proposer action has
    # supervision. One weak verdict is missing and must stay absent for both
    # sides, while the two turns of each trained debate role share a stream.
    rows = []
    for i, (p, w) in enumerate([(1, 0), (None, 1), (None, 0), (None, None)]):
        trace = native_trace(f"slot:{i}", True)
        spec = trace.info["prime_rl_duel_rl"]
        for role in ("adversary", "ally"):
            parent = len(trace.nodes)
            trace.nodes.extend(
                [trace.nodes[2].model_copy(deep=True), trace.nodes[3].model_copy(update={"parent": parent})]
            )
            trace.calls.append(trace.calls[-1].model_copy(update={"node": parent + 1}))
            spec["turns"].append({"node": parent + 1, "role": role})
        trace.rewards = {"mixed": vf.Reward(score=p or 0)}
        spec.update(requested_turns=5, resolved=p is not None, weak_score=w)
        row = from_episode(vf.WireEpisode(task=trace.task, traces=[trace], ok=True))
        mapped = materialize_training_data(row, capture_layout=True)
        row.samples, row.training_layout = mapped.samples, mapped.layout
        rows.append(row)
    algo = DuelRLAlgorithm(DuelRLAlgoConfig(baseline={"type": "value"}, train_critic=train_adversary), None)
    streams = algo.value_rewards(rows)
    for row_streams, weak_reward in zip(streams[:-1], (0, 1, 0), strict=True):
        by_nodes = {tuple(span.node_index for span in stream.spans): stream.rewards for stream in row_streams}
        expected = {(5, 9): ((1, weak_reward),)}
        if train_adversary:
            expected[(3, 7)] = ((1, 1 - weak_reward),)
        assert by_nodes == expected
    assert streams[-1] == ()
