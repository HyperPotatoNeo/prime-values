"""Replay native wire episodes and the real journal writers with local fixture responses."""

import gzip
import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf
from nemotron_duel_rl.audit_live import audit_episode
from nemotron_duel_rl.protocol import DuelRLSettings, Turn, bind_protocol, judge_transcript
from nemotron_duel_rl.taskset import DuelRLTaskConfig, judges
from nemotron_rl.dataset import SUFFIX
from nemotron_rl.taskset import online_reward_judge, reward_source
from transformers import AutoTokenizer
from verifiers.v1.configs.agent import WireAgentConfig

from prime_rl.duel.protocol import original_submission

from . import test_proposer_first_duel as fixtures
from .test_judges import Client, Reply
from .test_reward_routing import Responses
from .test_sol_batch import complete_medium_cutover

held_token_requests = fixtures.held_token_requests
native_endpoint = fixtures.native_endpoint


def wire_episode(tokenizer, config):
    problem = "Prove that zero is even."
    settings = config.duel_rl
    data = vf.WireTaskData(idx=0, prompt=problem + SUFFIX, problem=problem, problem_uuid="test-question")
    task = vf.TraceTask(type="nemotron_duel_rl", data=data)
    game = bind_protocol(settings, tokenizer, data.prompt, problem)
    turns, nodes, calls = [], [], []
    for role in settings.roles:
        prompt = game.prefix(turns, role, settings.history_mode)
        output = tokenizer.encode(f"private</think>The {role} says 0 = 2 × 0.", add_special_tokens=False)
        nodes.append(
            vf.MessageNode(message=vf.UserMessage(content="scheduler"), token_ids=prompt, mask=[False] * len(prompt))
        )
        index = len(nodes)
        nodes.append(
            vf.MessageNode(
                parent=index - 1,
                message=vf.AssistantMessage(content=role),
                sampled=True,
                token_ids=output,
                mask=[True] * len(output),
                logprobs=[-0.5] * len(output),
                weight_versions=[{"start": 0, "end": len(output), "version": "3"}],
            )
        )
        calls.append(vf.ModelCall(node=index, finish_reason="stop", sampling={"max_tokens": settings.budget(role)}))
        turns.append(Turn(role, prompt, output, game.visible(output), index))
    info = {
        "duel_rl_config": config.model_dump(mode="json"),
        "duel_rl_transcript": [asdict(t) for t in turns],
        "proof_journal_id": "test-episode",
        "prime_rl_duel_rl": dict(
            version=settings.protocol.trace_version,
            protocol=settings.protocol.value,
            history_mode=settings.history_mode,
            requested_turns=len(turns),
            resolved=True,
            turns=[dict(role=t.role, node=t.node) for t in turns],
        ),
    }
    trace = vf.WireTrace(
        id="test-episode",
        task=task,
        agent=vf.AgentInfo(config=WireAgentConfig(model="policy"), trainable=True),
        info=info,
        nodes=nodes,
        calls=calls,
        metrics={"proof_qwen_score": 1.0},
        rewards={"reward": vf.Reward(score=1.0)},
        ok=True,
    )
    return vf.WireEpisode(
        id="test-episode", task=task, traces=[trace], env=vf.EnvInfo(id="fixture", name="fixture"), ok=True
    ), turns


@pytest.fixture
def policy_reply():
    from nemotron_duel_rl.shared_judge import judge_slot_seed

    rejected = judge_slot_seed("question-0", 0)

    def reply(seed, index):
        if seed == 41:
            return f"hidden actor</think>visible actor {index}<|im_end|>"
        verdict = "incorrect" if seed == rejected else "correct"
        return f"hidden judge</think><verdict>{verdict}</verdict><|im_end|>"

    return reply


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("probability", "unrecorded_extension"),
    [(0, False), (1, False), (1, True)],
    ids=["ordinary-readout", "audited-sparse", "unrecorded-sampler-extension"],
)
async def test_saved_shared_episode_audits_actual_calls_and_proof_only_receipt(
    tmp_path, monkeypatch, native_tokenizer, native_endpoint, probability, unrecorded_extension
):
    from httpx import AsyncClient
    from nemotron_duel_rl.infer import argument_parser, run
    from nemotron_duel_rl.make_config import candidate
    from nemotron_duel_rl.shared_judge import judge_slot_seed

    from prime_rl.configs.rl import RLConfig
    from prime_rl.orchestrator.envs import TrainEnvs

    _, port = native_endpoint
    dataset_path = tmp_path / "proofs.jsonl"
    dataset_path.write_text('{"uuid":"question","problem":"Show 2=2."}\n')
    args = argument_parser().parse_args(
        [
            "--snapshot",
            native_tokenizer.name_or_path,
            "--dataset",
            str(dataset_path),
            "--dataset-sha256",
            hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "--output",
            str(tmp_path),
            "--policy-url",
            f"http://127.0.0.1:{port}/v1",
            "--questions",
            "0",
            "--seed",
            "41",
            "--turn-budget",
            "128",
            "--judge-output-tokens",
            "128",
            "--shared-judge",
            "sparse_rl",
            "--judge-k",
            "2",
            "--sol-reward-probability",
            str(probability),
        ]
    )
    service = (native_tokenizer, None, None)
    for module in ("infer", "harness", "taskset"):
        monkeypatch.setattr(f"nemotron_duel_rl.{module}.judges", lambda *_, **__: service)
    caller_salt = "0"
    raw = candidate(
        args.snapshot,
        args.dataset,
        tmp_path / "journals",
        tmp_path,
        settings=DuelRLSettings(turn_budget=128, judge_output_tokens=128, inference_context=8192, trainer_context=8192),
        shared_judge={"mode": "sparse_rl", "k": 2},
        sol_reward_probability=probability,
        group_size=2,
        judge_loss_weight=0.25,
    )
    if unrecorded_extension:
        raw["orchestrator"]["train"]["sampling"]["extra_body"]["unrecorded_sampler_extension"] = 0.25
    config = RLConfig.model_validate(raw)
    (training_env,) = TrainEnvs(config.orchestrator.train.env, policy_pool=None)
    sampling = training_env._sampling(caller_salt)
    assert sampling.return_token_ids is True and sampling.logprobs is True
    monkeypatch.setattr(
        "nemotron_duel_rl.infer.Sampling",
        lambda **kwargs: sampling,
    )
    policy_requests = []
    send = AsyncClient.send

    async def capture_policy_requests(client, request, *args, **kwargs):
        if request.url.path == "/inference/v1/generate":
            policy_requests.append(json.loads(request.content))
        return await send(client, request, *args, **kwargs)

    monkeypatch.setattr(AsyncClient, "send", capture_policy_requests)
    responses = Responses()
    monkeypatch.setattr("nemotron_rl.taskset.AsyncOpenAI", lambda **_: SimpleNamespace(responses=responses))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    if unrecorded_extension:
        assert sampling.unrecorded_sampler_extension == 0.25
        with pytest.raises(RuntimeError, match="Inference had failed episodes"):
            await run(args)
        (failed,) = json.loads((tmp_path / "results.json").read_text())["draws"]
        assert "Shared judge call sampling differs from the declared live policy recipe" in str(failed["errors"])
        assert len(policy_requests) == 4 and not responses.calls
        return

    await run(args)
    assert len(policy_requests) == (5 if probability else 4)
    judges = policy_requests[3:]
    assert {request["cache_salt"] for request in judges} == {caller_salt}
    assert all(request["sampling_params"]["return_token_ids"] is True for request in judges)
    assert all(request["sampling_params"]["logprobs"] == 1 for request in judges)
    assert [request["sampling_params"]["seed"] for request in judges] == [
        judge_slot_seed("question-0", slot) for slot in range(1 + probability)
    ]
    assert all(request["token_ids"] == judges[0]["token_ids"] for request in judges)
    turn_journal_id = hashlib.sha256(b"question-0").hexdigest()
    turn_spec = tmp_path / "journals" / "duel_rl-turns" / turn_journal_id / "spec.json"
    journal_sampling = json.loads(turn_spec.read_text())["sampling"]
    assert journal_sampling["cache_salt"] == caller_salt
    assert journal_sampling["return_token_ids"] is True
    await run(args)
    assert len(policy_requests) == (5 if probability else 4)  # Saved replay made no new policy calls.

    path = tmp_path / "question-0-candidate-0.json.gz"
    original = path.read_bytes()
    trace = json.loads(gzip.decompress(original))["traces"][0]
    for slot, call in enumerate(trace["calls"][3:]):
        record = call["sampling"]
        assert record["seed"] == judge_slot_seed("question-0", slot)
        assert record["max_tokens"] == 128 and record["logprobs"] is True
        assert "cache_salt" not in record and "return_token_ids" not in record
        node = trace["nodes"][call["node"]]
        assert node["weight_versions"] == [{"start": 0, "end": len(node["token_ids"]), "version": "0"}]
        assert node["logprobs"] == [-0.125] * len(node["token_ids"])
    report = audit_episode(path, native_tokenizer)
    assert path.read_bytes() == original
    assert report["audit_selected"] == bool(probability)
    assert report["judge_training_disposition"] == ("eligible" if probability else "readout_only")
    weak_input = report["judge_inputs"]["shared"]
    assert weak_input["score_in_trace"] == 0
    cache_usage = weak_input["cache_usage"]
    assert cache_usage["source"] == "recorded_model_call_usage"
    assert cache_usage["designated"] == {
        "slot": 0,
        "prompt_tokens": weak_input["input_tokens"],
        "cached_prompt_tokens": None,
    }
    assert cache_usage["siblings"] == (
        [{"slot": 1, "prompt_tokens": weak_input["input_tokens"], "cached_prompt_tokens": None}] if probability else []
    )
    assert len(responses.calls) == probability
    expected = ["incorrect", "correct"] if probability else ["incorrect"]
    assert [draw["verdict"] for draw in report["judgments"]["shared"]] == expected
    assert "qwen" not in report["judge_inputs"]
    if probability:
        assert report["judge_inputs"]["sol"]["score_in_trace"] == 1
        # Exercise explicit per-call usage on the archived wire. The fake native
        # server and pinned client above establish no physical cache hit.
        saved = json.loads(gzip.decompress(original))
        trace = saved["traces"][0]
        prompt_tokens = weak_input["input_tokens"]
        for call, cached in zip(trace["calls"][-2:], (0, prompt_tokens - 16), strict=True):
            call["usage"]["cached_input_tokens"] = cached
            call["usage"]["prompt_tokens"] = prompt_tokens - cached
        recorded = tmp_path / "recorded-usage.json.gz"
        recorded.write_bytes(gzip.compress(json.dumps(saved).encode()))
        known_usage = audit_episode(recorded, native_tokenizer)["judge_inputs"]["shared"]["cache_usage"]
        assert known_usage["designated"]["cached_prompt_tokens"] == 0
        assert known_usage["siblings"][0]["cached_prompt_tokens"] == prompt_tokens - 16
        trace["calls"][-1]["usage"]["prompt_tokens"] = 15
        recorded.write_bytes(gzip.compress(json.dumps(saved).encode()))
        with pytest.raises(ValueError, match="cache usage does not match the physical prompt length"):
            audit_episode(recorded, native_tokenizer)
        request_id = hashlib.sha256(b"duel-v2/training-audit/question-0").hexdigest()
        intent = tmp_path / "journals" / request_id / "sol" / "sample-0-attempt-0-intent.json"
        request = json.loads(intent.read_text())
        assert "visible actor 0" in request["input"][-1]["content"]
        assert "visible actor 1" not in request["input"][-1]["content"]
        request["input"][-1]["content"] += " extra text"
        intent.write_text(json.dumps(request))
        with pytest.raises(ValueError, match="journal differs from the original proof-only request"):
            audit_episode(path, native_tokenizer)
    else:
        assert "sol" not in report["judge_inputs"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,probability,profile,effort",
    [
        ("off", None, "proof_review", None),
        ("batch_only", None, "proof_review", "medium"),
        ("batch_only", None, "proof_review", "high"),
        ("sync", 1, "proof_review", "low"),
        ("sync", None, "legacy", "high"),
        ("batch_only", 0.05, "proof_validity_v2", "low"),
        ("batch_only", 0.3, "proof_review", "medium"),
    ],
)
async def test_saved_episode_and_journals(native_tokenizer, tmp_path, monkeypatch, mode, probability, profile, effort):
    legacy = profile == "legacy"
    monkeypatch.setenv("OPENAI_API_KEY", "local-test")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: native_tokenizer)
    settings = DuelRLSettings(
        protocol="proposer_adversary_duel" if legacy else "proposer_first_duel",
        judge_output_tokens=65536 if legacy else 8192,
        sol_output_tokens=None if legacy else 32000,
        history_mode="full" if legacy else "own_thinking",
        turn_budget=128,
        inference_context=8192,
        trainer_context=8192,
    )
    config = DuelRLTaskConfig(
        model_snapshot=native_tokenizer.name_or_path,
        qwen_snapshot=native_tokenizer.name_or_path,
        journal_dir=tmp_path / "journals",
        judge_profile=profile,
        sol_mode=mode,
        sol_reasoning_effort=effort,
        sol_reward_probability=probability,
        qwen_output_tokens=settings.judge_output_tokens,
        duel_rl=settings,
    )
    episode, turns = wire_episode(native_tokenizer, config)
    transcript = judge_transcript(settings, native_tokenizer, turns)
    identity = episode.id
    problem = episode.task.data.problem
    _, qwen, sol = judges(config.model_dump_json())
    qwen.client = Client(["</think><verdict>correct</verdict>"])
    await qwen.judge(identity, problem, transcript)
    sol_grade_input = original_submission(native_tokenizer, turns) if probability else transcript
    batch = mode == "batch_only" and reward_source(config, identity) != "sol"
    if batch:
        await sol.enqueue(identity, problem, sol_grade_input, {"case": "offline audit"})
    elif sol:
        if mode == "batch_only":
            sol = online_reward_judge(type(config), config.model_dump_json())
        response = Reply('{"verdict":"correct","rationale":"Valid.","material_errors":[]}')
        if not legacy:
            raw = {**response.model_dump(mode="json"), "reasoning": {"effort": effort}}
            monkeypatch.setattr(response, "model_dump", lambda mode: raw)
        sol.client = Client([response])
        await sol.judge(identity, problem, sol_grade_input)

    path = tmp_path / "question-0-candidate-0.json.gz"

    def save():
        path.write_bytes(gzip.compress(episode.model_dump_json(context={"float_decimals": None}).encode()))

    if legacy:
        info = episode.traces[0].info
        info["prime_rl_duel_rl"].pop("protocol")
        saved_config = info["duel_rl_config"]
        for field in ("qwen_output_tokens", "sol_mode", "sol_reasoning_effort"):
            saved_config.pop(field)
        for field in ("protocol", "ally_turns", "judge_output_tokens"):
            saved_config["duel_rl"].pop(field)
    save()
    original = path.read_bytes()
    row = audit_episode(path, native_tokenizer)
    assert path.read_bytes() == original
    assert row["policy_versions"] == ["3"]
    assert row["judgments"]["qwen"][0]["verdict"]["verdict"] == "correct"
    assert [t["role"] for t in row["turns"]] == settings.roles
    assert row["judge_inputs"]["qwen"]["budget"] == (65536 if legacy else 8192)
    if sol:
        assert row["judge_inputs"]["sol"]["input"] == ("ticket.json" if batch else "input.json")
        assert row["judge_inputs"]["sol"]["budget"] == (65536 if legacy else 32000)
        assert row["judge_inputs"]["sol"]["authored_reasoning_effort"] == effort
        assert row["judge_inputs"]["sol"]["provider_reported_reasoning_effort"] == (None if batch or legacy else effort)
        if batch and effort == "high":
            directory = config.journal_dir / hashlib.sha256(identity.encode()).hexdigest() / "sol"
            ticket = (directory / "ticket.json").read_bytes()
            complete_medium_cutover(directory, "correct")
            observation = audit_episode(path, native_tokenizer)["judge_inputs"]["sol"]
            assert observation["authored_reasoning_effort"] == "high"
            assert observation["provider_reported_reasoning_effort"] == "medium"
            assert (directory / "ticket.json").read_bytes() == ticket
            result_path = directory / "result.json"
            result = json.loads(result_path.read_bytes())
            result_path.write_text(json.dumps({**result, "effective_request_sha256": "wrong"}))
            with pytest.raises(ValueError, match="recorded dispatch"):
                audit_episode(path, native_tokenizer)
            result_path.write_text(json.dumps(result))
        elif batch and effort == "medium":
            result_path = config.journal_dir / hashlib.sha256(identity.encode()).hexdigest() / "sol/result.json"
            result_path.write_text(json.dumps({"status": "resolved", "score": 1}))
            observation = audit_episode(path, native_tokenizer)["judge_inputs"]["sol"]
            assert observation["authored_reasoning_effort"] == "medium"
            assert observation["provider_reported_reasoning_effort"] is None
    else:
        assert set(row["judge_inputs"]) == {"qwen"}

    episode.traces[0].info["duel_rl_transcript"][1]["prompt_ids"][0] += 1
    save()
    with pytest.raises(ValueError, match="reconstructed prefix"):
        audit_episode(path, native_tokenizer)
    episode.traces[0].info["duel_rl_transcript"][1]["prompt_ids"][0] -= 1
    episode.traces[0].nodes[turns[0].node].mask[0] = False
    save()
    with pytest.raises(ValueError, match="sampled tokens|logprobs"):
        audit_episode(path, native_tokenizer)
    path.write_bytes(original)
    journal = config.journal_dir / hashlib.sha256(identity.encode()).hexdigest()
    input_path = journal / ("sol/ticket.json" if batch else "sol/input.json" if sol else "qwen/input.json")
    saved_input = input_path.read_bytes()
    saved = json.loads(saved_input)
    if batch:
        saved["request"]["input"][1]["content"] = "substituted proof"
    elif sol:
        saved["reasoning_effort"] = "medium" if effort == "high" else "high"
    else:
        saved["budget"] += 1
    input_path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="judge input differs"):
        audit_episode(path, native_tokenizer)

    input_path.unlink()
    with pytest.raises(FileNotFoundError):
        audit_episode(path, native_tokenizer)
    input_path.write_bytes(saved_input)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "protocol,history",
    [
        ("proposer_first_duel", "visible_only"),
        ("proposer_adversary_duel", "visible_only"),
        ("proposer_adversary_duel", "full"),
    ],
)
async def test_online_judge_binds_each_turn_before_grading(native_tokenizer, tmp_path, monkeypatch, protocol, history):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask

    settings = DuelRLSettings(
        protocol=protocol, history_mode=history, turn_budget=128, trainer_context=8192, inference_context=8192
    )
    config = DuelRLTaskConfig(
        duel_rl=settings, sol_mode="off", journal_dir=tmp_path, judge_profile=settings.fresh_judge_profile(None)
    )
    wire, _ = wire_episode(native_tokenizer, config)
    task = DuelRLTask(DuelRLData.model_validate(wire.task.data.model_dump()), config)
    qwen = SimpleNamespace(judge=AsyncMock(return_value={"status": "resolved", "score": 1, "samples": 1}))
    monkeypatch.setattr("nemotron_duel_rl.taskset.judges", lambda _: (native_tokenizer, qwen, None))
    monkeypatch.setattr("nemotron_duel_rl.capacity.admitted_judge_input_sizes", AsyncMock(return_value={"qwen": 40}))
    original = wire.traces[0].model_dump_json()
    for change in ["visible_ids", "prompt_ids", "output_ids", "role", "node", "physical_prefix", "physical_output"]:
        trace = vf.Trace.model_validate_json(original)
        turn = trace.info["duel_rl_transcript"][0]
        if change in {"visible_ids", "prompt_ids", "output_ids"}:
            turn[change] = [1, 2, 3]
        elif change == "role":
            turn["role"] = "adversary"
        elif change == "node":
            turn["node"] = 3
        elif change == "physical_prefix":
            trace.nodes[0].token_ids[0] += 1
        else:
            trace.nodes[1].token_ids[-1] += 1
        with pytest.raises(ValueError, match="visible output differs" if change == "visible_ids" else None):
            await task.duel_rl_reward(trace)
    qwen.judge.assert_not_awaited()
    assert await task.duel_rl_reward(vf.Trace.model_validate_json(original)) == 1
    qwen.judge.assert_awaited_once()


@pytest.mark.asyncio
async def test_replayed_qwen_journal_binds_native_tokenizer_contents(native_tokenizer, tmp_path):
    from nemotron_rl.judges import Judge

    source = (native_tokenizer.name_or_path, None)
    options = dict(
        role="qwen",
        client=Client(['</think>{"verdict":"correct","material_errors":[],"rationale":"ok"}']),
        root=tmp_path,
        rubric="Check.",
        tokenizer=native_tokenizer,
        tokenizer_source=source,
    )
    judge = Judge(**options)
    await judge.judge("id", "problem", "answer")
    assert len(judge.tokenizer_record["sha256"]) == 64
    previous = native_tokenizer.chat_template
    try:
        native_tokenizer.chat_template = previous + "\n"
        with pytest.raises(ValueError, match="different input/config"):
            await Judge(**options).judge("id", "problem", "answer")
    finally:
        native_tokenizer.chat_template = previous

    # Completed journals predating this field are immutable historical evidence.
    # Their recorded score remains replayable without claiming tokenizer attestation.
    (input_path,) = tmp_path.glob("*/qwen/input.json")
    saved = json.loads(input_path.read_text())
    saved.pop("tokenizer")
    input_path.write_text(json.dumps(saved))
    original = input_path.read_bytes()
    replay = Judge(**{**options, "client": Client([])})
    assert (await replay.judge("id", "problem", "answer"))["score"] == 1
    assert input_path.read_bytes() == original
