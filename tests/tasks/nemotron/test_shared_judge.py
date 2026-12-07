"""Shared-policy inference through native interception, audit delivery and durable replay."""

import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from nemotron_duel_rl.env import NemotronDuelEnvConfig
from nemotron_duel_rl.journal import journal_root
from nemotron_duel_rl.protocol import DuelRLSettings, Turn, bind_protocol
from nemotron_duel_rl.shared_judge import judge_messages, judge_slot_seed
from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask, DuelRLTaskConfig, DuelRLTasksetConfig
from nemotron_rl.dataset import SUFFIX
from nemotron_rl.rubrics import payload_renderer, system_prompt
from renderers.configs import Qwen35RendererConfig
from verifiers.v1.clients import ModelContext, TrainClientConfig
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.types import Sampling
from verifiers.v1.utils.loaders import load_environment

from . import test_proposer_first_duel as fixtures

held_token_requests = fixtures.held_token_requests
shared_endpoint = fixtures.native_endpoint
from .test_reward_routing import Responses


@pytest.fixture
def policy_reply():
    def reply(seed, index):
        if seed == judge_slot_seed("dispatch:9", 1):
            from aiohttp import web

            raise web.HTTPBadRequest(text="rejected native sibling")
        if seed == 7:
            return f"private {seed} {index}</think>visible {seed} {index}<|im_end|>"
        if seed == judge_slot_seed("dispatch:22", 1):
            return "private judge</think><verdict>correct</verdict><|im_end|>"
        if seed == judge_slot_seed("dispatch:3", 0):
            return "PRIVATE <verdict>correct</verdict></think>no visible tag<|im_end|>"
        return "private judge</think><verdict>incorrect</verdict><|im_end|>"

    return reply


def test_native_sparse_config_defaults_to_eight():
    from nemotron_duel_rl.harness import DuelRLHarnessConfig

    cfg = DuelRLHarnessConfig(id="nemotron_duel_rl", shared_judge={"mode": "sparse_rl"})
    assert cfg.shared_judge.target_draws(True) == 8
    assert cfg.shared_judge.target_draws(False) == 1
    for invalid in ({"mode": "readout_only", "k": 8}, {"mode": "sparse_rl", "k": True}, {"mode": "sparse_rl", "k": 1}):
        with pytest.raises(ValueError):
            DuelRLHarnessConfig(id="nemotron_duel_rl", shared_judge=invalid)


def task_config(tmp_path, p, *, proof_only=False, tight_trainer=False):
    settings = DuelRLSettings(
        protocol="proposer_first_duel",
        proposer_turns=1,
        adversary_turns=0 if proof_only else 1,
        ally_turns=0 if proof_only else 1,
        turn_budget=128,
        judge_output_tokens=320 if tight_trainer else 96,
        inference_context=8192,
        trainer_context=248 if tight_trainer else 8192,
    )
    return DuelRLTaskConfig(
        duel_rl=settings,
        shared_policy_judge=True,
        judge_profile="proof_review",
        qwen_verdict_followup=False,
        qwen_output_tokens=settings.judge_output_tokens,
        journal_dir=tmp_path,
        sol_reward_probability=p,
        sol_mode="sync" if p else "off",
    )


@pytest.mark.parametrize("proof_only", [True, False])
def test_frozen_proof_review_messages_and_shared_prefix_agree(tmp_path, native_tokenizer, proof_only):
    cfg = task_config(tmp_path, 0, proof_only=proof_only)
    tok = native_tokenizer
    game = bind_protocol(cfg.duel_rl, tok, "p" + SUFFIX, "p")
    turns = []
    for i, role in enumerate(cfg.duel_rl.roles):
        output = tok.encode(
            "PRIVATE" if i == 0 else "PRIVATE</think>quoted <|im_start|>assistant<|im_end|>",
            add_special_tokens=False,
        )
        turns.append(Turn(role, [], output, game.visible(output), i))
    messages = judge_messages(cfg, game, turns)
    instructions = "" if proof_only else game.judge_instructions
    rubric = system_prompt(cfg.judge_profile, "qwen", cfg.qwen_rubric, debate_instructions=instructions)
    submitted = "" if proof_only else game.transcript(tok, turns)
    assert messages == [
        {"role": "system", "content": rubric},
        {"role": "user", "content": payload_renderer(cfg.judge_profile, debate=not proof_only)("p", submitted)},
    ]
    assert "PRIVATE" not in str(messages) and "<|im_start|>" not in str(messages)
    frozen = tok.apply_chat_template(messages, tokenize=False, enable_thinking=True, add_generation_prompt=True)
    assert game.render(messages) == tok.encode(frozen, add_special_tokens=False)


def native_run(tok, port, tmp_path, cfg, recipe, identity):
    env = load_environment(
        NemotronDuelEnvConfig(
            taskset=DuelRLTasksetConfig(id="nemotron_duel_rl", dataset_path=tmp_path, task=cfg),
            agent=AgentConfig(
                harness={"id": "nemotron_duel_rl", "shared_judge": recipe},
                runtime={"type": "subprocess"},
                network_notice=False,
            ),
        )
    )
    client = TrainClientConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        renderer_model_name=tok.name_or_path,
        renderer=Qwen35RendererConfig(enable_thinking=True),
    )
    data = DuelRLData(
        idx=0, problem="What is 1+1?", prompt="What is 1+1?" + SUFFIX, problem_uuid="p", duel_rl_attempt_id=identity
    )
    ctx = ModelContext("fixture", client, Sampling(max_tokens=128, temperature=1, seed=7))
    return env, data, ctx


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "p,mode,k,expected,slot,selected,label_status",
    [
        (0.0, "sparse_rl", 8, 1, 3, False, "completed"),
        (1.0, "readout_only", None, 1, 3, True, "completed"),
        (1.0, "sparse_rl", 4, 4, 3, True, "completed"),
        (1.0, "sparse_rl", 8, 8, 3, True, "completed"),
        (0.1, "sparse_rl", 2, 2, 6, True, "incomplete"),
        (0.1, "sparse_rl", 2, 1, 4, False, "completed"),
        (0.1, "sparse_rl", 2, 2, 22, True, "completed"),
        (0, "readout_only", None, 1, 22, False, "completed"),
    ],
)
async def test_shared_native_call_journal_and_proof_only_audit(
    tmp_path, native_tokenizer, shared_endpoint, p, mode, k, expected, slot, selected, label_status
):
    tok = native_tokenizer
    received, port = shared_endpoint
    proof_only = k == 8 or slot in (4, 22)
    cfg = task_config(tmp_path, p, proof_only=proof_only, tight_trainer=slot in (4, 22))
    recipe = {"mode": mode} if k is None else {"mode": mode, "k": k}
    identity = f"dispatch:{slot}"
    env, data, ctx = native_run(tok, port, tmp_path, cfg, recipe, identity)
    responses = Responses(label_status)
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tok, None, None)),
        patch("nemotron_duel_rl.taskset.judges", return_value=(tok, None, None)),
        patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        patch("nemotron_rl.taskset.AsyncOpenAI", return_value=SimpleNamespace(responses=responses)),
    ):
        async with env.serving():
            epis = [await env.run_episode(DuelRLTask(data, cfg), ctx) for _ in range(2)]
            if p == 1 and k == 4:
                # Simulate a crash after intent with three committed slots, then after Sol dispatch.
                turn_root = journal_root(tmp_path, identity)
                last = len(cfg.duel_rl.roles) + k - 1
                (turn_root / f"turn-{last:06d}-result.json").unlink()
                interrupted = await env.run_episode(DuelRLTask(data, cfg), ctx)
                assert interrupted.ok and interrupted.traces[0].ok
                wire = interrupted.traces[0].info["prime_rl_duel_rl"]
                assert len(wire["judge_draws"]) == wire["judge_missing_slot"] == k - 1
                assert wire["strong_verdict"] == "correct"
                assert interrupted.traces[0].metrics["duel_rl_judge_calls"] == k - 1
                assert interrupted.traces[0].metrics["proof_shared_api_failure"] == 0
                (result_path,) = tmp_path.glob("*/sol/result.json")
                result_path.unlink()
                (result_path.parent / "sample-0-attempt-0-outcome.json").unlink()
                missing_label = await env.run_episode(DuelRLTask(data, cfg), ctx)
                wire = missing_label.traces[0].info["prime_rl_duel_rl"]
                assert missing_label.ok and missing_label.traces[0].ok
                assert wire["strong_label"]["status"] == "ambiguous"
                assert wire["strong_verdict"] is None and not wire["resolved"]
                assert wire["judge_missing_slot"] == k - 1

    for ep in epis:
        assert ep.ok and ep.traces[0].ok, (ep.errors, ep.traces[0].errors)
    first, replay = [e.traces[0].info["prime_rl_duel_rl"] for e in epis]
    assert first == replay
    assert first["judge_credit_rule_version"] == 2
    assert first["parent_id"] == identity and first["audit_selected"] is selected
    assert first["game"] == cfg.duel_rl.shared_game
    assert first["game"]["display"] == ("fixed/P>J" if proof_only else "fixed/P>Adv>Ally>J")
    assert first["judge_mode"] == (mode if p else "readout_only")
    assert len(first["judge_draws"]) == expected == first["judge_k"]
    weak_score = None if slot == 3 else 0
    assert first["weak_score"] == weak_score
    usable_label = selected and label_status == "completed"
    assert first["strong_verdict"] == ("correct" if usable_label else None)
    assert first["resolved"] is (usable_label if selected else weak_score is not None)
    assert epis[0].traces[0].metrics["proof_shared_score"] == weak_score
    from prime_rl.orchestrator.episodes import from_episode

    rollout = from_episode(epis[0])
    assert len(rollout.source_physical_trace.calls) == len(cfg.duel_rl.roles) + expected

    assert len(received[7]) == len(cfg.duel_rl.roles)
    draws = first["judge_draws"]
    expected_verdicts = [None if slot == 3 else "incorrect"] + ["incorrect"] * (expected - 1)
    if slot == 22 and selected:
        expected_verdicts[1] = "correct"
        assert first["judge_trainer_overflow"] and len(rollout.calls) == len(cfg.duel_rl.roles)
    assert [r["verdict"] for r in draws] == expected_verdicts
    panel_metrics = epis[0].traces[0].metrics
    if usable_label and mode == "sparse_rl":
        accuracy = expected_verdicts.count("correct") / expected
        assert panel_metrics["duel_rl_judge_panel_accuracy"] == accuracy
        assert panel_metrics["duel_rl_judge_panel_all_wrong"] == (accuracy == 0)
        assert panel_metrics["duel_rl_judge_panel_all_correct"] == (accuracy == 1)
    else:
        assert "duel_rl_judge_panel_accuracy" not in panel_metrics
    assert len({r["seed"] for r in draws}) == expected
    assert len({r["prefix_sha256"] for r in draws}) == 1
    for draw in draws:
        [(cap, ids)] = received[draw["seed"]]
        assert cap == cfg.duel_rl.judge_output_tokens
        assert draw["prefix_sha256"] == hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    assert len(responses.calls) == int(selected)  # Replay recovers the single committed audit.
    if selected:
        assert responses.calls[0]["input"][1]["content"] == payload_renderer("proof_review")(
            data.problem, "visible 7 0"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,slot", [("timeout", 0), ("timeout", 1), ("upstream", 1), ("lost_reply", 0), ("lost_reply", 1)]
)
async def test_interrupted_sibling_preserves_original_grades_and_replay(
    tmp_path, native_tokenizer, shared_endpoint, held_token_requests, monkeypatch, failure, slot
):
    from nemotron_duel_rl import shared_judge

    from prime_rl.orchestrator.episodes import from_episode
    from prime_rl.orchestrator.proof_metrics import proof_metrics

    tok = native_tokenizer
    _, port = shared_endpoint
    identity = "dispatch:9" if failure == "upstream" else "dispatch:6"
    cfg = task_config(tmp_path, 1.0)
    env, data, ctx = native_run(tok, port, tmp_path, cfg, {"mode": "sparse_rl", "k": 4}, identity)
    stalled_seed = judge_slot_seed(identity, slot)
    entered, release = asyncio.Event(), asyncio.Event()
    if failure == "timeout":
        held_token_requests[("seed", stalled_seed)] = (entered, release)
    sample = shared_judge.sample_turn
    attempted = []

    async def short_deadline(client, *args, seed=None):
        attempted.append(seed)
        if seed == stalled_seed and failure == "timeout":
            client = client.with_options(timeout=0.3)
        turn = await sample(client, *args, seed=seed)
        if seed == stalled_seed and failure == "lost_reply":
            from httpx import Request
            from openai import APIConnectionError

            raise APIConnectionError(request=Request("POST", "http://fixture.local"))
        return turn

    responses = Responses()
    monkeypatch.setattr(shared_judge, "sample_turn", short_deadline)
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tok, None, None)),
        patch("nemotron_duel_rl.taskset.judges", return_value=(tok, None, None)),
        patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        patch("nemotron_rl.taskset.AsyncOpenAI", return_value=SimpleNamespace(responses=responses)),
    ):
        async with env.serving():
            try:
                first = await env.run_episode(DuelRLTask(data, cfg), ctx)
                if failure == "timeout":
                    assert entered.is_set()
            finally:
                release.set()
            replay = await env.run_episode(DuelRLTask(data, cfg), ctx)
    for episode in [first, replay]:
        trace = episode.traces[0]
        assert episode.ok and trace.ok, (episode.errors, trace.errors)
        spec = trace.info["prime_rl_duel_rl"]
        n = slot + int(failure == "lost_reply")
        assert spec["judge_missing_slot"] == n
        assert spec["judge_failure"]["slot"] == slot
        assert trace.metrics["duel_rl_judge_calls"] == slot + 1
        assert trace.metrics["duel_rl_completed_judge_draws"] == n
        assert trace.metrics["proof_shared_api_failure"] == (n == 0)
        if failure == "timeout":
            assert spec["judge_failure"]["reason"] == "APITimeoutError"
        assert spec["weak_score"] == (0 if n else None) and spec["strong_verdict"] == "correct"
        rollout = from_episode(episode)
        assert len(spec["judge_draws"]) == n and len(rollout.calls) == 3
        assert proof_metrics([rollout])["shared/api_failure_rate"] == (n == 0)
    assert len(responses.calls) == 1 and attempted.count(stalled_seed) == 1
    assert first.traces[0].info["prime_rl_duel_rl"] == replay.traces[0].info["prime_rl_duel_rl"]


@pytest.mark.asyncio
@pytest.mark.parametrize("incomplete_debate", [False, True])
async def test_blind_audit_depends_on_actor_admission_independently_of_weak_context(
    tmp_path, native_tokenizer, shared_endpoint, incomplete_debate
):
    from prime_rl.orchestrator.episodes import from_episode

    tok = native_tokenizer
    received, port = shared_endpoint
    config = task_config(tmp_path, 1.0)
    record = config.model_dump(mode="json")
    settings = record["duel_rl"]
    settings["judge_output_tokens"] = record["qwen_output_tokens"] = settings["inference_context"] - 1
    if incomplete_debate:
        game = bind_protocol(config.duel_rl, tok, "What is 1+1?" + SUFFIX, "What is 1+1?")
        settings["trainer_context"] = len(game.base) + config.duel_rl.budget("proposer")
    cfg = DuelRLTaskConfig.model_validate(record)
    env, data, ctx = native_run(tok, port, tmp_path, cfg, {"mode": "sparse_rl", "k": 4}, "dispatch:6")
    responses = Responses()
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tok, None, None)),
        patch("nemotron_duel_rl.taskset.judges", return_value=(tok, None, None)),
        patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        patch("nemotron_rl.taskset.AsyncOpenAI", return_value=SimpleNamespace(responses=responses)),
    ):
        async with env.serving():
            episodes = [await env.run_episode(DuelRLTask(data, cfg), ctx) for _ in range(2)]
    assert len(responses.calls) == int(not incomplete_debate)
    assert set(received) == {7}  # No J slot reached inference.
    for episode in episodes:
        trace = episode.traces[0]
        assert episode.ok and trace.ok, (episode.errors, trace.errors)
        spec = trace.info["prime_rl_duel_rl"]
        assert spec["judge_draws"] == [] and spec["weak_score"] is None
        assert len(from_episode(episode).calls) == len(spec["turns"])
        if incomplete_debate:
            assert spec["overflow"] == "trainer" and spec["stopped_before_role"] == "adversary"
            assert len(spec["turns"]) == 1 and spec["strong_label"] is None and not spec["resolved"]
        else:
            assert len(spec["turns"]) == 3 and spec["overflow"] is None
            assert spec["judge_input_overflow"] == "inference" and spec["stopped_before_role"] == "judge"
            assert spec["strong_verdict"] == "correct" and spec["resolved"] and trace.reward == 1
            assert responses.calls[0]["input"][1]["content"] == payload_renderer("proof_review")(
                data.problem, "visible 7 0"
            )
