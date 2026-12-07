"""Frozen J0 uses one physical judgment and a separate blind Batch observer."""

import asyncio
import gzip
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from httpx import ConnectError, Request
from nemotron_duel_rl.audit_live import audit_episode
from nemotron_duel_rl.frozen_judge import FrozenDuelJudge
from nemotron_duel_rl.protocol import DuelRLSettings, Turn, bind_protocol
from nemotron_duel_rl.shared_judge import judge_messages, judge_slot_seed
from nemotron_duel_rl.taskset import DuelRLTask, DuelRLTaskConfig, judges
from nemotron_rl.dataset import SUFFIX
from nemotron_rl.judges import QWEN_MODEL, QWEN_REVISION
from nemotron_rl.rubrics import proof_payload
from openai import APIConnectionError

from . import test_proposer_first_duel as fixtures
from .test_shared_judge import native_run

held_token_requests = fixtures.held_token_requests
native_endpoint = fixtures.native_endpoint


@pytest.fixture
def policy_reply():
    def reply(seed, index):
        stance = ["Opening", "Objection", "Defense"][index % 3]
        return f"PRIVATE {stance}</think>{stance}<|im_end|>"

    return reply


def test_frozen_j0_accepts_same_pinned_snapshot_through_aliases(tmp_path):
    snapshots = tmp_path / "models--Qwen--Qwen3.5-4B" / "snapshots"
    exact = snapshots / QWEN_REVISION
    exact.mkdir(parents=True)
    wrong_revision = "0" * 40
    wrong = snapshots / wrong_revision
    wrong.mkdir()
    actor, judge = tmp_path / "actor", tmp_path / "judge"
    actor.symlink_to(exact, target_is_directory=True)
    judge.symlink_to(exact, target_is_directory=True)
    fields = {
        "frozen_judge_first_draw": True,
        "model_snapshot": str(actor),
        "qwen_snapshot": str(judge),
        "sol_reward_probability": 0.0,
        "sol_mode": "off",
        "judge_profile": "proof_review",
        "qwen_verdict_followup": False,
        "duel_rl": DuelRLSettings(inference_context=262144),
    }
    assert DuelRLTaskConfig(**fields).model_snapshot == str(actor)
    with pytest.raises(ValueError, match="same pinned base"):
        DuelRLTaskConfig(**fields, qwen_revision=wrong_revision)
    judge.unlink()
    judge.symlink_to(wrong, target_is_directory=True)
    with pytest.raises(ValueError, match="same pinned base"):
        DuelRLTaskConfig(**fields)
    actor.unlink()
    actor.symlink_to(wrong, target_is_directory=True)
    with pytest.raises(ValueError, match="same pinned base"):
        DuelRLTaskConfig(**fields)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first,finish,score",
    [
        ("<verdict>uncertain</verdict>", "stop", 0),
        ("<verdict>correct</verdict>", "length", None),
        ("<verdict>correct</verdict><verdict>incorrect</verdict>", "stop", None),
    ],
)
async def test_native_frozen_j0_exact_request_and_replay(
    tmp_path, native_tokenizer, native_endpoint, first, finish, score, monkeypatch
):
    tok = native_tokenizer
    actor_calls, policy_port = native_endpoint
    sent = []

    async def complete(request):
        body = await request.json()
        sent.append(body)
        # An accidental subsequent mathematical draw would be accepted.
        tag = first if len(sent) == 1 else "<verdict>correct</verdict>"
        ids = tok.encode(f"judge derivation</think>{tag}<|im_end|>", add_special_tokens=False)
        return web.json_response(
            {
                "id": "cmpl-1",
                "model": QWEN_MODEL,
                "object": "text_completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "text": "ignored in favor of physical IDs",
                        "finish_reason": finish if len(sent) == 1 else "stop",
                        "token_ids": ids,
                        "prompt_token_ids": body["prompt"],
                    }
                ],
            }
        )

    app = web.Application()
    app.router.add_post("/v1/completions", complete)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    frozen_port = site._server.sockets[0].getsockname()[1]
    settings = DuelRLSettings(
        protocol="proposer_first_duel",
        turn_budget=128,
        judge_output_tokens=96,
        inference_context=8192,
        qwen_context=8192,
        trainer_context=8192,
    )
    cfg = DuelRLTaskConfig(
        duel_rl=settings,
        model_snapshot=tok.name_or_path,
        judge_profile="proof_review",
        qwen_verdict_followup=False,
        qwen_output_tokens=96,
        frozen_judge_first_draw=True,
        qwen_url=f"http://127.0.0.1:{frozen_port}/v1",
        journal_dir=tmp_path,
        sol_reward_probability=0.0,
        sol_batch_proof_only=True,
        sol_mode="batch_only",
        sol_model="fixture-judge",
        sol_reasoning_effort="medium",
    )
    problem = "What is 1+1?"
    planned_game = bind_protocol(settings, tok, problem + SUFFIX, problem)
    planned_turns = []
    for node, (role, text) in enumerate(zip(settings.roles, ["Opening", "Objection", "Defense"], strict=True)):
        output = tok.encode(f"PRIVATE {text}</think>{text}<|im_end|>", add_special_tokens=False)
        planned_turns.append(Turn(role, [], output, planned_game.visible(output), node))
    exact_context = len(planned_game.render(judge_messages(cfg, planned_game, planned_turns))) + 96
    settings = settings.model_copy(update={"inference_context": exact_context, "qwen_context": exact_context})
    cfg = cfg.model_copy(update={"duel_rl": settings})
    identity = "dispatch:3"
    task = DuelRLTask
    env, data, ctx = native_run(tok, policy_port, tmp_path, cfg, None, identity)
    # The actor's seed/version salt are distinct from the J0 seed and frozen namespace.
    ctx = replace(
        ctx, sampling=ctx.sampling.model_copy(update={"top_p": 0.9, "cache_salt": "policy-v17", "min_p": 0.01})
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    try:
        async with env.serving():
            episode = await env.run_episode(task(data, cfg), ctx)
            replayed = await env.run_episode(task(data, cfg), ctx)
        assert episode.ok and replayed.ok, (episode.traces[0].errors, replayed.traces[0].errors)
    finally:
        await runner.cleanup()

    trace = episode.traces[0]
    for current in (trace, replayed.traces[0]):
        spec = current.info["prime_rl_duel_rl"]
        assert spec["version"] == 2 and spec["resolved"] is (score is not None)
        assert spec["weak_score"] == current.metrics["proof_rl_score"] == score
        assert current.metrics["proof_qwen_attempted_samples"] == 1
        assert current.metrics["proof_qwen_verdict_followups"] == 0
        assert current.metrics["proof_qwen_resamples"] == 0
        assert current.metrics["proof_sol_pending"] == 1
    assert len(actor_calls[7]) == 3
    assert len(sent) == 1
    request = sent[0]
    game = bind_protocol(settings, tok, data.prompt, data.problem)
    turns = [Turn(**turn) for turn in trace.info["duel_rl_transcript"]]
    expected_messages = judge_messages(cfg, game, turns)
    assert request["prompt"] == game.render(expected_messages)
    assert all(text in expected_messages[1]["content"] for text in ("Opening", "Objection", "Defense"))
    assert "PRIVATE" not in str(expected_messages)
    assert request["max_tokens"] == 96
    assert len(request["prompt"]) + request["max_tokens"] == exact_context
    assert request["seed"] == judge_slot_seed(identity, 0)
    assert request["stop_token_ids"] == game.renderer.get_stop_token_ids()
    assert request["return_token_ids"] is True
    assert request["temperature"] == 1 and request["top_p"] == 0.9 and request["min_p"] == 0.01
    assert "cache_salt" not in request

    path = tmp_path / hashlib.sha256(identity.encode()).hexdigest()
    saved = json.loads((path / "qwen" / "input.json").read_bytes())
    assert saved["request"]["prompt"] == request["prompt"]
    assert saved["messages"] == expected_messages
    assert (path / "qwen" / "sample-0-attempt-0-outcome.json").exists()
    assert len(list((path / "qwen").glob("*intent.json"))) == 1
    ticket = json.loads((path / "sol" / "ticket.json").read_bytes())
    proof_request = ticket["request"]
    assert ticket["batch_only"] is True and ticket["completed_only"] is True
    assert ticket["api_failure_zero"] is False
    assert proof_request["model"] == "fixture-judge" and proof_request["reasoning"] == {"effort": "medium"}
    assert proof_request["prompt_cache_options"] == {"mode": "explicit"} and proof_request["store"] is False
    assert proof_request["input"][1]["content"] == proof_payload(data.problem, "Opening")
    assert "debate" not in proof_request["input"][0]["content"].lower()
    assert (tmp_path / "sol-batch" / "pending" / f"{ticket['key']}.json").exists()

    archive = tmp_path / "episode.json.gz"
    with gzip.open(archive, "wt") as handle:
        handle.write(episode.model_dump_json())
    report = audit_episode(archive, tok, journals=tmp_path)
    assert report["judge_inputs"]["qwen"]["score_in_trace"] == score
    assert report["judge_inputs"]["sol"]["authored_reasoning_effort"] == "medium"

    # A changed stochastic recipe under the same dispatch identity must fail closed.
    _, frozen, _ = judges(cfg.model_dump_json())
    frozen.client = AsyncMock()
    with pytest.raises(ValueError, match="Conflicting immutable observer record"):
        await frozen.judge(identity, game, expected_messages, request["prompt"], {"temperature": 0.8})


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed_unsent", [True, False])
async def test_frozen_retry_requires_confirmed_unsent(tmp_path, native_tokenizer, confirmed_unsent):
    tok = native_tokenizer
    cfg = DuelRLTaskConfig(journal_dir=tmp_path, judge_profile="proof_review", model_snapshot=tok.name_or_path)
    game = bind_protocol(cfg.duel_rl, tok, "problem" + SUFFIX, "problem")
    request = Request("POST", "http://localhost/v1/completions")
    connect_error = APIConnectionError(request=request)
    connect_error.__cause__ = ConnectError("failed to connect", request=request)
    failure = connect_error if confirmed_unsent else asyncio.CancelledError()
    create = AsyncMock(side_effect=[failure, APIConnectionError(request=request)])
    client = SimpleNamespace(completions=SimpleNamespace(create=create))
    frozen = FrozenDuelJudge(cfg, tok, client)
    messages, prefix = frozen.input(game, [])
    if not confirmed_unsent:
        with pytest.raises(asyncio.CancelledError):
            await frozen.judge("id", game, messages, prefix, {})
    result = await frozen.judge("id", game, messages, prefix, {})
    assert result["status"] == "transport_exhausted" and result["score"] is None
    assert await frozen.judge("id", game, messages, prefix, {}) == result
    assert frozen.verify("id", game, messages, prefix, {}) == result
    assert create.await_count == (2 if confirmed_unsent else 1)
    if confirmed_unsent:
        assert create.await_args_list[0] == create.await_args_list[1]
    else:
        assert result["error"] == "unfinished_intent"


@pytest.mark.asyncio
@pytest.mark.parametrize("overflow", ["qwen", "trainer"])
async def test_blind_observer_enqueues_without_weak_grade(tmp_path, native_tokenizer, native_endpoint, overflow):
    tok = native_tokenizer
    actor_calls, port = native_endpoint
    problem = "What is 1+1?"
    settings = DuelRLSettings(
        protocol="proposer_first_duel",
        turn_budget=128,
        judge_output_tokens=96,
        inference_context=600 if overflow == "qwen" else 8192,
        qwen_context=600 if overflow == "qwen" else 8192,
        trainer_context=8192,
    )
    if overflow == "trainer":
        game = bind_protocol(settings, tok, problem + SUFFIX, problem)
        settings = settings.model_copy(update={"trainer_context": len(game.base) + settings.turn_budget})
    cfg = DuelRLTaskConfig(
        duel_rl=settings,
        model_snapshot=tok.name_or_path,
        judge_profile="proof_review",
        qwen_verdict_followup=False,
        qwen_output_tokens=96,
        frozen_judge_first_draw=True,
        journal_dir=tmp_path,
        sol_reward_probability=0.0,
        sol_batch_proof_only=True,
        sol_mode="batch_only",
    )
    identity = "dispatch:overflow"
    env, data, ctx = native_run(tok, port, tmp_path, cfg, None, identity)
    async with env.serving():
        episode = await env.run_episode(DuelRLTask(data, cfg), ctx)
    trace = episode.traces[0]
    assert episode.ok, trace.errors
    assert len(actor_calls[7]) == (3 if overflow == "qwen" else 1)
    assert not trace.info["prime_rl_duel_rl"]["resolved"]
    assert trace.metrics["proof_sol_pending"] == 1 and trace.metrics["proof_rl_score"] is None
    assert trace.metrics["proof_qwen_score"] is None
    assert trace.info["prime_rl_duel_rl"].get("judge_input_overflow" if overflow == "qwen" else "overflow") == overflow
    key = hashlib.sha256(identity.encode()).hexdigest()
    path = tmp_path / key
    assert not (path / "qwen").exists()
    assert not (path / "sol" / "excluded.json").exists()
    pending = json.loads((tmp_path / "sol-batch" / "pending" / f"{key}.json").read_bytes())
    assert pending["request"]["input"][1]["content"] == proof_payload(data.problem, "Opening")
