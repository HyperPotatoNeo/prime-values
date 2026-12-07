"""Count real judge inputs without changing generation or reward semantics."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from nemotron_duel_rl.capacity import (
    JudgeCountError,
    admitted_judge_input_sizes,
    capacity_reason,
    judge_input_sizes,
)
from nemotron_duel_rl.protocol import DuelRLSettings
from nemotron_rl.rubrics import legacy_payload
from openai import APIConnectionError, AsyncOpenAI, BadRequestError
from transformers import BatchEncoding


class FakeJudge(SimpleNamespace):
    render_payload = staticmethod(legacy_payload)


class Tokenizer:
    def __init__(self, mapping=True):
        self.mapping = mapping

    def apply_chat_template(self, *args, **kwargs):
        ids = [1] * 8
        return BatchEncoding(dict(input_ids=ids, attention_mask=[1] * 8)) if self.mapping else ids


def counter(tmp_path, side_effect=None, count=30):
    return FakeJudge(
        root=tmp_path,
        model="fixture-judge",
        rubric="rubric",
        semaphore=asyncio.Semaphore(2),
        client=SimpleNamespace(
            post=AsyncMock(side_effect=side_effect, return_value=httpx.Response(200, json={"input_tokens": count}))
        ),
    )


def settings():
    return DuelRLSettings(
        turn_budget=16,
        inference_context=128,
        trainer_context=128,
        qwen_context=100,
        sol_context=100,
        judge_output_tokens=20,
    )


@pytest.mark.parametrize("mapping", [False, True])
def test_qwen_count_is_ids_not_batchencoding_fields(mapping):
    size = judge_input_sizes(Tokenizer(mapping), FakeJudge(rubric="q"), FakeJudge(rubric="s"), "p", [], settings())
    assert size["qwen"] == 8


def test_native_tokenizer_count_matches_rendered_prompt(native_tokenizer):
    q = FakeJudge(rubric="qwen rubric")
    s = FakeJudge(rubric="sol rubric")
    sizes = judge_input_sizes(native_tokenizer, q, s, "a problem", [], settings())
    from nemotron_duel_rl.protocol import PROTOCOLS

    payload = json.dumps(
        dict(problem="a problem", submitted_final=PROTOCOLS[settings().protocol].transcript(native_tokenizer, [])),
        ensure_ascii=False,
    )
    messages = [dict(role="system", content=q.rubric), dict(role="user", content=payload)]
    prompt = native_tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=True, add_generation_prompt=True
    )
    assert sizes["qwen"] == len(native_tokenizer.encode(prompt, add_special_tokens=False))
    assert sizes["qwen"] > 2


@pytest.mark.parametrize(
    "before_turn,exact,reason", [(False, 80, None), (False, 81, "sol"), (True, 60, None), (True, 61, "sol")]
)
def test_exact_fallback_respects_boundaries_and_output_reserve(tmp_path, before_turn, exact, reason):
    sol = counter(tmp_path, count=exact)
    size = asyncio.run(
        admitted_judge_input_sizes(
            Tokenizer(), FakeJudge(rubric="q"), sol, "p", [], settings(), "ep", before_turn=before_turn
        )
    )
    assert size["sol_exact"] and size["sol"] == exact
    assert capacity_reason(settings(), 1, size, before_turn=before_turn) == reason


@pytest.mark.parametrize("before_turn", [False, True])
def test_disabled_evaluator_never_counts_or_limits_qwen_only_episodes(before_turn):
    # A Sol context this small would stop every episode if Sol were configured.
    cfg = settings().model_copy(update={"sol_context": 1})
    sizes = asyncio.run(
        admitted_judge_input_sizes(
            Tokenizer(), FakeJudge(rubric="q"), None, "p", [], cfg, "ep", before_turn=before_turn
        )
    )
    assert sizes == {"qwen": 8}  # No byte bound, exact count, or count journal.
    assert capacity_reason(cfg, 1, sizes, before_turn=before_turn) is None
    assert capacity_reason(cfg, 1, {**sizes, "sol": 8}, before_turn=before_turn) == "sol"
    assert capacity_reason(cfg, 1, {"qwen": 100}, before_turn=before_turn) == "qwen"  # Qwen still limits.


@pytest.mark.parametrize("before_turn", [False, True])
def test_separate_sol_output_cap_limits_only_sol(before_turn):
    cfg = settings().model_copy(update={"sol_output_tokens": 30})
    reserve = 20 if before_turn else 0  # ceil(16 * 1.25)
    sol_fit, qwen_fit = 100 - 30 - reserve, 100 - 20 - reserve
    assert capacity_reason(cfg, 1, {"qwen": qwen_fit, "sol": sol_fit}, before_turn=before_turn) is None
    assert capacity_reason(cfg, 1, {"qwen": qwen_fit, "sol": sol_fit + 1}, before_turn=before_turn) == "sol"
    assert capacity_reason(cfg, 1, {"qwen": qwen_fit + 1, "sol": sol_fit}, before_turn=before_turn) == "qwen"
    # off and batch_only pass no Sol size, so the larger Sol cap never stops or excludes an episode.
    tiny = cfg.model_copy(update={"sol_context": 1})
    sizes = asyncio.run(
        admitted_judge_input_sizes(
            Tokenizer(), FakeJudge(rubric="q"), None, "p", [], tiny, "ep", before_turn=before_turn
        )
    )
    assert sizes == {"qwen": 8}
    assert capacity_reason(tiny, 1, sizes, before_turn=before_turn) is None


def test_sync_admission_counts_when_only_the_sol_cap_overflows_the_byte_bound(tmp_path):
    bound = judge_input_sizes(Tokenizer(), FakeJudge(rubric="q"), counter(tmp_path), "p", [], settings())["sol"]
    shared = settings().model_copy(update={"sol_context": bound + 25})
    split = shared.model_copy(update={"sol_output_tokens": 30})
    for cfg, exact in ((shared, False), (split, True)):
        sol = counter(tmp_path / str(exact), count=bound - 10)
        size = asyncio.run(
            admitted_judge_input_sizes(Tokenizer(), FakeJudge(rubric="q"), sol, "p", [], cfg, "ep", before_turn=False)
        )
        assert size["sol_exact"] is exact and sol.client.post.call_count == int(exact)
        assert capacity_reason(cfg, 0, size, before_turn=False) is None


def test_fast_fit_never_calls_counter(tmp_path):
    sol = counter(tmp_path)
    cfg = settings().model_copy(update={"sol_context": 100000})
    size = asyncio.run(
        admitted_judge_input_sizes(Tokenizer(), FakeJudge(rubric="q"), sol, "p", [], cfg, "ep", before_turn=False)
    )
    assert not size["sol_exact"]
    sol.client.post.assert_not_called()


def test_cache_identity_replay_and_sibling_isolation(tmp_path):
    sol = counter(tmp_path)
    q = FakeJudge(rubric="q")

    async def run():
        args = (Tokenizer(), q, sol, "p", [], settings())
        first = await admitted_judge_input_sizes(*args, "ep", before_turn=False)
        assert await admitted_judge_input_sizes(*args, "ep", before_turn=True) == first
        assert sol.client.post.call_count == 1
        await asyncio.gather(*(admitted_judge_input_sizes(*args, f"sibling-{i}", before_turn=False) for i in range(8)))
        sol.rubric = "different rubric"
        await admitted_judge_input_sizes(*args, "ep", before_turn=False)

    asyncio.run(run())
    assert sol.client.post.call_count == 10
    assert len(list(tmp_path.glob("*/input-counts/*/result.json"))) == 10
    request = sol.client.post.call_args.kwargs["body"]
    assert request["model"] == sol.model
    assert request["input"][0] == dict(role="system", content=sol.rubric)
    assert json.loads(request["input"][1]["content"])["problem"] == "p"


@pytest.mark.parametrize("permanent,attempts", [(False, 3), (True, 1)])
def test_count_errors_are_not_overflow_and_replay_is_bounded(tmp_path, permanent, attempts):
    req = httpx.Request("POST", "https://example.invalid/responses/input_tokens")
    error = (
        BadRequestError("bad", response=httpx.Response(400, request=req), body={})
        if permanent
        else APIConnectionError(request=req)
    )
    sol = counter(tmp_path, side_effect=error)

    async def run():
        with patch("nemotron_duel_rl.capacity.asyncio.sleep", new=AsyncMock()):
            for _ in range(2):
                with pytest.raises(JudgeCountError, match="capacity is unknown"):
                    await admitted_judge_input_sizes(
                        Tokenizer(), FakeJudge(rubric="q"), sol, "p", [], settings(), "ep", before_turn=False
                    )

    asyncio.run(run())
    assert sol.client.post.call_count == attempts
    assert not list(tmp_path.glob("*/input-counts/*/result.json"))


def test_count_through_native_sdk_and_http_transport(tmp_path):
    requests = []

    def serve(request):
        requests.append(request)
        assert request.url.path == "/v1/responses/input_tokens"
        assert request.extensions["timeout"]["read"] == 60.0
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 75})

    async def run():
        sol = counter(tmp_path)
        async with AsyncOpenAI(
            api_key="test",
            base_url="http://fake/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(serve)),
        ) as client:
            sol.client = client
            sizes = await admitted_judge_input_sizes(
                Tokenizer(), FakeJudge(rubric="q"), sol, "p", [], settings(), "ep", before_turn=False
            )
            assert sizes == {"qwen": 8, "sol": 75, "sol_exact": True}

    asyncio.run(run())
    assert len(requests) == 1
    assert json.loads(requests[0].content)["model"] == "fixture-judge"


def test_counter_programming_error_is_not_hidden_as_service_failure(tmp_path):
    sol = counter(tmp_path, side_effect=TypeError("incompatible SDK call"))
    with pytest.raises(TypeError, match="incompatible SDK call"):
        asyncio.run(
            admitted_judge_input_sizes(
                Tokenizer(), FakeJudge(rubric="q"), sol, "p", [], settings(), "ep", before_turn=False
            )
        )
    assert sol.client.post.call_count == 1
