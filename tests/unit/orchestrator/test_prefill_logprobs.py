import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI, InternalServerError

from prime_rl.configs.algorithm import FrozenModelConfig
from prime_rl.utils.client import (
    FrozenRouteError,
    FrozenRouteGuard,
    StaticInferencePool,
    client_identity,
    prefill_logprobs,
)
from tests.elastic.test_policy_pool import serving  # noqa: F401


class _FakeOpenAIClient:
    """Stand-in for ``AsyncOpenAI`` that captures the sole ``.post()`` call and
    returns a synthesized ``httpx.Response`` so ``cast_to=httpx.Response`` is
    handed back verbatim, mirroring the real SDK's short-circuit at
    ``AsyncAPIClient._process_response``."""

    def __init__(self, payload: dict):
        # Match what AsyncOpenAI exposes — prefill_logprobs reads ``str(openai.base_url)``.
        self.base_url = "http://fake-host:8000/v1"
        self.timeout = httpx.Timeout(10)
        self._payload = payload
        self.calls: list[dict] = []

    async def post(self, url, *, cast_to, body):
        self.calls.append({"url": url, "cast_to": cast_to, "body": body})
        request = httpx.Request("POST", url, json=body)
        return httpx.Response(
            status_code=200,
            content=json.dumps(self._payload).encode(),
            request=request,
        )


def test_scoring_request_fits_installed_vllm_token_route():
    protocol = pytest.importorskip("vllm.entrypoints.scale_out.token_in_token_out.protocol")
    client = _FakeOpenAIClient({"prompt_logprobs": [None]})
    assert asyncio.run(prefill_logprobs(client, "policy", [42])) == [0.0]
    request = protocol.GenerateRequest.model_validate(client.calls[0]["body"])
    assert request.return_token_ids is True and request.token_ids == [42]


def test_ordinary_teacher_keeps_sdk_transport_deadline():
    async def run():
        async def respond(request):
            await asyncio.sleep(0.02)  # The SDK owns the transport deadline on an ordinary endpoint.
            return httpx.Response(200, json={"prompt_logprobs": [None]})

        http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        async with AsyncOpenAI(
            api_key="EMPTY", base_url="http://teacher/v1", http_client=http, timeout=0.001
        ) as client:
            assert await prefill_logprobs(client, "model", [42]) == [0.0]

    asyncio.run(run())


@pytest.mark.parametrize("echo", [False, True])
def test_prefill_logprobs_uses_inference_generate(echo):
    async def _run():
        fake_openai = _FakeOpenAIClient(
            {
                "request_id": "gen-test",
                "choices": [],
                **({"prompt_token_ids": [1, 2, 3]} if echo else {}),
                # Upstream wire shape: list[dict[token_id, Logprob] | None]
                "prompt_logprobs": [
                    None,
                    {"11": {"logprob": -0.1}, "2": {"logprob": -0.7}},
                    {"3": {"logprob": -0.3}},
                ],
                "kv_transfer_params": None,
            }
        )
        result = await prefill_logprobs(fake_openai, "ref-model", [1, 2, 3])

        assert result == [0.0, -0.7, -0.3]
        assert fake_openai.calls == [
            {
                "url": "http://fake-host:8000/inference/v1/generate",
                "cast_to": httpx.Response,
                "body": {
                    "model": "ref-model",
                    "token_ids": [1, 2, 3],
                    "return_token_ids": True,
                    "sampling_params": {
                        "max_tokens": 1,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "prompt_logprobs": 1,
                    },
                },
            }
        ]

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (None, "one prompt logprob row per token"),
        ([None], "one prompt logprob row per token"),
        ([{"1": {"logprob": -0.4}}, {"2": {"logprob": -0.7}}], "leading token"),
        ([None, {"11": {"logprob": -0.1}}], "missing logprob for token 2 at position 1"),
        ([None, None], "missing logprob for token 2 at position 1"),
    ],
)
def test_prefill_logprobs_rejects_missing_or_misaligned_scores(rows, message):
    client = _FakeOpenAIClient(
        {"request_id": "gen-test", "choices": [], "prompt_token_ids": [1, 2], "prompt_logprobs": rows}
    )

    with pytest.raises(ValueError, match=message):
        asyncio.run(prefill_logprobs(client, "ref-model", [1, 2]))


def test_prefill_rejects_changed_prompt_even_if_the_requested_token_is_in_top_k():
    client = _FakeOpenAIClient(
        {
            "prompt_token_ids": [1, 91],
            "prompt_logprobs": [None, {"91": {"logprob": -1.0}, "2": {"logprob": -3.0}}],
        }
    )
    with pytest.raises(ValueError, match="exact submitted prompt"):
        asyncio.run(prefill_logprobs(client, "model", [1, 2]))


@pytest.mark.parametrize("sdk_retries,transient", [(2, "policy_updating"), (0, "policy_unavailable")])
def test_real_sdk_retries_the_entire_prompt_after_a_policy_update(sdk_retries, transient):
    async def scenario():
        attempts = []

        def handle(request):
            attempts.append(json.loads(request.content))
            if len(attempts) == 1:
                return httpx.Response(503, json={"error": {"type": transient}}, headers={"retry-after-ms": "1"})
            return httpx.Response(
                200,
                json={
                    "prompt_token_ids": [1, 2],
                    "prompt_logprobs": [None, {"91": {"logprob": -0.1}, "2": {"logprob": -3.0}}],
                },
            )

        http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        async with AsyncOpenAI(
            api_key="EMPTY", base_url="http://worker/v1", http_client=http, max_retries=sdk_retries
        ) as client:
            assert await prefill_logprobs(client, "model", [1, 2]) == [0.0, -3.0]
        assert len(attempts) == 2 and attempts[0] == attempts[1]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "error_type,expected", [("policy_updating", TimeoutError), ("replica_failed", InternalServerError)]
)
def test_score_deadline_and_permanent_failure(error_type, expected):
    async def scenario():
        calls = []

        def handle(request):
            calls.append(request.url)
            return httpx.Response(503, json={"error": {"type": error_type}}, headers={"x-should-retry": "false"})

        http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        async with AsyncOpenAI(api_key="EMPTY", base_url="http://worker/v1", http_client=http, timeout=0.05) as client:
            with pytest.raises(expected):
                await prefill_logprobs(client, "model", [1, 2])
        assert len(calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("claim,sdk_retries", [("other", 1), ("transient", 1), ("persistent", 1), ("persistent", 0)])
def test_frozen_score_across_owned_policy_membership(serving, claim, sdk_retries):  # noqa: F811
    async def scenario():
        # Reconcile real pool membership while the SDK sends (and possibly replays) the same prompt.
        s, policy = serving, serving.pool
        s.request([s.member("policy")])
        await policy.reconcile()
        cfg = FrozenModelConfig(name="model", base_url=["http://teacher/v1"])
        teacher = StaticInferencePool(cfg, "model")
        teacher.frozen_route_guard = FrozenRouteGuard("model", policy)
        joining = "other" if claim == "other" else "teacher"
        calls = 0

        async def handle(request):
            nonlocal calls
            calls += 1
            assert json.loads(request.content)["token_ids"] == [7, 8]
            if calls == 1:
                s.request([s.member("policy"), s.member(joining, "prepared")], revision=1)
                await policy.reconcile()
                return httpx.Response(503, json={"error": {"type": "policy_updating"}}, headers={"retry-after-ms": "1"})
            if calls == 2 and claim != "persistent":
                s.request([s.member("policy")], revision=2)
                await policy.reconcile()
                assert joining not in policy.endpoints
            return httpx.Response(200, json={"prompt_logprobs": [None, {"8": {"logprob": -float(calls)}}]})

        http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        client = teacher.train_clients[0]
        teacher._scorer._clients[client_identity(client)] = AsyncOpenAI(
            api_key="test", base_url=client.base_url, http_client=http, max_retries=sdk_retries
        )
        try:
            if claim == "persistent":
                with pytest.raises(FrozenRouteError, match="shares a mutable"):
                    await teacher.score([7, 8])
                assert calls == 1 + sdk_retries
            else:
                expected = 2 if claim == "other" else 3
                assert await teacher.score([7, 8]) == [0.0, -float(expected)]
                assert calls == expected
            assert not policy.frozen_route_claims.watchers
        finally:
            await teacher.stop()

    asyncio.run(scenario())
