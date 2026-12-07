"""Exercise the resolved native SDK transport without generating policy samples."""

import httpx
import pytest
from aiohttp import web
from nemotron_duel_rl.make_config import candidate
from nemotron_duel_rl.protocol import DuelRLSettings
from openai import APIConnectionError
from verifiers.v1.clients.base import build_async_openai

from prime_rl.configs.rl import RLConfig
from prime_rl.utils.client import setup_clients


@pytest.mark.asyncio
@pytest.mark.parametrize("adversary_turns", [0, 1])
async def test_native_connections_and_no_ambiguous_generation_retry(adversary_turns):
    received = []

    async def handle(request):
        body = await request.json()
        received.append((request.transport, request.headers.get("Connection"), body))
        if body.get("disconnect_after_accept"):
            request.transport.close()
            return web.Response(status=500)
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/inference/v1/generate", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    raw = candidate(
        "/model",
        "/data",
        "/journal",
        "/output",
        qwen_url="http://judge/v1",
        settings=DuelRLSettings(adversary_turns=adversary_turns),
    )
    config = RLConfig.model_validate(raw)
    config.orchestrator.model.client.base_url = [url + "/v1"]
    (native,) = setup_clients(config.orchestrator.model.client, "renderer", config.orchestrator.renderer, "/model")
    bodies = [
        {"token_ids": [11, 22], "sampling_params": {"max_tokens": 65536}},
        {"token_ids": [11, 22, 33], "sampling_params": {"max_tokens": 65536}},
        {"disconnect_after_accept": True},
    ]
    try:
        async with build_async_openai(native) as client:
            for body in bodies[:2]:
                response = await client.post(url + "/inference/v1/generate", cast_to=httpx.Response, body=body)
                assert response.json() == {"ok": True}
            with pytest.raises(APIConnectionError):
                await client.post(url + "/inference/v1/generate", cast_to=httpx.Response, body=bodies[2])
        assert [r[2] for r in received] == bodies  # No repeat after ambiguous acceptance.
        assert (received[0][0] is received[1][0]) is (adversary_turns == 0)
        if adversary_turns:
            assert [r[1] for r in received] == ["close", "close", "close"]
    finally:
        await runner.cleanup()
