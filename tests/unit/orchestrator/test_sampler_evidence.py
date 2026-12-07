"""Accepted native requests keep their own evidence across overlapping calls and retries."""

import asyncio
import json

import httpx
import numpy as np
import pytest
import verifiers.v1 as vf
from openai import AsyncOpenAI
from renderers import client as renderer_client
from renderers.base import ParsedResponse, RenderedTokens
from verifiers.v1.clients.client import ModelContext
from verifiers.v1.clients.train import ElasticRendererPool, RendererSlot, TrainClient
from verifiers.v1.graph import PendingTurn
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.session import RolloutSession
from verifiers.v1.types import Response

from prime_rl.inference.sampler_head import pack_sampler_head
from prime_rl.orchestrator.sampler_evidence import TRACE_EVIDENCE, install_sampler_evidence_bridge
from prime_rl.orchestrator.sampler_targets import read_node_evidence
from prime_rl.utils.replay_files import replay_key


def test_native_interception_binds_the_accepted_response_for_concurrent_identical_token_sequences(monkeypatch):
    # Restore upstream functions after this enabled-worker test.
    monkeypatch.setattr(renderer_client, "parse_generate_response", renderer_client.parse_generate_response)
    monkeypatch.setattr(PendingTurn, "commit", PendingTurn.commit)
    install_sampler_evidence_bridge()

    class Renderer:
        def get_stop_token_ids(self):
            return [9]

        def render(self, messages, **kwargs):
            return RenderedTokens(token_ids=[4, 8], message_indices=[0, -1], message_roles=["user"])

        def parse_response(self, ids, **kwargs):
            return ParsedResponse(content="answer")

    slot = RendererSlot(Renderer())

    async def grow(pool):
        return slot

    monkeypatch.setattr(ElasticRendererPool, "grow", grow)

    async def run():
        seen = []
        arrived, release = asyncio.Event(), asyncio.Event()

        def engine(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "policy", "max_model_len": 128}]})
            body = json.loads(request.content)
            assert body["token_ids"] == [4, 8] and body["sampling_params"]["logprobs"] == 1
            index = len(seen)
            seen.append(body)
            return httpx.Response(
                200,
                json={
                    "request_id": f"physical-{index}",
                    "prompt_token_ids": [4, 8],
                    "choices": [
                        {
                            "index": 0,
                            "token_ids": [9],
                            "finish_reason": "stop",
                            "logprobs": {"content": [{"token": "token_id:9", "logprob": -2.0}]},
                            "sampler_head": pack_sampler_head(
                                np.array([[index]], dtype="<i4"), np.array([[-0.7]], dtype="<f4")
                            ),
                            "replay_key": replay_key("a" * 32, f"{index:032x}"),
                        }
                    ],
                },
            )

        async def delay_first(response: Response):
            if response.id == "physical-0":
                arrived.set()
                await release.wait()
            elif response.id == "physical-2":
                response.message.content = "rewritten by task"
                return response

        config = vf.TrainClientConfig(base_url="http://policy/v1")
        native = object.__new__(TrainClient)
        native.config = config
        native.client = AsyncOpenAI(
            base_url="http://policy/v1",
            api_key="test",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(engine)),
        )
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
            task=vf.TraceTask(type="fixture", data=vf.TaskData(idx=0, prompt="same")),
        )
        session = RolloutSession(
            ctx=ModelContext("policy", config, vf.SamplingConfig(temperature=0.7)),
            trace=trace,
            response_interceptors=[delay_first],
        )
        server = InterceptionServer()
        server.clients[config.model_dump_json()] = native
        async with native.client, server:
            async with server.acquire(session) as (base_url, secret, _):
                async with httpx.AsyncClient(base_url=base_url) as http:

                    async def call(key):
                        result = await http.post(
                            "/v1/chat/completions",
                            headers={"Authorization": f"Bearer {secret}", "Idempotency-Key": key},
                            json={"model": "policy", "messages": [{"role": "user", "content": "same"}]},
                        )
                        result.raise_for_status()
                        return result.json()["id"]

                    first = asyncio.create_task(call("one"))
                    try:
                        await asyncio.wait_for(arrived.wait(), timeout=4)
                        assert await call("two") == "physical-1"
                    finally:
                        release.set()
                    assert await first == "physical-0"
                    assert await call("one") == "physical-0"
                    with pytest.raises(httpx.HTTPStatusError) as error:
                        await call("rewritten")
                    assert error.value.response.status_code == 502
        assert len(seen) == len(trace.calls) == 3
        assert trace.calls[-1].node is None and trace.calls[-1].error is not None
        # Exercise a fresh validated wire model, including the node index and ID metadata.
        wire = vf.WireTrace.model_validate(trace.model_dump(mode="python"))
        accepted = wire.calls[:2]
        assert len(wire.info[TRACE_EVIDENCE]) == len(accepted)
        decoded = read_node_evidence(wire, width=1, replay=True)
        for index, call in zip((1, 0), accepted, strict=True):
            node = wire.nodes[call.node]
            assert node.token_ids == [8, 9] and node.mask == [False, True]
            assert wire.info[TRACE_EVIDENCE][str(call.node)]["request_id"] == f"physical-{index}"
            (head,), key = decoded[id(node)]
            assert key == replay_key("a" * 32, f"{index:032x}")
            assert head.start == 1 and np.frombuffer(head.ids, dtype="<i4").tolist() == [index]

    asyncio.run(run())
