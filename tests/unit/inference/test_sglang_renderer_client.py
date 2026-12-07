"""Exercise the Nemotron proof runner's generation client and renderer against the in-process engine API."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest


def test_renderer_client_text_rollout_through_the_in_process_engine_api(tmp_path):
    from openai import AsyncOpenAI
    from renderers.client import generate
    from renderers.configs import Qwen35RendererConfig
    from renderers.qwen35 import Qwen35Renderer
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from prime_rl.inference.sglang.server import Settings, create_app
    from prime_rl.utils.client import check_health

    special = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    vocab = {word: i for i, word in enumerate([*special, "proof", "holds", "true"])}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")), unk_token="<unk>"
    )
    renderer = Qwen35Renderer(tokenizer, Qwen35RendererConfig(enable_thinking=True))
    sampled = [vocab["holds"], vocab["true"], vocab["<|im_end|>"]]
    native_bodies = []
    health_checks = []

    async def native_probe():
        health_checks.append(True)
        return len(health_checks) > 1

    async def native_generate(body):
        native_bodies.append(body)
        rows = [[-0.1 * (i + 1), token, None] for i, token in enumerate(sampled)]
        meta = {
            "id": body["rid"],
            "finish_reason": {"type": "stop", "matched": sampled[-1]},
            "prompt_tokens": len(body["input_ids"]),
            "completion_tokens": len(sampled),
            "weight_version": "default",
            "weight_versions": [{"version": "default", "start": 0, "end": len(sampled)}],
        }
        if body["return_logprob"]:
            meta["output_token_logprobs"] = rows
        if body.get("top_logprobs_num"):
            meta["output_top_logprobs"] = [[row] for row in rows]
        return {"text": "", "output_ids": sampled, "meta_info": meta}

    # The engine double is injected where the worker injects NativeRuntime: no loopback hop exists.
    settings = Settings(group_file=tmp_path / "group.json", tp_size=1, model="policy", api_key="front-secret")
    app = create_app(
        settings,
        native=SimpleNamespace(
            vocab_size=len(vocab), generate=native_generate, accepting=lambda: True, probe=native_probe
        ),
    )

    async def rollout():
        async with httpx.AsyncClient(
            base_url="http://policy", transport=httpx.ASGITransport(app=app), timeout=None
        ) as admin:
            await check_health([admin], interval=0, timeout=1)
        assert len(health_checks) == 2
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
        async with AsyncOpenAI(
            base_url="http://policy/v1", api_key="front-secret", http_client=http, max_retries=0
        ) as client:
            return await generate(
                client=client,
                renderer=renderer,
                model="policy",
                messages=[],
                prompt_ids=[vocab["proof"]],
                sampling_params=dict(
                    max_tokens=3, temperature=1, top_p=1, top_k=-1, min_p=0, seed=843, return_token_ids=True
                ),
                extra_headers={"X-Request-Id": "proof-client-test"},
            )

    result = asyncio.run(rollout())
    assert len(native_bodies) == 1
    assert native_bodies[0]["input_ids"] == [vocab["proof"]]
    assert native_bodies[0]["sampling_params"]["sampling_seed"] == 843
    assert result["completion_ids"] == sampled
    assert result["completion_logprobs"] == pytest.approx([-0.1, -0.2, -0.3])
