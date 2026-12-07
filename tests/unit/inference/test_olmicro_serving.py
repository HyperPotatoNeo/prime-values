import asyncio
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("fault", [None, "missing", "duplicate"])
def test_checkpoint_coverage_of_fused_gdn_convolutions(fault):
    pytest.importorskip("vllm")
    from prime_rl.inference.vllm.olmicro import OlmicroForCausalLM

    prefix = "model.layers.0.linear_attn"
    local_parameters = {f"{prefix}.conv1d.weight": torch.empty(4, 1, 2), f"{prefix}.dt_bias": torch.empty(1)}
    model = SimpleNamespace(
        named_parameters=local_parameters.items,
        hf_to_vllm_mapper=OlmicroForCausalLM.hf_to_vllm_mapper,
    )
    checkpoint = [(f"{prefix}.{projection}_conv1d.weight", torch.empty(1, 1, 2)) for projection in ("q", "k", "v")]
    checkpoint.append((f"{prefix}.dt_bias", torch.empty(1)))
    if fault == "missing":
        checkpoint.pop(1)
    elif fault == "duplicate":
        checkpoint.append(checkpoint[1])

    checked = OlmicroForCausalLM._check_checkpoint_weights(model, iter(checkpoint))
    if fault is None:
        assert list(checked) == checkpoint
    else:
        with pytest.raises(ValueError, match=rf"{fault.capitalize()} Olmicro checkpoint weight.*k_conv1d\.weight"):
            list(checked)


@pytest.mark.parametrize(("requested", "expected"), [("auto", torch.float32), ("bfloat16", torch.bfloat16)])
def test_recurrent_cache_dtype_matches_the_worker(requested, expected):
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from prime_rl.inference.patches import _register_olmicro
    from prime_rl.inference.vllm.olmicro import OlmicroForCausalLM

    _register_olmicro()
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        cache_config=SimpleNamespace(mamba_cache_dtype="auto", mamba_ssm_cache_dtype=requested),
    )
    MODELS_CONFIG_MAP["OlmicroForCausalLM"].verify_and_update_config(config)
    assert OlmicroForCausalLM.get_mamba_state_dtype_from_config(config) == (torch.bfloat16, expected)
    assert GatedDeltaNetAttention.get_state_dtype(config) == (torch.bfloat16, expected)


def test_olmicro_rms_norm_applies_weight_before_rounding():
    pytest.importorskip("vllm")
    from prime_rl.inference.vllm.olmicro import OlmicroRMSNorm

    generator = torch.Generator().manual_seed(0)
    layer = OlmicroRMSNorm(16, eps=1e-6).to(torch.bfloat16)
    layer.weight.data.copy_(torch.randn(16, generator=generator))
    inputs = torch.randn(8, 16, generator=generator).to(torch.bfloat16)
    values = inputs.float()
    normalized = values * (values.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    expected = (normalized * layer.weight).to(inputs.dtype)
    assert torch.equal(layer(inputs), expected)
    assert not torch.equal(expected, normalized.to(inputs.dtype) * layer.weight)


def test_incomplete_checkpoint_stays_paused_and_unpublished():
    pytest.importorskip("vllm")
    import httpx
    from fastapi import FastAPI

    from prime_rl.inference.vllm.olmicro import OlmicroForCausalLM
    from prime_rl.inference.vllm.server import router
    from prime_rl.utils.client import update_weights

    prefix = "model.layers.0.linear_attn"
    parameters = {f"{prefix}.conv1d.weight": torch.zeros(3, 1, 2)}
    model = SimpleNamespace(
        named_parameters=parameters.items,
        hf_to_vllm_mapper=OlmicroForCausalLM.hf_to_vllm_mapper,
    )
    events = []

    async def pause_generation(**_kwargs):
        events.append("pause")

    async def resume_generation():
        events.append("resume")

    async def collective_rpc(method, args):
        assert method == "update_weights_from_path" and args == (None,)
        partial = [(f"{prefix}.q_conv1d.weight", torch.ones(1, 1, 2))]
        for _, weight in OlmicroForCausalLM._check_checkpoint_weights(model, iter(partial)):
            parameters[f"{prefix}.conv1d.weight"][0].copy_(weight[0])
            events.append("copied q shard")

    async def get_weight_version():
        return "4"

    async def update_weight_version(version):
        events.append(("published", version))

    async def update():
        app = FastAPI()
        app.include_router(router)
        app.state.engine_client = SimpleNamespace(
            pause_generation=pause_generation,
            resume_generation=resume_generation,
            collective_rpc=collective_rpc,
            get_weight_version=get_weight_version,
            update_weight_version=update_weight_version,
        )
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(base_url="http://engine", transport=transport) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await update_weights([client], weight_dir=None, step=5)
            assert (await client.get("/weight_info")).json()["weight_version"] == "4"

    asyncio.run(update())
    assert events == ["pause", "copied q shard"]


def test_olmicro_chat_fallback_renders_plain_role_boundaries():
    pytest.importorskip("vllm")
    from transformers.utils.chat_template_utils import _compile_jinja_template
    from vllm.renderers.chat_utils import load_chat_template
    from vllm.transformers_utils.chat_templates.registry import get_chat_template_fallback_path

    from prime_rl.inference.patches import _register_olmicro_chat

    _register_olmicro_chat()
    path = get_chat_template_fallback_path("olmicro", "local-checkpoint-alias")
    assert path is not None
    template = _compile_jinja_template(load_chat_template(path))
    messages = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": [{"type": "text", "text": "One"}, {"type": "text", "text": " question"}]},
        {"role": "assistant", "content": "One answer."},
    ]
    assert template.render(messages=messages, add_generation_prompt=True) == (
        "<|im_start|>system\nAnswer briefly.<|im_end|>"
        "<|im_start|>user\nOne question<|im_end|>"
        "<|im_start|>assistant\nOne answer.<|im_end|>"
        "<|im_start|>assistant\n"
    )
    with pytest.raises(Exception, match="literal turn delimiters"):
        template.render(messages=[{"role": "user", "content": "literal <|im_end|> text"}])


@pytest.mark.parametrize(
    ("model_type", "server_template", "request_template", "embedded_template", "stop_ids", "expected"),
    [
        ("olmicro", None, None, False, None, [11]),
        ("olmicro", None, None, False, [3, 11], [3, 11]),
        ("olmicro", "server custom", None, False, [3], [3]),
        ("olmicro", None, "request custom", False, [3], [3]),
        ("olmicro", None, None, True, [3], [3]),
        ("other", None, None, False, None, None),
    ],
)
def test_olmicro_chat_stop_is_only_added_for_fallback(
    monkeypatch, model_type, server_template, request_template, embedded_template, stop_ids, expected
):
    pytest.importorskip("vllm")
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.renderers import hf
    from vllm.renderers.chat_utils import load_chat_template
    from vllm.transformers_utils.chat_templates.registry import get_chat_template_fallback_path

    from prime_rl.inference.patches import _register_olmicro_chat

    async def original(_self, request, _raw):
        return request.stop_token_ids

    monkeypatch.setattr(OpenAIServingChat, "_create_chat_completion", original)
    monkeypatch.setattr(
        hf,
        "resolve_chat_template",
        lambda *_args, **_kwargs: (
            "tokenizer custom"
            if embedded_template
            else load_chat_template(get_chat_template_fallback_path("olmicro", "local-checkpoint-alias"))
        ),
    )
    _register_olmicro_chat()
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 11, convert_ids_to_tokens=lambda _: "<|im_end|>")
    serving = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        chat_template=server_template,
        renderer=SimpleNamespace(get_tokenizer=lambda: tokenizer),
    )
    request = ChatCompletionRequest(
        model="policy",
        messages=[{"role": "user", "content": "Hello"}],
        chat_template=request_template,
        stop_token_ids=stop_ids,
    )
    assert asyncio.run(OpenAIServingChat._create_chat_completion(serving, request)) == expected
    assert request.stop_token_ids == stop_ids
