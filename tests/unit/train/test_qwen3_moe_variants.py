import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from prime_rl.configs.trainer import ActivationCheckpointConfig, ModelConfig
from prime_rl.trainer.parallel_dims import resolve_ep
from prime_rl.trainer.qwen3_moe_variants import qwen3_moe_impl


def tiny(**settings):
    return Qwen3MoeConfig(
        vocab_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        **settings,
    )


@pytest.mark.parametrize(
    "settings,attn,expected,ep",
    [
        ({"use_sliding_window": True, "sliding_window": 2}, "auto", "custom", 4),
        ({"use_sliding_window": True, "sliding_window": 2}, "sdpa", "hf", 1),
        ({"attention_bias": True}, "sdpa", "custom", 4),
        ({"attention_dropout": 0.2}, "auto", "hf", 1),
        ({"hidden_act": "gelu"}, "sdpa", "hf", 1),
        ({"hidden_act": "gelu", "mlp_only_layers": [1], "decoder_sparse_step": 2}, "sdpa", "custom", 1),
        ({}, "eager", "hf", 1),
    ],
)
def test_implementation_and_ep_share_checkpoint_geometry(tmp_path, settings, attn, expected, ep):
    hf = tiny(**settings)
    hf.save_pretrained(tmp_path)
    request = ModelConfig(name=str(tmp_path), attn=attn)
    assert qwen3_moe_impl(hf, request, attn=attn) == expected
    resolve_ep(request, world_size=8)
    assert request.ep == ep
    restored = ModelConfig.model_validate_json(request.model_dump_json())
    assert qwen3_moe_impl(hf, restored, attn=attn) == expected


@pytest.mark.parametrize(
    "settings,overrides,reason",
    [
        ({"hidden_act": "gelu"}, {"impl": "custom"}, "routed expert activation"),
        ({"hidden_act": "gelu"}, {"ep": 2}, "routed expert activation"),
        ({"attention_dropout": 0.1}, {"attn": "flash_attention_3"}, "attention_dropout"),
        ({"attention_dropout": 0.1}, {"cp": 2, "cp_style": "ring"}, "attention_dropout"),
        ({"use_sliding_window": True}, {"impl": "hf", "cp": 2, "cp_style": "ring"}, "sliding-window"),
    ],
)
def test_incompatible_explicit_settings_fail(settings, overrides, reason):
    config = ModelConfig(**overrides)
    with pytest.raises(ValueError, match=reason):
        qwen3_moe_impl(tiny(**settings), config, attn=config.attn)


def test_get_model_auto_fallback_matches_hf_parameters_logits_and_checkpointed_gradients(tmp_path):
    from prime_rl.trainer.model import apply_ac, get_model

    torch.manual_seed(21)
    upstream = Qwen3MoeForCausalLM(
        tiny(attention_dropout=0.25, attention_bias=True, hidden_act="gelu", attn_implementation="sdpa")
    ).train()
    upstream.save_pretrained(tmp_path)
    request = ModelConfig(name=str(tmp_path), attn="sdpa")
    actual = get_model(request, device=torch.device("cpu"), dtype=torch.float32).train()
    assert isinstance(actual, Qwen3MoeForCausalLM) and request.impl == "auto"
    apply_ac(actual, ActivationCheckpointConfig(mode="full"))
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    for model in (upstream, actual):
        torch.manual_seed(73)
        logits = model(tokens, use_cache=False).logits
        logits.float().square().mean().backward()
        if model is upstream:
            expected = logits.detach()
        else:
            torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    for (name, first), (other_name, second) in zip(upstream.named_parameters(), actual.named_parameters(), strict=True):
        assert name == other_name.replace("_checkpoint_wrapped_module.", "")
        assert first.grad is not None
        torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)


def test_native_window_output_bias_and_sparse_layer_placement(monkeypatch):
    from prime_rl.trainer.models.layers.attn import FlashAttention
    from prime_rl.trainer.models.layers.mlp import MLP
    from prime_rl.trainer.models.layers.moe import MoE
    from prime_rl.trainer.models.qwen3_moe import Qwen3MoeConfig as NativeConfig
    from prime_rl.trainer.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeDecoderLayer

    received = []

    def kernel(q, k, v, *args, **kwargs):
        received.append(kwargs["window_size"])
        return q

    monkeypatch.setitem(FlashAttention._funcs, 2, kernel)
    config = NativeConfig.from_dict(
        tiny(use_sliding_window=True, sliding_window=3, attention_bias=True, decoder_sparse_step=2).to_dict()
    )
    config._attn_implementation = "flash_attention_2"
    layers = [Qwen3MoeDecoderLayer(config, index) for index in range(3)]
    assert [type(layer.mlp) for layer in layers] == [MLP, MoE, MLP]
    q = torch.ones(8, 2, 8)
    for layer in layers:
        assert layer.self_attn.o_proj.bias.shape == (16,)
        layer.self_attn._compute_attention(q, q, q, torch.tensor([0, 8], dtype=torch.int32), 8)
    assert received == [(2, 0)] * 3
