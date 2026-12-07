import pytest
import torch
from transformers import AutoConfig, Qwen3_5Config, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer.model import ValueFunctionModel, get_model, get_value_model
from prime_rl.value import weights


def test_dedicated_critic_uses_serving_precision_for_experts(tmp_path):
    AutoConfig.for_model(
        "qwen3_moe",
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_experts=2,
        num_experts_per_tok=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        num_hidden_layers=1,
    ).save_pretrained(tmp_path)
    config = ModelConfig(name=str(tmp_path), impl="custom", attn="sdpa", fp8=True)
    device = torch.device("meta")
    serving = get_value_model(config, 2, device=device, dtype=torch.bfloat16)
    training = get_model(config, device=device, dtype=torch.bfloat16)
    assert serving.model.layers[0].mlp.experts.fp8 is False
    assert training.model.layers[0].mlp.experts.fp8 is True
    assert config.fp8 is True
    assert serving.fp32_router_state_keys


@pytest.mark.parametrize("composite", [False, True])
def test_value_publisher_groups_actual_decoder_and_preserves_raw_keys(composite, monkeypatch):
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            layer_types=["full_attention"] * 2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=2,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=32,
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        ),
    )
    base = Qwen3_5ForConditionalGeneration(config) if composite else Qwen3_5ForCausalLM(config.get_text_config())
    critic = ValueFunctionModel(base, 2)
    critic.model.layers.register_buffer("stray", torch.tensor([7], dtype=torch.int64))
    critic.model.layers.add_module("01", critic.model.layers[1])  # aliased state entries belong to layer 1
    protected = "model.layers.1.input_layernorm.weight"
    critic.fp32_router_state_keys = frozenset({protected})
    state = critic.state_dict()
    frames, headers = [], []
    pub = object.__new__(weights.ValueWeightPublisher)
    pub.communicator, pub.control_clients, pub.transfer_dtype = object(), [], torch.bfloat16
    monkeypatch.setattr(weights, "broadcast_integer", lambda value, _: headers.append(value))
    monkeypatch.setattr(weights, "broadcast_state_dict", lambda frame, _: frames.append(frame))
    pub.publish(critic, 7)
    assert headers == [7, 3]
    assert [list(frame) for frame in frames] == [
        [key for key in state if key.split(".")[:2] != ["model", "layers"] or key == "model.layers.stray"],
        [key for key in state if key.startswith("model.layers.0.")],
        [key for key in state if key.startswith(("model.layers.1.", "model.layers.01."))],
    ]
    for frame in frames:
        for name, tensor in frame.items():
            original = state[name]
            expected = original.bfloat16() if original.is_floating_point() and name != protected else original
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
