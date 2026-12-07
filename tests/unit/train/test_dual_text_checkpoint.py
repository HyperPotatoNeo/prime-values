from types import SimpleNamespace

import pytest
import torch

from prime_rl.configs.trainer import AdamWConfig, ModelConfig
from prime_rl.trainer import model as model_module
from prime_rl.trainer.ckpt import AppState
from prime_rl.trainer.optim import setup_optimizer
from prime_rl.utils.logger import setup_logger


@pytest.mark.parametrize("stable", [False, True])
def test_text_only_vision_freeze_preserves_tensors_and_strict_adam_restore(monkeypatch, stable):
    setup_logger()
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_5")
    model.model = torch.nn.Module()
    model.model.visual = torch.nn.Linear(3, 4)
    model.model.language_model = torch.nn.Module()
    model.model.language_model.layers = torch.nn.Sequential(torch.nn.Linear(3, 4))
    # Real HF configs always carry the concrete kernel get_model applied.
    model.model.language_model.config = SimpleNamespace(
        model_type="qwen3_5_text", _attn_implementation="flash_attention_2"
    )
    keys = tuple(model.state_dict())
    visual = {k: p.detach().clone() for k, p in model.model.visual.named_parameters()}
    monkeypatch.setattr(model_module, "get_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(model_module, "can_reinit_empty_buffers", lambda model: True)
    monkeypatch.setattr(model_module, "configure_moe_ep_backend", lambda *args: None)
    monkeypatch.setattr(model_module, "inject_prime_lm_head", lambda *args, **kwargs: None)

    class BeforeDistributedSetup(Exception):
        pass

    def stop_before_fsdp(*args):
        raise BeforeDistributedSetup

    monkeypatch.setattr(model_module, "setup_fsdp", stop_before_fsdp)
    cfg = ModelConfig(impl="hf", compile=None, ac=None, ac_offloading=None, qwen3_5_stable_packing=stable)
    dims = SimpleNamespace(ep_enabled=False, cp_enabled=False)
    with pytest.raises(BeforeDistributedSetup):
        model_module.setup_model(cfg, dims)
    assert tuple(model.state_dict()) == keys
    assert all(p.requires_grad is (not stable) for p in model.model.visual.parameters())
    assert all(p.requires_grad for p in model.model.language_model.parameters())
    if not stable:
        return  # The standard execution path is intentionally unchanged.

    optimizer = setup_optimizer(AdamWConfig(), list(model.named_parameters()), dims)
    model.model.language_model.layers(torch.ones(2, 3)).square().sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    saved = AppState(model, [optimizer], None, None).state_dict()
    restored = setup_optimizer(AdamWConfig(), list(model.named_parameters()), dims)
    AppState(model, [restored], None, None).load_state_dict(saved)
    assert len(restored.state) == 2
    for p, state in optimizer.state.items():
        for key, tensor in state.items():
            torch.testing.assert_close(restored.state[p][key], tensor, atol=0, rtol=0)
    for name, p in model.model.visual.named_parameters():
        torch.testing.assert_close(p, visual[name], atol=0, rtol=0)


@pytest.mark.parametrize("prefix", ["model.language_model", "model"])
def test_critic_loads_only_its_backbone_from_pretrained_snapshot(tmp_path, prefix):
    from safetensors.torch import save_file
    from torch.distributed.checkpoint import load
    from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader

    lm = torch.nn.Module()
    lm.config = SimpleNamespace(model_type="qwen3_5", hidden_size=3)
    lm.model = torch.nn.Module()
    lm.model.language_model = torch.nn.Linear(3, 3, bias=False)
    lm.lm_head = torch.nn.Linear(3, 4)
    critic = model_module.ValueFunctionModel(lm, output_size=1)
    head = critic.value_head.weight.detach().clone()
    expected = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    save_file({f"{prefix}.weight": expected}, tmp_path / "model-00001-of-00001.safetensors")
    state = critic.pretrained_backbone_state(critic.state_dict(), tmp_path)
    load(state, storage_reader=HuggingFaceStorageReader(path=str(tmp_path)))
    torch.testing.assert_close(critic.model.weight, expected, rtol=0, atol=0)
    torch.testing.assert_close(critic.value_head.weight, head, rtol=0, atol=0)


def _tiny_qwen35():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    return Qwen3_5ForConditionalGeneration(
        Qwen3_5Config(
            text_config=dict(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"],
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                max_position_embeddings=128,
                pad_token_id=0,
                eos_token_id=2,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [1, 1, 0],
                },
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
            tie_word_embeddings=False,
        )
    )


@pytest.mark.parametrize("optimization_dtype", ["float32", "bfloat16"])
def test_cpu_verifier_restores_dual_rotaries_and_checkpoint(tmp_path, monkeypatch, optimization_dtype):
    from torch.distributed.checkpoint import load, save
    from transformers import Qwen3_5ForConditionalGeneration

    from prime_rl.trainer.parallel_dims import ParallelDims

    base = tmp_path / "base"
    _tiny_qwen35().save_pretrained(base)
    cfg = ModelConfig(
        name=str(base), impl="hf", attn="sdpa", ep=1, ac=None, compile=None, optimization_dtype=optimization_dtype
    )
    dims = ParallelDims(dp_replicate=1, dp_shard=1, cp=1, pp=1, ep=1, world_size=1)
    eager, runtime_meta = model_module._prepare_model(cfg, dims)
    assert not runtime_meta

    # No full pretrained weight load is allowed in the bounded verifier.
    def unexpected_load(*args, **kwargs):
        raise AssertionError("CPU verifier attempted an eager weight load")

    monkeypatch.setattr(Qwen3_5ForConditionalGeneration, "from_pretrained", unexpected_load)
    with pytest.raises(ValueError, match="above the supplied bound"):
        model_module.setup_checkpoint_validation_model(cfg, max_bytes=1)
    restored = model_module.setup_checkpoint_validation_model(cfg, max_bytes=1 << 26)
    original = dict(eager.named_buffers())
    assert len(original) == 4
    assert set(dict(restored.named_buffers())) == original.keys()
    for name, buffer in restored.named_buffers():
        torch.testing.assert_close(buffer, original[name], atol=0, rtol=0)
    x = torch.zeros(1, 4, 16)
    positions = torch.arange(4).unsqueeze(0)
    for path, pos in (
        ("model.visual.rotary_pos_emb", positions.expand(2, -1)),
        ("model.language_model.rotary_emb", positions),
    ):
        target, source = restored.get_submodule(path), eager.get_submodule(path)
        assert target.original_inv_freq.data_ptr() != target.inv_freq.data_ptr()
        assert target.attention_scaling == source.attention_scaling
        torch.testing.assert_close(target(x, pos), source(x, pos), atol=0, rtol=0)
    checkpoint = tmp_path / "checkpoint"
    save(eager.state_dict(), checkpoint_id=checkpoint, no_dist=True)
    with torch.no_grad():
        for parameter in restored.parameters():
            parameter.fill_(float("nan"))
    load(restored.state_dict(), checkpoint_id=checkpoint, no_dist=True)
    torch.testing.assert_close(restored.state_dict(), eager.state_dict(), atol=0, rtol=0)
    get_model = model_module.get_model

    def future_model(*args, **kwargs):
        model = get_model(*args, **kwargs)
        model.register_buffer("unexpected", torch.zeros(1), persistent=False)
        return model

    monkeypatch.setattr(model_module, "get_model", future_model)
    with pytest.raises(ValueError, match="cannot bound"):
        model_module.setup_checkpoint_validation_model(cfg, max_bytes=1)


@pytest.mark.parametrize("attn", ["auto", "flash_attention_2", "flash_attention_4"])
def test_cpu_validation_builds_the_stable_model_with_a_private_sdpa_kernel(tmp_path, attn):
    base = tmp_path / "base"
    _tiny_qwen35().save_pretrained(base)
    cfg = ModelConfig(name=str(base), impl="hf", attn=attn, ep=1, ac=None, compile=None, qwen3_5_stable_packing=True)
    before = cfg.model_dump()
    model = model_module.setup_checkpoint_validation_model(cfg, max_bytes=1 << 26, validation_attention="sdpa")
    language = model_module.get_language_model(model)
    assert cfg.model_dump() == before
    assert language.config._attn_implementation == "sdpa" and language._prime_stable_packing
    assert not any(p.requires_grad for p in model.model.visual.parameters())
    assert all(p.requires_grad for p in language.parameters())
    # The substitution is private: SDPA itself is still rejected for stable training.
    with pytest.raises(ValueError, match="qwen3_5_stable_packing"):
        model_module.setup_checkpoint_validation_model(cfg.model_copy(update={"attn": "sdpa"}), max_bytes=1 << 26)
