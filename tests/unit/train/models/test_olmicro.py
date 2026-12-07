"""The depthwise convolution, recurrent state and NoPE attention must all reset between examples."""

import pytest
import torch
from transformers import AutoConfig

from prime_rl.trainer.models import AutoModelForCausalLMPrimeRL
from prime_rl.utils.olmicro_config import OlmicroConfig
from prime_rl.utils.sequence import prepare_packed_sequence_metadata


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
def test_olmicro_packed_gradients_and_hf_roundtrip(tmp_path, attention):
    torch.manual_seed(1234)
    config = OlmicroConfig(
        vocab_size=64,
        pad_token_id=0,
        eos_token_id=2,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        attn_implementation=attention,
    )
    model = AutoModelForCausalLMPrimeRL.from_config(config)
    assert model.generation_config.eos_token_id == 2
    model.save_pretrained(tmp_path)
    assert isinstance(AutoConfig.from_pretrained(tmp_path, trust_remote_code=False), OlmicroConfig)
    reloaded = AutoModelForCausalLMPrimeRL.from_pretrained(tmp_path, attn_implementation=attention)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    positions = torch.tensor([[0, 1, 2, 0, 0, 1, 2]])
    metadata = prepare_packed_sequence_metadata((3, 1, 3), total_tokens=7, device="cpu")
    packed = model(ids, position_ids=positions, packing_metadata=metadata).logits
    inferred = model(ids, position_ids=positions).logits
    torch.testing.assert_close(inferred, packed)
    single = torch.cat([reloaded(ids[:, a:b]).logits for a, b in zip(metadata.offsets, metadata.offsets[1:])], dim=1)
    torch.testing.assert_close(single, packed, atol=2e-6, rtol=1e-4)
    weights = torch.randn_like(single)
    (single * weights).sum().backward()
    (packed * weights).sum().backward()
    for (name, p), (reference_name, ref) in zip(model.named_parameters(), reloaded.named_parameters(), strict=True):
        assert name == reference_name
        assert ref.grad is not None and p.grad is not None, name
        torch.testing.assert_close(p.grad, ref.grad, atol=1e-4, rtol=1e-4, msg=name)


def test_export_preserves_release_auto_map_offline(tmp_path):
    source = tmp_path / "source"
    export = tmp_path / "export"
    source.mkdir()
    config = OlmicroConfig()
    config.auto_map = {
        "AutoConfig": "configuration_olmicro.OlmicroConfig",
        "AutoModelForCausalLM": "modeling_olmicro.OlmicroForCausalLM",
    }
    # Recreate the layout supplied by a local release checkout without running its code.
    (source / "config.json").write_text(config.to_json_string())
    for name in ("configuration_olmicro.py", "modeling_olmicro.py"):
        (source / name).write_bytes(f"# {name}\n".encode())
    local = AutoConfig.from_pretrained(source, trust_remote_code=False)
    assert type(AutoConfig.from_pretrained(source, trust_remote_code=True)) is OlmicroConfig
    local.save_pretrained(export)
    restored = AutoConfig.from_pretrained(export, trust_remote_code=False)
    assert restored.auto_map == config.auto_map
    for name in ("configuration_olmicro.py", "modeling_olmicro.py"):
        assert (export / name).read_bytes() == (source / name).read_bytes()

    # Some local snapshots contain only config, tokenizer and safetensors.
    (source / "modeling_olmicro.py").unlink()
    native_dir = tmp_path / "native_only"
    local.save_pretrained(native_dir)
    native = AutoConfig.from_pretrained(native_dir)
    assert type(native) is OlmicroConfig and not hasattr(native, "auto_map")
    assert local.auto_map == config.auto_map
    assert not (native_dir / "configuration_olmicro.py").exists()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlashAttention and FLA")
def test_olmicro_cuda_packed_gradients():
    torch.manual_seed(51)
    config = OlmicroConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        pad_token_id=0,
        eos_token_id=2,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=64,
        attn_implementation="flash_attention_2",
    )
    model = AutoModelForCausalLMPrimeRL.from_config(config, dtype=torch.bfloat16).cuda()
    ids = torch.randint(1, config.vocab_size, (1, 97), device="cuda")
    meta = prepare_packed_sequence_metadata((17, 1, 79), total_tokens=97, device="cuda")
    packed = model(ids, packing_metadata=meta).logits
    direction = torch.randn_like(packed, dtype=torch.float32)
    (packed.float() * direction).mean().backward()
    gradients = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    separate = torch.cat([model(ids[:, a:b]).logits for a, b in zip(meta.offsets, meta.offsets[1:])], dim=1)
    (separate.float() * direction).mean().backward()
    torch.testing.assert_close(packed.float(), separate.float(), rtol=0.02, atol=0.008)
    errors, norms = [], []
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        errors.append((p.grad.float() - gradients[name].float()).square().sum())
        norms.append(p.grad.float().square().sum())
    assert (torch.stack(errors).sum() / torch.stack(norms).sum()).sqrt() < 0.02
