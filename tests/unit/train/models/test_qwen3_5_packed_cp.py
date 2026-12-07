from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig

from prime_rl.trainer.models.layers import qwen35_cp
from prime_rl.trainer.models.layers.qwen35_cp_dense import install_dense_qwen35_cp
from prime_rl.utils.sequence import prepare_packed_sequence_metadata


@pytest.mark.parametrize("composite", [False, True])
def test_dense_cp_preserves_hf_checkpoint_names_optimizer_identities_and_ties(composite):
    text = Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        tie_word_embeddings=True,
    )
    with torch.device("meta"):
        if composite:
            config = Qwen3_5Config(text_config=text.to_dict(), tie_word_embeddings=True)
            model = Qwen3_5ForConditionalGeneration(config)
        else:
            model = Qwen3_5ForCausalLM(text)
    model.eval()
    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers())
    checkpoint = list(model.state_dict())
    install_dense_qwen35_cp(model)
    assert list(model.state_dict()) == checkpoint
    assert list(model.named_parameters(remove_duplicate=False)) == list(parameters.items())
    assert list(model.named_buffers()) == list(buffers.items())
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert all(not module.training for module in model.modules())


@pytest.mark.parametrize("lengths", [(1, 6, 1), (2, 2, 2, 2)])
def test_subhalo_shards_preserve_packed_convolution_values_and_gradients(monkeypatch, lengths):
    # Four two-token shards share a width-four convolution. The first layout
    # requires history from two preceding ranks; the second resets on every cut.
    seed = torch.Generator().manual_seed(23)
    x = torch.randn(1, 8, 3, generator=seed, dtype=torch.float64, requires_grad=True)
    cotangent = torch.randn(1, 8, 3, generator=seed, dtype=torch.float64)
    conv = torch.nn.Conv1d(3, 3, 4, padding=3, groups=3, dtype=x.dtype)
    with torch.no_grad():
        conv.weight.normal_(generator=seed)
        conv.bias.normal_(generator=seed)
    expected = torch.cat(
        [
            torch.nn.functional.silu(conv(seq.transpose(1, 2))[:, :, : seq.shape[1]]).transpose(1, 2)
            for seq in x.split(lengths, dim=1)
        ],
        dim=1,
    )
    expected_grads = torch.autograd.grad(expected, (x, conv.weight, conv.bias), cotangent)
    metadata = prepare_packed_sequence_metadata(lengths, total_tokens=8, device=x.device)
    shards = x.split(2, dim=1)
    monkeypatch.setattr(qwen35_cp, "all_gather_single_autograd", lambda local, dim, group: x.squeeze(0))
    monkeypatch.setattr(qwen35_cp.dist, "get_rank", lambda group: group)
    actual = torch.cat(
        [
            qwen35_cp._short_cp_convolution(
                SimpleNamespace(conv1d=conv), shard, SimpleNamespace(global_metadata=metadata, group=rank), None
            )
            for rank, shard in enumerate(shards)
        ],
        dim=1,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-14)
    for candidate, reference in zip(
        torch.autograd.grad(actual, (x, conv.weight, conv.bias), cotangent), expected_grads
    ):
        torch.testing.assert_close(candidate, reference)


@pytest.mark.parametrize("fused", [False, True])
def test_pointwise_cp_convolution_needs_no_halo_and_preserves_bf16_activation_order(fused):
    rng = torch.Generator().manual_seed(101)
    x = torch.randn(1, 11, 8, dtype=torch.bfloat16, generator=rng, requires_grad=True)
    conv = torch.nn.Conv1d(8, 8, 1, groups=8, dtype=torch.bfloat16)
    with torch.no_grad():
        conv.weight.normal_(generator=rng)
        conv.bias.normal_(generator=rng)
    module = SimpleNamespace(conv1d=conv, conv_kernel_size=1, _causal_conv1d_fn=object() if fused else None)
    # Reference via independent grouped 1D convolution at the requested accumulation order.
    inputs = x.float().transpose(1, 2)
    expected = torch.nn.functional.conv1d(inputs, conv.weight.float(), conv.bias.float(), groups=8).transpose(1, 2)
    if not fused:
        expected = expected.to(x.dtype)
    expected = torch.nn.functional.silu(expected).to(x.dtype)
    result = qwen35_cp._cp_convolution(module, x, None)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    cotangent = torch.randn(x.shape, dtype=x.dtype, generator=rng)
    for got, want in zip(
        torch.autograd.grad(result, (x, conv.weight, conv.bias), cotangent),
        torch.autograd.grad(expected, (x, conv.weight, conv.bias), cotangent),
        strict=True,
    ):
        torch.testing.assert_close(got, want, rtol=0.008, atol=1e-4)
