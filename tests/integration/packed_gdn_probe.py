"""Compare packed Qwen3.5 GatedDeltaNet and fused BF16 convolution against isolated segments."""


def main():
    import copy
    from unittest.mock import patch

    import torch
    from fla.modules import conv as fla_conv
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    from prime_rl.trainer.model import _patch_qwen3_5_linear_attn_varlen
    from prime_rl.trainer.models.layers.packed_conv import packed_causal_conv1d

    torch.manual_seed(20261109)
    _patch_qwen3_5_linear_attn_varlen()
    cfg = Qwen3_5TextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        linear_num_value_heads=8,
        linear_num_key_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention"],
    )
    a = Qwen3_5GatedDeltaNet(cfg, 0).cuda().to(torch.bfloat16)
    with torch.no_grad():
        a.A_log.uniform_(-2, 1)
        a.dt_bias.uniform_(-1, 1)
    b = copy.deepcopy(a)
    x = torch.randn(1, 192, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    cu = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
    packed = a(x, cu_seqlens=cu)
    # Use the same optimized kernel but separate calls; checks both recurrent and conv boundaries.
    separate = torch.cat(
        [
            b(y[:, :64], cu_seqlens=torch.tensor([0, 64], device="cuda", dtype=torch.int32)),
            b(y[:, 64:], cu_seqlens=torch.tensor([0, 128], device="cuda", dtype=torch.int32)),
        ],
        dim=1,
    )
    torch.testing.assert_close(packed, separate, rtol=0.03, atol=0.003)
    weights = torch.randn_like(packed)
    (packed.float() * weights).sum().backward()
    (separate.float() * weights).sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0.05, atol=0.01)
    for (name, p), (name2, q) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert name == name2 and torch.isfinite(p.grad).all()
        torch.testing.assert_close(p.grad, q.grad, rtol=0.05, atol=0.05)
    # Compare the new convolution directly to the old per-segment implementation.
    # The GDN packed/separate test alone cannot detect changing SiLU's BF16 rounding.
    conv = a.conv1d
    conv_input = torch.randn(1, conv.in_channels, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    boundaries = torch.tensor([0, 1, 1, 3, 66, 131, 2048], device="cuda", dtype=torch.int32)
    expected = packed_causal_conv1d(conv_input, conv, boundaries, use_fla=False)
    with patch.object(fla_conv, "causal_conv1d", wraps=fla_conv.causal_conv1d) as segmented_conv:
        actual = packed_causal_conv1d(conv_input, conv, boundaries)
        segmented_conv.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    signed = torch.randn_like(actual)
    expected_dx, expected_dw = torch.autograd.grad(expected, (conv_input, conv.weight), signed)
    actual_dx, actual_dw = torch.autograd.grad(actual, (conv_input, conv.weight), signed)
    torch.testing.assert_close(actual_dx, expected_dx, rtol=0.01, atol=0.01)
    # The FLA kernel accumulates the per-segment weight gradients in FP32.
    assert (actual_dw.float() - expected_dw).norm() < 0.01 * expected_dw.float().norm()


if __name__ == "__main__":
    main()
