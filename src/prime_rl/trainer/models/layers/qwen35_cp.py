"""Packed context-parallel Qwen3.5 Gated DeltaNet, shared by dense and MoE text models."""

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed._functional_collectives import all_gather_single_autograd, wait_tensor

from prime_rl.trainer.models.layers.packed_conv import packed_causal_conv1d

if TYPE_CHECKING:
    from prime_rl.utils.sequence import PackedContextParallel


def _short_cp_convolution(module, mixed_qkv, packed_cp, fused_conv):
    # FLA exchanges the previous rank's last W-1 inputs. A shorter rank
    # cannot supply that halo. The whole row is tiny here, so gather the
    # projections differentiably and run the ordinary segmented convolution.
    gathered = all_gather_single_autograd(mixed_qkv.squeeze(0).contiguous(), 0, packed_cp.group)
    whole = wait_tensor(gathered).unsqueeze(0)
    metadata = packed_cp.global_metadata
    if fused_conv is None:
        result = packed_causal_conv1d(whole.transpose(1, 2), module.conv1d, metadata.cu_seqlens).transpose(1, 2)
    else:
        lengths = metadata.cu_seqlens.diff()
        seq_idx = torch.repeat_interleave(
            torch.arange(len(metadata.lengths), dtype=torch.int32, device=whole.device),
            lengths,
            output_size=metadata.total_tokens,
        ).unsqueeze(0)
        result = fused_conv(
            x=whole.transpose(1, 2),
            weight=module.conv1d.weight.squeeze(1),
            bias=module.conv1d.bias,
            activation=module.activation,
            seq_idx=seq_idx,
        ).transpose(1, 2)
    seq_len = mixed_qkv.shape[1]
    return result.narrow(1, dist.get_rank(packed_cp.group) * seq_len, seq_len)


def _cp_convolution(module, mixed_qkv, packed_cp):
    # Follow the CP1 convolution's choice of fused activation. In the stable
    # trainer without the optional Dao kernel, the convolution rounds before SiLU.
    fused_conv = getattr(module, "_causal_conv1d_fn", None) or getattr(module, "causal_conv1d_fn", None)
    if module.conv_kernel_size == 1:
        # No halo exists. FLA's CP convolution indexes x[-(W-1):], which
        # selects the entire row for width one. Use the pointwise operator.
        scale = module.conv1d.weight[:, 0, 0]
        accum_dtype = torch.promote_types(mixed_qkv.dtype, torch.float32)
        product = mixed_qkv.to(accum_dtype) * scale.to(accum_dtype)
        if module.conv1d.bias is not None:
            product = product + module.conv1d.bias.to(accum_dtype)
        if fused_conv is None:
            product = product.to(mixed_qkv.dtype)
        return F.silu(product).to(mixed_qkv.dtype)
    if mixed_qkv.shape[1] < module.conv_kernel_size - 1:
        return _short_cp_convolution(module, mixed_qkv, packed_cp, fused_conv)
    from fla.modules.conv import causal_conv1d

    result, _ = causal_conv1d(
        x=mixed_qkv,
        weight=module.conv1d.weight.squeeze(1),
        bias=module.conv1d.bias,
        activation=module.activation if fused_conv is not None else None,
        cp_context=packed_cp.fla_context,
    )
    return F.silu(result) if fused_conv is None else result


def qwen35_cp_gated_delta(module: nn.Module, hidden_states: torch.Tensor, packed_cp: "PackedContextParallel"):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    batch_size, seq_len, _ = hidden_states.shape
    context = packed_cp.fla_context
    if context is None or context.conv1d_kernel_size != module.conv_kernel_size:
        raise ValueError("Qwen3.5 packed CP requires an FLA context matching its convolution width")

    mixed_qkv = module.in_proj_qkv(hidden_states)
    z = module.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, module.head_v_dim)
    b = module.in_proj_b(hidden_states)
    a = module.in_proj_a(hidden_states)
    mixed_qkv = _cp_convolution(module, mixed_qkv, packed_cp)

    query, key, value = mixed_qkv.split([module.key_dim, module.key_dim, module.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, module.num_k_heads, module.head_k_dim)
    key = key.reshape_as(query)
    value = value.reshape(batch_size, seq_len, module.num_v_heads, module.head_v_dim)
    repeats = module.num_v_heads // module.num_k_heads
    if repeats > 1:
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)
    beta = b.sigmoid()
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    core, _ = chunk_gated_delta_rule(
        query, key, value, g=g, beta=beta, use_qk_l2norm_in_kernel=True, cp_context=context
    )
    core = module.norm(core.reshape(-1, module.head_v_dim), z.reshape(-1, module.head_v_dim))
    return module.out_proj(core.reshape(batch_size, seq_len, -1))
