"""Packed causal Ulysses for varlen text decoders. All sequence state belongs to the forward."""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import all_to_all_single_autograd, wait_tensor

if TYPE_CHECKING:
    from prime_rl.utils.sequence import PackedContextParallel


def _kv_repeats(q_heads: int, kv_heads: int, cp_size: int) -> int:
    if cp_size < 1 or kv_heads <= 0 or q_heads <= 0 or q_heads % kv_heads or q_heads % cp_size:
        raise ValueError(
            f"Ulysses query head count ({q_heads}) must be positive and divisible by "
            f"both KV head count ({kv_heads}) and context parallel size ({cp_size})"
        )
    # Partition contiguous GQA groups across ranks without expanding all the way to q_heads.
    return cp_size // math.gcd(kv_heads, cp_size)


def _seq_to_heads(x: torch.Tensor, size: int, group: dist.ProcessGroup) -> torch.Tensor:
    tokens, heads, width = x.shape
    local_heads = heads // size
    send = x.reshape(tokens, size, local_heads, width).transpose(0, 1).contiguous()
    return all_to_all_single_autograd(send, None, None, group).reshape(tokens * size, local_heads, width)


def _heads_to_seq(x: torch.Tensor, size: int, group: dist.ProcessGroup) -> torch.Tensor:
    tokens, heads, width = x.shape
    send = x.reshape(size, tokens // size, heads, width).contiguous()
    received = all_to_all_single_autograd(send, None, None, group)
    return wait_tensor(received).transpose(0, 1).reshape(tokens // size, heads * size, width)


def ulysses_flash_attn_varlen_func(
    flash_fn: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool,
    cp_group: dist.ProcessGroup,
    cp_size: int,
    flash_attn_version: int = 2,
    window_size: tuple[int, int] = (-1, -1),
    softmax_scale: float | None = None,
    dropout_p: float = 0.0,
    deterministic: bool | None = None,
) -> torch.Tensor:
    """Transpose local RoPE-applied [tokens, heads, width] inputs, then attend on global segments."""
    repeats = _kv_repeats(q.shape[1], k.shape[1], cp_size)
    if dropout_p and flash_attn_version != 2:
        raise ValueError(f"FlashAttention {flash_attn_version} does not support attention dropout")
    if deterministic and flash_attn_version == 3 and q.shape[-1] == 256:
        raise ValueError("FlashAttention 3 does not support deterministic backward at head dimension 256")
    if repeats > 1:
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
    if cp_size > 1:
        q = _seq_to_heads(q, cp_size, cp_group)
        k = _seq_to_heads(k, cp_size, cp_group)
        v = _seq_to_heads(v, cp_size, cp_group)
        # All three exchanges are now enqueued. The eager functional collective's
        # view is a storage-less AsyncCollectiveTensor. CuTe reads its DLPack pointer
        # directly, bypassing PyTorch's automatic wait on the first ordinary ATen op.
        q, k, v = wait_tensor(q), wait_tensor(k), wait_tensor(v)
    kwargs = {}
    if window_size != (-1, -1):
        kwargs["window_size"] = window_size
    if dropout_p:
        kwargs["dropout_p"] = dropout_p
    if deterministic is not None:
        kwargs["deterministic"] = deterministic
    out = flash_fn(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=causal,
        softmax_scale=softmax_scale,
        **kwargs,
    )
    if isinstance(out, tuple):
        out = out[0]
    return _heads_to_seq(out, cp_size, cp_group) if cp_size > 1 else out


@dataclass(frozen=True, eq=False)
class PackedUlyssesAttention:
    kernel: Callable
    version: int
    group: dist.ProcessGroup
    size: int
    deterministic: bool

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        packed_cp: PackedContextParallel | None,
        *,
        scaling: float | None = None,
        sliding_window: int | None = None,
        dropout: float = 0.0,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if packed_cp is None or packed_cp.group is not self.group:
            raise ValueError("Packed Ulysses requires this forward's global packing metadata and configured CP group")
        metadata = packed_cp.global_metadata
        metadata.validate_shape(1, q.shape[0] * self.size, q.device)
        if q.shape[0] != k.shape[0] or v.shape != k.shape or k.shape[-1] != q.shape[-1]:
            raise ValueError("Packed causal self-attention needs aligned Q, K, V shards with matching head widths")
        return ulysses_flash_attn_varlen_func(
            self.kernel,
            q,
            k,
            v,
            metadata.cu_seqlens,
            metadata.cu_seqlens,
            metadata.max_seqlen,
            metadata.max_seqlen,
            True,
            self.group,
            self.size,
            flash_attn_version=self.version,
            softmax_scale=scaling,
            window_size=(sliding_window - 1, 0) if sliding_window is not None else (-1, -1),
            dropout_p=dropout,
            deterministic=self.deterministic or deterministic,
        )


def _hf_attention(
    module,
    query,
    key,
    value,
    attention_mask=None,
    *,
    packed_cp=None,
    scaling=None,
    dropout=0.0,
    sliding_window=None,
    deterministic=False,
    is_causal=None,
    **kwargs,
):
    from transformers.integrations.flash_attention import get_target_dtype

    if attention_mask is not None or query.shape[0] != 1 or not (module.is_causal if is_causal is None else is_causal):
        raise ValueError("Packed Ulysses requires unmasked, batch-one causal training")
    dtype = get_target_dtype(query, module)
    if dtype is not None:
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    out = module.packed_ulysses(
        query[0].transpose(0, 1),
        key[0].transpose(0, 1),
        value[0].transpose(0, 1),
        packed_cp,
        scaling=scaling,
        sliding_window=sliding_window,
        dropout=dropout,
        deterministic=deterministic,
    )
    return out.unsqueeze(0), None


def _load_kernel(implementation: str):
    if implementation == "flash_attention_2":
        from flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func, 2
    if implementation == "flash_attention_3":
        from flash_attn_interface import flash_attn_varlen_func

        return flash_attn_varlen_func, 3
    if implementation == "flash_attention_4":
        from flash_attn.cute.interface import flash_attn_varlen_func

        return flash_attn_varlen_func, 4
    raise ValueError(f"Packed Ulysses requires a varlen FlashAttention backend, got {implementation!r}")


# These upstream decoder families forward attention kwargs through every text layer.
# Their custom or remote implementations need an explicit opt-in of their own.
_HF_ATTENTION_CLASSES = {"llama": "LlamaAttention", "qwen2": "Qwen2Attention", "mistral": "MistralAttention"}


def configure_packed_ulysses(model: torch.nn.Module, cp_group: dist.ProcessGroup) -> bool:
    """Bind only this model's supported text layers; leave ordinary HF mask and kernel registrations intact."""
    from prime_rl.utils.vlm import get_language_model

    family = model.config.model_type
    if family not in _HF_ATTENTION_CLASSES and family not in {"qwen3", "qwen3_moe"}:
        if not getattr(model, "supports_packed_context_parallel", False):
            return False
    size = dist.get_world_size(cp_group)
    if size == 1:
        return False
    text = get_language_model(model)
    layers = [layer.self_attn for layer in text.layers if hasattr(layer, "self_attn")]
    if family in _HF_ATTENTION_CLASSES:
        upstream = import_module(f"transformers.models.{family}.modeling_{family}")
        expected = getattr(upstream, _HF_ATTENTION_CLASSES[family])
        if len(layers) != len(text.layers) or not all(isinstance(layer, expected) for layer in layers):
            return False
    if layers:
        config = text.config
        _kv_repeats(config.num_attention_heads, config.num_key_value_heads, size)
        # These two RoPE strategies update frequencies from the largest position in
        # the current input. A continuing local shard can observe a different maximum.
        rope_type = text.rotary_emb.rope_type
        if "dynamic" in rope_type or rope_type == "longrope":
            raise ValueError(f"Packed Ulysses requires shard-independent RoPE frequencies; got {rope_type!r}")
        uses_custom = hasattr(layers[0], "_flash_attn_call")
        if uses_custom:
            # Preserve the custom model's compile-aware varlen op and registered backward.
            kernel, version = layers[0]._flash_attn_call, layers[0]._flash_attn_version
            if kernel is None:
                raise ValueError(f"Packed Ulysses could not load the configured {config._attn_implementation} kernel")
        else:
            kernel, version = _load_kernel(config._attn_implementation)
        deterministic = (
            getattr(text, "_prime_stable_packing", False) or os.getenv("FLASH_ATTENTION_DETERMINISTIC") == "1"
        )
        backend = PackedUlyssesAttention(kernel, version, cp_group, size, deterministic)
        for layer in layers:
            layer.packed_ulysses = backend
        # HF attention selects its implementation from its own config. Give only those
        # layers a private selector. The enclosing backbone retains its normal FA mask
        # implementation and its serialized config; built-in kernels stay available to CP1.
        if not uses_custom:
            from transformers import AttentionInterface

            AttentionInterface.register("prime_packed_ulysses", _hf_attention)
            selector = copy.copy(config)
            selector._attn_implementation = "prime_packed_ulysses"
            for layer in layers:
                layer.config = selector
    model.supports_packed_context_parallel = True
    return True
