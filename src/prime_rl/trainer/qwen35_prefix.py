"""Differentiable state forks for the stable dense Qwen3.5 policy backbone."""

import inspect

import torch
from transformers.modeling_outputs import BaseModelOutputWithPast

from prime_rl.trainer.packed_prefix import QWEN35_GDN_CHUNK_SIZE, PackedPrefix


class SharedConvHalo(torch.autograd.Function):
    """Gather causal convolution history and add its few repeated gradients in a fixed order."""

    @staticmethod
    def forward(ctx, mixed_qkv, layout, width):
        ctx.layout = layout
        ctx.width = width
        return torch.nn.functional.pad(mixed_qkv, (0, 1)).index_select(2, layout.conv_tape)

    @staticmethod
    def backward(ctx, grad):
        layout = ctx.layout
        shared = layout.binary.shared
        width = ctx.width
        history = min(width, shared)
        # All compact tokens occur once as convolution outputs. Only the shared
        # history at the end of the root also occurs at the start of each child.
        result = grad.index_select(2, layout.conv_outputs)
        if history:
            dtype = torch.promote_types(grad.dtype, torch.float32)
            total = result[..., shared - history : shared].to(dtype)
            start = width + shared
            for length in layout.binary.suffixes:
                total = total + grad[..., start + width - history : start + width].to(dtype)
                start += width + length
            result[..., shared - history : shared] = total
        return result, None, None


def prefix_text_forward(model, layout: PackedPrefix, input_ids, inputs_embeds, position_ids):
    # Composite HF models have already called their shared embedding module.
    hidden = model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    positions = position_ids[None].expand(3, -1, -1)
    ropes = model.rotary_emb(hidden, positions)
    for layer in model.layers:
        hidden = layer(hidden, position_embeddings=ropes, prefix_layout=layout, attention_mask=None)
    # Temperature, next token, signed advantage, weights and policy version belong to the occurrence.
    return BaseModelOutputWithPast(last_hidden_state=model.norm(hidden))


def prefix_delta_rule(query, key, value, g, beta, layout):
    """At each fork, index_select fans out the parent state and its backward sums the child gradients."""
    levels = []
    state = None
    for i, level in enumerate(layout.levels):
        streams = [s[:, level.tokens].contiguous() for s in (query, key, value, g, beta)]
        q, k, v, gates, betas = streams
        initial = state.index_select(0, level.parents) if level.parents is not None else None
        options = dict(use_qk_l2norm_in_kernel=True, output_final_state=i + 1 < len(layout.levels))
        if query.is_cuda:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            output, state = chunk_gated_delta_rule(
                q,
                k,
                v,
                g=gates,
                beta=betas,
                cu_seqlens=level.offsets,
                initial_state=initial,
                chunk_size=QWEN35_GDN_CHUNK_SIZE,
                **options,
            )
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

            # The HF wrapper dispatches to an installed CUDA FLA even for CPU tensors.
            kernel = inspect.unwrap(torch_chunk_gated_delta_rule)
            pieces, states = [], []
            for j, (qs, ks, vs, gs, bs) in enumerate(
                zip(*(s.split(level.lengths, dim=1) for s in streams), strict=True)
            ):
                piece, tail = kernel(
                    qs, ks, vs, g=gs, beta=bs, initial_state=None if initial is None else initial[j : j + 1], **options
                )
                pieces.append(piece)
                if tail is not None:
                    states.append(tail)
            output = torch.cat(pieces, dim=1)
            state = torch.cat(states) if states else None
        levels.append(output)
    return torch.cat(levels, dim=1)


def binary_qwen_attention(module, hidden, position_embeddings, layout):
    """HF Qwen3.5 projections/gate around bounded ordinary attention calls for each branch."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    shape = (*hidden.shape[:-1], -1, module.head_dim)
    q, gate = module.q_proj(hidden).view(*hidden.shape[:-1], -1, 2 * module.head_dim).chunk(2, dim=-1)
    q = module.q_norm(q.reshape(shape)).transpose(1, 2)
    k = module.k_norm(module.k_proj(hidden).view(shape)).transpose(1, 2)
    v = module.v_proj(hidden).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    if hidden.is_cuda:
        from functools import partial

        kernel = partial(ALL_ATTENTION_FUNCTIONS["flash_attention_4"], module)
    else:

        def kernel(q, k, v, *, scaling, **kwargs):
            nq, nk = q.size(2), k.size(2)
            mask = torch.arange(nk)[None, :] <= torch.arange(nk - nq, nk)[:, None]
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scaling, enable_gqa=True
            )
            return out.transpose(1, 2), None

    q, k, v = (t[0].transpose(0, 1) for t in (q, k, v))
    out = layout.binary.apply(q, k, v, attention=kernel, scale=module.scaling, offsets=layout.binary_offsets)
    return module.o_proj(out.reshape(*hidden.shape[:-1], -1) * gate.reshape(*hidden.shape[:-1], -1).sigmoid()), None
