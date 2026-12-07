"""Packed-CP adapters for the dense HF Qwen3.5 text backbone."""

from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ModelOutputWithPast,
    Qwen3_5PreTrainedModel,
    Qwen3_5TextModel,
)

from prime_rl.trainer.models.layers.qwen35_cp import qwen35_cp_gated_delta


class PackedQwen35DeltaNet(nn.Module):
    def __init__(self, source: nn.Module):
        super().__init__()
        self.training = source.training
        # Retain both the original objects (including optimizer identity) and
        # their registration order; no extra wrapper prefix enters the state dict.
        for name, child in source.named_children():
            self.add_module(name, child)
        for name, param in source.named_parameters(recurse=False):
            self.register_parameter(name, param)
        self.num_v_heads = source.num_v_heads
        self.num_k_heads = source.num_k_heads
        self.head_k_dim = source.head_k_dim
        self.head_v_dim = source.head_v_dim
        self.key_dim = source.key_dim
        self.value_dim = source.value_dim
        self.conv_kernel_size = source.conv_kernel_size
        self.activation = source.activation
        self.causal_conv1d_fn = getattr(source, "causal_conv1d_fn", None)

    def forward(self, hidden_states, packed_cp):
        return qwen35_cp_gated_delta(self, hidden_states, packed_cp)


class PackedQwen35LinearDecoder(GradientCheckpointingLayer):
    def __init__(self, source: nn.Module):
        super().__init__()
        self.training = source.training
        self.block_type = "linear_attention"
        self.linear_attn = PackedQwen35DeltaNet(source.linear_attn)
        self.mlp = source.mlp
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm

    def forward(self, hidden_states, *, packed_cp):
        hidden_states = hidden_states + self.linear_attn(self.input_layernorm(hidden_states), packed_cp)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class PackedQwen35TextModel(Qwen3_5TextModel):
    def __init__(self, source: Qwen3_5TextModel):
        # This is constructed from an already loaded (or meta) HF backbone.
        # Keep its embeddings, norms, rotary buffers, MLPs and full-attention blocks.
        Qwen3_5PreTrainedModel.__init__(self, source.config)
        self.embed_tokens = source.embed_tokens
        self.layers = source.layers
        for index, layer in enumerate(self.layers):
            if layer.block_type == "linear_attention":
                self.layers[index] = PackedQwen35LinearDecoder(layer)
        self.norm = source.norm
        self.rotary_emb = source.rotary_emb
        self.gradient_checkpointing = source.gradient_checkpointing
        self.training = source.training

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        packed_cp=None,
        **kwargs,
    ):
        if packed_cp is None or position_ids is None or position_ids.ndim != 2:
            raise ValueError("Packed Qwen3.5 CP requires a global packing context and explicit local text positions")
        if past_key_values is not None or use_cache or attention_mask is not None:
            raise ValueError("Packed Qwen3.5 CP requires uncached text training with implicit varlen masking")
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Pass exactly one of input_ids or inputs_embeds")
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        pos = self.rotary_emb(hidden_states, position_ids)
        metadata = packed_cp.global_metadata
        for layer in self.layers:
            if layer.block_type == "linear_attention":
                hidden_states = layer(hidden_states, packed_cp=packed_cp)
            else:
                hidden_states = layer(
                    hidden_states,
                    position_embeddings=pos,
                    position_ids=position_ids,
                    packed_cp=packed_cp,
                    cu_seq_lens_q=metadata.cu_seqlens,
                    cu_seq_lens_k=metadata.cu_seqlens,
                    max_length_q=metadata.max_seqlen,
                    max_length_k=metadata.max_seqlen,
                    **({"deterministic": True} if getattr(self, "_prime_stable_packing", False) else {}),
                )
        return Qwen3_5ModelOutputWithPast(last_hidden_state=self.norm(hidden_states))


def install_dense_qwen35_cp(model: nn.Module):
    """Select packed text execution before activation checkpointing, FSDP or Adam."""
    parent, key = (model.model, "language_model") if hasattr(model.model, "language_model") else (model, "model")
    backbone = getattr(parent, key)
    if not isinstance(backbone, Qwen3_5TextModel):
        raise ValueError("Dense Qwen3.5 packed CP requires the HF text backbone")
    setattr(parent, key, PackedQwen35TextModel(backbone))
