# Copyright 2026 the HuggingFace Team and The Allen Institute for Artificial Intelligence.
# SPDX-License-Identifier: Apache-2.0
"""Olmicro training backbone, adapted from allenai/olmicro at 7bb974d.

Checkpoint tensors retain AllenAI's names. All three temporal operations (short
convolution, gated delta recurrence and full attention) share the same boundaries.
"""

from inspect import unwrap

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationConfig
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutput
from transformers.models.olmo_hybrid.modeling_olmo_hybrid import (
    OlmoHybridAttention,
    OlmoHybridGatedDeltaNet,
    OlmoHybridMLP,
    OlmoHybridPreTrainedModel,
    OlmoHybridRMSNorm,
    eager_attention_forward,
    torch_recurrent_gated_delta_rule,
)

from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.models.layers.flash_attn_ops import flash_attn_2_varlen_op, flash_attn_3_varlen_op
from prime_rl.utils.olmicro_config import OlmicroConfig
from prime_rl.utils.sequence import PackedSequenceMetadata, get_cu_seqlens_from_position_ids

# Transformers resolves this kernel to FLA at import time even for CPU tensors.
_cpu_delta_rule = unwrap(torch_recurrent_gated_delta_rule)


class OlmicroGatedDeltaNet(OlmoHybridGatedDeltaNet):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        # Olmicro checkpoints store independent depthwise kernels. Concatenate
        # their small weights for one GPU convolution over all three projections.
        del self.conv1d
        for name, width in [("q_conv1d", self.key_dim), ("k_conv1d", self.key_dim), ("v_conv1d", self.value_dim)]:
            setattr(self, name, nn.Conv1d(width, width, self.conv_kernel_size, groups=width, bias=False))

    def forward(self, hidden_states, cu, max_len):
        mixed = torch.cat([self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)], dim=-1)
        weight = torch.cat([self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight])
        if mixed.is_cuda:
            from fla.modules.conv import causal_conv1d

            mixed, _ = causal_conv1d(mixed, weight.squeeze(1), activation="silu", cu_seqlens=cu)
        else:
            offsets = cu.tolist()
            segments = []
            for start, end in zip(offsets, offsets[1:]):
                segment = mixed[:, start:end].transpose(1, 2)
                segment = F.pad(segment, (self.conv_kernel_size - 1, 0))
                segments.append(F.conv1d(segment, weight, groups=weight.shape[0]).transpose(1, 2))
            mixed = F.silu(torch.cat(segments, dim=1))

        q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q, k = (x.unflatten(-1, (self.num_k_heads, self.head_k_dim)) for x in (q, k))
        v = v.unflatten(-1, (self.num_v_heads, self.head_v_dim))
        repeats = self.num_v_heads // self.num_k_heads
        if repeats > 1:
            q, k = q.repeat_interleave(repeats, dim=2), k.repeat_interleave(repeats, dim=2)
        beta = self.b_proj(hidden_states).sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2
        decay = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias)
        gate = self.g_proj(hidden_states).reshape(-1, self.head_v_dim)
        if hidden_states.is_cuda:
            from fla.modules.fused_norm_gate import rms_norm_gated
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            output, _ = chunk_gated_delta_rule(q, k, v, g=decay, beta=beta, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
            output = rms_norm_gated(
                output.reshape_as(gate), gate, self.o_norm.weight, None, eps=self.o_norm.variance_epsilon
            )
        else:
            outputs = []
            for start, end in zip(offsets, offsets[1:]):
                tensors = [t[:, start:end] for t in (q, k, v, decay, beta)]
                segment, _ = _cpu_delta_rule(*tensors, use_qk_l2norm_in_kernel=True)
                outputs.append(segment)
            output = self.o_norm(torch.cat(outputs, dim=1).reshape_as(gate), gate)
        return self.o_proj(output.reshape(1, -1, self.value_dim))


class OlmicroAttention(OlmoHybridAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        if config.use_head_qk_norm:
            self.q_norm = OlmoHybridRMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = OlmoHybridRMSNorm(self.head_dim, config.rms_norm_eps)
        if config.use_attention_gate:
            self.attn_gate = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)

    def forward(self, hidden_states, cu, max_len):
        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        if not self.config.use_head_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (x.reshape(-1, x.shape[-1] // self.head_dim, self.head_dim) for x in (q, k, v))
        if self.config.use_head_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        impl = self.config._attn_implementation
        if impl in ("flash_attention_2", "flash_attention_3"):
            if self.training and self.attention_dropout:
                raise ValueError("Olmicro FlashAttention training requires zero attention dropout")
            attention = flash_attn_2_varlen_op if impl == "flash_attention_2" else flash_attn_3_varlen_op
            output = attention(q, k, v, cu, cu, max_len, max_len, causal=True)
        else:
            offsets = cu.tolist()
            outputs = []
            for start, end in zip(offsets, offsets[1:]):
                qs, ks, vs = (x[start:end].transpose(0, 1).unsqueeze(0) for x in (q, k, v))
                dropout = self.attention_dropout if self.training else 0.0
                if impl == "eager":
                    mask = qs.new_full((end - start, end - start), float("-inf")).triu_(1)
                    segment, _ = eager_attention_forward(self, qs, ks, vs, mask, scaling=self.scaling, dropout=dropout)
                elif impl == "sdpa":
                    segment = F.scaled_dot_product_attention(
                        qs, ks, vs, is_causal=True, enable_gqa=self.num_key_value_groups > 1, dropout_p=dropout
                    ).transpose(1, 2)
                else:
                    raise ValueError(f"Unsupported Olmicro attention implementation {impl!r}")
                outputs.append(segment.squeeze(0))
            output = torch.cat(outputs, dim=0)
        output = output.reshape(1, -1, self.config.num_attention_heads * self.head_dim)
        if self.config.use_attention_gate:
            output = output * self.attn_gate(hidden_states).float().sigmoid().to(output.dtype)
        return self.o_proj(output)


class OlmicroDecoderLayer(GradientCheckpointingLayer):
    # The release multiplies the FP32-normalized activation by its weight before
    # rounding to BF16. Keep its reduction order, including under eager training.
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = OlmicroGatedDeltaNet(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.self_attn = OlmicroAttention(config, layer_idx)
        else:
            raise ValueError(f"Unknown Olmicro layer type {self.layer_type!r}")
        self.mlp = OlmoHybridMLP(config)
        self.input_layernorm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_layernorm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, cu, max_len):
        mixer = self.linear_attn if self.layer_type == "linear_attention" else self.self_attn
        hidden_states = hidden_states + self.post_attention_layernorm(
            mixer(self.input_layernorm(hidden_states), cu, max_len)
        )
        return hidden_states + self.post_feedforward_layernorm(self.mlp(self.ffn_layernorm(hidden_states)))


class OlmicroModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.embed_norm = OlmoHybridRMSNorm(config.hidden_size, config.embedding_norm_eps)
        self.layers = nn.ModuleList(OlmicroDecoderLayer(config, idx) for idx in range(config.num_hidden_layers))
        self.norm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        packing_metadata: PackedSequenceMetadata | None = None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        inputs = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length, width = inputs.shape
        if packing_metadata is not None:
            packing_metadata.validate_shape(batch, length, inputs.device)
            cu, max_len = packing_metadata.cu_seqlens, packing_metadata.max_seqlen
        elif position_ids is None:
            cu = torch.arange(batch + 1, dtype=torch.int32, device=inputs.device) * length
            max_len = length
        else:
            # Physical rows always start a sequence. Within a packed row, zero marks each new example.
            positions = position_ids.expand(batch, length).contiguous().clone()
            positions[:, 0] = 0
            cu, max_len = get_cu_seqlens_from_position_ids(positions)
        hidden = self.embed_norm(inputs.reshape(1, -1, width) * self.config.embed_scale)
        for layer in self.layers:
            hidden = layer(hidden, cu, max_len)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden).reshape(batch, length, width))


class OlmicroForCausalLM(OlmoHybridPreTrainedModel, PreTrainedModelPrimeRL):
    config_class = OlmicroConfig
    config: OlmicroConfig
    _no_split_modules = ["OlmicroDecoderLayer"]
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    supports_packed_sequence_metadata = True

    def __init__(self, config):
        super().__init__(config)
        self.generation_config = GenerationConfig.from_model_config(config)
        self.model = OlmicroModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None, packing_metadata=None):
        # Proximax installs its RL or SFT head through inject_prime_lm_head.
        hidden = self.model(input_ids, position_ids, inputs_embeds, packing_metadata).last_hidden_state
        return CausalLMOutput(logits=self.lm_head(hidden))

    def init_buffers_post_meta(self):
        # No rotary embeddings or other nonpersistent state.
        pass

    @classmethod
    def is_hf_state_dict(cls, state_dict):
        return True

    @classmethod
    def is_prime_state_dict(cls, state_dict):
        # All state already has its HF names. Load DCP directly from the snapshot.
        return False

    @classmethod
    def convert_to_hf(cls, state_dict):
        return state_dict

    convert_to_prime = convert_to_hf

    @classmethod
    def convert_layer_to_hf(cls, state_dict, layer_idx):
        return state_dict

    convert_layer_to_prime = convert_layer_to_hf
