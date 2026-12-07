# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native vLLM executor for the released Olmicro checkpoint architecture.

Adapted from the Allen Institute for AI's Apache-2.0 vLLM plugin at
7bb974d2687be22a6d3b8f43d82e1c66dab600b9 (plugins/vllm_plugin/src/vllm_plugin/olmicro.py).
"""

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import divide, get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import ColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.olmo_gdn_linear_attn import OlmoHybridGatedDeltaNetAttention
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsLoRA, SupportsPP
from vllm.model_executor.models.olmo_hybrid import OlmoHybridForCausalLM, OlmoHybridMLP, OlmoHybridModel
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors


class OlmicroRMSNorm(nn.Module):
    """Apply the learned scale before rounding back to the activation dtype."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.float()
        variance = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(variance + self.eps)
        return (normalized * self.weight).to(hidden_states.dtype)


class OlmicroAttention(nn.Module):
    """
    Full attention for Olmicro with:
    - Per-head QK normalization (RMSNorm of size head_dim applied per head)
    - Elementwise sigmoid gate before o_proj
    - Always NoPE (no rotary embeddings)
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads or num_heads
        self.head_dim = config.head_dim or divide(hidden_size, num_heads)
        self.num_heads = divide(num_heads, tp_size)
        self.num_kv_heads = divide(num_kv_heads, tp_size) if num_kv_heads >= tp_size else 1
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            num_heads,
            num_kv_heads,
            bias=config.attention_bias,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        if not config.use_head_qk_norm:
            raise ValueError("Olmicro serving requires per-head query and key normalization")

        # Per-head QK norm: OlmicroRMSNorm(head_dim) applied independently per head
        # No all-gather needed since it's per-head
        self.q_norm = OlmicroRMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
        )
        self.k_norm = OlmicroRMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
        )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.attn",
        )

        self.o_proj = RowParallelLinear(
            num_heads * self.head_dim,
            hidden_size,
            bias=config.attention_bias,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Elementwise attention gate
        if config.use_attention_gate:
            self.attn_gate = ColumnParallelLinear(
                hidden_size,
                num_heads * self.head_dim,
                bias=False,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.attn_gate",
            )
        else:
            self.attn_gate = None

    def _apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Per-head norm: reshape to (tokens * heads, head_dim), norm, reshape back
        num_tokens = q.shape[0]
        q = q.reshape(num_tokens * self.num_heads, self.head_dim)
        q = self.q_norm(q)
        q = q.reshape(num_tokens, self.q_size)

        k = k.reshape(num_tokens * self.num_kv_heads, self.head_dim)
        k = self.k_norm(k)
        k = k.reshape(num_tokens, self.kv_size)
        return q, k

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self._apply_qk_norm(q, k)
        # NoPE: no rotary embeddings applied
        attn_output = self.attn(q, k, v)

        # Elementwise gate: sigmoid(linear(x)) * attn_output
        if self.attn_gate is not None:
            gate, _ = self.attn_gate(hidden_states)
            gate = torch.sigmoid(gate.float()).to(attn_output.dtype)
            attn_output = attn_output * gate

        output, _ = self.o_proj(attn_output)
        return output


class OlmicroDecoderLayer(nn.Module):
    """
    Decoder layer with peri-norm (pre + post norm) on both sub-blocks.

    For both linear_attention and full_attention layers:
        residual + post_norm(sublayer(pre_norm(x)))
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.layer_type = config.layer_types[extract_layer_index(prefix)]
        if self.layer_type == "linear_attention":
            self.linear_attn = OlmoHybridGatedDeltaNetAttention(config, vllm_config, prefix=f"{prefix}.linear_attn")
            # AutoWeightsLoader sends shard IDs on the tensor. The pinned GDN
            # convolution loader expects its shard ID as an explicit argument.
            conv_weight = self.linear_attn.conv1d.weight
            original_loader = conv_weight.weight_loader

            def load_conv_shard(param, loaded_weight):
                original_loader(param, loaded_weight, loaded_weight.shard_id)

            conv_weight.weight_loader = load_conv_shard
        else:
            self.self_attn = OlmicroAttention(vllm_config=vllm_config, prefix=f"{prefix}.self_attn")

        self.mlp = OlmoHybridMLP(
            vllm_config=vllm_config,
            prefix=f"{prefix}.mlp",
        )

        # Peri-norm: pre + post for attention sub-block
        self.input_layernorm = OlmicroRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = OlmicroRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        # Peri-norm: pre + post for FFN sub-block
        self.ffn_layernorm = OlmicroRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_feedforward_layernorm = OlmicroRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # Peri-norm attention block: residual + post_norm(attn(pre_norm(x)))
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.layer_type == "linear_attention":
            attn_output = torch.empty_like(hidden_states)
            self.linear_attn(
                hidden_states=hidden_states,
                output=attn_output,
            )
            hidden_states = attn_output
        else:
            hidden_states = self.self_attn(hidden_states)

        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        # Peri-norm FFN block: residual + post_norm(mlp(pre_norm(x)))
        residual = hidden_states
        hidden_states = self.ffn_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


@support_torch_compile
class OlmicroModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = config = vllm_config.model_config.hf_config

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: OlmicroDecoderLayer(vllm_config=vllm_config, prefix=prefix),
            prefix=f"{prefix}.layers",
        )

        # Embedding norm (applied after embed_scale)
        self.embed_norm = OlmicroRMSNorm(
            self.config.hidden_size,
            eps=self.config.embedding_norm_eps,
        )

        # Final norm before LM head
        self.norm = OlmicroRMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)

            # Embedding scaling + norm
            hidden_states = self.embed_norm(hidden_states * self.config.embed_scale)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            assert isinstance(hidden_states, torch.Tensor)

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(hidden_states)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states})

        hidden_states = self.norm(hidden_states)
        return hidden_states


class OlmicroForCausalLM(nn.Module, HasInnerState, SupportsPP, SupportsLoRA, IsHybrid):
    packed_modules_mapping = OlmoHybridForCausalLM.packed_modules_mapping
    hf_to_vllm_mapper = OlmoHybridModel.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        self.model = OlmicroModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return OlmoHybridForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return OlmoHybridForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return OlmoHybridForCausalLM.get_mamba_state_copy_func()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        if self.vllm_config.quant_config is None:
            weights = self._check_checkpoint_weights(weights)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def _check_checkpoint_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Validate the whole checkpoint streamed across all buckets.

        A live reload may reach this check after copying some weights. The
        publication controller keeps the worker paused until adoption succeeds.
        """
        expected = set(dict(self.named_parameters()))
        for source, (target, _) in self.hf_to_vllm_mapper.orig_to_new_stacked.items():
            for name in tuple(expected):
                if target + "." in name:
                    expected.add(name.replace(target + ".", source + ".", 1))
        targets = tuple(target + "." for target, _ in self.hf_to_vllm_mapper.orig_to_new_stacked.values())
        expected = {name for name in expected if not any(target in name for target in targets)}
        seen: set[str] = set()
        for name, tensor in weights:
            if name in expected:
                if name in seen:
                    raise ValueError(f"Duplicate Olmicro checkpoint weight: {name}")
                seen.add(name)
            yield name, tensor
        if missing := expected - seen:
            raise ValueError(f"Missing Olmicro checkpoint weights: {sorted(missing)}")
