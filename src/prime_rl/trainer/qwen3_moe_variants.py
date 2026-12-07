"""Choose the Qwen3-MoE implementation and expert mesh from the same checkpoint geometry."""

from typing import Literal

from transformers import PretrainedConfig

from prime_rl.configs.trainer import ModelConfig


def has_routed_layers(text: PretrainedConfig, config: ModelConfig) -> bool:
    layers = text.num_hidden_layers
    if config.debug.num_layers is not None:
        layers = min(layers, config.debug.num_layers)
    return text.num_experts > 0 and any(
        index not in text.mlp_only_layers
        for index in range(text.decoder_sparse_step - 1, layers, text.decoder_sparse_step)
    )


def qwen3_moe_impl(text: PretrainedConfig, config: ModelConfig, *, attn: str) -> Literal["hf", "custom"]:
    """Preserve checkpoint semantics before choosing the parameters and dispatcher a trainer will own."""
    if text.attention_dropout and (attn == "flash_attention_3" or (config.cp > 1 and config.cp_style == "ring")):
        raise ValueError("Qwen3-MoE attention_dropout requires eager, SDPA or FA2 (Ulysses when CP is enabled)")
    if config.impl == "hf":
        reason = None
    elif attn == "eager":
        reason = "eager attention"
    elif attn == "sdpa" and text.sliding_window is not None:
        reason = "sliding-window SDPA"
    elif text.attention_dropout:
        reason = "attention_dropout"
    elif text.hidden_act not in ("silu", "swish") and has_routed_layers(text, config):
        reason = f"routed expert activation {text.hidden_act!r}"
    else:
        return "custom"

    if text.sliding_window is not None and config.cp > 1 and config.cp_style == "ring":
        raise ValueError("HF Qwen3-MoE sliding-window attention requires Ulysses for CP")
    if reason and (
        config.impl == "custom"
        or (isinstance(config.ep, int) and config.ep > 1)
        or config.ep_comm_backend != "torch"
        or config.fp8
        or (config.ac is not None and config.ac.mode == "selective")
        or config.debug.force_balanced_routing
    ):
        raise ValueError(f"Qwen3-MoE {reason} requires the HF implementation and compatible trainer settings")
    return "hf"
