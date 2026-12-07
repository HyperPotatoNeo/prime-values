import logging
import os
import time
from pathlib import Path
from typing import Literal, cast

# Disable transformers hub kernel interception by default. The `kernels` package, when installed,
# causes transformers to auto-replace modules (e.g. mamba-ssm) with hub kernel versions that may
# have incompatible CUDA requirements. We only enable it explicitly for models that need it (GPT-OSS).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
import torch._dynamo
import torch.nn as nn
from huggingface_hub import snapshot_download
from jaxtyping import Float, Int
from torch import Tensor
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, OffloadPolicy, fully_shard
from torch.distributed.tensor.parallel import parallelize_module
from torchtitan.distributed.expert_parallel import ExpertParallel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, PretrainedConfig
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.utils.import_utils import is_flash_attn_3_available

from prime_rl.configs.trainer import (
    ActivationCheckpointConfig,
    CompileConfig,
    ModelConfig,
    TokenizerConfig,
    TrainerConfig,
)
from prime_rl.trainer.distributed import DeepEPExpertParallel
from prime_rl.trainer.lora import apply_lora_to_model, freeze_all_except_lora_and_specified, strip_lora_from_state_dict
from prime_rl.trainer.models import (
    AutoModelForCausalLMPrimeRL,
    PreTrainedModelPrimeRL,
    PrimeLmOutput,
    cast_float_and_contiguous,
    get_custom_vlm_cls,
    supports_custom_impl,
)
from prime_rl.trainer.models.glm_moe_dsa.sparse_mla_attention import Indexer
from prime_rl.trainer.models.layers.checkpointing import (
    get_supported_targets,
    set_selective_activation_checkpointing,
    supports_selective_activation_checkpointing,
    uses_dropout,
)
from prime_rl.trainer.models.layers.fp8_linear import replace_linear_with_fp8_blockwise_linear
from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear, inject_prime_lm_head
from prime_rl.trainer.models.layers.moe import LatentMoE, MoE, TokenChoiceTopKRouter
from prime_rl.trainer.packed_prefix import PackedPrefix, PrefixModelGeometry
from prime_rl.trainer.parallel_dims import ParallelDims
from prime_rl.trainer.qwen3_moe_variants import qwen3_moe_impl
from prime_rl.trainer.weights import (
    ensure_converted_weights,
    load_state_dict_keys,
    prepare_managed_conversion,
)
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import get_logger
from prime_rl.utils.sequence import (
    VALIDATED_FA4_VERSION,
    VARLEN_ATTENTION,
    PackedContextParallel,
    PackedSequenceMetadata,
    get_cu_seqlens_from_position_ids,
    model_supports_sequence_packing,
    qwen35_delta_requires_single_sequence,
    qwen35_dense_fa4_qualified,
    select_attn_implementation,
    validate_olmicro_context_parallelism,
)
from prime_rl.utils.utils import format_time
from prime_rl.utils.vlm import get_language_model, get_vision_encoder, is_vlm_architecture


def pre_download_model(model_name: str) -> None:
    """Pre-download model from HuggingFace Hub so all nodes have cached weights before training."""
    if Path(model_name).exists():
        get_logger().info(f"Model {model_name} found at local path, skipping download")
        return
    get_logger().info(f"Pre-downloading model {model_name}")
    t0 = time.perf_counter()
    path = snapshot_download(repo_id=model_name, repo_type="model")
    get_logger().debug(
        f"Finished pre-downloading model {model_name} to {path} in {format_time(time.perf_counter() - t0)}"
    )


def _patch_qwen3_5_moe_conversion_mapping():
    """Fix Qwen3.5 MoE conversion mapping incorrectly applying qwen2_moe expert weight splitting.

    Qwen3.5 MoE stores expert weights as fused 3D tensors natively in the checkpoint
    (e.g. experts.gate_up_proj [num_experts, 2*intermediate, hidden]). The upstream mapping
    incorrectly maps qwen3_5_moe → qwen2_moe, which assumes per-expert 2D checkpoint weights,
    causing revert_weight_conversion to produce wrong shapes during weight broadcasting.

    Remove once an official Transformers release fixes this.
    """
    from transformers.conversion_mapping import (
        get_checkpoint_conversion_mapping,
        register_checkpoint_conversion_mapping,
    )

    # qwen3_5_moe_text: keep only the qwen3_5_text renaming, remove qwen2_moe expert conversion
    qwen3_5_text_mapping = get_checkpoint_conversion_mapping("qwen3_5_text")
    if qwen3_5_text_mapping is not None:
        register_checkpoint_conversion_mapping("qwen3_5_moe_text", qwen3_5_text_mapping, overwrite=True)

    # qwen3_5_moe: remove the qwen2_moe fallback entirely
    register_checkpoint_conversion_mapping("qwen3_5_moe", [], overwrite=True)


def _patch_qwen3_5_text_position_ids():
    """Fix Qwen3.5 passing 3D MRoPE position_ids to decoder layers instead of 2D text_position_ids.

    Upstream fix: https://github.com/huggingface/transformers/pull/44399
    Remove once an official Transformers release includes this fix.
    """
    import inspect

    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextModel
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer, Qwen3_5MoeTextModel

    for text_model_cls, decoder_layer_cls in [
        (Qwen3_5TextModel, Qwen3_5DecoderLayer),
        (Qwen3_5MoeTextModel, Qwen3_5MoeDecoderLayer),
    ]:
        source = inspect.getsource(text_model_cls.forward)
        if "decoder_layer" in source and "position_ids=text_position_ids" in source.split("decoder_layer")[-1]:
            continue  # already fixed upstream

        if getattr(decoder_layer_cls.forward, "_prl_position_ids_patched", False):
            continue
        _original_forward = decoder_layer_cls.forward

        def _make_patched_forward(original):
            def _patched_forward(self, hidden_states, position_ids=None, **kwargs):
                if position_ids is not None and position_ids.ndim == 3:
                    position_ids = position_ids[0]
                return original(self, hidden_states, position_ids=position_ids, **kwargs)

            _patched_forward._prl_position_ids_patched = True
            return _patched_forward

        decoder_layer_cls.forward = _make_patched_forward(_original_forward)


def _patch_qwen3_5_linear_attn_varlen():
    """Thread cu_seqlens through Qwen3.5 GatedDeltaNet so packed batches don't
    leak conv/SSM state across sequences.

    HF's forward hardcodes seq_idx=None for causal_conv1d and omits cu_seqlens
    for chunk_gated_delta_rule, so packed RL training sees ~0.23 Mismatch KL vs
    vLLM (target <0.01). Mirrors the NemotronH mamba fix.
    """
    import torch.nn.functional as F
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5GatedDeltaNet,
        Qwen3_5TextModel,
        apply_mask_to_padding_states,
    )

    from prime_rl.trainer.models.layers.packed_conv import packed_causal_conv1d
    from prime_rl.trainer.packed_prefix import QWEN35_GDN_CHUNK_SIZE

    if getattr(Qwen3_5GatedDeltaNet.forward, "_prl_varlen_patched", False):
        return

    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

    original_attention = Qwen3_5Attention.forward

    def _attention_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        *,
        binary_layout=None,
        **kwargs,
    ):
        if binary_layout is not None:
            from prime_rl.trainer.qwen35_prefix import binary_qwen_attention

            return binary_qwen_attention(self, hidden_states, position_embeddings, binary_layout)
        return original_attention(
            self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs
        )

    Qwen3_5Attention.forward = _attention_forward
    _gdn_orig = Qwen3_5GatedDeltaNet.forward

    def _gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, cu_seqlens=None, prefix_layout=None):
        if (cu_seqlens is None and prefix_layout is None) or cache_params is not None:
            return _gdn_orig(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask)

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        conv_fn = getattr(self, "causal_conv1d_fn", None)
        if prefix_layout is not None:
            if prefix_layout.ordered_judge_gradients:
                from prime_rl.trainer.qwen35_prefix import SharedConvHalo

                tape = SharedConvHalo.apply(mixed_qkv, prefix_layout, self.conv1d.kernel_size[0] - 1)
            else:
                tape = F.pad(mixed_qkv, (0, 1)).index_select(2, prefix_layout.conv_tape)
            mixed_qkv = packed_causal_conv1d(tape, self.conv1d, prefix_layout.conv_offsets)
            mixed_qkv = mixed_qkv.index_select(2, prefix_layout.conv_outputs)
        elif conv_fn is not None:
            seg_lens = cu_seqlens[1:] - cu_seqlens[:-1]
            seq_idx = torch.repeat_interleave(
                torch.arange(seg_lens.numel(), dtype=torch.int32, device=hidden_states.device),
                seg_lens,
            ).unsqueeze(0)
            mixed_qkv = conv_fn(
                x=mixed_qkv,
                weight=self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.activation,
                seq_idx=seq_idx,
            )
        else:
            mixed_qkv = packed_causal_conv1d(mixed_qkv, self.conv1d, cu_seqlens)

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        # Transformers 5.19 moved kernel attributes to module-level dispatch.
        # Use the pinned FLA differentiable packed kernel directly for training.
        if prefix_layout is not None:
            from prime_rl.trainer.qwen35_prefix import prefix_delta_rule

            core_attn_out = prefix_delta_rule(query, key, value, g, beta, prefix_layout)
        else:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            core_attn_out, _ = chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                chunk_size=QWEN35_GDN_CHUNK_SIZE,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    _gdn_forward._prl_varlen_patched = True
    Qwen3_5GatedDeltaNet.forward = _gdn_forward

    _dec_orig = Qwen3_5DecoderLayer.forward

    def _dec_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        cu_seqlens=None,
        prefix_layout=None,
        **kwargs,
    ):
        if position_ids is not None and position_ids.ndim == 3:
            position_ids = position_ids[0]
        if getattr(self, "block_type", getattr(self, "layer_type", None)) != "linear_attention":
            if prefix_layout is not None:
                kwargs["binary_layout"] = prefix_layout
            return _dec_orig(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=None if prefix_layout is not None else attention_mask,
            cu_seqlens=cu_seqlens,
            prefix_layout=prefix_layout,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states

    Qwen3_5DecoderLayer.forward = _dec_forward

    _text_orig = Qwen3_5TextModel.forward

    def _text_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        attn_impl = getattr(self.config, "_attn_implementation", None)
        stable_packing = getattr(self, "_prime_stable_packing", False)
        if stable_packing and (
            position_ids is None or past_key_values is not None or attention_mask is not None or use_cache
        ):
            raise ValueError("Stable Qwen packing requires explicit positions and uncached, padding-free training")
        prefix_layout = kwargs.pop("prefix_layout", None)
        if prefix_layout is not None:
            # Hugging Face's pretrained loader can leave the RL actor in eval mode with autograd enabled.
            if not self.training and (not torch.is_grad_enabled() or self.config.attention_dropout):
                raise ValueError("Shared-prefix backward requires gradients and zero dropout on an eval-mode actor")
            if not stable_packing or kwargs or position_ids.ndim != 2:
                raise ValueError("Shared-prefix forward requires plain packed policy inputs")
            from prime_rl.trainer.qwen35_prefix import prefix_text_forward

            return prefix_text_forward(self, prefix_layout, input_ids, inputs_embeds, position_ids)
        cu_seqlens = None
        if attn_impl in VARLEN_ATTENTION and position_ids is not None:
            pids = position_ids
            if pids.ndim == 3:
                pids = pids[0]
            cu_seqlens, max_length = get_cu_seqlens_from_position_ids(pids)
            if stable_packing:
                if pids.ndim != 2 or pids.shape[0] != 1 or pids[0, 0] != 0:
                    raise ValueError("Stable Qwen packing requires batch-one positions starting at zero")
                if not ((pids[:, 1:] == pids[:, :-1] + 1) | (pids[:, 1:] == 0)).all():
                    raise ValueError("Stable Qwen packing requires contiguous positions within each sequence")
                # Force the same varlen path (FA2 or HF FA4) for singleton and
                # packed inputs. Otherwise HF dispatches the former to a different
                # kernel whose BF16 rounding can drift through later layers.
                kwargs.update(
                    cu_seq_lens_q=cu_seqlens,
                    cu_seq_lens_k=cu_seqlens,
                    max_length_q=max_length,
                    max_length_k=max_length,
                    # Repeated BF16 backward must not depend on atomic
                    # accumulation order, especially under opposing credit.
                    # FA3 has no deterministic backward at head_dim 256.
                    deterministic=True,
                )
        kwargs["cu_seqlens"] = cu_seqlens
        return _text_orig(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    Qwen3_5TextModel.forward = _text_forward


# Add filter to the standard logging module for transformers.modeling_utils to supress the
# flash attention dtype warnings since FSDP is used to handle mixed precision.
transformers_modeling_utils_logger = logging.getLogger("transformers.modeling_utils")
transformers_modeling_utils_logger.addFilter(
    lambda record: "Flash Attention 2 only supports torch.float16 and torch.bfloat16 dtypes" not in record.getMessage()
)

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

# We increase the torch.compile recompile limit and cache size as we found this
# necessary for training INTELLECT-3 with Muon.
torch._dynamo.config.recompile_limit = 16  # default: 8
torch._dynamo.config.cache_size_limit = 64  # default: 8


def freeze_vision_encoder(model: nn.Module, override_attr: str | None = None) -> None:
    logger = get_logger()
    vision_encoder = get_vision_encoder(model, override=override_attr)
    if vision_encoder is None:
        raise ValueError("Could not find vision encoder to freeze")
    num_frozen = 0
    for param in vision_encoder.parameters():
        param.requires_grad = False
        num_frozen += 1
    logger.info(f"Froze {num_frozen} parameters in vision encoder")


def freeze_moe_router(model: nn.Module) -> None:
    """Freeze MoE router parameters to maintain stable routing during training."""
    logger = get_logger()
    language_model = get_language_model(model)
    num_frozen = 0

    for layer in language_model.layers:
        mlp = layer.mlp if hasattr(layer, "mlp") else layer.feed_forward if hasattr(layer, "feed_forward") else None
        if mlp is None:
            continue

        # Custom implementation: MoE/LatentMoE class with router attribute
        if isinstance(mlp, (MoE, LatentMoE)):
            for param in mlp.router.parameters():
                param.requires_grad = False
                num_frozen += 1
        # HuggingFace implementation: gate attribute (nn.Linear)
        elif hasattr(mlp, "gate") and isinstance(mlp.gate, nn.Linear):
            for param in mlp.gate.parameters():
                param.requires_grad = False
                num_frozen += 1

    if num_frozen == 0:
        raise ValueError("No MoE router parameters found to freeze. Is this a MoE model?")

    logger.info(f"Froze {num_frozen} MoE router parameters")


def apply_fp32_moe_router(model: nn.Module) -> None:
    """Enable FP32 routing and record the critic state that must retain FP32 when published.

    The trainer applies the matching FSDP mixed precision policy in setup_fsdp.
    """
    critic = model if isinstance(model, ValueFunctionModel) else None
    root = critic if critic is not None else get_language_model(model)
    keys = set()
    num_routers = 0
    for name, mlp in root.named_modules():
        if not isinstance(mlp, (MoE, LatentMoE)):
            continue
        mlp.router.to(torch.float32)
        if isinstance(mlp.router, TokenChoiceTopKRouter):
            mlp.router.fp32_gate = True
        if critic is not None:
            keys.update(f"{name}.router.{key}" for key in mlp.router.state_dict())
            if mlp.expert_bias is not None:
                mlp.expert_bias = mlp.expert_bias.float()
                keys.add(f"{name}.expert_bias")
        num_routers += 1

    if critic is not None:
        critic.fp32_router_state_keys = frozenset(keys)
    if num_routers:
        get_logger().info(f"Running {num_routers} MoE router gates in fp32")


def freeze_sparse_indexer(model: nn.Module) -> None:
    """Freeze DSA sparse-attention indexer parameters.

    The indexer's `compute_sparse_indices` forward runs under `torch.no_grad()`, so its
    params never receive a gradient and cannot be trained. Left with requires_grad=True
    they stay stateless in the optimizer, which breaks strict checkpoint resume: DCP
    materializes optimizer state for every requires_grad param at load time, but the
    stateless params were never saved -> "Missing key in checkpoint state_dict". Freezing
    them keeps the saved and loaded optimizer state symmetric.
    """
    logger = get_logger()
    num_frozen = 0

    for module in model.modules():
        if isinstance(module, Indexer):
            for param in module.parameters():
                param.requires_grad = False
                num_frozen += 1

    if num_frozen > 0:
        logger.info(f"Froze {num_frozen} sparse indexer parameters")


def apply_force_balanced_routing(model: nn.Module) -> None:
    """Force MoE token-choice routers into round-robin assignment for fake-data smoke tests."""
    logger = get_logger()
    language_model = get_language_model(model)
    num_routers = 0

    for layer in language_model.layers:
        mlp = layer.mlp if hasattr(layer, "mlp") else layer.feed_forward if hasattr(layer, "feed_forward") else None
        if isinstance(mlp, (MoE, LatentMoE)):
            mlp.router.force_balanced = True
            num_routers += 1

    if num_routers == 0:
        raise ValueError("No MoE routers found to force-balance. Is this a custom-impl MoE model?")

    logger.warning(
        f"Forced balanced routing on {num_routers} MoE layers (debug.force_balanced_routing=True). "
        "Expert assignment is round-robin; gradient flow through the router is broken."
    )


def is_tt_moe_model(model: nn.Module) -> bool:
    return hasattr(model.config, "num_experts") or hasattr(model.config, "n_routed_experts")


def configure_moe_ep_backend(model: nn.Module, config: ModelConfig) -> None:
    backend = config.ep_comm_backend
    if backend == "deepep":
        from prime_rl.trainer.distributed.deepep import configure_num_sms

        configure_num_sms(config.deepep_num_sms)
    language_model = get_language_model(model)
    for transformer_block in language_model.layers:
        if not isinstance(transformer_block.mlp, (MoE, LatentMoE)):
            continue
        transformer_block.mlp.set_ep_comm_backend(backend)
        transformer_block.mlp.set_deepep_token_chunk_size(config.deepep_token_chunk_size)


def get_load_balance_stats(
    model: nn.Module, reset_stats: bool = True, try_to_avoid_padding_experts: bool = True
) -> dict[str, Tensor | None]:
    per_layer_max_vio = []
    per_layer_routing_confidence = []
    language_model = get_language_model(model)
    for transformer_block in language_model.layers:
        # This is necessary for models that have mixed dense layers
        block_mlp = getattr(transformer_block, "mlp", None)
        if block_mlp is None or not hasattr(block_mlp, "tokens_per_expert"):
            continue
        tokens_per_expert: torch.Tensor = block_mlp.tokens_per_expert
        num_routed_tokens = tokens_per_expert.sum() / block_mlp.router.top_k
        if try_to_avoid_padding_experts:
            tokens_per_expert = tokens_per_expert.sort(dim=0, descending=True).values[block_mlp.router.top_k :]
        balanced_load = tokens_per_expert.mean()
        max_vio = (tokens_per_expert.max() - balanced_load) / balanced_load
        per_layer_max_vio.append(max_vio.detach())

        routing_confidence = block_mlp.routing_confidence_sum / num_routed_tokens
        per_layer_routing_confidence.append(routing_confidence.detach())

        if reset_stats:
            block_mlp.tokens_per_expert.zero_()
            block_mlp.routing_confidence_sum.zero_()
    if len(per_layer_max_vio) == 0:
        return {"max_vio": None, "routing_confidence": None}
    return {
        "max_vio": torch.stack(per_layer_max_vio),
        "routing_confidence": torch.stack(per_layer_routing_confidence),
    }


class ValueFunctionModel(nn.Module):
    """Text language-model backbone with its token logits replaced by a value head."""

    fp32_router_state_keys: frozenset[str] = frozenset()

    def __init__(self, causal_lm: nn.Module, output_size: int):
        super().__init__()
        self.config = causal_lm.config
        self._prime_conversion_cls = type(causal_lm) if isinstance(causal_lm, PreTrainedModelPrimeRL) else None
        self._is_vlm = getattr(causal_lm, "_is_vlm", False)
        self.model = get_language_model(causal_lm)
        # Critic checkpoints call the backbone "model"; the pretrained HF model owns its source name.
        self._hf_backbone_path = next(name for name, module in causal_lm.named_modules() if module is self.model)
        text_config = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        old_head = causal_lm.lm_head
        self.value_head = nn.Linear(
            text_config.hidden_size,
            output_size,
            device=old_head.weight.device,
            dtype=old_head.weight.dtype,
        )

    def pretrained_backbone_state(self, state: dict, snapshot_path: Path) -> dict:
        """Return load destinations for the pretrained backbone. The value head starts fresh."""
        state = {key: value for key, value in state.items() if not key.startswith("value_head.")}
        if self._prime_conversion_cls is not None or self._hf_backbone_path == "model":
            return state
        # Full VLM snapshots keep the text module nested. Older text-only snapshots
        # may already use critic names. Choose a complete namespace before DCP loads.
        keys = set(load_state_dict_keys(snapshot_path))
        nested = {f"{self._hf_backbone_path}.{key.removeprefix('model.')}": value for key, value in state.items()}
        if nested.keys() <= keys:
            return nested
        if state.keys() <= keys:
            return state
        raise ValueError(
            f"Pretrained snapshot lacks a complete critic backbone at {self._hf_backbone_path!r} or 'model'"
        )

    def init_value_head(self) -> None:
        self.value_head.reset_parameters()

    @property
    def supports_packed_sequences(self) -> bool:
        """Whether reset position IDs create true varlen attention boundaries."""
        return self._prime_conversion_cls is not None and model_supports_sequence_packing(self)

    @property
    def supports_packed_sequence_metadata(self) -> bool:
        return bool(getattr(self._prime_conversion_cls, "supports_packed_sequence_metadata", False))

    def init_buffers_post_meta(self) -> None:
        if self._prime_conversion_cls is not None:
            self._prime_conversion_cls.init_buffers_post_meta(self)
        else:
            fix_model_post_empty(self)

    def forward(
        self,
        input_ids: Int[Tensor, "batch seq"],
        position_ids: Int[Tensor, "batch seq"],
        packing_metadata: PackedSequenceMetadata | None = None,
    ) -> Float[Tensor, "batch seq output"]:
        kwargs = {}
        if packing_metadata is not None:
            if not model_supports_packed_sequence_metadata(self):
                raise ValueError("This value backbone does not support explicit packing metadata")
            kwargs["packing_metadata"] = packing_metadata
        outputs = self.model(input_ids=input_ids, position_ids=position_ids, **kwargs)
        hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        return self.value_head(hidden_states).float()


def get_value_model(
    config: ModelConfig,
    output_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> ValueFunctionModel:
    """Build a dedicated critic serving copy in its selected precision."""
    # The trainer's FP8 option also controls grouped expert GEMMs at model construction.
    serving_config = config.model_copy(update={"fp8": False})
    model = ValueFunctionModel(get_model(serving_config, device=device, dtype=dtype), output_size)
    model.init_value_head()
    if config.moe_router_dtype == "float32":
        apply_fp32_moe_router(model)
    return model


def get_model(
    config: ModelConfig,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.bfloat16,
    *,
    checkpoint_source_attn: str | None = None,
) -> nn.Module:
    logger = get_logger()
    _reject_legacy_fa4(config)
    logger.info(
        f"Loading model config (name={config.name}, attn={config.attn}, trust_remote_code={config.trust_remote_code})"
    )

    is_vlm_training = config.vlm is not None

    # The only HF config load: ``auto`` is resolved against this config, not a second read.
    model_config = cast(
        PretrainedConfig,
        AutoConfig.from_pretrained(
            config.name,
            attn_implementation=None if config.attn == "auto" else config.attn,
            trust_remote_code=config.trust_remote_code,
        ),
    )
    resolved = resolve_attn_implementation(config, model_config)
    if resolved.attn != config.attn:
        # HF's setter also updates every sub-config, as from_pretrained(attn_implementation=...) does.
        model_config._attn_implementation = resolved.attn
    config = resolved
    validate_olmicro_context_parallelism(getattr(model_config, "model_type", None), cp=config.cp)
    qwen35_single_sequence = False
    if getattr(model_config, "model_type", "").startswith("qwen3_5"):
        qwen35_single_sequence = qwen35_delta_requires_single_sequence(
            model_config.to_dict(), impl=config.impl, cp=config.cp, cp_style=config.cp_style, vlm=is_vlm_training
        )
    model_config.use_cache = False
    is_vlm_arch = is_vlm_architecture(model_config)

    if is_vlm_training:
        logger.info(f"Detected vision-language model: {config.name}")
        if config.optimization_dtype != "bfloat16" or config.reduce_dtype != "bfloat16":
            raise ValueError(
                "VLM models must use optimization_dtype='bfloat16' and reduce_dtype='bfloat16' to match vLLM inference."
            )

    # GPT-OSS only supports FlashAttention via kernels-community/vllm-flash-attn3, which requires Hopper (SM 90).
    # On other architectures (e.g. Blackwell), users must fall back to eager attention.
    HOPPER_MAJOR = 9
    if getattr(model_config, "model_type", "") == "gpt_oss":
        if config.attn != "eager":
            major, minor = torch.cuda.get_device_capability()
            if major != HOPPER_MAJOR:
                raise ValueError(
                    f"GPT-OSS requires 'attn = \"eager\"' on non-Hopper GPUs (detected SM {major}{minor}). "
                    f"The only flash attention kernel supported by GPT-OSS (kernels-community/vllm-flash-attn3) is Hopper-only. "
                    f'Set [trainer.model] attn = "eager" in your config.'
                )
        # Enable hub kernels for GPT-OSS (disabled by default to avoid interfering with other models).
        import transformers.integrations.hub_kernels as _hub_kernels

        _hub_kernels._kernels_enabled = True

    if getattr(model_config, "model_type", "").startswith("qwen3_5"):
        _patch_qwen3_5_moe_conversion_mapping()
        if config.cp == 1:
            _patch_qwen3_5_text_position_ids()
            _patch_qwen3_5_linear_attn_varlen()
    for subconfig_key in getattr(model_config, "sub_configs", {}):
        subconfig = getattr(model_config, subconfig_key, None)
        if subconfig is not None and hasattr(subconfig, "use_cache"):
            subconfig.use_cache = False
    model_config.use_grouped_mm = config.moe_use_grouped_mm
    model_config.fp8 = config.fp8

    if config.index_cache is not None:
        model_config.use_index_cache = True
        model_config.index_topk_freq = config.index_cache.topk_freq
        model_config.index_topk_pattern = config.index_cache.topk_pattern
        # Explicit override supersedes the model's native IndexShare schedule.
        model_config.indexer_types = None
    else:
        # Auto-enable IndexShare from the model's own indexer schedule (e.g. GLM-5.2). The model
        # reads `indexer_types` directly: shared layers reuse cached indices and carry no indexer weights.
        indexer_types = getattr(model_config, "indexer_types", None)
        if indexer_types and any(t == "shared" for t in indexer_types):
            model_config.use_index_cache = True
            logger.info(
                f"Auto-enabled IndexShare from indexer_types schedule "
                f"({sum(t == 'full' for t in indexer_types)}/{len(indexer_types)} full layers)"
            )

    # Ensure pad_token_id is set (some models like Qwen3MoE don't have it).
    # In transformers v5, token IDs moved from PretrainedConfig to GenerationConfig.
    if not hasattr(model_config, "pad_token_id") or model_config.pad_token_id is None:
        gen_config = GenerationConfig.from_model_config(model_config)
        # Use `is not None` instead of truthiness: token ID 0 is valid.
        pad_token_id = next(
            (
                v
                for v in [gen_config.pad_token_id, gen_config.eos_token_id, getattr(model_config, "eos_token_id", None)]
                if v is not None
            ),
            None,
        )
        # Some HF configs (e.g. Llama 3.2) set pad_token_id to a list, which
        # crashes both huggingface_hub's strict setter and transformers'
        # GenerationConfig.validate(). Unwrap before assigning.
        if isinstance(pad_token_id, list):
            pad_token_id = pad_token_id[0]
        model_config.pad_token_id = pad_token_id

    # Handle list pad_token_id that was already set on the config (not from our
    # fallback above, but directly in the model's config.json).
    if isinstance(getattr(model_config, "pad_token_id", None), list):
        model_config.pad_token_id = model_config.pad_token_id[0]

    # NOTE: For VLM models, we do NOT propagate dtype to sub_configs.
    # The model should load in its default dtype (bf16) to match vLLM inference.
    # The FSDP MixedPrecisionPolicy handles compute dtype separately.

    logger.debug(f"Loaded model config ({model_config.to_dict()})")

    # NemotronH: transformers' Mamba2 mixer __init__ calls lazy_load_kernel("mamba-ssm" /
    # "causal-conv1d") whenever config.use_mamba_kernels is set. That hub-kernel path is gated only
    # by whether the `kernels` package is importable (NOT by USE_HUB_KERNELS) and resolves from the
    # HF Hub, which hard-crashes under HF_HUB_OFFLINE=1. prime-rl swaps in its own mamba_ssm Triton
    # SSD kernels via _patch_mamba2_use_triton_ssd, so the hub kernels are redundant; disable them
    # to keep model init offline-safe.
    if getattr(model_config, "model_type", "") == "nemotron_h":
        model_config.use_mamba_kernels = False

    if config.debug.num_layers is not None:
        # VLM configs nest num_hidden_layers under text_config
        target_config = getattr(model_config, "text_config", model_config)
        num_hidden_layers = min(config.debug.num_layers, target_config.num_hidden_layers)
        logger.warning(
            f"Setting the number of layers to {config.debug.num_layers} in the model config. This means {target_config.num_hidden_layers - num_hidden_layers} layers will not be loaded."
        )
        target_config.num_hidden_layers = num_hidden_layers

    # Determine the implementation to use
    custom_vlm_cls = get_custom_vlm_cls(model_config) if is_vlm_arch else None
    if model_config.model_type == "qwen3_moe":
        # The checkpoint verifier may substitute SDPA only to instantiate state on CPU.
        # Its owner and expert parameter names must still match the training implementation.
        impl_to_use = qwen3_moe_impl(model_config, config, attn=checkpoint_source_attn or config.attn)
        logger.info(f"Selected Qwen3-MoE implementation: {impl_to_use}")
    elif config.impl == "auto":
        if is_vlm_arch:
            impl_to_use = "custom" if custom_vlm_cls is not None else "hf"
        else:
            impl_to_use = "custom" if supports_custom_impl(model_config) else "hf"
        logger.info(f"Auto-selected implementation: {impl_to_use}")
    else:
        impl_to_use = config.impl

    if impl_to_use == "custom" and custom_vlm_cls is not None:
        model_cls = custom_vlm_cls
    elif is_vlm_arch:
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    else:
        match impl_to_use:
            case "hf":
                model_cls = AutoModelForCausalLM
            case "custom":
                model_cls = AutoModelForCausalLMPrimeRL

    load_model_start_time = time.perf_counter()
    # HF VLM models require torch_dtype; custom PrimeRL models and text Auto models use dtype
    use_torch_dtype = is_vlm_arch and model_cls is not custom_vlm_cls
    dtype_kwarg = {"torch_dtype": dtype} if use_torch_dtype else {"dtype": dtype}
    if device == torch.device("meta"):
        with device:
            logger.info(f"Loading model {config.name} using {model_cls.__name__} to meta device")
            model = model_cls.from_config(model_config, trust_remote_code=config.trust_remote_code, **dtype_kwarg)
    else:
        # A torch.device context asks Transformers to use its device-map path,
        # which requires the optional ``accelerate`` package. Load once on CPU
        # and move explicitly for standalone serving copies such as the value
        # evaluator; distributed trainers continue to use the meta/DCP path.
        logger.info(f"Loading model {config.name} using {model_cls.__name__} to CPU")
        model = model_cls.from_pretrained(
            pretrained_model_name_or_path=config.name,
            config=model_config,
            trust_remote_code=config.trust_remote_code,
            **dtype_kwarg,
        )
        if device.type != "cpu":
            logger.info(f"Moving model {config.name} to {device}")
            model.to(device)
    logger.debug(f"Loaded model {config.name} in {time.perf_counter() - load_model_start_time:.2f} seconds")

    if config.cp > 1 and config.cp_style == "ulysses" and not is_vlm_training:
        text_type = model_config.get_text_config().model_type
        if text_type == "qwen3_5_text":
            from prime_rl.trainer.models.layers.qwen35_cp_dense import install_dense_qwen35_cp

            install_dense_qwen35_cp(model)
            model.supports_packed_context_parallel = True
        elif text_type == "qwen3_5_moe_text" and impl_to_use == "custom":
            model.supports_packed_context_parallel = True

    if qwen35_single_sequence or (model_config.model_type == "olmicro" and impl_to_use == "hf"):
        model.requires_single_sequence = True

    # For VLM models, optionally freeze the vision encoder
    if is_vlm_training and config.vlm.freeze_vision_encoder:
        freeze_vision_encoder(model, override_attr=config.vlm.vision_encoder_attr)

    assert model.lm_head.weight.dtype == dtype, (
        f"LM head dtype wasnt loaded correctly {model.lm_head.weight.dtype} != {dtype}"
    )
    return model


def setup_tokenizer(config: TokenizerConfig) -> PreTrainedTokenizer:
    logger = get_logger()
    tokenizer = AutoTokenizer.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)
    if config.chat_template is not None:
        path = Path(config.chat_template)
        if path.is_file():
            logger.info(f"Loading custom chat template from file: {path}")
            tokenizer.chat_template = path.read_text()
            logger.debug(f"Chat template content:\n{tokenizer.chat_template}")
        else:
            logger.info("Using inline custom chat template")
            tokenizer.chat_template = config.chat_template
    tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def setup_fsdp(model: nn.Module, config: ModelConfig, parallel_dims: ParallelDims):
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=DTYPE_MAP[config.reduce_dtype])
    offload_policy: OffloadPolicy = CPUOffloadPolicy(pin_memory=True) if config.fsdp_cpu_offload else OffloadPolicy()

    fsdp_config = {
        "mp_policy": mp_policy,
        "offload_policy": offload_policy,
        "reshard_after_forward": config.reshard_after_forward,
    }

    hsdp_mesh = parallel_dims.get_mesh("hsdp")

    dp_mod_ep_mesh: DeviceMesh | None = None
    if parallel_dims.ep_enabled:
        dp_mod_ep_mesh_dim_names = []
        if parallel_dims.dp_replicate_enabled:
            dp_mod_ep_mesh_dim_names.append("dp_replicate")
        dp_mod_ep_mesh_dim_names.append("dp_shard_mod_ep")

        dp_mod_ep_mesh = parallel_dims.world_mesh[tuple(dp_mod_ep_mesh_dim_names)]

    is_vlm_training = config.vlm is not None
    if is_vlm_training:
        vision_encoder = get_vision_encoder(model, override=config.vlm.vision_encoder_attr)
        if vision_encoder is None:
            raise ValueError(f"VLM model {config.name} has no recognized vision encoder")

        fully_shard(vision_encoder, mesh=hsdp_mesh, **fsdp_config)
        get_logger().info(f"Applied FSDP to vision encoder (frozen={config.vlm.freeze_vision_encoder})")

    language_model = get_language_model(model, override=config.vlm.language_model_attr if is_vlm_training else None)
    transformer_layers = language_model.layers

    for transformer_block in transformer_layers:
        block_mlp = getattr(transformer_block, "mlp", None)
        if parallel_dims.ep_enabled and block_mlp is not None and isinstance(block_mlp, (MoE, LatentMoE)):
            fully_shard(block_mlp.experts, mesh=dp_mod_ep_mesh, **fsdp_config)

            block_mlp.experts.set_gradient_divide_factor(parallel_dims.fsdp_gradient_divide_factor)

        if config.moe_router_dtype == "float32" and isinstance(block_mlp, (MoE, LatentMoE)):
            # Own FSDP unit with an fp32 policy so the gate weight is not cast to
            # bf16 for forward and its gradients reduce in fp32.
            fully_shard(
                block_mlp.router,
                mesh=hsdp_mesh,
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32),
                offload_policy=offload_policy,
                reshard_after_forward=config.reshard_after_forward,
            )

        fully_shard(
            transformer_block,
            mesh=hsdp_mesh,
            **fsdp_config,
        )

    head_module = getattr(model, "value_head", getattr(model, "lm_head", None))
    shard_norm_and_head = isinstance(model, ValueFunctionModel) or (
        hasattr(model, "config") and not model.config.tie_word_embeddings
    )

    if shard_norm_and_head:
        # This optimization breaks weight tying
        embed_module = getattr(language_model, "embed_tokens", None) or getattr(language_model, "embeddings", None)
        fully_shard(
            embed_module,
            mesh=hsdp_mesh,
            **fsdp_config,
        )
        norm_module = getattr(language_model, "norm", None) or language_model.norm_f
        fully_shard(
            [head_module, norm_module],
            mesh=hsdp_mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=False,
        )
    else:
        get_logger().warning("Model uses tied word embeddings, so skipping the last-layer no-reshard optimization.")

    fully_shard(
        model,
        mesh=hsdp_mesh,
        mp_policy=mp_policy,
        offload_policy=offload_policy,
        reshard_after_forward=config.reshard_after_forward,
    )

    if not parallel_dims.ep_enabled:
        return

    # if EP is enabled, d2h syncs in the dispatch/combine can interfere with FSDP prefetch, that's why we set it below manually
    # the rest of the function handles only that

    transformer_blocks = list(language_model.layers)
    next_transformer_blocks = transformer_blocks[1:] + [None]

    embed_module = getattr(language_model, "embed_tokens", None) or getattr(language_model, "embeddings", None)
    if embed_module is not None and len(language_model.layers) > 0:
        if shard_norm_and_head:
            embed_module.set_modules_to_forward_prefetch([transformer_blocks[0]])

    for transformer_block, next_transformer_block in zip(transformer_blocks, next_transformer_blocks):
        if next_transformer_block is not None:
            next_mlp = getattr(next_transformer_block, "mlp", None)
            if next_mlp is not None and isinstance(next_mlp, (MoE, LatentMoE)):
                prefetch_modules = [next_transformer_block]
                if isinstance(next_mlp.router, FSDPModule):
                    prefetch_modules.append(next_mlp.router)
                prefetch_modules.append(next_mlp.experts)
                transformer_block.set_modules_to_forward_prefetch(prefetch_modules)
            else:
                transformer_block.set_modules_to_forward_prefetch([next_transformer_block])
        elif language_model.norm is not None and head_module is not None:
            if shard_norm_and_head:
                transformer_block.set_modules_to_forward_prefetch([language_model.norm, head_module])

    # backward
    reversed_transformer_blocks = list(reversed(language_model.layers))
    prev_transformer_blocks = reversed_transformer_blocks[1:] + [None]

    if language_model.norm is not None and head_module is not None and len(language_model.layers) > 0:
        if shard_norm_and_head:
            head_module.set_modules_to_backward_prefetch([reversed_transformer_blocks[0]])
        else:
            model.set_modules_to_backward_prefetch([reversed_transformer_blocks[0]])

    for transformer_block, prev_transformer_block in zip(reversed_transformer_blocks, prev_transformer_blocks):
        if prev_transformer_block is not None:
            prev_mlp = getattr(prev_transformer_block, "mlp", None)
            if prev_mlp is not None and isinstance(prev_mlp, (MoE, LatentMoE)):
                prefetch_modules = [prev_transformer_block, prev_mlp.experts]
                if isinstance(prev_mlp.router, FSDPModule):
                    prefetch_modules.append(prev_mlp.router)
                transformer_block.set_modules_to_backward_prefetch(prefetch_modules)
            else:
                transformer_block.set_modules_to_backward_prefetch([prev_transformer_block])
        elif embed_module is not None:
            if shard_norm_and_head:
                transformer_block.set_modules_to_backward_prefetch([embed_module])


def _materialize_validation_model(model, *, device):
    # Module.to_empty may replace a shared parameter once per module. Preserve
    # actual pre-shard aliases and the native model's declared embedding tie.
    first, aliases = {}, []
    for name, param in model.named_parameters(remove_duplicate=False):
        canonical = first.setdefault(id(param), name)
        if canonical != name:
            aliases.append((name, canonical))
    model.to_empty(device=device)
    for name, canonical in aliases:
        target = model.get_parameter(canonical)
        if model.get_parameter(name) is not target:
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, target)
    if isinstance(model, PreTrainedModelPrimeRL) and model.config.tie_word_embeddings:
        model.tie_weights()


def load_dcp_from_hf(model: nn.Module, config: ModelConfig, parallel_dims: ParallelDims):
    device = "cpu" if config.fsdp_cpu_offload else "cuda"
    model.to_empty(device=device)
    torch.distributed.barrier()

    def _init_buffers_post_meta():
        if isinstance(model, ValueFunctionModel):
            model.init_buffers_post_meta()
            model.init_value_head()
        elif isinstance(model, PreTrainedModelPrimeRL):
            model.init_buffers_post_meta()
        else:
            fix_model_post_empty(model)

    logger = get_logger()
    if config.debug.random_init:
        logger.warning("Randomly initializing model. Skipping loading weights from HF.")
        _init_buffers_post_meta()
        _move_buffers_to_cuda(model, config)
        return

    if not Path(config.name).exists():
        snapshot_path = Path(snapshot_download(repo_id=config.name, repo_type="model"))
    else:
        logger.info(
            f"Loading model weights from path {config.name}, skipping snapshot download. If this is not expected, please remove the directory {config.name} and run again"
        )
        snapshot_path = Path(config.name)

    # Dynamically convert between different weight formats if needed.
    # All ranks read just the key names (cheap) to determine the path independently.
    # Only master loads the full state dict when conversion is actually needed.
    prime_conversion_cls = None
    if isinstance(model, PreTrainedModelPrimeRL):
        prime_conversion_cls = type(model)
    elif isinstance(model, ValueFunctionModel):
        prime_conversion_cls = model._prime_conversion_cls

    if prime_conversion_cls is not None:
        snapshot_keys = dict.fromkeys(load_state_dict_keys(snapshot_path))
        model_keys = dict.fromkeys(
            key for key in strip_lora_from_state_dict(model.state_dict()) if not key.startswith("value_head.")
        )

        target_format = None
        if prime_conversion_cls.is_hf_state_dict(snapshot_keys) and prime_conversion_cls.is_prime_state_dict(
            model_keys
        ):
            logger.warning(
                "Found HF weight format in snapshot state dict and PrimeRL weight format in model state dict. Trying to auto-convert..."
            )
            target_format = "prime"
            converter = prime_conversion_cls.convert_to_prime

        elif prime_conversion_cls.is_prime_state_dict(snapshot_keys) and prime_conversion_cls.is_hf_state_dict(
            model_keys
        ):
            logger.warning(
                "Found PrimeRL weight format in snapshot state dict and HF weight format in model state dict. Trying to auto-convert..."
            )
            target_format = "hf"
            converter = prime_conversion_cls.convert_to_hf

        if target_format is not None:
            required_keys = set(model_keys)
            if "lm_head.weight" in snapshot_keys:
                # The critic shares the policy's base cache even though it
                # replaces the language-model head with its own value head.
                required_keys.add("lm_head.weight")
            elif model.config.tie_word_embeddings:
                required_keys.discard("lm_head.weight")
            if "PRIME_ELASTIC_CONTEXT" not in os.environ:
                if get_world().is_master:
                    ensure_converted_weights(snapshot_path, target_format, converter, required_keys)
                snapshot_path = snapshot_path / target_format
            else:
                snapshot_path = prepare_managed_conversion(
                    snapshot_path, target_format, converter, required_keys, is_master=get_world().is_master
                )

    # All ranks wait for master rank to finish conversion
    torch.distributed.barrier()

    logger.info(f"Loading weights using HF DCP from {snapshot_path}")
    load_dcp_start_time = time.perf_counter()
    state_dict = model.state_dict()
    state_dict = strip_lora_from_state_dict(state_dict)
    if isinstance(model, ValueFunctionModel):
        state_dict = model.pretrained_backbone_state(state_dict, snapshot_path)
    if model.config.tie_word_embeddings and "lm_head.weight" in state_dict:
        del state_dict["lm_head.weight"]
    dcp_load(
        state_dict,
        storage_reader=HuggingFaceStorageReader(path=snapshot_path.as_posix()),
    )
    # Restore weight tying broken by to_empty() for HF models
    if not isinstance(model, (PreTrainedModelPrimeRL, ValueFunctionModel)) and model.config.tie_word_embeddings:
        model.tie_weights()
    _init_buffers_post_meta()

    _move_buffers_to_cuda(model, config)

    lora_modules = [m for m in model.modules() if hasattr(m, "_init_lora_parameters")]
    if lora_modules:
        generator: torch.Generator | None = None
        if parallel_dims.dp_replicate_enabled:
            # Synchronize LoRA initialization across dp_replicate ranks by broadcasting a seed
            dp_replicate_mesh = parallel_dims.world_mesh["dp_replicate"]
            seed_tensor = torch.empty(1, dtype=torch.long, device="cuda")
            if dp_replicate_mesh.get_local_rank() == 0:
                seed_tensor.random_()
            torch.distributed.broadcast(seed_tensor, src=0, group=dp_replicate_mesh.get_group())
            generator = torch.Generator(device="cuda").manual_seed(seed_tensor.item())
        for module in lora_modules:
            module._init_lora_parameters(generator)
    logger.debug(f"Loaded weights using HF DCP in {time.perf_counter() - load_dcp_start_time:.2f} seconds")


def can_reinit_empty_buffers(model: nn.Module):
    """Whether the model will be loaded correctly by load_dcp_from_hf.

    The main issue is with anything that is not in the checkpoint.
    This is usually any non-persistent buffers.
    """
    # Custom PrimeRL models handle buffer reinit via init_buffers_post_meta
    if isinstance(model, PreTrainedModelPrimeRL) or (
        isinstance(model, ValueFunctionModel) and model._prime_conversion_cls is not None
    ):
        return True

    buffer_names = [name for name, _ in model.named_buffers()]

    # TT MoE buffers
    buffer_names = [
        name
        for name in buffer_names
        if not (name.startswith("model.layers.") and name.endswith("mlp.tokens_per_expert"))
    ]
    buffer_names = [
        name for name in buffer_names if not (name.startswith("model.layers.") and name.endswith("mlp.expert_bias"))
    ]
    # HF standard transformer model
    if len(buffer_names) == 1 and buffer_names[0] == "model.rotary_emb.inv_freq":
        return True

    # GPT-OSS (has original_inv_freq alongside inv_freq from dynamic rope scaling)
    gpt_oss_buffers = {"model.rotary_emb.inv_freq", "model.rotary_emb.original_inv_freq"}
    if set(buffer_names) == gpt_oss_buffers:
        return True

    # Gemma3 model (has embed_scale and local rotary emb)
    gemma3_buffers = {"model.embed_tokens.embed_scale", "model.rotary_emb.inv_freq", "model.rotary_emb_local.inv_freq"}
    if set(buffer_names) == gemma3_buffers:
        return True

    get_logger().warning(f"Model cannot be loaded using meta device because of buffers: {buffer_names}")
    return False


def fix_model_post_empty(model: nn.Module):
    buffer_names = [name for name, _ in model.named_buffers()]
    # HF standard transformer model
    if "model.rotary_emb.inv_freq" in buffer_names:
        rotary_emb = model.model.rotary_emb
        if hasattr(rotary_emb, "rope_init_fn"):
            rope_init_fn = rotary_emb.rope_init_fn
        else:
            # GPT-OSS stores rope_init_fn only as a local in __init__; re-derive it
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            rope_init_fn = (
                ROPE_INIT_FUNCTIONS[rotary_emb.rope_type]
                if rotary_emb.rope_type != "default"
                else rotary_emb.compute_default_rope_parameters
            )
        inv_freq, rotary_emb.attention_scaling = rope_init_fn(rotary_emb.config, device=rotary_emb.inv_freq.device)
        rotary_emb.inv_freq.copy_(inv_freq)
        if "model.rotary_emb.original_inv_freq" in buffer_names:
            rotary_emb.original_inv_freq.copy_(inv_freq)
    # Gemma3 local rotary emb
    if "model.rotary_emb_local.inv_freq" in buffer_names:
        rotary_emb_local = model.model.rotary_emb_local
        inv_freq_local, rotary_emb_local.attention_scaling = rotary_emb_local.rope_init_fn(
            rotary_emb_local.config, device=rotary_emb_local.inv_freq.device
        )
        rotary_emb_local.inv_freq.copy_(inv_freq_local)
    # Gemma3 embed_scale (scalar computed from hidden_size)
    if "model.embed_tokens.embed_scale" in buffer_names:
        embed_scale = model.config.hidden_size**0.5
        model.model.embed_tokens.embed_scale.fill_(embed_scale)


def reshard_module(model: nn.Module):
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()


def apply_ac(model: nn.Module, ac_config: ActivationCheckpointConfig):
    logger = get_logger()
    language_model = get_language_model(model)
    target_list = sorted(frozenset(ac_config.targets))
    selective_layers = 0
    full_layers = 0
    fallback_layer_types: set[str] = set()
    model_supported_targets: set[str] = set()

    for layer_id, (layer_name, transformer_block) in enumerate(language_model.layers.named_children()):
        if layer_id % ac_config.freq != 0:
            continue

        if ac_config.mode == "selective" and supports_selective_activation_checkpointing(transformer_block):
            model_supported_targets.update(get_supported_targets(transformer_block))
            set_selective_activation_checkpointing(transformer_block, target_list)
            selective_layers += 1
        else:
            if ac_config.mode == "selective":
                fallback_layer_types.add(type(transformer_block).__name__)
            # HF blocks can contain arbitrary stochastic operations, including functional
            # dropout with no nn.Dropout child. Only skip replay for our deterministic blocks.
            preserve_rng = not isinstance(model, PreTrainedModelPrimeRL) or uses_dropout(transformer_block)
            transformer_block = checkpoint_wrapper(transformer_block, preserve_rng_state=preserve_rng)
            full_layers += 1

        language_model.layers.register_module(layer_name, transformer_block)

    if ac_config.mode == "selective":
        unsupported_targets = frozenset(target_list) - model_supported_targets
        if unsupported_targets:
            raise ValueError(
                f"Selective activation checkpoint targets {sorted(unsupported_targets)} are not supported "
                f"by the selected model layers. Supported targets across the model: {sorted(model_supported_targets)}"
            )
        if fallback_layer_types:
            logger.warning(
                "Selective activation checkpointing is not supported for layer types "
                f"{sorted(fallback_layer_types)}; falling back to full checkpointing for those layers."
            )
        logger.info(
            "Applied selective activation checkpointing "
            f"(freq={ac_config.freq}, targets={target_list}, selective_layers={selective_layers}, "
            f"full_fallback_layers={full_layers})"
        )
        return

    logger.info(f"Applied activation checkpointing (freq={ac_config.freq})")


def apply_compile(model: nn.Module, compile_config: CompileConfig):
    torch._dynamo.config.capture_scalar_outputs = True
    language_model = get_language_model(model)
    for layer_id in range(len(language_model.layers)):
        # Doing it in-place avoids mangled fqn which can break checkpoint loading
        language_model.layers[layer_id].compile(fullgraph=compile_config.fullgraph)
    get_logger().info(f"Compiled {len(language_model.layers)} layers (fullgraph={compile_config.fullgraph})")


def _expert_layers_for_degree(model: nn.Module, degree: int):
    language_model = get_language_model(model)
    expert_layers = [
        layer.mlp.experts
        for layer in language_model.layers
        if isinstance(getattr(layer, "mlp", None), (MoE, LatentMoE))
    ]
    if not expert_layers:
        raise ValueError(f"EP degree {degree} requires a model with native expert-parallel layers")
    for experts in expert_layers:
        if experts.num_experts % degree:
            raise ValueError(f"EP degree {degree} must divide the number of routed experts ({experts.num_experts})")
    return expert_layers


def apply_ep(model: nn.Module, config: ModelConfig, parallel_dims: ParallelDims):
    expert_layers = _expert_layers_for_degree(model, parallel_dims.ep)
    plan = ExpertParallel if config.ep_comm_backend == "torch" else DeepEPExpertParallel
    for experts in expert_layers:
        parallelize_module(experts, device_mesh=parallel_dims.get_mesh("ep"), parallelize_plan=plan())


def _move_buffers_to_cuda(model: nn.Module, config: ModelConfig) -> None:
    """FSDP CPU offloading only manages parameters, not buffers. Move buffers to CUDA."""
    if not config.fsdp_cpu_offload:
        return
    for _, buffer in model.named_buffers():
        if buffer.device.type == "cpu":
            buffer.data = buffer.data.to("cuda")


def _reset_runtime_moe_buffers(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (MoE, LatentMoE)) and module.tokens_per_expert.device.type != "meta":
            module.tokens_per_expert.zero_()


def _validate_flash_attn_4_installed() -> None:
    """Check that the FA4 varlen entrypoint is defined in flash-attn-4's own recorded file."""
    import inspect

    from flash_attn.cute.interface import flash_attn_varlen_func

    from prime_rl.utils.fa4_install import verified_fa4_interface

    expected = verified_fa4_interface().resolve()
    if Path(inspect.getsourcefile(inspect.unwrap(flash_attn_varlen_func))).resolve() != expected:
        raise ValueError(f"flash_attn.cute.interface is not imported from flash-attn-4 ({expected})")


def _fa4_install_status() -> tuple[str | None, str | None]:
    """``(version, None)`` for a usable flash-attn-4, else ``(None, reason)``."""
    import importlib.metadata

    try:
        version = importlib.metadata.version("flash-attn-4")
    except importlib.metadata.PackageNotFoundError:
        return None, "flash-attn-4 is not installed"
    try:
        _validate_flash_attn_4_installed()
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        # Importing flash_attn.cute loads CUDA libraries, so a broken or foreign host
        # raises OSError/RuntimeError here rather than ImportError.
        return None, f"flash-attn-4 {version} is unusable ({type(exc).__name__}: {exc})"
    return version, None


def resolve_attn_implementation(config: ModelConfig, model_config: PretrainedConfig) -> ModelConfig:
    """Resolve ``attn='auto'`` and check explicit HF FA4, using the HF config `get_model` loaded.

    Returns a copy with a concrete kernel; the caller's config is not modified, so
    serialized configs keep ``auto``. Explicit kernels other than FA4 pass through.
    """
    if config.attn not in ("auto", "flash_attention_4"):
        return config
    capability = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
    qualified = qwen35_dense_fa4_qualified(
        model_config.to_dict(),
        impl=config.impl,
        cp=config.cp,
        cp_style=config.cp_style,
        vlm=config.vlm is not None,
        capability=capability,
    )
    logger = get_logger()
    if config.attn == "flash_attention_4":
        if not qualified:
            raise ValueError(
                "attn='flash_attention_4' is validated only for HF dense Qwen3.5 (head_dim 256), local or Ulysses attention, "
                f"text-only, on SM90 (detected capability {capability}). Use 'auto' or an explicit FA2/FA3."
            )
        version, problem = _fa4_install_status()
        if version is None:
            raise ValueError(
                f"attn='flash_attention_4' requires the flash-attn-4 extra ({problem}): "
                "`uv sync --locked --extra flash-attn-4` (Linux x86_64; scripts/install.sh installs it)"
            )
        if version != VALIDATED_FA4_VERSION:
            logger.warning(f"flash-attn-4 {version} is installed; only {VALIDATED_FA4_VERSION} is validated")
        return config
    stable = config.qwen3_5_stable_packing
    # Ordinary HF CP uses FA2. The dense stable-packing path can use deterministic FA4.
    qualified = qualified and (config.cp == 1 or stable)
    fa4_version, fa4_problem = _fa4_install_status() if qualified and stable else (None, None)
    fa3_available = qualified and not stable and is_flash_attn_3_available()
    resolved = select_attn_implementation(
        qualified=qualified, stable_packing=stable, fa3_available=fa3_available, fa4_version=fa4_version
    )
    if qualified and resolved == "flash_attention_2":
        if stable:
            problem = fa4_problem or f"flash-attn-4 {fa4_version} is not the validated build"
            wanted = f"flash-attn-4=={VALIDATED_FA4_VERSION}"
        else:
            problem, wanted = "flash-attn-3 is not installed", "flash-attn-3"
        logger.warning(f"attn='auto' qualifies for {wanted} but {problem}; using flash_attention_2")
    logger.info(f"Resolved attn='auto' to {resolved}")
    return config.model_copy(update={"attn": resolved})


def _reject_legacy_fa4(config: ModelConfig) -> None:
    # ModelConfig rejects ``fa4``; this repeats it for configs mutated after validation.
    if config.attn == "fa4":
        raise ValueError(
            "attn='fa4' (legacy custom-model FA4) is not supported; "
            "use attn='flash_attention_4' or 'auto' on the HF dense Qwen3.5 path"
        )


def _prepare_model(
    config: ModelConfig,
    parallel_dims: ParallelDims,
    fused_cross_entropy: bool | str = False,
    value_head_output_size: int | None = None,
    checkpoint_validation: bool = False,
    validation_attention: Literal["sdpa"] | None = None,
) -> tuple[nn.Module, bool]:
    if value_head_output_size is not None and config.lora is not None:
        raise ValueError("value functions do not support LoRA yet")
    if config.qwen3_5_stable_packing:
        # Parent configs can mutate nested fields after ModelConfig validation.
        config.validate_stable_qwen_packing()
        if value_head_output_size is not None or fused_cross_entropy:
            raise ValueError("Stable Qwen packing is only validated for policy RL, not value/SFT models")
    # Before the private validation kernel swap below hides the declared kernel.
    _reject_legacy_fa4(config)
    checkpoint_source_attn = config.attn if validation_attention is not None else None
    if validation_attention is not None:
        # CPU-only checkpoint validation (`setup_checkpoint_validation_model`). The declared
        # config was validated above; this private copy only swaps a weightless GPU kernel,
        # and every other setting, including stable-packing parameter ownership, is kept.
        config = config.model_copy(update={"attn": validation_attention})
    elif config.attn == "flash_attention_3" and not is_flash_attn_3_available():
        raise ValueError(
            "attn='flash_attention_3' requires the flash_attn_3 package. Install the locked extra with "
            "`uv sync --locked --extra flash-attn-3` (scripts/install.sh installs it)."
        )

    logger = get_logger()

    # 1. We load to meta device by default
    model = get_model(
        config,
        device=torch.device("meta"),
        dtype=DTYPE_MAP[config.optimization_dtype],
        checkpoint_source_attn=checkpoint_source_attn,
    )
    if value_head_output_size is not None:
        model = ValueFunctionModel(model, value_head_output_size)
    if not checkpoint_validation:
        configure_moe_ep_backend(model, config)

    possible_to_load_to_meta = can_reinit_empty_buffers(model)

    if config.debug.random_init and not possible_to_load_to_meta:
        raise ValueError(
            "It's not possible to load to meta device and random initialize is enabled. Please disable random initialize or use a different model."
        )

    # 1a. We load to CPU if we cannot reinit empty buffers
    if not possible_to_load_to_meta:
        if not checkpoint_validation:
            logger.warning("Cannot load model to meta device only, loading to CPU instead.")
            model = get_model(config, device=torch.device("cpu"), dtype=DTYPE_MAP[config.optimization_dtype])
            if value_head_output_size is not None:
                model = ValueFunctionModel(model, value_head_output_size)
            configure_moe_ep_backend(model, config)
        else:
            _cpu_verifier_rotaries(model)  # Reject unknown nonpersistent buffers before applying transforms.

    lm_head_chunk_size: int | None = None
    if isinstance(config.fused_lm_head_token_chunk_size, int):
        lm_head_chunk_size = config.fused_lm_head_token_chunk_size

    if value_head_output_size is None:
        inject_prime_lm_head(
            model,
            chunk_size=lm_head_chunk_size,
            fused_cross_entropy=fused_cross_entropy,
            stats_backend=config.lm_head_stats_backend or "torch",
            fp32_logits=config.lm_head_fp32_logits,
            fp32_grad_accumulation=config.lm_head_fp32_grad_accumulation,
        )

    if config.qwen3_5_stable_packing:
        from prime_rl.trainer.token_tiled_linear import STABLE_QWEN3_5_TOKEN_TILE_ROWS, apply_token_tiled_linears

        language_model = get_language_model(model)
        if getattr(language_model.config, "model_type", None) != "qwen3_5_text":
            raise ValueError("Stable Qwen packing requires the dense Qwen3.5 text backbone")
        if parallel_dims.ep_enabled:
            raise ValueError("Stable Qwen packing does not support EP")
        # This opt-in path is text-only. HF's conditional-generation wrapper
        # still contains a vision tower, which receives no text gradients.
        # Exclude it from Adam so strict checkpoint restore does not demand
        # optimizer state that was never produced. Retain all model tensors.
        if get_vision_encoder(model) is not None:
            freeze_vision_encoder(model)
        apply_token_tiled_linears(language_model)
        language_model._prime_stable_packing = True
        logger.info(
            f"Enabled stable Qwen3.5 packing: {STABLE_QWEN3_5_TOKEN_TILE_ROWS}-row projections and singleton/packed "
            f"{language_model.config._attn_implementation} varlen"
        )

    if config.fp8:
        replace_linear_with_fp8_blockwise_linear(model)

    # Apply LoRA before FSDP setup
    if config.lora is not None and value_head_output_size is None:
        apply_lora_to_model(model, config.lora)

    if config.freeze_moe_router:
        freeze_moe_router(model)

    if config.moe_router_dtype == "float32":
        apply_fp32_moe_router(model)

    # The DSA sparse-attention indexer runs its forward under torch.no_grad(), so it is
    # never trainable. Freeze it so optimizer state stays symmetric across checkpoint
    # save/resume. No-op for models without a sparse indexer.
    freeze_sparse_indexer(model)

    if config.debug.force_balanced_routing:
        apply_force_balanced_routing(model)

    if parallel_dims.ep_enabled:
        apply_ep(model, config, parallel_dims)
        # EP replaces params with DTensors that default to requires_grad=True,
        # re-freeze base params that LoRA froze earlier.
        if config.lora is not None:
            freeze_all_except_lora_and_specified(model, config.lora)

    # the right order is AC -> Compile -> FSDP
    if config.ac is not None:
        apply_ac(model, config.ac)
    if config.compile is not None:
        apply_compile(model, config.compile)

    return model, possible_to_load_to_meta


def setup_model(
    config: ModelConfig,
    parallel_dims: ParallelDims,
    loading_from_checkpoint_later: bool = False,
    fused_cross_entropy: bool | str = False,
    value_head_output_size: int | None = None,
) -> nn.Module:
    model, possible_to_load_to_meta = _prepare_model(
        config, parallel_dims, fused_cross_entropy=fused_cross_entropy, value_head_output_size=value_head_output_size
    )
    logger = get_logger()

    setup_fsdp(model, config, parallel_dims)

    if not possible_to_load_to_meta:
        _move_buffers_to_cuda(model, config)

    # 2. if we can load to meta, we either:
    if possible_to_load_to_meta:
        # - load from checkpoint later if needed
        if loading_from_checkpoint_later:
            logger.warning(
                "Skipping loading weights. Initializing an empty model on device, loading from checkpoint later."
            )
            device = "cpu" if config.fsdp_cpu_offload else "cuda"
            model.to_empty(device=device)
            torch.distributed.barrier()
            if isinstance(model, PreTrainedModelPrimeRL):
                model.init_buffers_post_meta()
            elif isinstance(model, ValueFunctionModel):
                model.init_buffers_post_meta()
                model.init_value_head()
            else:
                fix_model_post_empty(model)
                # Restore weight tying broken by to_empty() for HF models
                if model.config.tie_word_embeddings:
                    model.tie_weights()

            _move_buffers_to_cuda(model, config)
        # - or load from HF with dcp
        else:
            load_dcp_from_hf(model, config, parallel_dims)

    _reset_runtime_moe_buffers(model)
    return model


def _cpu_verifier_rotaries(model: nn.Module) -> dict[str, nn.Module]:
    """The two weightless HF constructors reproduced by the bounded CPU verifier."""
    unsupported = "CPU checkpoint validation cannot bound this model's non-meta buffer constructor"
    if getattr(model.config, "model_type", None) != "qwen3_5":
        raise ValueError(unsupported)
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextRotaryEmbedding,
        Qwen3_5VisionRotaryEmbedding,
    )

    if type(model) is not Qwen3_5ForConditionalGeneration:
        raise ValueError(unsupported)
    expected = (
        ("model.language_model.rotary_emb", Qwen3_5TextRotaryEmbedding, "default"),
        ("model.visual.rotary_pos_emb", Qwen3_5VisionRotaryEmbedding, "axial"),
    )
    names = {"inv_freq", "original_inv_freq"}
    if {key for key, _ in model.named_buffers(remove_duplicate=False)} != {
        f"{path}.{name}" for path, _, _ in expected for name in names
    }:
        raise ValueError(unsupported)
    rotaries = {}
    for path, cls, rope_type in expected:
        rotary = model.get_submodule(path)
        if type(rotary) is not cls or rotary.rope_type != rope_type or rotary._non_persistent_buffers_set != names:
            raise ValueError(unsupported)
        rotaries[path] = rotary
    return rotaries


def setup_checkpoint_validation_model(
    config: ModelConfig,
    *,
    max_bytes: int,
    fused_cross_entropy: bool | str = False,
    value_head_output_size: int | None = None,
    validation_attention: Literal["sdpa"] | None = None,
) -> nn.Module:
    """Build the normal pre-sharding parameter topology for CPU-only restore validation.

    No mesh, training loop, optimizer update or device transfer to a GPU occurs.
    Unsupported pre-sharding transforms must fail rather than replace model settings.
    Optimizer placement is validated separately by the checkpoint consumer.
    ``validation_attention='sdpa'`` constructs the model with that CPU kernel after the
    declared configuration (including stable packing) is validated; kernels own no state.
    """
    if validation_attention not in (None, "sdpa"):
        raise ValueError("CPU checkpoint validation can only substitute the sdpa kernel")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("CPU checkpoint validation requires an explicit positive memory bound")
    if type(config.ep) is not int or config.ep < 1:
        raise ValueError("CPU checkpoint validation requires the resolved expert-parallel degree")
    dims = ParallelDims(dp_replicate=1, dp_shard=1, cp=1, pp=1, ep=1, world_size=1)
    # Head injection and other transforms also construct tensors before the byte check.
    with torch.device("meta"):
        model, runtime_meta_supported = _prepare_model(
            config,
            dims,
            fused_cross_entropy=fused_cross_entropy,
            value_head_output_size=value_head_output_size,
            checkpoint_validation=True,
            validation_attention=validation_attention,
        )
    # EP shards dimension zero of existing expert parameters. DCP addresses their global
    # names and shapes, so its single-rank reader uses every expert on the CPU.
    if config.ep > 1:
        _expert_layers_for_degree(model, config.ep)
    rotaries = {} if runtime_meta_supported else _cpu_verifier_rotaries(model)
    # to_empty can materialize both sides of a tied parameter before tie_weights reconnects them.
    size = sum(p.numel() * p.element_size() for _, p in model.named_parameters(remove_duplicate=False))
    size += sum(b.numel() * b.element_size() for _, b in model.named_buffers(remove_duplicate=False))
    if size > max_bytes:
        raise ValueError(f"CPU checkpoint model needs {size} bytes, above the supplied bound {max_bytes}")
    # Construct these tiny modules before the model occupies CPU RAM. Detach the meta
    # originals so to_empty never allocates or overwrites their nonpersistent buffers.
    fresh_rotaries = {}
    with torch.device("cpu"):
        for path, rotary in rotaries.items():
            fresh_rotaries[path] = type(rotary)(rotary.config)
            model.set_submodule(path, nn.Identity())
    _materialize_validation_model(model, device="cpu")
    for path, rotary in fresh_rotaries.items():
        model.set_submodule(path, rotary)
    if isinstance(model, (PreTrainedModelPrimeRL, ValueFunctionModel)):
        model.init_buffers_post_meta()
        if isinstance(model, ValueFunctionModel):
            model.init_value_head()
    else:
        fix_model_post_empty(model)
        if model.config.tie_word_embeddings:
            model.tie_weights()
    _reset_runtime_moe_buffers(model)
    return model


def setup_value_model(
    config: ModelConfig,
    parallel_dims: ParallelDims,
    *,
    output_size: int,
    loading_from_checkpoint_later: bool = False,
) -> ValueFunctionModel:
    model = setup_model(
        config,
        parallel_dims,
        loading_from_checkpoint_later=loading_from_checkpoint_later,
        value_head_output_size=output_size,
    )
    return cast(ValueFunctionModel, model)


def predict_value(
    model: nn.Module,
    input_ids: Int[Tensor, "batch seq"],
    position_ids: Int[Tensor, "batch seq"],
    packing_metadata: PackedSequenceMetadata | None = None,
) -> Float[Tensor, "batch seq output"]:
    if not isinstance(model, ValueFunctionModel):
        raise TypeError(f"expected ValueFunctionModel, got {type(model).__name__}")
    return model(input_ids=input_ids, position_ids=position_ids, packing_metadata=packing_metadata)


def policy_prefix_geometry(
    model: nn.Module,
    config: TrainerConfig,
    parallel_dims: ParallelDims,
    *,
    auto_binary: bool = False,
    judge: bool = False,
) -> PrefixModelGeometry | None:
    """Enable only the implemented single-policy objective, model and kernel combination."""
    if (
        (not judge and not auto_binary and config.data.binary_prefix in (None, "off", "auto"))
        or (judge and parallel_dims.pp != 1)
        or config.data.fake is not None
        or config.max_concurrent_runs != 1
        or (
            config.loss.type != "default"
            and not (judge and config.loss.type == "reinforce" and config.loss.score_centering is None)
        )
        or config.enable_token_export
        or config.enable_router_replay
        or config.model.compile is not None
        or config.model.lora is not None
        or config.model.fp8
        or config.model.vlm is not None
        or parallel_dims.cp_enabled
        or parallel_dims.ep_enabled
        or (not model.training and not ((auto_binary or judge) and torch.is_grad_enabled()))
        or not model_supports_sequence_packing(model)
        or getattr(model.config, "model_type", None) not in {"qwen3_5", "qwen3_5_text"}
    ):
        return None
    language_model = get_language_model(model)
    text = language_model.config
    rope = getattr(text, "rope_parameters", None)
    if (
        not getattr(language_model, "_prime_stable_packing", False)
        or text.model_type != "qwen3_5_text"
        or text._attn_implementation != "flash_attention_4"
        or text.attention_dropout
        or text.output_attentions
        or text.output_hidden_states
        or not isinstance(rope, dict)
        or rope.get("rope_type") != "default"
        or set(text.layer_types) - {"linear_attention", "full_attention"}
    ):
        return None
    # Module.compile() may target a checkpoint-wrapped layer or its inner decoder. torch.compile()
    # may also return an OptimizedModule wrapper. Ragged prefix kernels are qualified separately.
    if any(m._compiled_call_impl is not None or isinstance(m, torch._dynamo.OptimizedModule) for m in model.modules()):
        return None
    return PrefixModelGeometry.from_text_config(text)


def policy_binary_budget(model, config, geometry, *, auto_binary: bool = False):
    from prime_rl.configs.trainer import BinaryPrefixConfig, resolve_pack_max_tokens
    from prime_rl.trainer.binary_batch import BinaryPrefixBudget

    options = (
        BinaryPrefixConfig(max_logical_tokens=172032, max_head_workspace_mib=3072)
        if auto_binary
        else config.data.binary_prefix
    )
    head = getattr(model, "lm_head", None)
    if (
        not isinstance(options, BinaryPrefixConfig)
        or geometry is None
        or not geometry.fits_state_slots(3)
        or not isinstance(head, FusedOutputLinear)
    ):
        return None
    text = get_language_model(model).config
    if text.head_dim % 8:
        return None
    return BinaryPrefixBudget(
        resolve_pack_max_tokens(config.model.seq_len, 1, config.data.pack_max_tokens),
        options.max_logical_tokens,
        head.in_features,
        geometry.conv_width,
        options.max_head_workspace_mib * 1024**2,
        fork_alignment=geometry.fork_alignment,
        require_fewer_mixed_calls=auto_binary,
    )


def model_supports_packed_sequence_metadata(model: nn.Module) -> bool:
    return (
        bool(getattr(model, "supports_packed_sequence_metadata", False))
        and getattr(model.config, "_attn_implementation", None) in VARLEN_ATTENTION
    )


def value_model_supports_packing(model: nn.Module) -> bool:
    if not isinstance(model, ValueFunctionModel):
        raise TypeError(f"expected ValueFunctionModel, got {type(model).__name__}")
    return model.supports_packed_sequences


def forward(
    model: nn.Module,
    input_ids: Int[Tensor, "batch seq"],
    position_ids: Int[Tensor, "batch seq"],
    labels: Int[Tensor, "batch seq"] | None = None,
    temperature: Tensor | None = None,
    routed_experts: Int[Tensor, "batch seq layers topk"] | None = None,
    # Generic multimodal kwargs (e.g. {"pixel_values": ...,
    # "image_grid_thw": ...} for Qwen3-VL; just {"pixel_values": ...}
    # for Gemma3). Passed straight through to ``model(**kwargs)`` so
    # the model's HF forward signature is the schema. ``mm_token_type_ids``
    # is split out because it's prime-rl-computed (from token ids),
    # not a renderer/processor output.
    mm_kwargs: dict[str, Tensor] | None = None,
    mm_token_type_ids: Int[Tensor, "batch seq"] | None = None,
    packing_metadata: PackedSequenceMetadata | None = None,
    packed_cp: PackedContextParallel | None = None,
    prefix_layout: PackedPrefix | None = None,
    candidate_ids: Tensor | None = None,
) -> PrimeLmOutput:
    # Build kwargs for model forward
    kwargs = {
        "input_ids": input_ids,
        "labels": labels,
        "temperature": temperature,
    }

    if mm_kwargs:
        # Forward the per-model multimodal tensors verbatim, plus the
        # renderer-supplied ``mm_token_type_ids`` (renderer owns the
        # token→modality mapping via ``mm_token_type_id_map``).
        kwargs.update(mm_kwargs)
        if mm_token_type_ids is not None:
            kwargs["mm_token_type_ids"] = mm_token_type_ids
        # ``position_ids`` for MRoPE families: Qwen3-VL's HF forward
        # recomputes 3D positions from ``image_grid_thw`` and breaks if
        # given the trainer's pre-computed 1D ``position_ids``. Detect
        # via the mm_kwargs shape so we don't enumerate model_types.
        if "image_grid_thw" not in mm_kwargs:
            kwargs["position_ids"] = position_ids
    else:
        kwargs["position_ids"] = position_ids

    if routed_experts is not None:
        kwargs["routed_experts"] = routed_experts

    if packed_cp is not None:
        kwargs["packed_cp"] = packed_cp
    if packing_metadata is not None:
        if not model_supports_packed_sequence_metadata(model):
            raise ValueError("This policy backbone does not support explicit packing metadata")
        kwargs["packing_metadata"] = packing_metadata

    if prefix_layout is not None:
        kwargs["prefix_layout"] = prefix_layout
    if candidate_ids is not None:
        kwargs["candidate_ids"] = candidate_ids
    out = model(**kwargs)

    # PrimeLmOutput is a TypedDict (dict at runtime), HF outputs are dataclass-like objects
    if isinstance(out, dict):
        return cast_float_and_contiguous(out)

    return cast_float_and_contiguous(PrimeLmOutput(logits=out.logits))
