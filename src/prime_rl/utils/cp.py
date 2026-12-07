from __future__ import annotations

# ruff: noqa: I001 — `prime_rl._compat` must run before `ring_flash_attn` imports below.
import prime_rl._compat  # noqa: F401

from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist
import torch.distributed.nn as dist_nn
import torch.nn as nn
from ring_flash_attn import update_ring_flash_attn_params

from prime_rl.utils.sequence import PackedContextParallel, PackedSequenceMetadata, get_cu_seqlens_from_position_ids

if TYPE_CHECKING:
    from prime_rl.configs.trainer import ModelConfig
    from prime_rl.trainer.parallel_dims import ParallelDims

CPStyle = Literal["ring", "ulysses"]


def _has_linear_attn_layer(model: nn.Module) -> bool:
    """True if the model contains any non-softmax (linear/SSM) attention layer."""
    return any(
        module._modules.get("linear_attn") is not None or module._modules.get("mamba") is not None
        for module in model.modules()
    )


def assert_cp_style_supports_model(cp_style: CPStyle, model: nn.Module) -> None:
    """Refuse `cp_style='ring'` on models that have linear/SSM attention layers.

    The hybrid model path pairs Ulysses full attention with its mixer's own CP kernel.
    """
    if cp_style == "ring" and _has_linear_attn_layer(model):
        raise ValueError(
            "cp_style='ring' is not supported for models with linear-attention "
            "or Mamba/SSM layers (e.g. Qwen3.5 hybrid, NemotronH). Use "
            "cp_style='ulysses' instead."
        )


def configure_context_parallel(model: nn.Module, config: ModelConfig, dims: ParallelDims) -> bool:
    """Configure this trainer's attention backends. True means forwards take an explicit packed_cp."""
    if not dims.cp_enabled:
        return False
    mesh = dims.world_mesh["cp"]
    group, rank = mesh.get_group(), mesh.get_local_rank()
    assert_cp_style_supports_model(config.cp_style, model)
    if config.cp_style == "ulysses":
        from prime_rl.trainer.packed_ulysses import configure_packed_ulysses

        if configure_packed_ulysses(model, group):
            return True
        from prime_rl.trainer.models.layers.ulysses_attn import substitute_hf_ulysses_attn, substitute_ulysses_attn

        substitute_hf_ulysses_attn(group)
        substitute_ulysses_attn(group, attn_impl=config.attn)
        setup_nemotron_h_cp(model, group, rank, dims.cp)
    else:
        from ring_flash_attn import substitute_hf_flash_attn

        from prime_rl.trainer.models.layers.attn import substitute_ring_attn

        native_classes = substitute_ring_attn(group, heads_k_stride=1, attn_impl=config.attn)
        ring_kernel = native_classes[0]._compute_attention
        modules = list(model.modules())
        native_modules = {module for module in modules if isinstance(module, native_classes)}
        for module in native_modules:
            method = getattr(module._compute_attention, "__func__", module._compute_attention)
            if method is not ring_kernel:
                raise ValueError(f"{type(module).__name__} overrides the installed native ring attention kernel")
        # Module traversal includes compiled, distributed and adapter wrappers. A
        # mixed decoder's feedforward-only blocks have no attention backend to patch.
        attention_slots = (
            child
            for module in modules
            for name, child in module.named_children()
            if name in ("self_attn", "attention", "attn")
        )
        use_hf = not native_modules or any(native_modules.isdisjoint(attn.modules()) for attn in attention_slots)
        if use_hf:
            substitute_hf_flash_attn(group, heads_k_stride=1)
        from prime_rl.utils.logger import get_logger

        get_logger().info(
            f"Configured ring attention for {type(model).__name__}: "
            f"{len(native_modules)} native modules, HF adapter {'enabled' if use_hf else 'unused'}"
        )
    setup_sparse_mla_cp(model, group, rank, dims.cp)
    return False


def prepare_packed_cp(
    model: nn.Module, metadata: PackedSequenceMetadata, group: dist.ProcessGroup
) -> PackedContextParallel:
    """Build kernel metadata once before splitting the row and preserve it through recomputation."""
    metadata.validate_shape(1, metadata.total_tokens, metadata.cu_seqlens.device)
    if metadata.total_tokens % group.size():
        raise ValueError("Packed token count must be divisible by context parallel world size")
    text = getattr(model.config, "text_config", model.config)
    fla_context = None
    if "linear_attention" in (getattr(text, "layer_types", None) or ()):
        from fla.ops.cp import build_cp_context

        fla_context = build_cp_context(
            metadata.cu_seqlens,
            group=group,
            conv1d_kernel_size=text.linear_conv_kernel_dim,
            cu_seqlens_cpu=torch.tensor(metadata.offsets, device="cpu", dtype=torch.long),
        )
    return PackedContextParallel(metadata, group, fla_context)


def setup_nemotron_h_cp(model: nn.Module, cp_group: dist.ProcessGroup, cp_rank: int, cp_world_size: int) -> None:
    """Configure NemotronH Mamba layers for ulysses-style all-to-all head partitioning."""
    layers = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers

    if layers is None:
        return

    count = 0
    for layer in layers:
        if hasattr(layer, "mamba") and hasattr(layer, "set_context_parallel_attributes"):
            layer.set_context_parallel_attributes(cp_group, cp_rank, cp_world_size)
            count += 1

    if count > 0:
        from prime_rl.utils.logger import get_logger

        # The CP convolution and state scan process the entire sequence without boundary resets.
        model.requires_single_sequence = True
        get_logger().info(f"Configured NemotronH CP on {count} Mamba layers (all-to-all head partitioning)")


def setup_sparse_mla_cp(model: nn.Module, cp_group: dist.ProcessGroup, cp_rank: int, cp_world_size: int) -> None:
    """Configure GLM-5 sparse MLA modules for context-parallel gather/scatter."""

    count = 0
    if not hasattr(model, "model"):
        return

    if not hasattr(model.model, "layers"):
        return

    for layer in model.model.layers:
        if not hasattr(layer, "set_context_parallel_attributes"):
            continue

        layer.set_context_parallel_attributes(cp_group, cp_rank, cp_world_size)
        count += 1

    if count > 0:
        from prime_rl.utils.logger import get_logger

        get_logger().info(f"Configured sparse MLA CP on {count} DSA layers")


def shard_for_cp(t: torch.Tensor, cp_rank: int, cp_world_size: int) -> torch.Tensor:
    """
    Shard a tensor for context parallelism.
    Args:
        t: The tensor to shard.
        cp_rank: The rank of the current process.
        cp_world_size: The number of processes in the context parallel group.
    Returns:
        The shard of the tensor for the current rank.
    """

    assert t.shape[0] == 1, "For CP, tensor must have batch dimension of 1"

    if t.shape[1] % cp_world_size or not 0 <= cp_rank < cp_world_size:
        raise ValueError("CP requires equal contiguous shards and a valid context rank")
    chunk = t.shape[1] // cp_world_size
    return t.narrow(1, cp_rank * chunk, chunk)


def gather_for_cp(t: torch.Tensor, cp_group: dist.ProcessGroup) -> torch.Tensor:
    gathered_t = dist_nn.all_gather(t, group=cp_group)

    return torch.cat(gathered_t, dim=1)


def gather_for_cp_wo_grad(t: torch.Tensor, cp_world_size: int, cp_group: dist.ProcessGroup) -> torch.Tensor:
    empty_like_t = [torch.empty_like(t) for _ in range(cp_world_size)]
    dist.all_gather(empty_like_t, t, group=cp_group)
    return torch.cat(empty_like_t, dim=1)


def setup_cp_params(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    cp_rank: int,
    cp_world_size: int,
    cp_group: dist.ProcessGroup,
    cp_style: CPStyle = "ring",
    packing_metadata: PackedSequenceMetadata | PackedContextParallel | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Prepare the input for context parallelism and set required attention params.

    Packed model adapters receive their global boundaries in the forward call.
    Older backends consume them through their attention parameter registry.
    """
    if cp_world_size > 1 and input_ids.shape[0] != 1:
        raise ValueError("Context-parallel varlen attention requires a single packed batch row")
    if isinstance(packing_metadata, PackedContextParallel):
        packing_metadata.global_metadata.validate_shape(input_ids.shape[0], input_ids.shape[1], input_ids.device)
        return shard_for_cp(input_ids, cp_rank, cp_world_size), shard_for_cp(position_ids, cp_rank, cp_world_size)
    if packing_metadata is None:
        cu_seqlens, max_seqlen = get_cu_seqlens_from_position_ids(position_ids)
    else:
        packing_metadata.validate_shape(input_ids.shape[0], input_ids.shape[1], input_ids.device)
        cu_seqlens, max_seqlen = packing_metadata.cu_seqlens, packing_metadata.max_seqlen

    if cp_style == "ring":
        update_ring_flash_attn_params(cu_seqlens, cp_group)
    elif cp_style == "ulysses":
        # Delayed import: ulysses_attn lives under trainer.models, which imports
        # back into prime_rl.utils — top-level import would deadlock at startup.
        from prime_rl.trainer.models.layers.ulysses_attn import update_ulysses_params

        update_ulysses_params(cu_seqlens, max_seqlen)
    else:
        raise ValueError(f"Unknown cp_style: {cp_style}")

    input_ids = shard_for_cp(input_ids, cp_rank=cp_rank, cp_world_size=cp_world_size)
    position_ids = shard_for_cp(position_ids, cp_rank=cp_rank, cp_world_size=cp_world_size)
    return input_ids, position_ids
