from collections import deque
from functools import partial
from typing import Generator, Iterable

import torch
from torch.nn import Module
from vllm.config import set_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.model_loader import DefaultModelLoader
from vllm.model_executor.model_loader.reload import finalize_layerwise_reload, initialize_layerwise_reload
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.model_loader.weight_utils import remap_moe_expert_weights

logger = init_logger("vllm.inference.vllm.worker_weight_transfer")


def _prepare_layerwise_loaders(model: Module) -> None:
    """vLLM 0.32 uses __name__ to detect wrapped loaders. MiniMax M2 binds some loaders with partial."""
    for layer in model.modules():
        # Reload restores these recorded tensors on meta before wrapping their original callbacks.
        for tensors in get_layerwise_info(layer).restore_metadata:
            for tensor in tensors.values():
                loader = getattr(tensor, "weight_loader", None)
                if isinstance(loader, partial) and not hasattr(loader, "__name__"):
                    # Preserve the partial's signature and bound arguments (including TP rank).
                    loader.__name__ = getattr(loader.func, "__name__", "partial_weight_loader")


def _gpt_oss_reload_weights(model, weights, loaded_sinks: set[str]):
    """Use the pinned vLLM per-expert loader and its layerwise callbacks for BF16 GPT-OSS.

    Its bulk-checkpoint path copies directly to meta tensors during a reload. The expert
    loader handles TP/EP sharding and repacking. The attention sinks use TP head sharding.
    """
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from vllm.model_executor.models.utils import is_pp_missing_parameter

    expert_parameters = {"gate_up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias"}
    for name, tensor in weights:
        parent, _, field = name.rpartition(".")
        if parent.endswith(".mlp.experts") and field in expert_parameters:
            if tensor.size(0) != model.config.num_local_experts:
                raise ValueError(f"Unexpected expert count for {name}: {tensor.size(0)}")
            for expert_id, expert_tensor in enumerate(tensor.unbind(0)):
                yield f"{parent}.{expert_id}.{field}", expert_tensor
        elif field == "sinks":
            for mapped, _ in model.hf_to_vllm_mapper.apply([(name, tensor)]):
                if is_pp_missing_parameter(mapped, model):
                    continue
                param = model.get_parameter(mapped)
                heads = param.numel()
                if tensor.shape != (heads * get_tensor_model_parallel_world_size(),):
                    raise ValueError(f"Incorrect attention sink shape for {name}: {tensor.shape}")
                param.weight_loader(param, tensor.narrow(0, get_tensor_model_parallel_rank() * heads, heads))
                loaded_sinks.add(mapped)
        else:
            yield name, tensor


def load_weights_checkpoint_layerwise(
    model: Module,
    state_iter: Iterable[tuple[str, torch.Tensor]],
    model_config,
    vllm_config,
) -> None:
    logger.info("Reloading checkpoint-format weights with vLLM layerwise processing")
    device = next(model.parameters()).device
    with torch.device(device), set_current_vllm_config(vllm_config):
        source = iter(state_iter)
        initialized = False
        try:
            is_gpt_oss = getattr(getattr(model, "config", None), "model_type", None) == "gpt_oss"
            if is_gpt_oss and model_config.quantization is not None:
                raise ValueError("GPT-OSS checkpoint reload requires an unquantized serving model")
            _prepare_layerwise_loaders(model)
            initialized = True
            initialize_layerwise_reload(model)
            loaded_sinks: set[str] = set()
            weights = _gpt_oss_reload_weights(model, source, loaded_sinks) if is_gpt_oss else source
            loaded = model.load_weights(weights)  # type: ignore
            leftover = next(weights, None)
            if leftover is not None:
                raise ValueError(f"The model loader returned before consuming policy weight {leftover[0]!r}")
            if model_config.quantization is None and loaded is not None:
                # Cold load validates checkpoint parameters before MLA synthesizes its absorbed weights.
                DefaultModelLoader(vllm_config.load_config).track_weights_loading(model, loaded | loaded_sinks)
        except Exception as error:
            # Drain the wire itself, without invoking any more model callbacks. Other ranks
            # must be able to finish the same broadcast even when this loader rejects a tensor.
            try:
                deque(source, maxlen=0)
            except Exception as drain_error:
                error.add_note(f"Policy stream also failed to drain: {drain_error!r}")
            if initialized:
                try:
                    finalize_layerwise_reload(model, model_config)
                except Exception as finalize_error:
                    error.add_note(f"Interrupted model reload also failed to finalize: {finalize_error!r}")
            raise
        finalize_layerwise_reload(model, model_config)


def _invert_logical_to_physical_map(logical_to_physical_map: torch.Tensor, num_physical_experts: int) -> torch.Tensor:
    """Build a physical expert -> logical expert map from vLLM EPLB state."""
    physical_to_logical = torch.full(
        (num_physical_experts,),
        -1,
        dtype=torch.long,
        device=logical_to_physical_map.device,
    )
    logical_indices = torch.arange(
        logical_to_physical_map.shape[0],
        dtype=torch.long,
        device=logical_to_physical_map.device,
    )[:, None].expand_as(logical_to_physical_map)
    physical_indices = logical_to_physical_map.to(torch.long)
    invalid = (physical_indices < -1) | (physical_indices >= num_physical_experts)
    if invalid.any():
        invalid_indices = physical_indices[invalid].unique().tolist()
        raise ValueError(f"EPLB maps to invalid physical experts: {invalid_indices}")

    valid = physical_indices >= 0
    physical_to_logical[physical_indices[valid]] = logical_indices[valid]
    return physical_to_logical


def _build_expert_source_indices(routed_experts, router) -> torch.Tensor | None:
    if routed_experts._expert_map is None:
        return None

    physical_indices = torch.where(routed_experts._expert_map >= 0)[0]
    local_indices = routed_experts._expert_map[physical_indices]
    physical_indices = physical_indices[local_indices.argsort()]

    eplb_layer_state = getattr(router, "eplb_state", None)
    logical_to_physical_map = getattr(eplb_layer_state, "logical_to_physical_map", None)
    if logical_to_physical_map is None:
        return physical_indices

    physical_to_logical = _invert_logical_to_physical_map(logical_to_physical_map, routed_experts.global_num_experts)
    logical_indices = physical_to_logical[physical_indices.to(physical_to_logical.device)]
    if (logical_indices < 0).any():
        missing = physical_indices[(logical_indices < 0).to(physical_indices.device)].tolist()
        raise ValueError(f"EPLB has no logical mapping for local physical experts: {missing}")

    return logical_indices.to(physical_indices.device)


def build_expert_map(model: Module) -> dict[str, torch.Tensor]:
    """Map MoE module names to source expert indices local to this worker.

    vLLM 0.24 turned ``FusedMoE`` into a factory returning a ``MoERunner`` and
    split the state that used to live on the ``FusedMoE`` module: the expert map
    (``_expert_map`` / ``global_num_experts``) now lives on
    ``MoERunner.routed_experts`` (a ``RoutedExperts``), and the EPLB state on
    ``MoERunner.router``. Keying by the ``MoERunner`` name prefix-matches the
    nested ``routed_experts.*`` weight params after ``load_weights_kernel``
    remaps incoming flat names via ``remap_moe_expert_weights``.
    """
    from vllm.model_executor.layers.fused_moe import MoERunner

    source_indices_by_module: dict[str, torch.Tensor] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, MoERunner):
            continue
        source_indices = _build_expert_source_indices(module.routed_experts, module.router)
        if source_indices is None:
            continue
        source_indices_by_module[module_name] = source_indices
    return source_indices_by_module


@torch.no_grad()
def load_weights_kernel(model: Module, state_iter: Generator[tuple[str, torch.Tensor], None, None]) -> None:
    """Load vLLM kernel-format tensors using in-place copy_ updates."""
    params = dict(model.named_parameters())
    expert_source_indices = build_expert_map(model)

    loaded = 0
    skipped: list[str] = []
    shape_mismatches: list[str] = []

    # The trainer emits pre-0.24 flat kernel names (``...experts.w13_weight``); since
    # vLLM 0.24 the expert params are nested (``...experts.routed_experts.w13_weight``).
    # ``remap_moe_expert_weights`` is upstream's compat shim for exactly this transition.
    for name, tensor in remap_moe_expert_weights(state_iter, params):
        if name not in params:
            skipped.append(name)
            continue

        param = params[name]
        if param.shape != tensor.shape:
            for module_name, source_indices in expert_source_indices.items():
                if not name.startswith(f"{module_name}."):
                    continue
                tensor = tensor[source_indices.to(tensor.device)]
                break

            if param.shape != tensor.shape:
                shape_mismatches.append(f"{name}: param={list(param.shape)} != received={list(tensor.shape)}")
                continue

        param.copy_(tensor)
        loaded += 1

    if shape_mismatches:
        raise ValueError(f"Kernel weight transfer had {len(shape_mismatches)} shape mismatches: {shape_mismatches}")
    if skipped:
        raise ValueError(f"Kernel weight transfer skipped {len(skipped)} weights not found in model: {skipped}")
    logger.debug(f"Kernel weight transfer copied {loaded} weights in-place")


@torch.no_grad()
def update_mla_absorbed_weights(model: Module) -> None:
    """Recompute MLA absorbed KV weights after in-place kv_b_proj updates."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import get_and_maybe_dequant_weights

    for name, module in model.named_modules():
        has_absorbed_weights = hasattr(module, "W_UV") or hasattr(module, "W_UK_T")
        if not has_absorbed_weights or not hasattr(module, "kv_b_proj"):
            continue

        if hasattr(module, "W_UV"):
            out_dtype = module.W_UV.dtype
        else:
            out_dtype = torch.bfloat16

        kv_b_proj_weight = get_and_maybe_dequant_weights(module.kv_b_proj, out_dtype=out_dtype).T
        kv_b_proj_weight = kv_b_proj_weight.view(
            module.kv_lora_rank,
            module.num_heads,
            module.qk_nope_head_dim + module.v_head_dim,
        )
        w_uk, w_uv = kv_b_proj_weight.split([module.qk_nope_head_dim, module.v_head_dim], dim=-1)

        if hasattr(module, "W_UV"):
            module.W_UV.copy_(w_uv.transpose(0, 1))
        if hasattr(module, "W_UK_T"):
            module.W_UK_T.copy_(w_uk.permute(1, 2, 0))

        logger.debug(f"Updated MLA absorbed weights for module {name}")
