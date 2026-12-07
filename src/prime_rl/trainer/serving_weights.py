"""Canonical names and serving dtypes for weight exports, shared by the filesystem and NCCL broadcasts."""

import torch
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import _get_fqns as get_fqns


def canonical_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """The model's state dict keyed by canonical names, e.g. without the ``_orig_mod.`` a compiled module adds.

    These are the names the checkpoint converters, the layer prefix and the fp32 transfer rules are written
    against, and the names the filesystem export writes.
    """
    state: dict[str, Tensor] = {}
    for key, value in model.state_dict().items():
        fqns = get_fqns(model, key)
        if len(fqns) != 1:
            raise ValueError(f"State-dict key {key!r} resolves to {sorted(fqns)}")
        name = next(iter(fqns))
        if name in state:
            raise ValueError(f"Two state-dict keys resolve to {name!r}")
        state[name] = value
    return state


def serving_dtype(model: nn.Module, name: str, dtype: torch.dtype | None) -> torch.dtype | None:
    """The dtype a sharded weight is cast to before it is gathered for serving.

    float32 when the model's ``keep_in_fp32_for_weight_transfer`` claims the canonical ``name`` (the inference
    engine keeps that weight in fp32), otherwise ``dtype``. ``None`` keeps every weight's own dtype. Callers apply
    it to DTensors only: an unsharded tensor keeps its dtype whatever the rule says, as upstream.
    """
    keep_in_fp32 = getattr(model, "keep_in_fp32_for_weight_transfer", None)
    if dtype is None:
        return None
    # vLLM's Qwen gated delta net stores A_log in fp32. The HF dense class has no PrimeRL
    # transfer hook; FSDP keeps an fp32 optimizer parameter even when the base checkpoint is bf16.
    if getattr(getattr(model, "config", None), "model_type", None) in {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    } and name.endswith(".linear_attn.A_log"):
        return torch.float32
    if keep_in_fp32 is not None and keep_in_fp32(name):
        return torch.float32
    return dtype


def vlm_remap_moves_other_weights(names) -> bool:
    """Whether the Qwen3.5 full-dict VLM remap renames a weight the per-layer wrapper never sees.

    The full converter flattens ``model.language_model.*`` and afterwards prefixes every
    ``model.*`` key outside the vision tower, so any other ``model.*`` weight changes name there only.
    """
    lm, visual = "model.language_model.", "model.visual."
    return any(name.startswith(lm) for name in names) and any(
        name.startswith("model.") and not name.startswith((lm, visual)) for name in names
    )


def hf_conversion_only_renames(model: nn.Module) -> bool:
    """Whether every transform `revert_weight_conversion` could apply is a one-key WeightRenaming.

    Reads the declarations that function reads. A PrefixChange it would drop for a model built
    from scratch is a WeightRenaming too, so keeping it in this check only errs toward safety.
    """
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming

    conversions = getattr(model, "_weight_conversions", None)
    if conversions is None:
        conversions = get_model_conversion_mapping(model, add_legacy=False)
    return all(isinstance(c, WeightRenaming) and not isinstance(c, WeightConverter) for c in conversions)


def checkpoint_state_dict(model: nn.Module, state: dict[str, Tensor], prime: bool) -> dict[str, Tensor]:
    """Convert the entire gathered policy for either durable export or a whole-model live conversion."""
    if prime:
        converted = model.convert_to_hf(state)
        return state if converted is None else converted
    from transformers.core_model_loading import revert_weight_conversion

    return revert_weight_conversion(model, state)
