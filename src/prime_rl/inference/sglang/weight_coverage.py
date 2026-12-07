"""Resident policy coverage shared by SGLang file and live weight adoption."""

from contextlib import ExitStack, contextmanager
from typing import Any
from weakref import WeakKeyDictionary

import torch

from prime_rl.configs.inference_backend import SGLANG_POLICY_ARCHITECTURE

_verified_file_loads = WeakKeyDictionary()


def verified_file_loads(model):
    return _verified_file_loads.get(model, 0)


TIED_EMBED_NAME = "model.embed_tokens.weight"
TIED_HEAD_NAME = "lm_head.weight"

# Fused resident parameters and the checkpoint shards the native loader writes into them.
# Mirrors ``stacked_params_mapping`` in sglang/srt/models/qwen3_5.py (pinned v0.5.23).
STACKED_SHARDS: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
}
# Marks a fused parameter written whole from an already-fused checkpoint key.
WHOLE_FUSED = "*"

TIED_HEAD_COMPARE_BYTES = 64 * 1024**2


class ReceiverError(RuntimeError):
    """The receiver cannot proceed; the replica must be restarted."""


class PolicyError(ReceiverError):
    """The model or update is outside the supported BF16 dense Qwen3.5 text policy."""


def _preview(items: Any, limit: int = 8) -> str:
    items = list(items.items()) if isinstance(items, dict) else list(items)
    suffix = f" ... (+{len(items) - limit} more)" if len(items) > limit else ""
    return f"{items[:limit]}{suffix}"


def owned_parameters(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return dict(model.named_parameters(remove_duplicate=False))


def _fused_kind(name: str) -> str | None:
    if name.startswith(("visual.", "model.visual.")):
        return None
    return next((kind for kind in STACKED_SHARDS if f".{kind}." in name), None)


def _shard_tag(source_key: str, kind: str) -> str:
    if f".{kind}." in source_key:
        return WHOLE_FUSED
    tags = [shard for shard in STACKED_SHARDS[kind] if f".{shard}." in source_key]
    if len(tags) != 1:
        raise PolicyError(f"cannot attribute {source_key!r} to exactly one shard of fused {kind}")
    return tags[0]


def _submodule(model: torch.nn.Module, name: str) -> torch.nn.Module | None:
    try:
        return model.get_submodule(name)
    except AttributeError:
        return None


def _tied_head_matches(model: torch.nn.Module, head: torch.Tensor, embed: torch.Tensor) -> bool:
    """Chunked equality of the real-vocabulary rows, so no full-size temporary is allocated."""
    if head.shape != embed.shape or head.dtype != embed.dtype or head.dim() == 0:
        return False
    rows = head.shape[0]
    shard_indices = getattr(_submodule(model, "lm_head"), "shard_indices", None)
    rows = min(rows, getattr(shard_indices, "num_org_elements", rows))  # skip vocab padding rows
    row_bytes = max(1, head[0].numel() * head.element_size())
    step = max(1, TIED_HEAD_COMPARE_BYTES // row_bytes)
    for start in range(0, rows, step):
        if not torch.equal(head[start : start + step], embed[start : start + step]):
            return False
    return True


class CoverageTracker:
    """Records what the native loader accepted and proves the update covered every owned parameter."""

    def __init__(self, model: torch.nn.Module):
        self._params = owned_parameters(model)
        self._plain: set[str] = set()
        self._fused: dict[str, set[str]] = {}

    def record(self, source_key: str, accepted: Any) -> None:
        if accepted is None:
            raise ReceiverError("native load_weights did not report accepted parameters")
        accepted = set(accepted)
        if not accepted:
            raise PolicyError(f"native loader did not accept {source_key!r}")
        for name in accepted:
            kind = _fused_kind(name)
            if kind is None:
                if name in self._plain:
                    raise PolicyError(f"parameter {name!r} written twice in one update (by {source_key!r})")
                self._plain.add(name)
                continue
            tag = _shard_tag(source_key, kind)
            tags = self._fused.setdefault(name, set())
            if tag in tags or WHOLE_FUSED in tags or (tag == WHOLE_FUSED and tags):
                raise PolicyError(f"fused parameter {name!r} shard {tag!r} written twice in one update")
            tags.add(tag)

    def verify(self, model: torch.nn.Module) -> int:
        covered = set(self._plain)
        incomplete = {}
        for name, tags in self._fused.items():
            missing_shards = set(STACKED_SHARDS[_fused_kind(name)]) - tags
            if WHOLE_FUSED in tags or not missing_shards:
                covered.add(name)
            else:
                incomplete[name] = sorted(missing_shards)
        if incomplete:
            raise PolicyError(f"fused parameters missing shards: {_preview(incomplete)}")

        # Parameters shared under several names (e.g. a tied head) count once.
        aliases: dict[int, list[str]] = {}
        for name, param in self._params.items():
            aliases.setdefault(id(param), []).append(name)
        missing = [names for names in aliases.values() if covered.isdisjoint(names)]

        # The native loader writes a separate tied head from the embedding without reporting it.
        if getattr(getattr(model, "config", None), "tie_word_embeddings", False) and TIED_EMBED_NAME in covered:
            head, embed = self._params.get(TIED_HEAD_NAME), self._params.get(TIED_EMBED_NAME)
            if head is not None and embed is not None and head is not embed:
                if not _tied_head_matches(model, head, embed):
                    raise PolicyError(f"tied head does not match the updated {TIED_EMBED_NAME}")
                missing = [names for names in missing if TIED_HEAD_NAME not in names]
        if missing:
            names = sorted(group[0] for group in missing)
            raise PolicyError(f"update did not cover {len(names)} parameters: {_preview(names)}")

        return len(aliases)


def check_supported_model(model: torch.nn.Module, tp_size: int, expected_tp: int) -> None:
    architecture = type(model).__name__
    if architecture != SGLANG_POLICY_ARCHITECTURE:
        raise PolicyError(f"unsupported model {architecture}; supported: {SGLANG_POLICY_ARCHITECTURE}")
    if tp_size != expected_tp:
        raise PolicyError(f"server TP size {tp_size} differs from configured tp={expected_tp}")
    if getattr(model, "quant_config", None) is not None:
        raise PolicyError("quantized models are not supported")
    # Both dense and expert variants use a text config that declares expert defaults.
    # The pinned backend already resolves them to different concrete model classes.
    pp_group = getattr(model, "pp_group", None)
    if pp_group is not None and getattr(pp_group, "world_size", 1) != 1:
        raise PolicyError("pipeline parallelism is not supported")
    if not callable(getattr(model, "load_weights", None)):
        raise PolicyError(f"{architecture} has no native load_weights")
    params = owned_parameters(model)
    if not params:
        raise PolicyError(f"{architecture} has no parameters to update")
    wrong = [
        f"{name}:{param.dtype}" for name, param in params.items() if param.dtype not in (torch.bfloat16, torch.float32)
    ]
    if wrong:
        raise PolicyError(f"unsupported resident dtypes (expected BF16 or FP32): {_preview(wrong)}")


@contextmanager
def _replace_instance_attribute(owner, name, replacement):
    """Restore an inherited method as inherited, or the exact original instance binding."""
    previous = vars(owner).get(name)
    owned = name in vars(owner)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if owned:
            setattr(owner, name, previous)
        else:
            delattr(owner, name)


def _checked_model_load(model, native_load, weights):
    """Keep the native single-pass loader. Observe actual shard writes into packed parameters."""
    tracker = CoverageTracker(model)
    current = None
    source = iter(weights)
    seen = set()

    def inputs():
        nonlocal current
        for current, tensor in source:
            if current in seen:
                raise PolicyError(f"duplicate checkpoint tensor {current!r}")
            seen.add(current)
            yield current, tensor

    def track_write(destination, write):
        def load(*args, **kwargs):
            result = write(*args, **kwargs)
            tracker.record(current, [destination])
            return result

        return load

    with ExitStack() as stack:
        for name, parameter in owned_parameters(model).items():
            if _fused_kind(name) is None:
                continue
            # Native packed Parameters either expose the callable on the instance or expose
            # a read-only weight_loader property backed by _weight_loader (SGLang 0.5.23).
            field = (
                "_weight_loader"
                if isinstance(getattr(type(parameter), "weight_loader", None), property)
                else "weight_loader"
            )
            stack.enter_context(
                _replace_instance_attribute(parameter, field, track_write(name, parameter.weight_loader))
            )
        accepted = native_load(inputs())
    if accepted is None or next(source, None) is not None:
        raise PolicyError("native file loader must consume the full checkpoint and report accepted parameters")
    for name in accepted:
        if _fused_kind(name) is None:
            tracker.record(name, [name])
    tracker.verify(model)
    return accepted


def checked_file_load(original, model, weights, target_device):
    """Wrap only the managed DefaultModelLoader's ordinary load call; it retains native postprocessing."""
    import os

    from sglang.srt.runtime_context import get_parallel

    check_supported_model(model, get_parallel().tp_size, int(os.environ["PV_SGL_TP"]))
    native_load = model.load_weights
    loaded = False

    def checked(rows):
        nonlocal loaded
        accepted = _checked_model_load(model, native_load, rows)
        loaded = True
        return accepted

    with _replace_instance_attribute(model, "load_weights", checked):
        result = original(model, weights, target_device)
    if not loaded:
        raise PolicyError("native file loader bypassed the policy model's load_weights")
    _verified_file_loads[model] = verified_file_loads(model) + 1
    return result
