"""Cooperative full-weight export: every rank converts and writes the decoder layers it owns.

The filesystem broadcast takes this path only when the model's own declarations show that
converting complete layers separately equals converting the full state dict. The real
converter then runs on each rank's real tensors. Anything else keeps the master-only export.
"""

import hashlib
import json
import os
import re
import stat
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
import torch.distributed as dist
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import _get_fqns as get_fqns
from torch.distributed.tensor import DTensor
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

from prime_rl.trainer.serving_weights import hf_conversion_only_renames, serving_dtype, vlm_remap_moves_other_weights
from prime_rl.utils.logger import get_logger

_LORA_MARKERS = (".base_layer.", "lora_A", "lora_B")
_LAYER_RE = re.compile(r"^(.*?\blayers\.(\d+))\.")

# Modules whose convert_to_hf was read and found to leave non-layer weights untouched and to
# equal convert_layer_to_hf on each complete layer. A class qualifies when it takes both
# methods from one of them, so a subclass that overrides either keeps the master-only export.
_LAYER_LOCAL_PRIME_CONVERSIONS = frozenset(
    {
        "prime_rl.trainer.models.qwen3.modeling_qwen3",  # identity
        "prime_rl.trainer.models.qwen3_5_moe.modeling_qwen3_5_moe",  # per-layer expert unstack
    }
)


class ExportPlan(NamedTuple):
    owners: dict[str, int]  # canonical weight name -> owning rank
    names: dict[str, str]  # state-dict key -> canonical weight name
    prime: bool  # the model's prime conversion applies, else the Transformers reverse conversion


class ShardReport(NamedTuple):
    size: int  # file bytes
    tensors: dict[str, int]  # tensor name -> tensor bytes
    # Elastic only: (inode, mtime_ns, ctime_ns, sha256) of the file as its writer hashed it.
    receipt: tuple | None = None


def resolve_fqn(model: nn.Module, key: str) -> str:
    """Resolve a state-dict key to the parameter's canonical fully-qualified name.

    Strips wrapper prefixes that training composes onto module paths, e.g. with
    ``torch.compile`` the key ``model._orig_mod.layers.0.self_attn.q_proj.weight``
    resolves to ``model.layers.0.self_attn.q_proj.weight`` — the name the tensor
    has in the HF checkpoint.
    """
    fqns = get_fqns(model, key)
    assert len(fqns) == 1
    return next(iter(fqns))


def partition_weights(state_dict: dict[str, Tensor], world_size: int, dtype: torch.dtype) -> dict[str, int]:
    """Assign each state-dict key an owner rank, balanced by byte size.

    All keys of one decoder layer share an owner, so per-rank prime->HF conversion
    (which stacks/unstacks tensors within a layer) always sees complete layers.
    """
    key_to_unit: dict[str, str] = {}
    unit_bytes: dict[str, int] = {}
    for key, value in state_dict.items():
        match = _LAYER_RE.match(key)
        unit = match.group(1) if match else ""
        key_to_unit[key] = unit
        itemsize = dtype.itemsize if isinstance(value, DTensor) else value.element_size()
        unit_bytes[unit] = unit_bytes.get(unit, 0) + value.numel() * itemsize
    loads = [0] * world_size
    unit_owner: dict[str, int] = {}
    for unit in sorted(unit_bytes, key=lambda unit: (-unit_bytes[unit], unit)):
        owner = min(range(world_size), key=lambda rank: loads[rank])
        unit_owner[unit] = owner
        loads[owner] += unit_bytes[unit]
    return {key: unit_owner[unit] for key, unit in key_to_unit.items()}


def all_gather(value: Any) -> list[Any]:
    """Collective: every rank's small picklable value, in rank order."""
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def broadcast_from_master(value: Any) -> Any:
    """Collective: rank zero's small picklable value."""
    payload = [value]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def _prime_conversion_is_layer_local(model_class: type) -> bool:
    modules = {
        getattr(getattr(getattr(model_class, method, None), "__func__", None), "__module__", None)
        for method in ("convert_to_hf", "convert_layer_to_hf")
    }
    return len(modules) == 1 and modules <= _LAYER_LOCAL_PRIME_CONVERSIONS


def _plan_export(model: nn.Module, world, save_format: str, save_sharded: bool) -> ExportPlan:
    from prime_rl.trainer.models import PreTrainedModelPrimeRL

    if (world.rank, world.world_size) != (dist.get_rank(), dist.get_world_size()):
        raise ValueError("torchrun topology differs from the process group")
    if save_format != "safetensors" or not save_sharded:
        raise ValueError("only sharded safetensors are written cooperatively")
    state = model.state_dict()
    names = {key: resolve_fqn(model, key) for key in state}
    canonical = {names[key]: value for key, value in state.items()}
    if len(canonical) != len(state):
        raise ValueError("state-dict keys collide after canonicalization")
    if any(marker in name for name in canonical for marker in _LORA_MARKERS):
        raise ValueError("LoRA-wrapped weights are cleaned on the master rank")
    # Detect the format on the full key set: a rank's slice may hold none of the telltale keys.
    prime = isinstance(model, PreTrainedModelPrimeRL) and model.is_prime_state_dict(canonical)
    if prime and not _prime_conversion_is_layer_local(type(model)):
        raise ValueError(f"{type(model).__name__} prime conversion is not reviewed as layer-local")
    if prime and vlm_remap_moves_other_weights(canonical):
        raise ValueError("the full-dict VLM key remap renames weights outside the decoder layers")
    if not prime and not hf_conversion_only_renames(model):
        raise ValueError("the Transformers reverse conversion declares a many-key WeightConverter")
    return ExportPlan(partition_weights(canonical, dist.get_world_size(), torch.bfloat16), names, prime)


def plan_cooperative_export(model: nn.Module, world, save_format: str, save_sharded: bool) -> ExportPlan | None:
    """Collective when distributed: the export plan once every rank has derived the same one.

    Returns None on one rank, and on every rank together when any rank cannot show the
    conversion is layer-local or the ranks disagree, so all of them take the master-only export.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return None
    plan, reason, digest = None, None, None
    try:
        plan = _plan_export(model, world, save_format, save_sharded)
        digest = hashlib.sha256(json.dumps([plan.prime, sorted(plan.owners.items())]).encode()).hexdigest()
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
    reports = all_gather((reason, digest))
    reasons = sorted({rank_reason for rank_reason, _ in reports if rank_reason is not None})
    if not reasons and len({rank_digest for _, rank_digest in reports}) != 1:
        reasons = ["ranks disagree on the export plan"]
    if reasons:
        if dist.get_rank() == 0:
            get_logger().debug(f"Master-only weight export: {'; '.join(reasons)}")
        return None
    return plan


def gather_owned_weights(
    model: nn.Module, plan: ExportPlan, dtype: torch.dtype = torch.bfloat16
) -> tuple[dict[str, Tensor], str | None]:
    """Collective: gather as the master-only export does, keeping this rank's layers on CPU.

    Names were resolved while planning. A rank whose CPU copy fails still joins every remaining
    gather and returns its error for the ranks to agree on. A failure inside ``full_tensor`` is a
    failed collective on every rank and propagates; an OOM kill cannot be handled here at all.
    """
    rank = dist.get_rank()
    owned: dict[str, Tensor] = {}
    error = None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="torch.distributed")
        warnings.filterwarnings("ignore", category=UserWarning, module="torch.distributed.*")

        for key, value in model.state_dict().items():
            if isinstance(value, DTensor):
                # only gather after the downcast to dtype as it will be faster
                value = cast(DTensor, value.to(serving_dtype(model, plan.names.get(key, key), dtype))).full_tensor()
            if error is None:
                try:
                    name = plan.names[key]
                    if plan.owners[name] == rank:
                        owned[name] = value.to("cpu", non_blocking=False)
                except Exception as e:
                    owned, error = {}, f"{type(e).__name__}: {e}"
        # No trailing barrier: the caller's next step is an all_gather that every rank joins.
    return owned, error


def convert_owned_weights(model: nn.Module, state: dict[str, Tensor], prime: bool) -> dict[str, Tensor]:
    """Run the model's real converter on this rank's complete layers."""
    if not prime:
        from transformers.core_model_loading import revert_weight_conversion

        converted = revert_weight_conversion(model, state)
        if len(converted) != len(state):
            raise ValueError("the Transformers reverse conversion merged or split weights")
        return converted
    units: dict[tuple[str, int] | None, dict[str, Tensor]] = {}
    for name, value in state.items():
        match = _LAYER_RE.match(name)
        units.setdefault((match.group(1), int(match.group(2))) if match else None, {})[name] = value
    converted = {}
    for unit, weights in units.items():
        # Only a layer holding prime weights goes to this cooperative converter: a
        # vision tower's own "layers.N" names are not decoder layers.
        if unit is not None and model.is_prime_state_dict(weights):
            model.convert_layer_to_hf(weights, unit[1])  # in place
        # A layer the converter skipped (e.g. it misjudged the key layout of a slice) is still prime.
        if model.is_prime_state_dict(weights) and not model.is_hf_state_dict(weights):
            raise ValueError(f"{unit[0] if unit else 'non-layer weights'} left in prime format")
        if converted.keys() & weights.keys():
            raise ValueError("two layers converted to the same weight names")
        converted.update(weights)
    return converted


def split_owned_shards(state: dict[str, Tensor]) -> list[list[str]]:
    """Tensor names of each shard this rank will write, in order. An empty rank writes none."""
    if not state:
        return []
    split = split_torch_state_dict_into_shards(state, filename_pattern="owned{suffix}.safetensors")
    return [list(names) for names in split.filename_to_tensors.values() if names]


def shard_filename(index: int, total: int) -> str:
    if total == 1:
        return SAFE_WEIGHTS_NAME
    return SAFE_WEIGHTS_NAME.replace(".safetensors", f"-{index:05d}-of-{total:05d}.safetensors")


def _unshared(state: dict[str, Tensor], names: list[str]) -> dict[str, Tensor]:
    """One shard's tensors, none sharing storage with another.

    ``save_file`` refuses tensors that share memory. Tied weights held as plain CPU tensors do (a
    CPU copy of a CPU tensor is the tensor itself), while device copies and DTensor gathers already
    give each name its own bytes. The later name is cloned, so both names are written either way.
    """
    tensors, storages = {}, set()
    for name in names:
        tensor = state[name].contiguous()
        if tensor.numel() and tensor.untyped_storage().data_ptr() in storages:
            tensor = tensor.clone()
        storages.add(tensor.untyped_storage().data_ptr())
        tensors[name] = tensor
    return tensors


def write_owned_shards(
    state: dict[str, Tensor], shards: list[list[str]], staging: Path, first: int, total: int, receipts: bool = False
) -> dict[str, ShardReport]:
    """Write this rank's shards under their global names; report each file's size and tensor bytes.

    With ``receipts`` (elastic publication) one worker runs the serving export's source digest:
    the shard's real safetensors header plus the tensor bytes still in memory, never a payload
    reread. A shard gets no receipt, and the certifier reads it back, when that worker is still
    busy or its tensors are not plain CPU tensors. A header, layout or length that differs from
    the source raises. The worker is joined before returning, also when a write fails.
    """
    written: dict[str, ShardReport] = {}
    pending = None
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="owned-shard") if receipts and shards else None
    if pool is not None:
        from prime_rl.trainer.rl.broadcast import shards as source_digests

    def collect():
        nonlocal pending
        filename, future = pending
        pending = None
        try:
            shard = future.result()
        finally:
            del future  # A failed future's traceback can retain the source tensors.
        # st_dev is each client's own mount id; rank zero matches inode and times, then uses its stat.
        info = shard.file
        receipt = (info.st_ino, info.st_mtime_ns, info.st_ctime_ns, shard.sha256)
        written[filename] = written[filename]._replace(receipt=receipt)

    try:
        for offset, names in enumerate(shards):
            filename = shard_filename(first + offset, total)
            path = staging / filename
            tensors = _unshared(state, names)
            save_file(tensors, path, metadata={"format": "pt"})
            installed = os.stat(path, follow_symlinks=False)
            sizes = {name: tensor.nbytes for name, tensor in tensors.items()}
            written[filename] = ShardReport(installed.st_size, sizes)
            if pool is None:
                continue
            if pending is not None:
                if not pending[1].done():
                    continue  # Keep writing when storage outpaces SHA-256; the certifier reads this one.
                collect()
            if source_digests.source_digestible(tensors.values()):
                if not stat.S_ISREG(installed.st_mode) or installed.st_nlink != 1:
                    raise ValueError(f"Expected a new unaliased shard: {path}")
                pending = filename, pool.submit(source_digests._digest_shard, path, tensors, installed)
        if pending is not None:
            collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        pending = None
    return written


def install_export(reports: list[dict[str, ShardReport]], staging: Path, save_dir: Path, total: int) -> dict[str, Any]:
    """Rank zero: verify every rank's shards, write the index, then atomically install the directory.

    Anything already at the target belongs to another attempt (a crashed install, a racing
    publisher, a pending certifier) and is never moved, replaced or written into: ``mkdir`` claims
    the name exclusively, as the elastic master-only export does, and the rename then replaces
    only that empty claim. Returns the writers' hash receipts that match the staged files; the
    rename changes no shard's inode or times, so they stay valid at the installed path.
    """
    shards: dict[str, ShardReport] = {}
    for report in reports:
        for filename, shard in report.items():
            if filename in shards:
                raise ValueError(f"Two ranks wrote {filename}")
            shards[filename] = shard
    if not shards or shards.keys() != {shard_filename(index, total) for index in range(1, total + 1)}:
        raise ValueError("Written shards differ from the cooperative plan")
    weight_map, receipts = {}, {}
    for filename in sorted(shards):
        installed = os.stat(staging / filename, follow_symlinks=False)
        if not stat.S_ISREG(installed.st_mode) or installed.st_size != shards[filename].size:
            raise ValueError(f"Staged shard differs from its writer's report: {filename}")
        # st_dev is each client's own mount id, so it is not compared across ranks. Rank zero's stat
        # becomes the receipt's file version, which the certifier checks again at the installed path.
        receipt = shards[filename].receipt
        version = (installed.st_ino, installed.st_mtime_ns, installed.st_ctime_ns)
        if receipt is not None and version == tuple(receipt[:3]):
            from prime_rl.utils.elastic_execution.storage import WrittenShard

            receipts[filename] = WrittenShard(installed, receipt[3])
        for name in shards[filename].tensors:
            if name in weight_map:
                raise ValueError(f"Two shards hold {name}")
            weight_map[name] = filename
    if total > 1:
        total_size = sum(size for shard in shards.values() for size in shard.tensors.values())
        index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        with open(staging / SAFE_WEIGHTS_INDEX_NAME, "w", encoding="utf-8") as f:
            f.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
    try:
        os.mkdir(save_dir)
    except FileExistsError:
        raise FileExistsError(f"{save_dir} appeared during this publication and is left untouched") from None
    os.rename(staging, save_dir)
    return receipts
