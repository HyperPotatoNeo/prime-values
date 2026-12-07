import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import _get_fqns as get_fqns
from torch.distributed.tensor import DTensor
from transformers.utils import (
    ADAPTER_SAFE_WEIGHTS_NAME,
    ADAPTER_WEIGHTS_NAME,
    SAFE_WEIGHTS_INDEX_NAME,
    SAFE_WEIGHTS_NAME,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
)

from prime_rl.utils.logger import get_logger

_CONVERSION_MANIFEST = ".conversion.json"


def _conversion_path(path: Path) -> None:
    if not path.is_absolute() or any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Managed conversion paths must be absolute and contain no symlinks")


def _conversion_files(path: Path, *, pinned_source: Path | None = None) -> list[str]:
    _conversion_path(path)
    files = []
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise ValueError("Managed converted weights cannot contain symlinks")
        metadata = entry.stat()
        # The serving pool hardlinks the read-only base snapshot, including any
        # pretrained conversion. Its manifest verifies these exact names and bytes.
        if stat.S_ISREG(metadata.st_mode) and (metadata.st_nlink == 1 or path == pinned_source):
            files.append(entry.relative_to(path).as_posix())
        elif not stat.S_ISDIR(metadata.st_mode):
            raise ValueError("Managed converted weights must be regular, unaliased files")
    return sorted(files)


def _managed_conversion_spec(source, target_format, convert, required_keys):
    from prime_rl.utils.elastic_execution.context import load_context

    root, asset = _managed_conversion_binding(source)
    code = load_context().get("conversion_code_sha256")
    if not isinstance(code, str) or len(code) != 64 or any(character not in "0123456789abcdef" for character in code):
        raise ValueError("Managed conversion requires its complete pinned source identity")
    # The converter may call helpers in other modules. Its defining file alone
    # cannot establish compatibility of a previously derived cache.
    converter = {"module": convert.__module__, "name": convert.__qualname__, "source_sha256": code}
    identity = {
        "source_sha256": asset["content_sha256"],
        "converter_sha256": hashlib.sha256(json.dumps(converter, sort_keys=True).encode()).hexdigest(),
        "required_keys_sha256": hashlib.sha256(json.dumps(sorted(required_keys)).encode()).hexdigest(),
        "target_format": target_format,
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return root / fingerprint, identity, asset


def _conversion_manifest(path, identity, source, asset, files):
    from prime_rl.utils.elastic_execution.storage import read_json

    if path == source / identity["target_format"]:
        prefix = f"{identity['target_format']}/"
        entries = [entry for entry in asset["files"] if entry["path"].startswith(prefix)]
        if {entry["path"][len(prefix) :] for entry in entries} != set(files):
            raise ValueError("Source conversion cache is outside the pinned input inventory")
        return {"schema_version": 1, "identity": identity, "files": entries}, source
    manifest = read_json(path / _CONVERSION_MANIFEST)
    if manifest.get("identity") != identity or set(files) != {
        _CONVERSION_MANIFEST,
        *(entry["path"] for entry in manifest["files"]),
    }:
        raise ValueError("Converted weight manifest identity/inventory mismatch")
    return manifest, path


def load_state_dict_keys(save_dir: Path) -> list[str]:
    """Load only the key names from safetensor files without reading tensor data."""
    keys: list[str] = []
    for safetensor_path in save_dir.glob("*.safetensors"):
        with safe_open(safetensor_path, framework="pt", device="cpu") as f:
            keys.extend(f.keys())
    return keys


def load_state_dict(save_dir: Path) -> dict[str, Tensor]:
    """Load a state dict from a local directory with safetensor files."""
    safetensors_paths = list(save_dir.glob("*.safetensors"))
    state_dict = {}
    for safetensor_path in safetensors_paths:
        with safe_open(safetensor_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
    return state_dict


def save_state_dict(
    state_dict: dict[str, Tensor],
    save_dir: Path,
    save_format: Literal["torch", "safetensors"] = "safetensors",
    save_sharded: bool = True,
    adapter: bool = False,
    *,
    observe_shard: Callable[[Path, dict[str, Tensor]], None] | None = None,
):
    """Save a state dict in safetensors or torch format.

    After each nonfinal safetensors shard closes, an optional observer can use its exact
    contiguous tensors while the next shard is written. The caller owns the observer's lifetime.
    """
    logger = get_logger()
    if adapter:
        weights_name = ADAPTER_SAFE_WEIGHTS_NAME if save_format == "safetensors" else ADAPTER_WEIGHTS_NAME
    else:
        weights_name = SAFE_WEIGHTS_NAME if save_format == "safetensors" else WEIGHTS_NAME
    save_dir.mkdir(parents=True, exist_ok=True)
    if save_sharded:
        filename_pattern = weights_name.replace(".bin", "{suffix}.bin").replace(".safetensors", "{suffix}.safetensors")
        state_dict_split = split_torch_state_dict_into_shards(
            state_dict,
            filename_pattern=filename_pattern,
        )
        if state_dict_split.is_sharded:
            filenames = state_dict_split.filename_to_tensors.keys()
            logger.debug(f"Saving sharded weights to {len(filenames)} files: ({', '.join(filenames)})")
        else:
            logger.debug(f"Saving unsharded weights to {weights_name}")

        # Save weights (https://github.com/huggingface/transformers/blob/cd74917ffc3e8f84e4a886052c5ab32b7ac623cc/src/transformers/modeling_utils.py#L4252)
        filename_to_tensors = state_dict_split.filename_to_tensors.items()
        last_file = next(reversed(state_dict_split.filename_to_tensors), None) if observe_shard is not None else None
        for shard_file, tensors in filename_to_tensors:
            shard = {}
            for tensor in tensors:
                assert isinstance(state_dict[tensor], Tensor)
                shard[tensor] = state_dict[tensor].contiguous()
                # delete reference, see https://github.com/huggingface/transformers/pull/34890
                del state_dict[tensor]
            if save_format == "safetensors":
                save_file(shard, save_dir / shard_file, metadata={"format": "pt"})
                if observe_shard is not None and shard_file != last_file:
                    observe_shard(save_dir / shard_file, shard)
            else:
                torch.save(shard, save_dir / shard_file)
        del state_dict

        # Save index (https://github.com/huggingface/transformers/blob/cd74917ffc3e8f84e4a886052c5ab32b7ac623cc/src/transformers/modeling_utils.py#L4301)
        if state_dict_split.is_sharded:
            index = {
                "metadata": {**state_dict_split.metadata},
                "weight_map": state_dict_split.tensor_to_filename,
            }
            save_index_file = SAFE_WEIGHTS_INDEX_NAME if save_format == "safetensors" else WEIGHTS_INDEX_NAME
            save_index_file = save_dir / save_index_file
            # Save the index as well
            with open(save_index_file, "w", encoding="utf-8") as f:
                content = json.dumps(index, indent=2, sort_keys=True) + "\n"
                f.write(content)
    else:
        if save_format == "safetensors":
            save_file(state_dict, save_dir / weights_name, metadata={"format": "pt"})
        else:
            torch.save(state_dict, save_dir / weights_name)


def ensure_converted_weights(
    source: Path,
    target_format: Literal["prime", "hf"],
    convert: Callable[[dict[str, Tensor]], None],
    required_keys: set[str],
    *,
    cache_root: Path | None = None,
) -> Path:
    """Publish a complete derived cache; an owned root leaves the source untouched."""
    managed = cache_root is not None and "PRIME_ELASTIC_CONTEXT" in os.environ
    if managed:
        from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, verify_artifact_manifest

        source = source.resolve(strict=True)
        bound_root = managed_conversion_cache_root(source)
        if cache_root != bound_root:
            raise ValueError("Managed conversion cache root differs from the supervisor binding")
        cache_root, conversion_identity, asset = _managed_conversion_spec(source, target_format, convert, required_keys)
        _conversion_path(cache_root)

    def complete(path: Path) -> bool:
        if managed:
            files = _conversion_files(path, pinned_source=source_cache)  # Unsafe paths never become repair targets.
        try:
            if managed:
                manifest, root = _conversion_manifest(path, conversion_identity, source, asset, files)
                verify_artifact_manifest(root, manifest, required_identity=tuple(conversion_identity))
            file_keys = {}
            for shard in path.glob("*.safetensors"):
                with safe_open(shard, framework="pt", device="cpu") as handle:
                    file_keys[shard.name] = set(handle.keys())
            keys = set().union(*file_keys.values()) if file_keys else set()
            if not keys or not required_keys <= keys or sum(map(len, file_keys.values())) != len(keys):
                return False
            index_path = path / SAFE_WEIGHTS_INDEX_NAME
            if not index_path.exists():
                return set(file_keys) == {SAFE_WEIGHTS_NAME}
            index = json.loads(index_path.read_text())
            weight_map = index.get("weight_map") if isinstance(index, dict) else None
            return (
                isinstance(weight_map, dict)
                and weight_map.keys() == keys
                and all(
                    isinstance(shard, str) and key in file_keys.get(shard, set()) for key, shard in weight_map.items()
                )
            )
        except (OSError, SafetensorError, json.JSONDecodeError):
            return False
        except (ValueError, KeyError, TypeError):
            if managed:
                return False
            raise

    # A valid cache also works on read-only snapshots. Recheck after locking
    # because another trainer may finish conversion while we wait.
    source_cache = source / target_format
    if complete(source_cache):
        return source_cache
    cache_parent = source if cache_root is None else cache_root
    destination = cache_parent / target_format
    if cache_root is not None:
        if cache_parent.is_symlink():
            raise ValueError(f"Conversion cache root must not be a symlink: {cache_parent}")
        cache_parent.mkdir(parents=True, exist_ok=True)
        if complete(destination):
            return destination
    # Only generated children are replaced; a directly selected model directory
    # is never repaired here. The lock also covers policy/value trainer races.
    lock_path = cache_parent / f".{target_format}-conversion.lock"
    if managed:
        _conversion_path(lock_path)
    with (
        os.fdopen(os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600), "a")
        if managed
        else lock_path.open("a")
    ) as lock:
        if managed and (not stat.S_ISREG(os.fstat(lock.fileno()).st_mode) or os.fstat(lock.fileno()).st_nlink != 1):
            raise ValueError("Managed conversion lock must be a regular unaliased file")
        fcntl.flock(lock, fcntl.LOCK_EX)
        if complete(destination):
            return destination
        if managed:
            for prefix in (f".{target_format}-conversion-", f".{target_format}-incomplete-"):
                for stale in cache_parent.glob(f"{prefix}*"):
                    _conversion_files(stale)
                    stale.chmod(0o700)
                    shutil.rmtree(stale)
        if destination.is_symlink():
            raise ValueError(f"Refusing to replace an incomplete symlinked conversion cache: {destination}")
        if destination.exists() and not destination.is_dir():
            raise ValueError(f"Conversion cache is not a directory: {destination}")
        if destination.exists():
            get_logger().warning(f"Rebuilding incomplete converted weight cache {destination}")
        temporary = Path(tempfile.mkdtemp(dir=cache_parent, prefix=f".{target_format}-conversion-"))
        obsolete = None
        try:
            if managed:
                verify_artifact_manifest(
                    source,
                    {"schema_version": 1, "identity": conversion_identity, "files": asset["files"]},
                    required_identity=tuple(conversion_identity),
                )
            state_dict = load_state_dict(source)
            convert(state_dict)
            missing = required_keys - state_dict.keys()
            if missing:
                raise ValueError(f"Converted weights are missing required model keys: {sorted(missing)}")
            save_state_dict(state_dict, temporary)
            if managed:
                files = _conversion_files(temporary)
                for relative in files:
                    with (temporary / relative).open("rb") as stream:
                        os.fsync(stream.fileno())
                manifest = artifact_manifest(
                    temporary, files, identity=conversion_identity, required_identity=tuple(conversion_identity)
                )
                atomic_json(temporary / _CONVERSION_MANIFEST, manifest, immutable=True)
            if not complete(temporary):
                raise RuntimeError(f"Converted weight cache failed validation: {temporary}")
            if managed:
                for path in temporary.iterdir():
                    path.chmod(0o444)
                # Keep owner directory cleanup compatible with normal retention;
                # cached payloads are read-only and verified again before reuse.
                temporary.chmod(0o755)
            if destination.exists():
                obsolete = Path(tempfile.mkdtemp(dir=cache_parent, prefix=f".{target_format}-incomplete-"))
                obsolete.rmdir()
                os.replace(destination, obsolete)
            os.replace(temporary, destination)
            if managed:
                descriptor = os.open(cache_parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        finally:
            if temporary.exists():
                if managed:
                    temporary.chmod(0o700)
                shutil.rmtree(temporary)
        if obsolete is not None:
            if managed:
                obsolete.chmod(0o700)
            shutil.rmtree(obsolete)
        return destination


def _managed_conversion_binding(source):
    from prime_rl.utils.elastic_execution.context import load_context
    from prime_rl.utils.elastic_execution.storage import read_json

    context = load_context()
    root = context.get("conversion_cache_dir")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("Managed model conversion requires an owned absolute conversion_cache_dir")
    _conversion_path(Path(root))
    source = source.resolve(strict=True)
    asset = read_json(source / ".asset.json")
    digest = asset.get("content_sha256")
    if (
        asset.get("kind") != "elastic_model_asset"
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or context.get("conversion_source_ids", {}).get(str(source)) != digest
        or hashlib.sha256(json.dumps(asset.get("files"), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        != digest
    ):
        raise ValueError("Managed model conversion requires a pinned base content identity")
    key = hashlib.sha256(f"{source}\0{digest}".encode()).hexdigest()
    destination = Path(root) / key
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Managed conversion output must be disjoint from the pinned source")
    return destination, asset


def managed_conversion_cache_root(source: Path) -> Path | None:
    """Keep managed policy/critic conversion caches outside immutable base assets."""
    return _managed_conversion_binding(source)[0] if "PRIME_ELASTIC_CONTEXT" in os.environ else None


def managed_conversion_selection(source, target_format, convert, required_keys, selected):
    """Check the master's attestation is visible before any rank starts DCP reads."""
    from prime_rl.utils.elastic_execution.storage import sha256_file

    source = source.resolve(strict=True)
    root, identity, asset = _managed_conversion_spec(source, target_format, convert, required_keys)
    path = Path(selected["path"])
    if path not in (source / target_format, root / target_format):
        raise ValueError("Managed converter selected an unbound weight path")
    files = _conversion_files(path, pinned_source=source / target_format)
    _conversion_manifest(path, identity, source, asset, files)
    marker = source / ".asset.json" if path == source / target_format else path / _CONVERSION_MANIFEST
    if sha256_file(marker) != selected["sha256"]:
        raise ValueError("Managed converted weight attestation changed before DCP read")
    return path


def prepare_managed_conversion(source, target_format, convert, required_keys, *, is_master):
    """Share either one attested conversion path or one collective startup failure."""
    from prime_rl.utils.elastic_execution.storage import sha256_file

    selected = [None]
    if is_master:
        try:
            path = ensure_converted_weights(
                source,
                target_format,
                convert,
                required_keys,
                cache_root=managed_conversion_cache_root(source),
            )
            marker = source / ".asset.json" if path == source / target_format else path / _CONVERSION_MANIFEST
            selected[0] = {"ok": True, "path": str(path), "sha256": sha256_file(marker)}
        except BaseException as error:
            selected[0] = {"ok": False, "error": type(error).__name__}
    torch.distributed.broadcast_object_list(selected, src=0)
    if not selected[0]["ok"]:
        raise RuntimeError(f"Managed weight conversion failed: {selected[0]['error']}")
    local_error, path = None, None
    try:
        path = managed_conversion_selection(source, target_format, convert, required_keys, selected[0])
    except BaseException as error:
        local_error = type(error).__name__
    errors = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(errors, local_error)
    if any(error is not None for error in errors):
        raise RuntimeError("Managed converted weight attestation is unavailable on one or more ranks")
    return path


def gather_weights_on_master(
    model: nn.Module, is_master: bool, dtype: torch.dtype | None = torch.bfloat16, *, for_serving: bool = False
) -> dict[str, Tensor]:
    """Gather distributed weights on CPU on master rank.

    With ``for_serving``, sharded weights the model keeps in fp32 for weight transfer are gathered in fp32, as the
    cooperative and NCCL exports gather them. Checkpoint callers leave it off and keep their dtype rule.
    """
    from prime_rl.trainer.serving_weights import serving_dtype

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="torch.distributed")
        warnings.filterwarnings("ignore", category=UserWarning, module="torch.distributed.*")

        cpu_state = {}
        for key, value in model.state_dict().items():
            fqns = get_fqns(model, key)
            assert len(fqns) == 1
            name = next(iter(fqns))
            if isinstance(value, DTensor):
                # only gather after the downcast to dtype as it will be faster
                target = serving_dtype(model, name, dtype) if for_serving else dtype
                value = cast(DTensor, value.to(target) if target is not None else value).full_tensor()

            if is_master:
                # TODO(Sami) Blocking to avoid race condition, should make non-blocking long-term tho
                cpu_state[name] = value.to("cpu", non_blocking=False)
        torch.distributed.barrier()

    # Always clean up the state dict for HF compatibility
    if any(".base_layer." in key or "lora_A" in key or "lora_B" in key for key in cpu_state.keys()):
        from prime_rl.trainer.lora import clean_lora_state_dict

        cpu_state = clean_lora_state_dict(cpu_state)

    return cpu_state
