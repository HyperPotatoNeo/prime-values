"""Offline fixed export with byte-pinned assets and a real bounded CPU consumer.

The validation subprocess constructs the ordinary parameter/optimizer/state owners
and calls their checkpoint loaders. It never runs a training forward or update.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from prime_rl.utils.elastic_execution.storage import (
    atomic_json,
    cold_artifact_io,
    read_json,
    sha256_file,
    verify_artifact_manifest,
)

from .profile import orchestrator_tokenizers

_OWNERS = ((), ("trainer",), ("orchestrator",), ("inference",), ("value_function",), ("orchestrator", "value_function"))


def _at(value, path):
    for key in path:
        if isinstance(value, dict) and isinstance(key, str) and key in value:
            value = value[key]
        elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
            value = value[key]
        else:
            raise ValueError(f"Portable asset does not name a configured owner leaf: {'.'.join(map(str, path))}")
    return value


def _set(value, path, item):
    parent = _at(value, path[:-1])
    if not isinstance(parent, dict):
        raise ValueError("Portable asset owner is not a configuration object")
    parent[path[-1]] = item


def _asset_leaf(path):
    if tuple(path) in (("value_function", "tokenizer_name"), ("orchestrator", "value_function", "tokenizer_name")):
        return True
    return any(
        tuple(path) == (*owner, key, leaf)
        for owner in _OWNERS
        for key in ("model", "tokenizer")
        for leaf in ("name", "chat_template")
    )


def validate_source_assets(bundle, *, verify=verify_artifact_manifest):
    """Verify complete named model/tokenizer bindings using normal owner paths.

    Export/materialization uses the default fresh full-byte verifier. Owner live
    certification passes its budgeted, identity-checked verifier (``verified.verify``).
    """
    rows = bundle.get("asset_bindings")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Portable fixed export requires complete attested model/tokenizer asset bindings")
    required = set()
    tokenizer_names = {
        ("orchestrator", *path): name
        for path, _, name in orchestrator_tokenizers(bundle["request"].get("orchestrator") or {})
    }
    required.update(tokenizer_names)
    for owner in _OWNERS:
        try:
            config = _at(bundle["request"], owner)
        except ValueError:
            continue
        if not isinstance(config, dict):
            continue
        if owner in (("value_function",), ("orchestrator", "value_function")) and config.get("tokenizer_name"):
            required.add((*owner, "tokenizer_name"))
        for key in ("model", "tokenizer"):
            component = config.get(key)
            if not isinstance(component, dict):
                continue
            if component.get("name"):
                required.add((*owner, key, "name"))
            template = component.get("chat_template")
            if isinstance(template, str) and "{{" not in template and "{%" not in template and "\n" not in template:
                if template.startswith(("/", "./", "../", "~/")) or Path(template).suffix.lower() in {
                    ".jinja",
                    ".jinja2",
                    ".j2",
                    ".tmpl",
                    ".txt",
                }:
                    required.add((*owner, key, "chat_template"))
    # Older bundles may have pinned the same tokenizer via the trainer or policy
    # without recording the orchestrator alias. Reuse that existing byte proof.
    rows = list(rows)
    named = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") not in ("model", "tokenizer"):
            continue
        name = row.get("configured")
        if isinstance(name, str) and (row["kind"] == "tokenizer" or name not in named):
            named[name] = row
    for path, name in tokenizer_names.items():
        if name in named and not any(isinstance(row, dict) and row.get("config_path") == list(path) for row in rows):
            rows.append({**named[name], "config_path": list(path), "kind": "tokenizer"})
    seen, verified, verified_refs = set(), [], set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("config_path"), list):
            raise ValueError("Invalid portable asset owner record")
        path = tuple(row["config_path"])
        if (
            not all(isinstance(key, str) or type(key) is int for key in path)
            or (path not in tokenizer_names and not _asset_leaf(path))
            or path in seen
        ):
            raise ValueError("Unknown/duplicate portable asset owner leaf")
        seen.add(path)
        configured = _at(bundle["request"], path)
        if configured is None:
            configured = tokenizer_names.get(path)
        if not isinstance(configured, str) or configured != row.get("configured"):
            raise ValueError("Portable asset binding changes its configured scientific identity")
        ref = row.get("ref")
        if (
            not isinstance(ref, dict)
            or any(
                not isinstance(ref.get(key), str) or not Path(ref[key]).is_absolute()
                for key in ("path", "manifest_path")
            )
            or sha256_file(ref["manifest_path"]) != ref.get("sha256")
        ):
            raise ValueError("Portable asset manifest reference is missing or changed")
        manifest = read_json(ref["manifest_path"])
        key = (ref["path"], ref["sha256"])
        if key not in verified_refs:
            verify(ref["path"], manifest)
            verified_refs.add(key)
        if not manifest["files"]:
            raise ValueError("Portable asset inventory is empty")
        kind = row.get("kind")
        if path[-1] in ("name", "tokenizer_name", "learner_tokenizer_name"):
            expected_kind = path[-2] if path[-1] == "name" else "tokenizer"
            if kind != expected_kind or row.get("mapped") != ref["path"]:
                raise ValueError("Named portable asset does not bind its exact model/tokenizer root")
            if manifest.get("identity", {}).get("content_sha256") != row.get("content_identity"):
                raise ValueError("Portable model content identity differs from its owner manifest")
            target_file = None
        else:
            if kind != "file" or len(manifest["files"]) != 1:
                raise ValueError("Portable template requires one exact registered file")
            target_file = manifest["files"][0]["path"]
            if str(Path(ref["path"]) / target_file) != row.get("mapped") or manifest["files"][0]["sha256"] != row.get(
                "content_identity"
            ):
                raise ValueError("Portable template bytes differ from the configured source")
        verified.append((row, manifest, target_file))
    if not required.issubset(seen):
        raise ValueError("Portable fixed export is missing model/tokenizer/template owner bindings")
    return verified


def materialize_fixed_assets(stage, new_root, bundle):
    """Copy pinned regular assets; retain native capability-sensitive basenames."""
    from .recovery import _copy_inventory

    result, copied = [], {}
    for row, manifest, target_file in validate_source_assets(bundle):
        source = row["ref"]
        basename = Path(source["path"]).name
        payload = Path("assets") / basename
        key = payload.as_posix()
        if key in copied and copied[key] != source["sha256"]:
            raise ValueError("Portable assets have conflicting physical basenames")
        if key not in copied:
            _copy_inventory(source["path"], manifest, stage / payload)
            atomic_json(stage / "asset-manifests" / f"{source['sha256']}.json", manifest, immutable=True)
            copied[key] = source["sha256"]
        target = payload if target_file is None else payload / target_file
        result.append(
            {
                "config_path": row["config_path"],
                "configured": row["configured"],
                "source_ref": source,
                "relative_payload": payload.as_posix(),
                "relative_target": target.as_posix(),
                "relative_manifest": f"asset-manifests/{source['sha256']}.json",
                "target": str(new_root / target),
            }
        )
    return result


def normalize_fixed_assets(bundle, candidate, bindings, stage, new_root):
    """Prove exact allowed path aliases independently of the consumer's report."""
    original = validate_source_assets(bundle)
    if not isinstance(bindings, list) or len(bindings) != len(original):
        raise ValueError("Portable asset normalization has incomplete owner bindings")
    result = copy.deepcopy(candidate)
    for supplied, (row, manifest, target_file) in zip(bindings, original, strict=True):
        source = row["ref"]
        payload = Path("assets") / Path(source["path"]).name
        target = payload if target_file is None else payload / target_file
        expected = {
            "config_path": row["config_path"],
            "configured": row["configured"],
            "source_ref": source,
            "relative_payload": payload.as_posix(),
            "relative_target": target.as_posix(),
            "relative_manifest": f"asset-manifests/{source['sha256']}.json",
            "target": str(new_root / target),
        }
        if supplied != expected or _at(candidate, row["config_path"]) != expected["target"]:
            raise ValueError("Portable asset alias differs from its exact owner-backed destination")
        if sha256_file(stage / expected["relative_manifest"]) != source["sha256"]:
            raise ValueError("Portable asset manifest changed during export")
        verify_artifact_manifest(stage / payload, manifest)
        _set(result, row["config_path"], _at(bundle["request"], row["config_path"]))
    return result


def _full_checkpoint(config, defaults, *, step, output=None):
    value = copy.deepcopy(defaults if config is None else config)
    value["resume_step"] = step
    if config is None and "interval" in value:
        value["interval"] = None
    if "output_dir" in value:
        value["output_dir"] = output
    for flag in ("weights_only", "skip_optimizer", "skip_scheduler", "skip_progress", "skip_dataloader"):
        if config is None and flag in value:
            value[flag] = False
    return value


def build_fixed_request(request, bundle, new_root, bindings, defaults, *, endpoints, implicit_nccl=False):
    """Choose only declared ordinary execution paths/selectors and local endpoints."""
    fixed = copy.deepcopy(request)
    fixed["elastic_execution"] = False
    fixed["execution_time_limit_seconds"] = None
    fixed["output_dir"] = str(new_root)
    if implicit_nccl:
        # The ordinary parser expands this shared choice to its own per-role NCCL settings.
        fixed["weight_broadcast"] = {"type": "nccl"}
        for role in ("trainer", "orchestrator", "inference"):
            del fixed[role]["weight_broadcast"]
    for role, output in (
        ("trainer", new_root),
        ("orchestrator", new_root / "run_default"),
        ("inference", new_root / "inference"),
        ("value_function", new_root / "value"),
    ):
        if isinstance(fixed.get(role), dict):
            fixed[role]["output_dir"] = str(output)
    fixed["ckpt"] = _full_checkpoint(fixed.get("ckpt"), defaults["shared"], step=bundle["step"], output=str(new_root))
    for role in ("trainer", "orchestrator"):
        fixed[role]["ckpt"] = _full_checkpoint(
            fixed[role].get("ckpt"),
            defaults[role],
            step=bundle["step"],
            output=str(new_root) if role == "trainer" else None,
        )
    for flag in ("skip_scheduler", "skip_progress", "skip_dataloader"):
        if flag in fixed["trainer"]["ckpt"]:
            # Earlier RL trainers always restored these owners, even with the SFT flags set.
            fixed["trainer"]["ckpt"][flag] = False
    value = bundle["value_selection"]
    if isinstance(fixed.get("value_function"), dict):
        selected = value.get("version") if value["mode"] == "checkpoint" else None
        if fixed["value_function"].get("ckpt") is not None or selected is not None:
            fixed["value_function"]["ckpt"] = _full_checkpoint(
                fixed["value_function"].get("ckpt"), defaults["value_function"], step=selected
            )
        fixed["orchestrator"]["value_function"] = copy.deepcopy(fixed["value_function"])
    for binding in bindings:
        _set(fixed, binding["config_path"], binding["target"])
    allowed = {
        ("orchestrator", "model", "client", "base_url"),
        ("orchestrator", "model", "client", "admin_base_url"),
        ("value_function", "evaluator", "base_url"),
        ("orchestrator", "value_function", "evaluator", "base_url"),
    }
    for entry in endpoints:
        path = tuple(entry.get("config_path", []))
        if path not in allowed or not isinstance(entry.get("value"), list) or not entry["value"]:
            raise ValueError("Fixed export endpoint must name a registered native client leaf")
        _set(fixed, path, entry["value"])
    for owner in _OWNERS:
        try:
            component = _at(fixed, owner)
        except ValueError:
            continue
        if isinstance(component, dict):
            for key in ("env_vars", "prefill_env_vars", "decode_env_vars"):
                env = component.get(key)
                if isinstance(env, dict):
                    for name in list(env):
                        if name.startswith("PRIME_ELASTIC_") or name in {
                            "WANDB_RUN_ID",
                            "WANDB_SHARED_RUN_ID",
                            "WANDB_RESUME",
                            "PRIME_RUN_ID",
                            "PRIME_RL_RUN_ID",
                        }:
                            env.pop(name)
    return fixed


def _equal_state(expected, actual, *, path="app", stream=None):
    import torch

    if stream is not None:
        from .checkpoint_stream import ExpectedTensor

        if isinstance(expected, ExpectedTensor):
            if not isinstance(actual, torch.Tensor):
                raise ValueError(f"Ordinary consumer tensor omitted at {path}")
            stream.compare_tensor(expected.name, actual)
            return
    if isinstance(expected, torch.Tensor):
        if (
            not isinstance(actual, torch.Tensor)
            or expected.shape != actual.shape
            or expected.dtype != actual.dtype
            or not torch.equal(expected.cpu(), actual.cpu())
        ):
            raise ValueError(f"Ordinary consumer state differs at {path}")
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"Ordinary consumer omitted/added state at {path}")
        for key in expected:
            _equal_state(expected[key], actual[key], path=f"{path}.{key}", stream=stream)
    elif isinstance(expected, (tuple, list)):
        if type(actual) is not type(expected) or len(expected) != len(actual):
            raise ValueError(f"Ordinary consumer sequence differs at {path}")
        for index, item in enumerate(expected):
            _equal_state(item, actual[index], path=f"{path}.{index}", stream=stream)
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"Ordinary consumer scalar differs at {path}")


def _optimizer_containers(value, schema):
    """Reify only container structure omitted by DCP's flattened leaf inventory."""
    kind = schema["kind"]
    if kind == "dict":
        value = {} if value is None else value
        if not isinstance(value, dict) or set(value) - set(schema["items"]):
            raise ValueError("Optimizer checkpoint container differs from its saved schema")
        for key, child in schema["items"].items():
            if key not in value and child["kind"] not in ("dict", "list", "tuple"):
                raise ValueError("Optimizer checkpoint is missing a required saved leaf")
            value[key] = _optimizer_containers(value.get(key), child)
    elif kind in ("list", "tuple"):
        value = [] if value is None else list(value)
        if len(value) > len(schema["items"]):
            raise ValueError("Optimizer checkpoint sequence differs from its saved schema")
        for index, child in enumerate(schema["items"]):
            if index == len(value):
                if child["kind"] not in ("dict", "list", "tuple"):
                    raise ValueError("Optimizer checkpoint is missing a required saved leaf")
                value.append(None)
            value[index] = _optimizer_containers(value[index], child)
        if kind == "tuple":
            value = tuple(value)
    return value


def _payload_sizes(artifacts):
    files = artifacts["files"]
    sizes = {entry["path"]: entry["size_bytes"] for entry in files}
    if len(sizes) != len(files):
        raise ValueError("Duplicate checkpoint artifact path")
    return sizes


def _state_bytes(payload_bytes, *, tensor_bytes=0):
    # Raw state, model/EMA, optimizer, gradients and load scratch. The worker also needs runtime reserve.
    return 4 * max(payload_bytes, tensor_bytes)


def _certified_metadata(path, artifacts):
    """Authenticate the exact byte string passed to the DCP metadata unpickler."""
    import hashlib
    import pickle

    from prime_rl.utils.elastic_execution.storage import _artifact_path, _read_fresh_bytes

    (entry,) = [f for f in artifacts["files"] if f["path"] == ".metadata"]
    data = _read_fresh_bytes(_artifact_path(path.resolve(strict=True), ".metadata"), entry["size_bytes"])
    if len(data) != entry["size_bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("DCP metadata differs from its certified inventory")
    return pickle.loads(data)


def _read_full_dcp(path, max_state_bytes, *, certified_manifest=None, storage_reader=None):
    import torch
    from torch.distributed.checkpoint import FileSystemReader, load
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    from prime_rl.trainer.checkpoint_owners import OWNER_FILE
    from prime_rl.trainer.optimizer_checkpoint import _metadata_tree

    path = Path(path).resolve(strict=True)
    # Ordinary export generates its own owner sidecar. Native restore reads the exact
    # manifest already verified by consume_trainer_checkpoint; a periodic cut puts it
    # alongside the DCP shards and a nested cut puts it outside the DCP directory.
    sidecar, artifacts = certified_manifest if certified_manifest is not None else (path / OWNER_FILE, None)
    sizes = {
        file.relative_to(path).as_posix(): file.stat().st_size
        for file in path.rglob("*")
        if file != sidecar and (file.is_file() or (artifacts is not None and file.is_symlink()))
    }
    if artifacts is not None and sizes != _payload_sizes(artifacts):
        raise ValueError("Native DCP payload differs from its certified inventory")
    reader = storage_reader if storage_reader is not None else FileSystemReader(path)
    metadata = reader.read_metadata()
    tensor_bytes = 0
    for entry in metadata.state_dict_metadata.values():
        if isinstance(entry, TensorStorageMetadata):
            elements = math.prod(entry.size)
            tensor_bytes += elements * torch.empty((), dtype=entry.properties.dtype).element_size()
    required = _state_bytes(sum(sizes.values()), tensor_bytes=tensor_bytes)
    if required > max_state_bytes:
        raise ValueError(f"CPU restore validation needs at least {required} state bytes; bound is {max_state_bytes}")
    state = {"app": _metadata_tree(metadata, ("app",), full_tensors=True)}
    load(state, storage_reader=reader)
    if set(state) != {"app"} or not isinstance(state["app"], dict):
        raise ValueError("Checkpoint is not the ordinary complete AppState encoding")
    app = state["app"]
    _restore_empty_containers(app)
    return app, required


def _restore_empty_containers(app):
    if "optimizer_codec" in app:
        header = json.loads(app["optimizer_codec"])
        if header.get("schema_version") != 1:
            raise ValueError("Unknown optimizer checkpoint encoding")
        for index, entry in enumerate(header["optimizers"]):
            key = str(index)
            app["optimizers"][key] = _optimizer_containers(app["optimizers"].get(key), entry["tree"])
    elif isinstance(app.get("optimizers"), dict):
        # The original format has no structural header; its required optimizer
        # state map can be empty, and normal DCP metadata then has no state leaf.
        app["optimizers"].setdefault("state", {})


def _poison_state_tensors(value, seen=None, *, expected=None, canary_only=False):
    """Make skipped/no-op loads observable without changing shapes or schema."""
    import torch

    seen = set() if seen is None else seen
    if isinstance(value, torch.Tensor):
        if canary_only and value.numel():
            value = value[(0,) * value.ndim]
        key = (value.untyped_storage().data_ptr(), value.storage_offset(), value.numel(), value.dtype)
        if key not in seen:
            seen.add(key)
            with torch.no_grad():
                if value.is_floating_point() or value.is_complex():
                    value.fill_(float("nan"))
                elif expected is not None:
                    # Map zero to one and all nonzero values to zero, including unsigned storage types.
                    torch.eq(expected, 0, out=value)
                else:
                    value.fill_(1)  # WindowReader also poisons each actual planner destination from its saved byte.
    elif isinstance(value, dict):
        for key, item in value.items():
            _poison_state_tensors(
                item, seen, expected=expected[key] if expected is not None else None, canary_only=canary_only
            )
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _poison_state_tensors(
                item, seen, expected=expected[idx] if expected is not None else None, canary_only=canary_only
            )


# Attention kernels that exist only on a GPU. They own no parameter or buffer.
# ``auto`` resolves to one of them at model load, so it is replaced as well. Legacy
# ``fa4`` is not listed: ModelConfig rejects it, so it never reaches this point.
_GPU_ONLY_ATTENTION = frozenset({"auto", "flash_attention_2", "flash_attention_3", "flash_attention_4"})


def _cpu_validation_attention(model_config):
    """The CPU kernel the validation model is constructed with, or None to use the declared one.

    A flash attention kernel cannot be constructed in a process without a GPU, and the saved state
    is the same whichever kernel computes attention. The declared configuration itself is passed to
    `setup_checkpoint_validation_model`, which validates it (including stable packing) and only then
    swaps the kernel in a private copy. The request and the checkpoint are not changed, and this is
    never a training or serving setting. Nothing is run through the model. Every parameter, buffer
    and registered owner must still equal the checkpoint exactly, so a kernel that did change the
    state layout fails the validation instead of passing it.
    """
    return "sdpa" if model_config.attn in _GPU_ONLY_ATTENTION else None


@cold_artifact_io()
def consume_trainer_checkpoint(
    path,
    config,
    *,
    max_state_bytes,
    expected_step,
    expected_inventory,
    value_loss=None,
    run_config=None,
    checkpoint_config=None,
    native_checkpoint=None,
    certified_artifacts=None,
    runtime_reserve_bytes=2 << 30,
    scratch_dir=None,
):
    """Actually load and compare every ordinary AppState member on CPU.

    The validation model is built with a CPU attention kernel when the request names a GPU-only
    one (see `_cpu_validation_attention`); the result names the kernel it was built with.
    ``native_checkpoint`` is the selected bundle's immutable trainer reference. Its verified
    owner metadata replaces the exported ordinary sidecar only on this explicit native route.
    """

    import prime_rl._compat  # noqa: F401

    if type(runtime_reserve_bytes) is not int or runtime_reserve_bytes < 1:
        raise ValueError("Export CPU runtime reserve must be positive and finite")
    if type(max_state_bytes) is not int or max_state_bytes < 1:
        raise ValueError("Supply a positive finite CPU checkpoint state-memory bound")

    native_owners = certified_manifest = None
    if native_checkpoint is not None:
        from .recovery import _dcp, _ref

        native_owners = _ref(native_checkpoint)
        if (
            value_loss is not None
            or native_owners.get("step") != expected_step
            or native_owners.get("inventory") != expected_inventory
            or not isinstance(native_owners.get("state_layouts"), dict)
        ):
            raise ValueError("Native trainer checkpoint owner metadata differs from the selected cut")
        native_path, artifacts = _dcp(Path(native_checkpoint["path"]), native_owners)
        if native_path.resolve() != Path(path).resolve():
            raise ValueError("Native trainer checkpoint reference names a different DCP path")
        sidecar = Path(native_checkpoint["manifest_path"])
        certified_manifest = (sidecar.parent.resolve() / sidecar.name, artifacts)
    from torch.distributed.checkpoint import FileSystemReader

    from prime_rl.trainer.checkpoint_owners import OWNER_FILE
    from prime_rl.trainer.runs import isolated_multi_run_manager

    from .checkpoint_stream import (
        WINDOW,
        MetadataReader,
        TensorArena,
        WindowReader,
        anonymous_memory_limit,
        disk_demand,
        expected_tree,
        memory_observation,
        page_table_demand,
        process_disk_io,
        sizing,
    )

    path = Path(path).resolve(strict=True)
    if certified_artifacts is not None:
        certified_manifest = (path / OWNER_FILE, certified_artifacts)
    sidecar, artifacts = certified_manifest if certified_manifest is not None else (path / OWNER_FILE, None)
    sizes = {
        f.relative_to(path).as_posix(): f.stat().st_size
        for f in path.rglob("*")
        if f != sidecar and (f.is_file() or (artifacts is not None and f.is_symlink()))
    }
    if artifacts is not None and sizes != _payload_sizes(artifacts):
        raise ValueError("Native DCP payload differs from its certified inventory")
    metadata = _certified_metadata(path, artifacts) if artifacts is not None else FileSystemReader(path).read_metadata()
    payload, disk_bound = disk_demand(metadata, sizes)
    pinned_reader = MetadataReader(path, metadata) if artifacts is not None else None
    required = sizing(metadata, sizes)
    if required > max_state_bytes and _state_bytes(payload) > max_state_bytes:
        raise ValueError(
            f"CPU restore validation needs at least {min(required, _state_bytes(payload))} state bytes; bound is {max_state_bytes}"
        )
    arguments = (
        path,
        config,
        expected_step,
        expected_inventory,
        value_loss,
        run_config,
        checkpoint_config,
        native_checkpoint,
        native_owners,
    )
    if _state_bytes(payload) <= max_state_bytes:
        raw, bound = _read_full_dcp(
            path, max_state_bytes, certified_manifest=certified_manifest, storage_reader=pinned_reader
        )
        return _consume_owners(
            *arguments, raw=raw, required=bound, model_bound=max_state_bytes // 4, pinned_reader=pinned_reader
        )
    # Model, resident owners and optimizer slots share a private, disk-backed arena.
    # The ceiling includes optimizer reset/reconstruction and tied parameter materialization.
    started = time.monotonic()
    initial_io = process_disk_io()
    initial_memory = memory_observation()
    arena = TensorArena(scratch_dir or os.environ.get("PROXIMAX_CHECKPOINT_SCRATCH_DIR"), disk_bound)
    verified = False
    try:
        reader = WindowReader(path, arena, metadata)
        raw = expected_tree(reader)
        _restore_empty_containers(raw)
        model_storage = sum(
            entry.size.numel() * entry.properties.dtype.itemsize
            for name, entry in metadata.state_dict_metadata.items()
            if tuple(metadata.planner_data[name][:2]) == ("app", "model") and hasattr(entry, "properties")
        )
        with (
            isolated_multi_run_manager(),
            anonymous_memory_limit(required - page_table_demand(disk_bound), runtime_reserve_bytes),
            arena,
        ):
            # Bound physical model geometry separately from the resident tensor windows.
            result = _consume_owners(
                *arguments, raw=raw, required=required, model_bound=model_storage + required, stream=reader
            )
        final_io = process_disk_io()
        result.update(
            validation_mode="windowed",
            io_window_bytes=WINDOW,
            scratch_file_bytes=arena.file_size,
            scratch_limit_bytes=disk_bound,
            page_table_allowance_bytes=page_table_demand(disk_bound),
            worker_memory_bytes=max_state_bytes + runtime_reserve_bytes,
            memory_before=initial_memory,
            memory_after=memory_observation(),
            windowed_io={
                "seconds": time.monotonic() - started,
                "scratch_explicit_reservation_bytes": arena.reservation_bytes,
                "scratch_reservation_seconds": arena.reservation_seconds,
                "load_seconds": reader.load_seconds,
                "comparison_seconds": reader.compare_seconds,
                "tensor_bytes_loaded": reader.loaded_bytes,
                "tensor_bytes_compared": reader.compared_bytes,
                "scratch_writeback_calls": arena.writebacks,
                "scratch_writeback_range_bytes": arena.writeback_bytes,
                "process_disk_bytes": {k: final_io[k] - v for k, v in initial_io.items() if k in final_io},
            },
        )
        verified = True
        return result
    finally:
        arena.close(require_released=verified)


def _consume_owners(
    path,
    config,
    expected_step,
    expected_inventory,
    value_loss,
    run_config,
    checkpoint_config,
    native_checkpoint,
    native_owners,
    *,
    raw,
    required,
    model_bound,
    stream=None,
    pinned_reader=None,
):
    import torch

    from prime_rl.trainer.checkpoint_owners import load_checkpoint_owners, setup_resident_owners
    from prime_rl.trainer.ckpt import AppState, CheckpointManager
    from prime_rl.trainer.model import setup_checkpoint_validation_model
    from prime_rl.trainer.optim import setup_optimizer
    from prime_rl.trainer.optimizer_checkpoint import OptimizerCheckpoint
    from prime_rl.trainer.parallel_dims import ParallelDims
    from prime_rl.trainer.resources import trainer_resource_requirements
    from prime_rl.trainer.runs import Progress, setup_multi_run_manager
    from prime_rl.trainer.scheduler import setup_scheduler
    from prime_rl.trainer.state import StateRegistry

    if config.model.optim_cpu_offload:
        raise ValueError("Fixed export requires parameter-resident optimizer state (optim_cpu_offload=false)")
    dims = ParallelDims(dp_replicate=1, dp_shard=1, cp=1, pp=1, ep=1, world_size=1, mesh_device_type="cpu")
    runs = setup_multi_run_manager(Path(path).parents[2], 1, torch.device("cpu"), config.model.lora)
    output_size = None
    if value_loss is not None:
        from prime_rl.value.math import value_head_output_size

        output_size = value_head_output_size(value_loss)
    validation_attention = _cpu_validation_attention(config.model)
    model = setup_checkpoint_validation_model(
        config.model,
        max_bytes=model_bound,
        fused_cross_entropy=getattr(config, "fused_cross_entropy", False),
        value_head_output_size=output_size,
        validation_attention=validation_attention,
    )
    registry = StateRegistry()
    if value_loss is None:
        # Resident owners are normal registered owners, built by the trainer's own construction
        # path with a bounded CPU reference. No update() or publication is called.
        resources = trainer_resource_requirements(config)
        resident_owners = setup_resident_owners(
            config.loss,
            model,
            lambda: setup_checkpoint_validation_model(
                config.model, max_bytes=model_bound, validation_attention=validation_attention
            ),
            declared=resources["resident_models"] + resources.get("dedicated_models", []),
            initialize_from_policy=stream is None,
        )
        for name, owner in resident_owners.items():
            registry.register(name, owner)
        if native_owners is None:
            _, registry = load_checkpoint_owners(path, config.loss, registry.states)
        else:
            from prime_rl.trainer.rl.loss import setup_rl_loss_fn

            setup_rl_loss_fn(config.loss, state_registry=registry)
            registry.validate(native_owners["inventory"], native_owners["state_layouts"])
    if registry.inventory() != expected_inventory:
        raise ValueError("Ordinary consumer cannot construct every exact registered checkpoint owner")
    if config.model.lora is not None:
        if run_config is None:
            raise ValueError("LoRA fixed restore needs the ordinary run-0 configuration")
        runs._create_run_data("run_default", 0, run_config)
        runs._create_run_hooks(0, "run_default", reset_parameters=stream is None)
    optimizer = setup_optimizer(
        config.optim,
        list(model.named_parameters()),
        dims,
        lora=config.model.lora is not None,
        cpu_offload=False,
    )
    scheduler = setup_scheduler(optimizer, config.scheduler, config.max_steps, config.optim.lr)
    optimizer_updates = []
    step_hooks = [optimizer.register_step_pre_hook(lambda *args: optimizer_updates.append("update"))]
    progress = Progress(step=0)
    if stream is None:
        codec = OptimizerCheckpoint.read(path, model, [optimizer], storage_reader=pinned_reader)
        state = AppState(model, [optimizer], scheduler, progress, registry.states, optimizer_checkpoint=codec)
        state.load_state_dict(copy.deepcopy(raw))
        _equal_state(raw, state.state_dict())
        _poison_state_tensors(state.state_dict(), expected=raw)
    else:
        _poison_state_tensors(model.state_dict(), canary_only=True)
        for owner in registry.states.values():
            _poison_state_tensors(owner.state_dict(), canary_only=True)
    selected_config = checkpoint_config or config.ckpt
    if selected_config is None and native_owners is not None:
        from prime_rl.configs.trainer import CheckpointConfig

        selected_config = CheckpointConfig(interval=None, weights=None, resume_step=expected_step)
    if selected_config is None:
        raise ValueError("Ordinary full-state validation requires its normal checkpoint container")
    full_config = selected_config.model_copy(update={"skip_optimizer": False})
    manager = CheckpointManager(Path(config.output_dir), full_config)
    manager.bind_state_registry(registry)
    manager.portable_registry = registry
    progress.step = progress.total_tokens = progress.total_samples = -1
    scheduler.last_epoch = -1
    loader_reader = stream if stream is not None else pinned_reader
    reader_args = {"storage_reader": loader_reader} if loader_reader is not None else {}
    restored = manager.load_from_path(Path(path), model, [optimizer], scheduler, progress, **reader_args)
    if stream is not None:
        stream.verify_transfers()
        if not isinstance(restored, AppState):
            raise ValueError("Ordinary loader did not apply the streamed AppState")
        restored.loading = False  # Inspect the owners after application, including owners with custom templates.
    observed = restored.state_dict() if stream is not None else state.state_dict()
    _equal_state(raw, observed, stream=stream)
    del observed, restored
    optimizer_reset = bool(selected_config.skip_optimizer)
    if optimizer_reset:
        saved_lrs = tuple(scheduler.get_last_lr())  # The full restore just verified this ordinary scheduler.
        optimizer = setup_optimizer(
            config.optim, list(model.named_parameters()), dims, cpu_offload=False, lora=config.model.lora is not None
        )
        scheduler = setup_scheduler(optimizer, config.scheduler, config.max_steps, config.optim.lr)
        step_hooks.append(optimizer.register_step_pre_hook(lambda *args: optimizer_updates.append("update")))
        progress = Progress(step=0)
        state = AppState(model, [optimizer], scheduler, progress, registry.states, managed_checkpoint=True)
        # Fixed resume keeps fresh slots but adopts the restored scheduler's last LR.
        # Compute that expected optimizer (including its structural header) before load.
        initial_lrs = [group["lr"] for group in optimizer.param_groups]
        for group, lr in zip(optimizer.param_groups, saved_lrs, strict=True):
            group["lr"] = lr
        fresh_state = state.state_dict()
        fresh_optimizer = copy.deepcopy(fresh_state["optimizers"])
        for group, lr in zip(optimizer.param_groups, initial_lrs, strict=True):
            group["lr"] = lr
        _poison_state_tensors(
            state.state_dict()["model"],
            expected=raw["model"] if stream is None else None,
            canary_only=stream is not None,
        )
        manager = CheckpointManager(Path(config.output_dir), selected_config)
        manager.bind_state_registry(registry)
        manager.portable_registry = registry
        if stream is not None:
            stream.transferred.clear()
        manager.load_from_path(Path(path), model, [optimizer], scheduler, progress, **reader_args)
        if stream is not None:
            stream.verify_transfers(skip_optimizer=True)
        expected = {**raw, "optimizers": fresh_optimizer, "optimizer_codec": fresh_state["optimizer_codec"]}
        _equal_state(expected, state.state_dict(), stream=stream)
    if progress.step != expected_step:
        raise ValueError("Ordinary checkpoint consumer restored a different completed-update cursor")
    if torch.cuda.is_initialized():
        raise ValueError("Offline checkpoint consumer initialized a GPU")
    for hook in step_hooks:
        hook.remove()
    if optimizer_updates:
        raise ValueError("Ordinary checkpoint validation executed an optimizer update")
    if native_owners is not None:
        from .recovery import _dcp, _ref

        _dcp(Path(native_checkpoint["path"]), _ref(native_checkpoint))  # Recheck shard identities and bytes on change.
    return {
        "full_state_verified": True,
        "state_bytes_bound": required,
        "step": progress.step,
        "inventory": registry.inventory(),
        "optimizer_updates": len(optimizer_updates),
        "optimizer_reset": optimizer_reset,
        "validation_attention": validation_attention or config.model.attn,
        "configured_skip_flags": {
            name: getattr(selected_config, name)
            for name in ("skip_optimizer", "skip_scheduler", "skip_progress", "skip_dataloader")
        },
    }


def consume_fixed_layout(
    stage, request, bundle, *, max_state_bytes, asset_bindings=None, runtime_reserve_bytes=2 << 30, scratch_dir=None
):
    """Validate the normal typed RL request and real trainer/orch/value consumers."""
    from dataclasses import asdict

    import torch

    from prime_rl.configs.rl import RLConfig
    from prime_rl.configs.trainer import CheckpointConfig as TrainerCheckpointConfig
    from prime_rl.orchestrator.algo import build_algorithm
    from prime_rl.orchestrator.ckpt import CheckpointManager as OrchestratorCheckpointManager
    from prime_rl.orchestrator.types import Progress as OrchestratorProgress

    from .recovery import _ref

    validation_request = copy.deepcopy(request)
    for binding in asset_bindings or []:
        _set(validation_request, binding["config_path"], str(stage / binding["relative_target"]))
    config = RLConfig.model_validate(validation_request)
    if config.elastic_execution or config.trainer.max_concurrent_runs != 1:
        raise ValueError("Fixed consumer requires an ordinary single-run RL request")
    trainer_result = consume_trainer_checkpoint(
        stage / "checkpoints" / f"step_{bundle['step']}" / "trainer",
        config.trainer,
        max_state_bytes=max_state_bytes,
        expected_step=bundle["step"],
        expected_inventory=bundle["trainer_inventory"],
        run_config=config.orchestrator,
        runtime_reserve_bytes=runtime_reserve_bytes,
        scratch_dir=scratch_dir,
        certified_artifacts=_ref(bundle["trainer"])["artifacts"] if "trainer" in bundle else None,
    )
    orch_progress = OrchestratorProgress()
    orch_manager = OrchestratorCheckpointManager(
        stage / "run_default", config.orchestrator.ckpt.model_copy(update={"skip_progress": False})
    )
    algorithm_states = orch_manager.load(orch_progress, bundle["step"])
    saved = torch.load(
        stage / "run_default/checkpoints" / f"step_{bundle['step']}" / "orchestrator/progress.pt",
        map_location="cpu",
        weights_only=False,
    )
    _equal_state(asdict(saved["progress"]), asdict(orch_progress), path="orchestrator.progress")
    _equal_state(saved.get("algorithm_states", {}), algorithm_states, path="orchestrator.algorithm_states")
    if orch_progress.step not in (bundle["step"], bundle["next_step"]):
        raise ValueError("Ordinary orchestrator consumer restored a different shipping cursor")
    # The native orchestrator derives this cursor from the selected directory;
    # shutdown snapshots save the completed step, periodic ones the next step.
    orch_progress.step = bundle["next_step"]
    if config.orchestrator.ckpt.skip_progress:
        orch_progress = OrchestratorProgress()
        actual = OrchestratorCheckpointManager(stage / "run_default", config.orchestrator.ckpt)
        restored_algorithms = actual.load(orch_progress, bundle["step"])
        _equal_state(saved.get("algorithm_states", {}), restored_algorithms, path="orchestrator.algorithm_states")
        _equal_state(asdict(OrchestratorProgress()), asdict(orch_progress), path="orchestrator.reset_progress")
        orch_progress.step = bundle["next_step"]
    names = {env.resolved_name for env in config.orchestrator.train.env}
    if set(algorithm_states) - names:
        raise ValueError("Checkpoint has algorithm state without a matching ordinary environment owner")
    for env in config.orchestrator.train.env:
        # Constructor and state interface are the normal owner factory. No
        # setup(), task loading, renderer connection or network operation runs.
        algorithm = build_algorithm(
            env.algo,
            object(),
            value_evaluator=object() if config.value_function is not None else None,
            value_config=config.value_function,
            policy_seq_len=config.trainer.model.seq_len,
        )
        expected = algorithm_states.get(env.resolved_name, {})
        if expected:
            algorithm.load_state_dict(copy.deepcopy(expected))
        _equal_state(expected, algorithm.state_dict(), path=f"orchestrator.algorithm.{env.resolved_name}")
    value_result = None
    selection = bundle["value_selection"]
    if selection["mode"] == "checkpoint":
        if config.value_function is None:
            raise ValueError("Explicit independent critic checkpoint has no ordinary value owner")
        value = config.value_function.model_copy(deep=True)
        value_result = consume_trainer_checkpoint(
            stage / "value/checkpoints" / f"step_{selection['version']}" / "trainer",
            value,
            max_state_bytes=max_state_bytes,
            expected_step=selection["version"],
            expected_inventory=[],
            value_loss=value.loss,
            runtime_reserve_bytes=runtime_reserve_bytes,
            scratch_dir=scratch_dir,
            certified_artifacts=_ref(selection["ref"])["artifacts"] if "ref" in selection else None,
            checkpoint_config=TrainerCheckpointConfig(resume_step=selection["version"], interval=None),
        )
    return {
        "validated": True,
        "full_state_verified": True,
        "inventory": bundle["trainer_inventory"],
        "trainer": trainer_result,
        "orchestrator": {
            "full_state_verified": True,
            "step": orch_progress.step,
            "algorithm_owners": sorted(algorithm_states),
            "progress_counters_reset": config.orchestrator.ckpt.skip_progress,
        },
        "value": value_result,
        "optimizer_updates": trainer_result["optimizer_updates"] + (value_result or {}).get("optimizer_updates", 0),
    }


def checkpoint_defaults():
    from prime_rl.configs.orchestrator import CheckpointConfig as OrchestratorCheckpointConfig
    from prime_rl.configs.rl import SharedCheckpointConfig
    from prime_rl.configs.trainer import CheckpointConfig as TrainerCheckpointConfig
    from prime_rl.configs.value import ValueCheckpointConfig

    return {
        "shared": SharedCheckpointConfig().model_dump(mode="json"),
        "trainer": TrainerCheckpointConfig().model_dump(mode="json"),
        "orchestrator": OrchestratorCheckpointConfig().model_dump(mode="json"),
        "value_function": ValueCheckpointConfig().model_dump(mode="json"),
    }


def ordinary_endpoint_bindings(request):
    result = []
    for prefix in (
        ("orchestrator", "model", "client"),
        ("value_function", "evaluator"),
        ("orchestrator", "value_function", "evaluator"),
    ):
        try:
            owner = _at(request, prefix)
        except ValueError:
            continue
        if isinstance(owner, dict):
            for leaf in ("base_url", "admin_base_url"):
                if isinstance(owner.get(leaf), list) and owner[leaf]:
                    urls = owner[leaf]
                    if prefix == ("orchestrator", "model", "client") and _single_node_sglang(request):
                        urls = _fixed_sglang_urls(request)
                    result.append({"config_path": [*prefix, leaf], "value": urls})
    return result


def _single_node_sglang(request):
    return (request.get("inference") or {}).get("backend") == "sglang" and (request.get("deployment") or {}).get(
        "type"
    ) == "single_node"


def _fixed_sglang_urls(request):
    from prime_rl.configs.inference import ServerConfig

    infer = request["inference"]
    server = ServerConfig.model_validate(infer["server"])
    groups = request["deployment"]["num_infer_gpus"] // infer["parallel"]["tp"]
    return [server.local_client_url(rank) for rank in range(groups)]


def _uses_implicit_fixed_nccl(request, mesh_intent):
    from .profile import policy_transport

    transport = policy_transport(request, mesh_intent, "bfloat16")
    if transport["transport"] != "nccl":
        raise ExportRequestError(
            "Fixed SGLang requires NCCL publication. This source used filesystem transport or lacks "
            "evidence of the implicit live transport. Continue with elastic resume."
        )
    return transport["requested"] == "default"


def _check_fixed_admin_urls(urls, request):
    from httpx import URL, InvalidURL

    from prime_rl.configs.inference_backend import serving_hosts, wildcard_families

    expected = [URL(url) for url in _fixed_sglang_urls(request)]
    error = "Fixed SGLang publication requires one distinct admin endpoint for each launched TP group"
    if not isinstance(urls, list) or len(urls) != len(expected) or not all(isinstance(url, str) for url in urls):
        raise ExportRequestError(error)
    bind = request["inference"]["server"]["host"] or "127.0.0.1"
    allowed_hosts = set(serving_hosts(bind.lower()))
    ports = {url.port or 80 for url in expected}
    for url in urls:
        try:
            # setup_admin_clients strips this suffix before HTTPX resolves the request path.
            root = URL(url.rstrip("/").removesuffix("/v1"))
        except InvalidURL as exc:
            raise ExportRequestError(error) from exc
        port = root.port if root.port is not None else 80
        if (
            root.scheme != "http"
            or root.raw_path != b"/"
            or root.userinfo
            or root.fragment
            or wildcard_families(root.host, sglang=True)
            or port not in ports
            or (root.host != expected[0].host and not allowed_hosts.issuperset(serving_hosts(root.host)))
        ):
            raise ExportRequestError(error)
        ports.remove(port)


def normalize_fixed_sglang_request(bundle, comparison, mesh_intent):
    """Verify the fixed transport encoding and the optional execution-only list of admin listeners."""
    source = bundle["request"]
    if _uses_implicit_fixed_nccl(source, mesh_intent):
        roles = ("trainer", "orchestrator", "inference")
        if comparison.get("weight_broadcast") != {"type": "nccl"} or any(
            "weight_broadcast" in comparison[role] for role in roles
        ):
            raise ValueError("Fixed SGLang transport differs from the ordinary implicit NCCL conversion")
        comparison["weight_broadcast"] = source["weight_broadcast"]
        for role in roles:
            comparison[role]["weight_broadcast"] = source[role]["weight_broadcast"]
    client = comparison["orchestrator"]["model"]["client"]
    admin = client["admin_base_url"]
    if _single_node_sglang(source):
        _check_fixed_admin_urls(admin or client["base_url"], source)
    source_admin = source["orchestrator"]["model"]["client"]["admin_base_url"]
    if admin != source_admin:
        path = ["orchestrator", "model", "client", "admin_base_url", "*"]
        if path not in bundle["execution_leaves"]:
            raise ExportRequestError("The source certificate does not allow admin endpoints to be rebound")
        if source_admin is None and admin:
            # The fingerprint excludes entries of the list, but distinguishes [] from null.
            client["admin_base_url"] = None
    return comparison


def _plan_fixed_sglang(bundle, destination, mesh_intent, endpoints):
    from prime_rl.configs.rl import RLConfig

    request = bundle["request"]
    implicit_nccl = _uses_implicit_fixed_nccl(request, mesh_intent)
    defaults = ordinary_endpoint_bindings(request)
    overrides = {tuple(entry["config_path"]) for entry in endpoints or []}
    endpoints = [entry for entry in defaults if tuple(entry["config_path"]) not in overrides] + (endpoints or [])
    # Use the immutable source paths while validating, before destination assets exist.
    bindings = [
        {"config_path": row["config_path"], "target": row["mapped"]} for row in bundle.get("asset_bindings", [])
    ]
    fixed = build_fixed_request(
        request,
        bundle,
        Path(destination).absolute(),
        bindings,
        checkpoint_defaults(),
        endpoints=endpoints,
        implicit_nccl=implicit_nccl,
    )
    RLConfig.model_validate(fixed)
    # Exercise the same certificate checks as the post-copy consumer before staging checkpoints.
    normalize_fixed_sglang_request(bundle, fixed, mesh_intent)
    if not bindings:
        raise ExportRequestError(
            "Portable fixed export requires attested model/tokenizer asset bindings. Continue with elastic resume."
        )
    return endpoints, implicit_nccl


def estimate_export_state(bundle, *, runtime_reserve_bytes=2 << 30, max_state_bytes=None):
    """Bound the CPU worker separately from the idle allocation coordinator."""
    from .recovery import _ref

    if type(runtime_reserve_bytes) is not int or runtime_reserve_bytes < 1:
        raise ValueError("Export CPU runtime reserve must be positive and finite")
    refs = {"trainer": bundle["trainer"]}
    if bundle["value_selection"]["mode"] == "checkpoint":
        refs["value_trainer"] = bundle["value_selection"]["ref"]

    from .checkpoint_stream import disk_demand, page_table_demand, sizing

    sizes, bounds, scratch = {}, {}, {}
    for owner, ref in refs.items():
        manifest = _ref(ref)
        files = _payload_sizes(manifest["artifacts"])
        sizes[owner] = sum(files.values())
        subdir = manifest.get("dcp_subdir", "dcp")
        if subdir not in (".", "dcp"):
            raise ValueError("Unsupported checkpoint layout")
        path = Path(ref["path"]) / subdir
        metadata = _certified_metadata(path, manifest["artifacts"])
        windowed = sizing(metadata, files)
        payload, disk = disk_demand(metadata, files)
        eager = _state_bytes(payload)
        budget = min(eager, windowed) if max_state_bytes is None else max_state_bytes
        if budget < min(eager, windowed):
            raise ValueError(
                f"CPU restore validation needs at least {min(eager, windowed)} state bytes; bound is {budget}"
            )
        bounds[owner] = eager if eager <= budget else windowed
        scratch[owner] = 0 if eager <= budget else disk
    # Fully certified export bundles also name every byte to be copied into the
    # destination. Owner-only sizing is useful before the other roles are sealed.
    stage_bytes = None
    if "orchestrator" in bundle and "policy" in bundle:
        stage_bytes = sum(sizes.values()) + (32 << 20)
        for role in ("orchestrator", "policy"):
            stage_bytes += sum(_payload_sizes(_ref(bundle[role])).values())
        assets = {}
        for row in bundle.get("asset_bindings", []):
            ref = row["ref"]
            basename = Path(ref["path"]).name
            if basename in assets:
                if assets[basename] != ref["sha256"]:
                    raise ValueError("Portable assets have conflicting physical basenames")
                continue
            assets[basename] = ref["sha256"]
            stage_bytes += sum(_payload_sizes(_ref(ref)).values()) + Path(ref["manifest_path"]).stat().st_size
    state = max(bounds.values()) if max_state_bytes is None else max_state_bytes
    return {
        "schema_version": 1,
        "checkpoint_bytes": sizes,
        "staging_disk_bytes": stage_bytes,
        "scratch_disk_bytes": max(scratch.values()),
        "page_table_allowance_bytes": page_table_demand(max(scratch.values())),
        "max_state_bytes": state,
        "runtime_reserve_bytes": runtime_reserve_bytes,
        "worker_memory_bytes": state + runtime_reserve_bytes,
        "gpus": 0,
        "owners_loaded_sequentially": True,
    }


class OrdinaryConsumer:
    """Invoke a real source-pinned CPU consumer in a finite private subprocess."""

    def __init__(
        self,
        new_root,
        *,
        site,
        max_state_bytes,
        timeout_seconds,
        endpoints=None,
        implicit_nccl=False,
        runtime_reserve_bytes=2 << 30,
        scratch_dir=None,
        require_memory_cgroup=False,
    ):
        if type(max_state_bytes) is not int or max_state_bytes < 1:
            raise ValueError("Supply a positive finite CPU checkpoint state-memory bound")
        if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Supply a positive finite CPU validation timeout")
        if not Path(site["python"]).is_absolute() or not Path(site["source_root"]).is_absolute():
            raise ValueError("Offline validation requires the pinned absolute runtime/source")
        self.new_root, self.site = Path(new_root).absolute(), site
        self.max_state_bytes, self.timeout = max_state_bytes, timeout_seconds
        self.runtime_reserve_bytes = runtime_reserve_bytes
        self.scratch_dir = Path(
            scratch_dir or os.environ.get("PROXIMAX_CHECKPOINT_SCRATCH_DIR") or self.new_root.parent
        ).resolve()
        self.require_memory_cgroup = require_memory_cgroup
        self.endpoints = endpoints
        self.implicit_nccl = implicit_nccl

    def preflight(self, bundle):
        from prime_rl.configs.trainer import ModelConfig

        from .checkpoint_stream import check_scratch_capacity, memory_observation

        request = bundle["request"]
        policy_model = ModelConfig.model_validate((request.get("trainer") or {}).get("model") or {})
        selected_models = {"trainer": policy_model}
        if bundle["value_selection"]["mode"] == "checkpoint":
            value_model = (request.get("value_function") or {}).get("model")
            selected_models["value_function"] = (
                policy_model if value_model is None else ModelConfig.model_validate(value_model)
            )
        for role, model in selected_models.items():
            if model.optim_cpu_offload:
                raise ExportRequestError(f"Fixed export requires {role}.model.optim_cpu_offload=false")
        if self.require_memory_cgroup:
            cap = memory_observation().get("memory.max")
            if cap is None or cap > self.max_state_bytes + self.runtime_reserve_bytes:
                raise ExportRequestError("Configure the CPU worker cgroup memory.max at or below its requested budget")
        demand = estimate_export_state(
            bundle, runtime_reserve_bytes=self.runtime_reserve_bytes, max_state_bytes=self.max_state_bytes
        )
        scratch = demand["scratch_disk_bytes"]
        staging = demand["staging_disk_bytes"]
        if staging is None:
            raise ExportRequestError("Ordinary export requires the certified orchestrator and policy inventories")
        output = self.new_root.parent
        try:
            if scratch and self.scratch_dir.stat().st_dev == output.stat().st_dev:
                check_scratch_capacity(self.scratch_dir, scratch + staging)
            else:
                check_scratch_capacity(output, staging, disk_backed=bool(scratch))
                if scratch:
                    check_scratch_capacity(self.scratch_dir, scratch)
        except (OSError, ValueError) as error:
            raise ExportRequestError(str(error)) from error

    def __call__(self, stage, request, bundle):
        from .recovery import _ref

        bindings = materialize_fixed_assets(stage, self.new_root, bundle)
        source_state = _ref(bundle["trainer"])
        atomic_json(
            stage / "checkpoints" / f"step_{bundle['step']}" / "trainer/state-owners.json",
            {
                "schema_version": 1,
                "inventory": source_state["inventory"],
                "state_layouts": source_state["state_layouts"],
            },
            immutable=True,
        )
        defaults = checkpoint_defaults()
        endpoints = ordinary_endpoint_bindings(request) if self.endpoints is None else self.endpoints
        fixed = build_fixed_request(
            request, bundle, self.new_root, bindings, defaults, endpoints=endpoints, implicit_nccl=self.implicit_nccl
        )
        if fixed.get("clean_output_dir"):
            raise ValueError("Fixed resume must not clean its exported checkpoint destination")
        private = Path(tempfile.mkdtemp(prefix=".ordinary-consumer-", dir=stage))
        try:
            spec = {
                "schema_version": 1,
                "stage": str(stage),
                "request": fixed,
                "bundle": bundle,
                "max_state_bytes": self.max_state_bytes,
                "runtime_reserve_bytes": self.runtime_reserve_bytes,
                "scratch_dir": str(self.scratch_dir),
                "require_memory_cgroup": self.require_memory_cgroup,
                "asset_bindings": bindings,
            }
            atomic_json(private / "spec.json", spec, immutable=True, max_bytes=4 << 20)
            env = {key: value for key, value in os.environ.items() if not key.startswith("PRIME_ELASTIC_")}
            env.update(
                CUDA_VISIBLE_DEVICES="",
                HIP_VISIBLE_DEVICES="",
                RANK="0",
                WORLD_SIZE="1",
                LOCAL_RANK="0",
                LOCAL_WORLD_SIZE="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            env["PYTHONPATH"] = os.pathsep.join(
                [
                    *(
                        str(Path(self.site["source_root"]) / subdir)
                        for subdir in (
                            "src",
                            "packages/proximax-configs/src",
                            "packages/duel_rl/src",
                            "tasks/nemotron",
                            "tasks/rg_mix",
                            ".",
                        )
                    ),
                    *filter(None, env.get("PYTHONPATH", "").split(os.pathsep)),
                ]
            )
            diagnostics = private / "stderr.log"
            with diagnostics.open("wb") as errors:
                process = subprocess.Popen(
                    [
                        self.site["python"],
                        "-m",
                        "internal.elastic_run.fixed_export",
                        "consume",
                        "--spec",
                        str(private / "spec.json"),
                        "--report",
                        str(private / "report.json"),
                    ],
                    cwd=self.site["source_root"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=errors,
                    start_new_session=True,
                )
            # Monitor only this private subprocess. VmHWM retains spikes between samples.
            deadline = time.monotonic() + self.timeout
            from .checkpoint_stream import memory_observation

            rss_peak = pte_peak = cgroup_peak = 0
            budget = self.max_state_bytes + self.runtime_reserve_bytes
            status_path = Path(f"/proc/{process.pid}/status")
            try:
                while process.poll() is None:
                    try:
                        rows = dict(line.split(":", 1) for line in status_path.read_text().splitlines())
                    except FileNotFoundError:
                        rows = {}
                    cgroup_peak = max(cgroup_peak, memory_observation().get("memory.current", 0))
                    rss_peak = max(rss_peak, int(rows.get("VmHWM", "0").split()[0]) * 1024)
                    pte_peak = max(pte_peak, int(rows.get("VmPTE", "0").split()[0]) * 1024)
                    if rss_peak + pte_peak > budget:
                        raise ValueError(
                            f"Observed worker peak RSS + page tables {rss_peak + pte_peak} exceeds {budget}"
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ValueError("Ordinary CPU checkpoint validation exceeded its finite timeout")
                    try:
                        process.wait(timeout=min(0.25, remaining))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            if process.returncode != 0 and not (private / "report.json").is_file():
                with diagnostics.open("rb") as errors:
                    errors.seek(max(0, diagnostics.stat().st_size - 2000))
                    detail = errors.read().decode(errors="replace")
                raise ValueError(f"Ordinary CPU consumer exited {process.returncode} before reporting: {detail}")
            report = read_json(private / "report.json", max_bytes=4 << 20)
            if process.returncode != 0 or report.get("validated") is not True:
                raise ValueError(
                    f"Ordinary CPU checkpoint consumption failed: {report.get('error', 'no valid report')}"
                )
            if "worker_memory" in report:
                report["worker_memory"].update(
                    supervisor_peak_rss_bytes=rss_peak,
                    supervisor_peak_page_table_bytes=pte_peak,
                    sampled_shared_cgroup_peak_bytes=cgroup_peak,
                )
            report.update(
                request=fixed,
                checkpoint_defaults=defaults,
                asset_bindings=bindings,
                managed_endpoints_rebound=True,
                endpoint_bindings=endpoints,
                restart_semantics={
                    "orchestrator": "normal pending requests/source iterators/eval reset; checkpointed algorithm state restored",
                    "value": "independent selected version; replay fresh/reset"
                    if bundle["value_selection"]["mode"] == "checkpoint"
                    else "fresh explicit owner",
                },
            )
            return report
        finally:
            import shutil

            shutil.rmtree(private)


class ExportRequestError(ValueError):
    """A request the export refuses before copying anything; the CLI exits 2."""


def require_ordinary_target(request):
    """The fixed request turns elastic execution off; reject targets ordinary validation needs Slurm for."""
    if isinstance(request.get("slurm"), dict):
        return
    if (request.get("deployment") or {}).get("type") == "multi_node":
        raise ExportRequestError(
            "Fixed export needs a Slurm table for an ordinary multi-node target; this request has none. "
            "Continue it with elastic manual resume (--elastic-execution --ckpt.resume-step)."
        )
    if ((request.get("inference") or {}).get("kv_cache_offload") or {}).get("type") == "mooncake":
        raise ExportRequestError("Fixed export of Mooncake KV offload needs a Slurm table; this request has none.")


@cold_artifact_io()
def export_ordinary(
    bundle_ref,
    destination,
    *,
    source_proof_resolver,
    site,
    max_state_bytes,
    timeout_seconds,
    runtime_reserve_bytes=2 << 30,
    scratch_dir=None,
    require_memory_cgroup=False,
    value_selection=None,
    endpoints=None,
):
    """Production adapter: source identity, typed request and actual state consumer."""
    from .native import _source_proof, validate_resume_source
    from .recovery import _closure, export_fixed, export_source_owners, validate_bundle

    # Every refusal that needs no copy happens here, before any checkpoint byte moves.
    mesh_intent = None
    implicit_nccl = False
    try:
        bundle = validate_bundle(bundle_ref, value_selection=value_selection)
        from .execution_scheduling import require_exportable

        require_exportable(bundle)  # a non-baseline execution-only cap has no ordinary equivalent
        runtime = _source_proof(site)
        for run, attempt in export_source_owners(bundle):
            source = _closure(source_proof_resolver, run, attempt)
            validate_resume_source(source.get("source_ref"), runtime)
            if (run, attempt) == (bundle["run_uid"], bundle["attempt_uid"]):
                mesh_intent = source.get("mesh_intent")
        require_ordinary_target(bundle["request"])
        if (bundle["request"].get("inference") or {}).get("backend") == "sglang":
            endpoints, implicit_nccl = _plan_fixed_sglang(bundle, destination, mesh_intent, endpoints)
        if Path(destination).exists() or Path(destination).is_symlink():
            raise FileExistsError(destination)
    except (ValueError, KeyError, TypeError, FileExistsError, FileNotFoundError) as error:
        if isinstance(error, ExportRequestError):
            raise
        raise ExportRequestError(f"{type(error).__name__}: {error}") from error
    consumer = OrdinaryConsumer(
        destination,
        site=site,
        max_state_bytes=max_state_bytes,
        timeout_seconds=timeout_seconds,
        runtime_reserve_bytes=runtime_reserve_bytes,
        scratch_dir=scratch_dir,
        require_memory_cgroup=require_memory_cgroup,
        endpoints=endpoints,
        implicit_nccl=implicit_nccl,
    )
    return export_fixed(
        bundle_ref,
        destination,
        bundle["request"],
        consumer,
        source_proof_resolver=source_proof_resolver,
        value_selection=value_selection,
    )


def _consume_main(args):
    """Private CPU entry; a missing/error report can never certify an export."""
    import contextlib
    import traceback

    try:
        spec = read_json(args.spec, max_bytes=4 << 20)
        if spec.get("schema_version") != 1:
            raise ValueError("Unknown ordinary CPU-consumer schema")
        import torch
        import torch.distributed as dist

        from prime_rl.utils.logger import setup_logger

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        from .checkpoint_stream import memory_observation

        runtime = spec.get("runtime_reserve_bytes", 2 << 30)
        budget = spec["max_state_bytes"] + runtime
        before = memory_observation()
        cgroup_limit = before.get("memory.max")
        isolated = cgroup_limit is not None and cgroup_limit <= budget
        if spec.get("require_memory_cgroup") and not isolated:
            raise ValueError(f"Set the worker cgroup memory.max at or below {budget} bytes")
        setup_logger("warning")
        with tempfile.TemporaryDirectory(prefix=".cpu-store-", dir=Path(args.spec).parent) as rendezvous:
            dist.init_process_group("gloo", init_method=Path(rendezvous, "store").as_uri(), rank=0, world_size=1)
            try:
                report = consume_fixed_layout(
                    Path(spec["stage"]),
                    spec["request"],
                    spec["bundle"],
                    max_state_bytes=spec["max_state_bytes"],
                    asset_bindings=spec["asset_bindings"],
                    runtime_reserve_bytes=runtime,
                    scratch_dir=spec.get("scratch_dir"),
                )
            finally:
                dist.destroy_process_group()
        after = memory_observation()
        roles = [r for r in (report["trainer"], report["value"]) if r is not None]
        peak_rss = max([after.get("VmHWM", 0)] + [r.get("memory_after", {}).get("VmHWM", 0) for r in roles])
        peak_pte = max([after.get("VmPTE", 0)] + [r.get("memory_after", {}).get("VmPTE", 0) for r in roles])
        if peak_rss + peak_pte > budget:
            raise ValueError(f"Observed worker peak RSS + page tables {peak_rss + peak_pte} exceeds {budget}")
        report["worker_memory"] = {
            "budget_bytes": budget,
            "scratch_dir": spec.get("scratch_dir"),
            "require_memory_cgroup": bool(spec.get("require_memory_cgroup")),
            "peak_rss_bytes": peak_rss,
            "observed_page_table_bytes": peak_pte,
            "cgroup_limit_within_budget": isolated,
            "before": before,
            "after": after,
            "mode": "kernel_cgroup" if isolated else ("observed_linux_process" if after else "unavailable"),
        }
        atomic_json(args.report, {"schema_version": 1, **report}, immutable=True, max_bytes=4 << 20)
        return 0
    except BaseException as error:
        with contextlib.suppress(BaseException):
            atomic_json(
                args.report,
                {
                    "schema_version": 1,
                    "validated": False,
                    "error": f"{type(error).__name__}: {str(error)[:2000]}",
                    "traceback": traceback.format_exc()[-8000:],
                },
                immutable=True,
            )
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    consume = commands.add_parser("consume", help=argparse.SUPPRESS)
    consume.add_argument("--spec", required=True)
    consume.add_argument("--report", required=True)
    export = commands.add_parser("export", help="Offline ordinary export after positive source release proof")
    export.add_argument(
        "--runtime", required=True, help="JSON describing python, source_root, runtime_id and source_manifest"
    )
    export.add_argument("--bundle", required=True)
    export.add_argument("--bundle-sha256", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--source-receipt", action="append", required=True)
    export.add_argument("--max-state-bytes", type=int, required=True)
    export.add_argument("--runtime-reserve-bytes", type=int, default=2 << 30)
    export.add_argument("--scratch-dir", help="Disk-backed directory; defaults to the output parent")
    export.add_argument(
        "--require-memory-cgroup", action="store_true", help="Require a kernel-enforced worker RAM limit"
    )
    export.add_argument("--timeout-seconds", type=float, required=True)
    export.add_argument("--endpoints")
    export.add_argument("--value-selection")
    args = parser.parse_args(argv)
    if args.command == "consume":
        return _consume_main(args)
    try:
        try:
            sources = {}
            for path in args.source_receipt:
                source = read_json(path, max_bytes=4 << 20)
                owner = source.get("run_uid"), source.get("attempt_uid")
                if owner in sources and sources[owner] != source:
                    raise ValueError("Conflicting release receipts for one source owner")
                sources[owner] = source
            site = read_json(args.runtime, max_bytes=4 << 20)
            value_selection = None if args.value_selection is None else read_json(args.value_selection)
            endpoints = None if args.endpoints is None else read_json(args.endpoints)["bindings"]
        except (ValueError, KeyError, TypeError, OSError) as error:
            raise ExportRequestError(f"{type(error).__name__}: {error}") from error
        result = export_ordinary(
            {"path": str(Path(args.bundle).absolute()), "sha256": args.bundle_sha256},
            args.output,
            source_proof_resolver=lambda run, attempt: sources[(run, attempt)],
            site=site,
            max_state_bytes=args.max_state_bytes,
            timeout_seconds=args.timeout_seconds,
            runtime_reserve_bytes=args.runtime_reserve_bytes,
            scratch_dir=args.scratch_dir,
            require_memory_cgroup=args.require_memory_cgroup,
            value_selection=value_selection,
            endpoints=endpoints,
        )
    except Exception as error:
        # One JSON line, never a traceback: 2 for a refused request, 1 for a failed export.
        code = 2 if isinstance(error, ExportRequestError) else 1
        phase = "INVALID_REQUEST" if code == 2 else "EXPORT_FAILED"
        print(json.dumps({"phase": phase, "error_type": type(error).__name__, "reason": str(error)[:2000]}))
        return code
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
