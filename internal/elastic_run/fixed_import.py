"""Versioned ordinary AppState import; source files are never modified.

A committed trainer cut and its ordinary shipped progress are copied into a new
managed namespace. Historical binary/asset provenance is unknown. The normal
trainer must restore every required owner and export the actual restored policy
before the existing initial-publication barrier permits traffic.
"""

import copy
import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

from prime_rl.configs.head_resume import bind_checkpoint_heads, saved_head_backends
from prime_rl.trainer.checkpoint_owners import PARALLEL_GEOMETRY_PATH, checkpoint_owner_names
from prime_rl.trainer.gradient_checkpoint import (
    UNRECORDED_CLIPPING,
    check_gradient_clipping_record,
    read_checkpoint_gradient_clipping,
)
from prime_rl.utils.elastic_execution.storage import (
    artifact_manifest,
    atomic_json,
    decode_json,
    read_json,
    read_verified_json,
    sha256_file,
    verify_artifact_manifest,
)

from .planner import EMA_PARALLEL_LEAVES, EMA_PLACEMENT_LEAVES, assert_same_science
from .profile import EXECUTION_LEAVES, require_served_policy_equivalence, resolve_renderer, trainer_geometry

ENCODING = "prime_rl.AppState/v1"


def managed_destination(source_root, checkpoint_root):
    """A stable lookup anchor, isolated from ordinary recursive cleanup."""
    source, checkpoints = Path(source_root).resolve(), Path(checkpoint_root).resolve()
    binding = {"schema_version": 1, "source_root": str(source), "checkpoint_root": str(checkpoints)}
    digest = hashlib.sha256((str(source) + "\0" + str(checkpoints)).encode()).hexdigest()[:16]
    parent = checkpoints.parent if source.is_relative_to(checkpoints) else source.parent
    destination = parent / (source.name + ".elastic-" + digest)
    if checkpoints.is_relative_to(source):
        managed_checkpoints = destination / checkpoints.relative_to(source)
    else:
        managed_checkpoints = checkpoints.with_name(checkpoints.name + ".elastic-" + digest)
    binding["managed_checkpoint_root"] = str(managed_checkpoints)
    return destination, binding


def _files(root):
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Ordinary import source cannot be a symlink")
    files = []
    for path in root.rglob("*"):
        if len(files) >= 100000:
            raise ValueError("Ordinary import exceeds the bounded checkpoint file inventory")
        if path.is_symlink():
            raise ValueError("Ordinary import source contains a symlink")
        if path.is_file():
            files.append(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError("Ordinary import requires regular checkpoint files")
    return sorted(files)


def checkpoint_metadata(path):
    """Read the normal DCP metadata and small progress, without a model/GPU."""
    import torch
    from torch.distributed.checkpoint import FileSystemReader, load

    from prime_rl.trainer.ckpt import checkpoint_optimizer_state_empty
    from prime_rl.trainer.rl.fixed_checkpoint import validate_checkpoint_shards
    from prime_rl.trainer.rl.head_checkpoint import checkpoint_head
    from prime_rl.trainer.runs import Progress

    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    validate_checkpoint_shards(path, metadata)
    names = checkpoint_owner_names(metadata.planner_data.values())
    if any(tuple(parts) == ("app", "optimizer_codec") for parts in metadata.planner_data.values()):
        header = {"app": {"optimizer_codec": b""}}
        load(state_dict=header, storage_reader=reader, no_dist=True)
        encoded = header["app"]["optimizer_codec"]
        if (
            not isinstance(encoded, (bytes, str))
            or len(encoded) > 4 << 20
            or json.loads(encoded).get("schema_version") != 1
        ):
            raise ValueError("Unsupported ordinary optimizer checkpoint encoding")
    state = {"app": {"progress": Progress().checkpoint_fields()}}
    load(state_dict=state, storage_reader=reader, no_dist=True)
    step = state["app"]["progress"]["step"]
    if type(step) is not int or step < 0 or torch.cuda.is_initialized():
        raise ValueError("Unsupported ordinary checkpoint progress/GPU initialization")
    head = checkpoint_head(reader, metadata)
    training = {}
    if ".".join(PARALLEL_GEOMETRY_PATH) in metadata.state_dict_metadata:
        namespace, key = PARALLEL_GEOMETRY_PATH
        record = {namespace: {key: b""}}
        load(record, storage_reader=reader, no_dist=True)
        training[key] = decode_json(record[namespace][key], max_bytes=4096)
    clipping = read_checkpoint_gradient_clipping(reader, metadata)
    if clipping is not UNRECORDED_CLIPPING:
        if not isinstance(clipping, bytes) or len(clipping) > 128:
            raise ValueError(f"Invalid gradient clipping record at {path}")
        training["gradient_clipping"] = clipping.decode()
    return {
        **training,
        "step": step,
        "owner_names": names,
        "optimizer_state_empty": [checkpoint_optimizer_state_empty(path)],
        **({"head_backends": head} if head is not None else {}),
    }


def _check_source_clipping(directory, metadata, config, *, inherited_model=None):
    record = metadata.get("gradient_clipping")
    model = config.get("model") or inherited_model
    check_gradient_clipping_record(
        record.encode() if record is not None else UNRECORDED_CLIPPING,
        model.get("ep_comm_backend", "torch"),
        config.get("optim", {}).get("max_norm", 1.0),
        directory,
    )


def _typed_source(cls, path, *, omitted=()):
    """Parse one config from a single read; return it with the SHA of exactly those bytes."""
    from prime_rl.configs.orchestrator import OrchestratorConfig

    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Saved ordinary configuration must be a regular file")
        data = stream.read((4 << 20) + 1)
    raw = decode_json(data, max_bytes=4 << 20)
    try:
        config = cls.model_validate(raw, context={"resolved_checkpoint_request": True})
        orchestrator = getattr(config, "orchestrator", config)
        if isinstance(orchestrator, OrchestratorConfig):
            from prime_rl.orchestrator.grading import bind_saved_grading

            bind_saved_grading(orchestrator, raw.get("orchestrator", raw), normalize_saved=True)
    except Exception as error:
        raise ValueError(
            f"Saved ordinary {Path(path).name} is unsupported by the current schema ({type(error).__name__})"
        ) from None
    normal = config.model_dump(mode="json")
    for key in omitted:
        if key not in raw:
            normal.pop(key, None)
    if raw != normal:
        raise ValueError("Ordinary source config is not a lossless resolved current-schema request")
    return config, hashlib.sha256(data).hexdigest()


def _source_request(root, candidate):
    """Use normal resolved configuration files, never candidate-derived geometry."""
    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.rl import RLConfig
    from prime_rl.configs.trainer import TrainerConfig
    from prime_rl.configs.value import ValueFunctionConfig

    fork_request = root / "configs/fork-child.json"
    full = root / "configs/rl.json"
    if os.path.lexists(fork_request) or os.path.lexists(root / "checkpoint-fork.json"):
        raise ValueError("A checkpoint fork requires its own lineage import adapter")
    if full.is_file():
        source, digest = _typed_source(RLConfig, full, omitted=("slurm", "dry_run", "clean_output_dir"))
        if source.elastic_execution:
            raise ValueError("A managed elastic source requires its certified lineage adapter")
        resolve_renderer(source)
        data = source.model_dump(mode="json")
        deployment = data["deployment"]
        world = (
            deployment["num_train_gpus"]
            if deployment["type"] == "single_node"
            else deployment["num_train_nodes"] * deployment["gpus_per_node"]
        )
        return data, {str(full): digest}, world, False
    # Component-only launch records need the actual deployment to disambiguate
    # CP worker counts: local launchers recorded DP lanes and Slurm recorded ranks.
    classes = {"trainer": TrainerConfig, "orchestrator": OrchestratorConfig, "inference": InferenceConfig}
    if candidate.get("value_function") is not None:
        classes["value"] = ValueFunctionConfig
    digests, data = {}, {}
    for name, cls in classes.items():
        path = root / "configs" / f"{name}.json"
        component, digests[str(path)] = _typed_source(
            cls, path, omitted=("deployment", "slurm", "output_dir", "dry_run") if name == "inference" else ()
        )
        if name == "orchestrator":
            from types import SimpleNamespace

            resolve_renderer(SimpleNamespace(orchestrator=component))
        data["value_function" if name == "value" else name] = component.model_dump(mode="json")
    data.setdefault("value_function", None)
    cp = data["trainer"]["model"]["cp"]
    world = data["orchestrator"]["num_train_workers"]
    if cp != 1:
        from pydantic import RootModel

        from prime_rl.configs.rl import DeploymentConfig

        path = root / "configs/deployment.json"
        if not path.is_file():
            raise ValueError(
                "Ordinary CP import requires the saved full deployment configuration or deployment receipt"
            )
        receipt, digests[str(path)] = _typed_source(RootModel[DeploymentConfig], path)
        deployment = receipt.root
        data["deployment"] = deployment.model_dump(mode="json")
        if deployment.type == "single_node":
            world = deployment.num_train_gpus
            expected_workers = world // cp
        else:
            world = deployment.num_train_nodes * deployment.gpus_per_node
            expected_workers = world
        if world < cp or world % cp or expected_workers != data["orchestrator"]["num_train_workers"]:
            raise ValueError("Ordinary CP deployment and recorded trainer workers disagree")
    return data, digests, world, True


def saved_judge_prefix_sharing(source):
    """Read the trainer request from the existing import receipt without changing its pinned bytes."""
    for filename, digest in source["configs"].items():
        name = Path(filename).name
        if name in {"rl.json", "fork-child.json", "trainer.json"}:
            config = read_verified_json(filename, digest, max_bytes=4 << 20)
            trainer = config if name == "trainer.json" else config["trainer"]
            return trainer["data"].get("judge_prefix_sharing")
    raise ValueError("Ordinary import lacks its pinned trainer configuration")


def _compare(source, candidate, *, components_only):
    from .native import _checkpoint_defaults, normalize_checkpoint_request

    left, right = copy.deepcopy(source), copy.deepcopy(candidate)
    requested_data = right["trainer"].get("data", {})
    if requested_data.get("judge_prefix_sharing") == "auto":
        del requested_data["judge_prefix_sharing"]
        saved_data = left["trainer"].get("data", {})
        if "judge_prefix_sharing" in saved_data:
            requested_data["judge_prefix_sharing"] = saved_data["judge_prefix_sharing"]
    bind_checkpoint_heads(right, saved_head_backends(left))
    if right["trainer"]["model"].get("ep") == "auto":
        # Selection below must independently resolve to this frozen explicit EP.
        right["trainer"]["model"]["ep"] = left["trainer"]["model"]["ep"]
    # ``attn`` gets no such exemption: the launched request must name the saved kernel itself.
    for owner in (right.get("value_function"), (right.get("orchestrator") or {}).get("value_function")):
        if owner is not None and left.get("value_function") is not None and owner["model"].get("ep") == "auto":
            owner["model"]["ep"] = left["value_function"]["model"]["ep"]
    if components_only:
        right = {key: right.get(key) for key in left}
    version = ((candidate.get("value_function") or {}).get("ckpt") or {}).get("resume_step")
    selector = ((candidate.get("trainer") or {}).get("ckpt") or {}).get("resume_step")
    # Check what the caller actually requested. Normalization below represents
    # historical no-op flags in the original fingerprint for comparison only.
    for flag in ("skip_scheduler", "skip_progress", "skip_dataloader"):
        if (right["trainer"].get("ckpt") or {}).get(flag):
            raise ValueError(f"trainer.ckpt.{flag} is supported only for SFT")
    right = normalize_checkpoint_request(left, right, _checkpoint_defaults(), selector=selector, value_version=version)
    skips = (("trainer", "ckpt", "skip_optimizer"), ("orchestrator", "ckpt", "skip_progress"))
    assert_same_science(left, right, EXECUTION_LEAVES + EMA_PLACEMENT_LEAVES + EMA_PARALLEL_LEAVES + skips)


def _fixed_geometry(source, world, metadata):
    """Cross-check the selected DCP cut against the saved launcher configuration."""
    if "parallel_geometry" in metadata:
        record = metadata["parallel_geometry"]
        model = source["trainer"]["model"]
        expected = {
            "world_size": world,
            "dp_replicate": model["dp_replicate"],
            "cp": model["cp"],
            "ep": model["ep"],
            "cp_style": model["cp_style"],
            "ep_comm_backend": model["ep_comm_backend"],
        }
        if expected["ep"] == "auto" and isinstance(record, dict):
            actual_ep = record.get("ep")
            if type(actual_ep) is int and actual_ep > 0:
                expected["ep"] = actual_ep
        if (
            not isinstance(record, dict)
            or record.keys() != expected.keys()
            or any(type(record[k]) is not type(v) or record[k] != v for k, v in expected.items())
        ):
            raise ValueError("Ordinary checkpoint parallel geometry differs from the saved launch configuration")
        model["ep"] = expected["ep"]
    elif source.get("trainer", {}).get("model", {}).get("ep") == "auto":
        raise ValueError("Saved ordinary auto EP does not prove its resolved geometry without a checkpoint record")
    # Legacy cuts must already name a concrete EP degree in the source config.
    return trainer_geometry(source, {"trainer_gpus": world})


def inspect_source(root, checkpoint_root, candidate, selector, *, value_intent):
    """Select and byte-attest a complete ordinary cut before ROOT selection."""
    root, checkpoint_root = Path(root).resolve(strict=True), Path(checkpoint_root).resolve(strict=True)
    # Digests are of the exact bytes parsed and compared, never a later re-read.
    source, configs, world, components_only = _source_request(root, candidate)
    value_ep = None
    if source.get("value_function") is not None:
        if components_only and "deployment" not in source:
            raise ValueError("Ordinary value import requires its saved full deployment configuration")
        value_ep = source["value_function"]["model"]["ep"]
        if type(value_ep) is not int:
            raise ValueError("Saved ordinary value auto EP does not prove its resolved geometry")
        fields = (
            "type",
            "gpus_per_node",
            "num_value_train_gpus",
            "num_value_eval_gpus",
            "num_value_train_nodes",
            "num_value_eval_nodes",
        )
        if any(source["deployment"].get(key) != candidate["deployment"].get(key) for key in fields):
            raise ValueError("Ordinary import must preserve its saved independent value ownership geometry")
    model = source["trainer"]["model"]
    # The import serves its selected checkpoint, never the pinned base step 0.
    require_served_policy_equivalence(model, starts_from_base=False)
    trainer_ckpt = source["trainer"].get("ckpt") or {}
    configured_root = trainer_ckpt.get("output_dir") or source["trainer"].get("output_dir")
    if Path(configured_root).resolve() != checkpoint_root:
        raise ValueError("Ordinary trainer checkpoint override differs from its saved source configuration")
    orch_root = Path(source["orchestrator"]["output_dir"]).resolve()
    if not orch_root.is_relative_to(root):
        raise ValueError("Ordinary orchestrator source is outside the associated run root")
    eligible = []
    for path in (checkpoint_root / "checkpoints").glob("step_*"):
        suffix = path.name.removeprefix("step_")
        if suffix.isdecimal() and (path / "trainer/.metadata").is_file():
            step = int(suffix)
            if (orch_root / "checkpoints" / path.name / "orchestrator/progress.pt").is_file():
                eligible.append(step)
    step = max(eligible) if selector == -1 and eligible else selector
    if type(step) is not int or step not in eligible:
        raise ValueError("No paired committed ordinary trainer/orchestrator checkpoint matches the selector")
    target = candidate["trainer"].get("max_steps")
    if target is not None and step > target:
        raise ValueError("Ordinary checkpoint is beyond the requested final target")
    identity = {"run_uid": "ordinary-source", "attempt_uid": "fixed", "step": step}
    trainer = checkpoint_root / "checkpoints" / f"step_{step}" / "trainer"
    modes = saved_head_backends(source)
    metadata = checkpoint_metadata(trainer)
    _check_source_clipping(trainer, metadata, source["trainer"])
    if components_only and "deployment" in source and "parallel_geometry" not in metadata:
        raise ValueError("Ordinary CP deployment receipt requires matching checkpoint parallel geometry")
    geometry = _fixed_geometry(source, world, metadata)
    _compare(source, candidate, components_only=components_only)
    if (record := metadata.get("head_backends")) is not None and record["trainer"] != modes.get("trainer"):
        raise ValueError("Ordinary checkpoint and saved trainer config disagree on lm_head_stats_backend")
    if metadata["step"] != step:
        raise ValueError("Ordinary trainer progress does not match its selected directory")
    orch = orch_root / "checkpoints" / f"step_{step}" / "orchestrator"
    import torch

    saved = torch.load(orch / "progress.pt", map_location="cpu", weights_only=False)
    cursor = getattr(saved.get("progress"), "step", None)
    if type(cursor) is not int or cursor not in (step, step + 1):
        raise ValueError("Ordinary orchestrator cut does not match the completed trainer update")
    if not isinstance(saved.get("algorithm_states", {}), dict):
        raise ValueError("Ordinary orchestrator algorithm state is unsupported")
    value = None
    if candidate.get("value_function") is not None:
        if value_intent.get("mode") not in ("fresh", "checkpoint"):
            raise ValueError("Ordinary import requires an explicit independent critic checkpoint or fresh choice")
        if value_intent["mode"] == "checkpoint":
            version = value_intent.get("version")
            if type(version) is not int or version < 0:
                raise ValueError("Ordinary critic import needs an explicit retained version")
            value_root = Path(source["value_function"]["output_dir"]).resolve()
            if not value_root.is_relative_to(root):
                raise ValueError("Ordinary critic source is outside the associated run root")
            path = value_root / "checkpoints" / f"step_{version}"
            if not (path / "STABLE").is_file():
                raise ValueError("Selected independent ordinary critic checkpoint is not STABLE")
            info = checkpoint_metadata(path / "trainer")
            _check_source_clipping(
                path / "trainer", info, source["value_function"], inherited_model=source["trainer"]["model"]
            )
            if info["step"] != version or info["owner_names"]:
                raise ValueError("Unsupported independent ordinary critic checkpoint owners/version")
            value = {
                "path": str(path / "trainer"),
                "version": version,
                "manifest": artifact_manifest(path / "trainer", _files(path / "trainer"), identity=identity),
            }
            if checkpoint_metadata(path / "trainer") != info:
                raise ValueError("Ordinary critic checkpoint changed while pinning its bytes")
    trainer_manifest = artifact_manifest(trainer, _files(trainer), identity=identity)
    # A same-step ordinary save may rewrite shards before replacing .metadata.
    # Validate the commit again after hashing, before accepting those bytes.
    if checkpoint_metadata(trainer) != metadata:
        raise ValueError("Ordinary trainer checkpoint changed while pinning its bytes")
    if any(sha256_file(path) != digest for path, digest in configs.items()):
        raise ValueError("Ordinary source configuration changed after it was compared")
    orchestrator_manifest = artifact_manifest(orch, ["progress.pt"], identity=identity)
    selected = {
        "schema_version": 1,
        "encoding": ENCODING,
        **({"head_backends": modes} if modes else {}),
        "source_root": str(root),
        "checkpoint_root": str(checkpoint_root),
        "step": step,
        "next_step": step + 1,
        "geometry": geometry,
        "value_ep": value_ep,
        "metadata": metadata,
        "configs": configs,
        "stable": (
            {str(trainer.parent / "STABLE"): sha256_file(trainer.parent / "STABLE")}
            if (trainer.parent / "STABLE").is_file()
            else {}
        ),
        "trainer": {"path": str(trainer), "manifest": trainer_manifest},
        "orchestrator": {"path": str(orch), "manifest": orchestrator_manifest},
        "value": value,
        "historical_source": "UNKNOWN",
        "historical_runtime": "UNKNOWN",
        "historical_model_asset_identity": "UNKNOWN",
        "source_liveness": "not inferred; only committed, byte-verified cut bytes are imported",
    }
    return selected


def _require_snapshot_space(source, destination, checkpoints, skip_orchestrator_progress, minimum_free_bytes):
    """Budget known payload copies by filesystem. Retention rechecks actual free space after staging."""

    def payload_bytes(role):
        return sum(entry["size_bytes"] for entry in source[role]["manifest"]["files"])

    local_bytes = sum(Path(path).stat().st_size for path in source["configs"])
    local_bytes += payload_bytes("orchestrator") * (2 if skip_orchestrator_progress else 1)
    if source["value"] is not None:
        local_bytes += payload_bytes("value")
    scopes = []
    required = {}
    for path, size in ((destination, local_bytes), (checkpoints, payload_bytes("trainer"))):
        # Direct callers can supply a fresh attempt directory on an existing mount.
        parent = next(part for part in (path, *path.parents) if part.exists())
        device = parent.stat().st_dev
        scopes.append((parent, device))
        required[device] = required.get(device, 0) + size
    for parent, device in scopes:
        available = shutil.disk_usage(parent).free
        if available < required[device] + minimum_free_bytes:
            raise ValueError(
                f"Ordinary import at {parent} needs {required[device]} payload bytes plus "
                f"{minimum_free_bytes} bytes of storage headroom, with {available} bytes free"
            )


def snapshot_source(
    source,
    attempt_root,
    *,
    identity,
    branch_id,
    checkpoint_dir=None,
    skip_orchestrator_progress=False,
    minimum_free_bytes=0,
):
    """Copy, verify both sides, then publish a receipt; no source hardlinks."""
    from .recovery import _copy_inventory

    destination = Path(attempt_root).resolve()
    checkpoints = destination / "checkpoints" if checkpoint_dir is None else Path(checkpoint_dir)
    if (
        not checkpoints.is_absolute()
        or checkpoints.resolve() != checkpoints
        or (
            checkpoints != destination / "checkpoints"
            and checkpoints.parts[-3:] != ("attempts", identity["attempt_uid"], "checkpoints")
        )
    ):
        raise ValueError("Imported checkpoint destination must belong to the exact new attempt")
    sources = [
        Path(source[key]["path"]).resolve() for key in ("trainer", "orchestrator", "value") if source[key] is not None
    ]
    sources.extend(Path(source[key]).resolve() for key in ("source_root", "checkpoint_root") if key in source)
    if any(
        destination.is_relative_to(path)
        or path.is_relative_to(destination)
        or checkpoints.is_relative_to(path)
        or path.is_relative_to(checkpoints)
        for path in sources
    ):
        raise ValueError("Ordinary import destination overlaps a source root")
    _require_snapshot_space(source, destination, checkpoints, skip_orchestrator_progress, minimum_free_bytes)
    root = destination / "imported-fixed"
    root.mkdir(parents=True, exist_ok=False)
    descriptor = os.open(destination, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)  # the receipt below names a tree under this new entry
    finally:
        os.close(descriptor)
    step = source["step"]
    for key, digest in {**source.get("stable", {}), **source["configs"]}.items():
        if sha256_file(key) != digest:
            raise ValueError("Ordinary source configuration changed during import")
    for key, digest in source["configs"].items():
        target = root / "configs" / Path(key).name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(key, target)
        # The receipt below is durable; every copy it names must be durable first.
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
        if sha256_file(target) != digest:
            raise ValueError("Copied ordinary source configuration differs")
    if source["configs"]:
        descriptor = os.open(root / "configs", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    trainer = checkpoints / "imported-fixed/trainer"
    _copy_inventory(source["trainer"]["path"], source["trainer"]["manifest"], trainer / "dcp")
    manifest = {
        "schema_version": 1,
        "identity": identity,
        "step": step,
        "next_step": step + 1,
        "dcp_subdir": "dcp",
        "ordinary_import": {"schema_version": 1, "encoding": ENCODING, **source["metadata"]},
        "artifacts": {**source["trainer"]["manifest"], "identity": {**identity, "step": step}},
    }
    import_manifest = root / "trainer.json"
    atomic_json(import_manifest, manifest, immutable=True)
    orch = Path(attempt_root) / "canonical/orchestrator-cuts" / f"step_{step}"
    orch_source = source["orchestrator"]
    _copy_inventory(orch_source["path"], orch_source["manifest"], orch)
    orch_identity = {**identity, "step": step, "shipped_step": step, "next_step": step + 1}
    if skip_orchestrator_progress:
        # Preserve the raw copy for an interrupted import. Publish the same reset counters
        # and retained algorithm states that the normal orchestrator starts learning with.
        from prime_rl.orchestrator.ckpt import load_progress, save_progress
        from prime_rl.orchestrator.types import Progress

        _copy_inventory(orch, orch_source["manifest"], root / "orchestrator")
        progress = Progress(step=step + 1)
        algorithm_states = load_progress(orch, progress, skip_progress=True)
        save_progress(orch, progress, algorithm_states=algorithm_states)
        orch_manifest = artifact_manifest(orch, ["progress.pt"], identity=orch_identity)
    else:
        orch_manifest = {**source["orchestrator"]["manifest"], "identity": orch_identity}
    atomic_json(orch / "manifest.json", orch_manifest, immutable=True)
    selection = {"mode": "fresh"}
    if source["value"] is not None:
        value = source["value"]
        path = destination / "value/checkpoints" / f"step_{value['version']}" / "trainer"
        _copy_inventory(value["path"], value["manifest"], path)
        header = {
            "schema_version": 1,
            "owner": "value_trainer",
            "identity": identity,
            "branch_id": branch_id,
            "version": value["version"],
            "dcp_subdir": ".",
            "source_policy_lower_bound": None,
            "artifacts": {**value["manifest"], "identity": {**identity, "version": value["version"]}},
        }
        atomic_json(path / "value_manifest.json", header, immutable=True)
        atomic_json(
            destination / "control/value-checkpoints" / f"version_{value['version']}.json",
            {
                "schema_version": 1,
                **identity,
                "version": value["version"],
                "path": str(path),
                "manifest_path": str(path / "value_manifest.json"),
                "sha256": sha256_file(path / "value_manifest.json"),
                "ordinary_import": True,
            },
            immutable=True,
        )
        selection = {
            "mode": "checkpoint",
            "version": value["version"],
            "branch_id": branch_id,
            "ref": {
                "path": str(path),
                "manifest_path": str(path / "value_manifest.json"),
                "sha256": sha256_file(path / "value_manifest.json"),
            },
            "source_policy_lower_bound": None,
            "source_policy_bounds": "unknown",
            "replay": "fresh/reset",
        }
    for key in ("trainer", "orchestrator", "value"):
        entry = source[key]
        if entry is not None:
            verify_artifact_manifest(entry["path"], entry["manifest"])
    for key, digest in {**source.get("stable", {}), **source["configs"]}.items():
        if sha256_file(key) != digest:
            raise ValueError("Ordinary source configuration changed during import")
    for key, digest in source["configs"].items():
        if sha256_file(root / "configs" / Path(key).name) != digest:
            raise ValueError("Staged ordinary source configuration changed during import")
    receipt = {
        **source,
        "identity": identity,
        "managed_attempt": str(Path(attempt_root)),
        "owned_trainer": str(trainer),
        "orchestrator_progress_reset": skip_orchestrator_progress,
        "value_selection": selection,
        "import_manifest": {"path": str(import_manifest), "sha256": sha256_file(import_manifest)},
        "restore_confirmation": "PENDING_NORMAL_TRAINER_READY",
    }
    receipt_path = root / "receipt.json"
    atomic_json(receipt_path, receipt, immutable=True, max_bytes=4 << 20)
    return {
        "disposition": "ORDINARY_IMPORT",
        "source_attempt": None,
        "bundle_ref": {"path": str(receipt_path), "sha256": sha256_file(receipt_path), "kind": "ordinary_import"},
        "bundle": {
            "step": step,
            "next_step": step + 1,
            "trainer": {"path": str(trainer)},
            "orchestrator": {"path": str(orch), "sha256": sha256_file(orch / "manifest.json")},
            "policy": None,
            "trainer_inventory": {
                "names": source["metadata"]["owner_names"],
                "implementation": "PENDING_NORMAL_TRAINER_READY",
            },
        },
        "value_selection": selection,
        "import_manifest": {"path": str(import_manifest), "sha256": sha256_file(import_manifest)},
        "retry": source.get("retry"),
    }


def retry_source(prior, attempt_root, candidate, selector, *, value_intent):
    """Retry only an originally pinned cut whose bootstrap never advanced."""
    from .recovery import _closure

    _closure(lambda run, attempt: prior, prior["run_uid"], prior["attempt_uid"])
    root = Path(attempt_root).resolve(strict=True)
    ref = (prior.get("resume_selection") or {}).get("bundle_ref", {})
    path = root / "imported-fixed/receipt.json"
    if ref.get("kind") != "ordinary_import" or ref.get("path") != str(path):
        raise ValueError("Ordinary import retry lacks its exact originally pinned receipt")
    source = read_verified_json(path, ref.get("sha256"), max_bytes=4 << 20)
    if (
        source.get("schema_version") != 1
        or source.get("managed_attempt") != str(root)
        or any(source.get("identity", {}).get(key) != prior[key] for key in ("run_uid", "attempt_uid"))
    ):
        raise ValueError("Ordinary import retry receipt belongs to another attempt")
    step = source["step"]
    if selector not in (-1, step):
        raise ValueError("Ordinary import retry can select only its originally pinned cut")
    if (
        prior.get("generation") != 0
        or prior.get("restored_step") != step
        or prior.get("first_progress")
        or prior.get("last_progress_step", step) > step
        or prior.get("recovery_bundles")
    ):
        raise ValueError("Ordinary import retry is limited to bootstrap before any completed new generation")
    if type(prior.get("highest_certified_step", -1)) is not int or prior.get("highest_certified_step", -1) >= step:
        raise ValueError("An import that already certified its cut must use its retained recovery bundle")
    if any(
        row.get("status") == "COMMITTED" or row.get("end_step") is not None
        for row in prior.get("generation_ranges", {}).values()
    ):
        raise ValueError("An advanced import generation requires its certified recovery bundle")
    control = Path(prior["paths"]["control"])
    try:
        progress = read_json(control / "trainer/generation_0/progress.json")
    except FileNotFoundError:
        progress = None  # All writers are positively stopped/fenced above.
    if progress is not None and (
        progress.get("schema_version") != 1
        or any(progress.get(key) != prior[key] for key in ("run_uid", "attempt_uid"))
        or type(progress.get("step")) is not int
        or progress["step"] > step
    ):
        raise ValueError("Import advanced without certifying its source cut; recovery evidence needs reconciliation")
    try:
        read_json(Path(prior["paths"]["canonical"]) / "policy-publications" / f"step_{step + 1}.json")
    except FileNotFoundError:
        pass
    else:
        raise ValueError("Import published a new update without certifying its source cut")
    configs = root / "imported-fixed/configs"
    pinned = {str(configs / Path(original).name): digest for original, digest in source["configs"].items()}

    def check_pinned():
        if any(sha256_file(path) != digest for path, digest in pinned.items()):
            raise ValueError("Pinned ordinary import configuration changed")

    check_pinned()
    if source.get("checkpoint_fork") is not None:
        raise ValueError("A checkpoint fork requires its own lineage import adapter")
    staged = root / "imported-fixed"
    saved, _, world, components = _source_request(staged, candidate)
    if _fixed_geometry(saved, world, source["metadata"]) != source["geometry"]:
        raise ValueError("Pinned ordinary import geometry changed")
    _compare(saved, candidate, components_only=components)
    check_pinned()  # The staged copy compared above is still the pinned one.
    selection = source["value_selection"]
    if candidate.get("value_function") is not None:
        expected = (
            {"mode": "checkpoint", "version": selection["version"]}
            if selection["mode"] == "checkpoint"
            else {"mode": "fresh"}
        )
        if value_intent != expected:
            raise ValueError("Ordinary bootstrap retry must keep its explicit pinned independent critic choice")
    source["configs"] = pinned
    trainer = Path(prior["paths"].get("checkpoint", root / "checkpoints")) / "imported-fixed/trainer"
    if source.get("owned_trainer") != str(trainer):
        raise ValueError("Pinned ordinary checkpoint copy differs from its exact registered owner root")
    source["trainer"]["path"] = str(trainer / "dcp")
    raw_orch = root / "canonical/orchestrator-cuts" / f"step_{step}"
    if source.get("orchestrator_progress_reset"):
        raw_orch = root / "imported-fixed/orchestrator"
    source["orchestrator"]["path"] = str(raw_orch)
    if source["value"] is not None:
        source["value"]["path"] = str(root / "value/checkpoints" / f"step_{selection['version']}" / "trainer")
    for key in ("trainer", "orchestrator", "value"):
        if source[key] is not None:
            verify_artifact_manifest(source[key]["path"], source[key]["manifest"])
    if checkpoint_metadata(source["trainer"]["path"]) != source["metadata"]:
        raise ValueError("Pinned ordinary AppState metadata changed")
    source["stable"] = {}  # The positively closed owned copy replaces source liveness assumptions.
    source["retry"] = {
        "prior_attempt_uid": prior["attempt_uid"],
        "receipt_sha256": ref["sha256"],
        "completed_new_generation": False,
        "discarded_work": "uncommitted/partial rollout, evaluation and independent value work may be lost; replay resets",
    }
    return source
