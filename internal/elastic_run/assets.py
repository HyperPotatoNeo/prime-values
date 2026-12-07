"""Copy trusted installed HF snapshots into immutable regular-file run assets.

This module never downloads, writes to the HF cache, or hardlinks cache files.
The basename is retained because native model capability validation observes it.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

from prime_rl.utils.elastic_execution.storage import (
    artifact_manifest,
    atomic_json,
    read_json,
    sha256_file,
)

from .recovery import _rename_unused


def _inside(path, roots):
    resolved = Path(path).resolve(strict=True)
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(f"Model asset escapes trusted read roots: {path}")
    return resolved


def _read_regular(path, destination=None):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Model asset is not a regular file: {path}")
        digest = hashlib.sha256()
        copied = 0
        output = None if destination is None else Path(destination).open("xb")
        try:
            while block := source.read(8 << 20):
                digest.update(block)
                copied += len(block)
                if output is not None:
                    output.write(block)
            if output is not None:
                output.flush()
                os.fsync(output.fileno())
        finally:
            if output is not None:
                output.close()
        after = os.fstat(source.fileno())
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, key) != getattr(after, key) for key in fields) or copied != before.st_size:
            raise ValueError(f"Model source changed during reading: {path}")
    return {"size_bytes": copied, "sha256": digest.hexdigest()}


def _source_inventory(source, trusted_roots, *, max_files):
    source = _inside(source, trusted_roots)
    if not source.is_dir():
        raise ValueError(f"Installed model mapping is not a directory: {source}")
    result = []
    for parent, directories, files in os.walk(source, followlinks=False):
        for name in directories:
            if (Path(parent) / name).is_symlink():
                raise ValueError(f"Model directory symlinks are unsupported: {Path(parent) / name}")
        for name in sorted(files):
            candidate = Path(parent) / name
            if candidate.name == ".asset.json":
                raise ValueError("Installed source includes reserved asset-owner metadata")
            target = _inside(candidate, trusted_roots)
            state = _read_regular(target)
            if _inside(candidate, trusted_roots) != target:
                raise ValueError(f"Model symlink changed during inspection: {candidate}")
            result.append({"path": candidate.relative_to(source).as_posix(), **state, "source": str(target)})
            if len(result) > max_files:
                raise ValueError("Installed model exceeds the declared file inventory bound")
    return sorted(result, key=lambda entry: entry["path"])


def _inspect_model(configured_name, *, site, require_model_config=True):
    if not isinstance(configured_name, str) or not configured_name:
        raise ValueError("Configured model name is missing")
    source = site.get("model_paths", {}).get(configured_name)
    if not isinstance(source, str) or not Path(source).is_absolute():
        raise ValueError(f"No installed local model mapping for {configured_name}; remote download is not enabled")
    read_roots = site.get("trusted_read_roots")
    if not isinstance(read_roots, list) or not read_roots:
        raise ValueError("Model materialization requires explicit installed trusted_read_roots")
    trusted = []
    for root in read_roots:
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise ValueError("Trusted model read roots must be absolute")
        trusted.append(Path(root).resolve(strict=True))
    basename = configured_name.rstrip("/").rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", basename) or len(basename.encode()) > 180:
        raise ValueError("Configured model basename cannot be retained safely")
    max_files = site.get("asset_max_files", 10000)
    if type(max_files) is not int or not 1 <= max_files <= 100000:
        raise ValueError("asset_max_files must be a finite positive inventory bound")
    try:
        entries = _source_inventory(source, trusted, max_files=max_files)
    except FileNotFoundError as error:
        raise ValueError(f"Installed model bytes are unavailable for {configured_name}: {error.filename}") from None
    if not entries:
        raise ValueError(f"Installed model snapshot is empty: {configured_name}")
    names = {entry["path"] for entry in entries}
    if require_model_config and (
        "config.json" not in names or not any(name.endswith((".safetensors", ".bin", ".gguf")) for name in names)
    ):
        raise ValueError(f"Installed HF model lacks local config/weight bytes: {configured_name}")
    files = [{key: entry[key] for key in ("path", "size_bytes", "sha256")} for entry in entries]
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "source": source,
        "trusted": trusted,
        "basename": basename,
        "max_files": max_files,
        "entries": entries,
        "files": files,
        "content_sha256": digest,
    }


def inspect_model(configured_name, *, site, require_model_config=True):
    """Read the exact installed byte identity without writes or downloads."""
    inspected = _inspect_model(configured_name, site=site, require_model_config=require_model_config)
    return {
        "configured_name": configured_name,
        "content_sha256": inspected["content_sha256"],
        "files": inspected["files"],
        "source": inspected["source"],
    }


def check_model_asset_inventory(destination, files, digest, basename):
    """Verify exactly the directory and sidecar that a model or tokenizer loader can see."""
    expected = {entry["path"] for entry in files} | {".asset.json"}
    actual = set()
    if destination.is_symlink():
        raise ValueError("Immutable model asset has missing/extra/symlink files")
    for path in destination.rglob("*"):
        mode = path.lstat().st_mode
        if stat.S_ISREG(mode):
            actual.add(path.relative_to(destination).as_posix())
        elif not stat.S_ISDIR(mode):
            raise ValueError("Immutable model asset has missing/extra/symlink files")
    if actual != expected:
        raise ValueError("Immutable model asset has missing/extra/symlink files")
    if read_json(destination / ".asset.json") != {
        "schema_version": 1,
        "kind": "elastic_model_asset",
        "content_sha256": digest,
        "configured_basename": basename,
        "files": files,
    }:
        raise ValueError("Existing model asset conflicts with the installed content identity")


def materialize_model(configured_name, *, logical_root, site, identity, require_model_config=True):
    """Return an attested base/step0 artifact for an installed local model.

    The caller updates its model_paths/model_identities with path/content_sha256;
    all trainer, serving and reference consumers must use that same mapped path.
    """
    for key in ("run_uid", "attempt_uid"):
        if not isinstance(identity.get(key), str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", identity[key]
        ):
            raise ValueError(f"Invalid asset {key}")
    for key in ("term", "generation"):
        if type(identity.get(key)) is not int or identity[key] < 0:
            raise ValueError(f"Invalid asset {key}")
    inspected = _inspect_model(configured_name, site=site, require_model_config=require_model_config)
    source, trusted, basename, max_files, entries, files, digest = (
        inspected[key] for key in ("source", "trusted", "basename", "max_files", "entries", "files", "content_sha256")
    )
    names = {entry["path"] for entry in entries}
    assets = Path(logical_root).resolve() / "assets"
    destination = assets / f"{basename}-{digest}"
    assets.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError("Immutable model destination must not be a symlink")
    if not destination.exists():
        reserve = site.get("limits", {}).get("storage_reserve_bytes")
        if type(reserve) is not int or reserve < 0:
            raise ValueError("Model materialization requires a declared storage reserve")
        if shutil.disk_usage(assets).free < sum(entry["size_bytes"] for entry in entries) + reserve:
            raise ValueError("Insufficient storage for regular model snapshot plus declared reserve")
        stage = Path(tempfile.mkdtemp(prefix=f".{basename}.materialize-", dir=assets))
        try:
            for entry in entries:
                target = stage / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                copied = _read_regular(Path(entry["source"]), target)
                if copied != {key: entry[key] for key in ("size_bytes", "sha256")}:
                    raise ValueError(f"Model source changed before copying: {entry['path']}")
            if _source_inventory(source, trusted, max_files=max_files) != entries:
                raise ValueError("Installed model source changed during materialization")
            atomic_json(
                stage / ".asset.json",
                {
                    "schema_version": 1,
                    "kind": "elastic_model_asset",
                    "content_sha256": digest,
                    "configured_basename": basename,
                    "files": files,
                },
                immutable=True,
            )
            for directory in [*sorted((path for path in stage.rglob("*") if path.is_dir()), reverse=True), stage]:
                descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            try:
                _rename_unused(stage, destination)
            except FileExistsError:
                pass  # A racing identical materialization is verified below, never overwritten.
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    check_model_asset_inventory(destination, files, digest, basename)
    model_identity = {**identity, "step": 0, "kind": "base", "base_model": str(destination), "content_sha256": digest}
    # The one destination read: every payload file is hashed here and must equal the inspected source.
    manifest = artifact_manifest(destination, sorted(names), identity=model_identity)
    if manifest["files"] != files:
        raise ValueError("Immutable model asset payload differs from its installed source")
    manifest_path = (
        assets
        / ".manifests"
        / destination.name
        / identity["attempt_uid"]
        / f"base-{identity['term']}-{identity['generation']}.json"
    )
    atomic_json(manifest_path, manifest, immutable=True)
    return {
        "schema_version": 1,
        **model_identity,
        "path": str(destination),
        "manifest_path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "configured_name": configured_name,
    }


def _inspect_file(configured_name, *, site):
    source = site.get("asset_paths", {}).get(configured_name)
    roots = site.get("trusted_read_roots")
    if not isinstance(source, str) or not Path(source).is_absolute() or not isinstance(roots, list) or not roots:
        raise ValueError("File materialization requires an installed asset_paths binding and trusted_read_roots")
    if any(not isinstance(root, str) or not Path(root).is_absolute() for root in roots):
        raise ValueError("Trusted file read roots must be absolute")
    trusted = [Path(root).resolve(strict=True) for root in roots]
    original = _inside(source, trusted)
    before = _read_regular(original)
    basename = Path(configured_name).name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", basename) or len(basename.encode()) > 180:
        raise ValueError("Configured file basename cannot be retained safely")
    return original, before, basename


def inspect_file(configured_name, *, site):
    """Read one trusted source file's exact byte identity without materializing it."""
    original, before, basename = _inspect_file(configured_name, site=site)
    return {
        "configured_name": configured_name,
        "source": str(original),
        "filename": basename,
        "content_sha256": before["sha256"],
        "size_bytes": before["size_bytes"],
    }


def materialize_file(configured_name, *, logical_root, site, identity):
    """Copy one declared template file into an immutable owned regular-file asset."""
    original, before, basename = _inspect_file(configured_name, site=site)
    for key in ("run_uid", "attempt_uid"):
        if not isinstance(identity.get(key), str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", identity[key]
        ):
            raise ValueError(f"Invalid file-asset {key}")
    for key in ("term", "generation"):
        if type(identity.get(key)) is not int or identity[key] < 0:
            raise ValueError(f"Invalid file-asset {key}")
    assets = Path(logical_root).resolve() / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    destination = assets / f"{basename}-{before['sha256']}"
    if destination.is_symlink():
        raise ValueError("Immutable file asset must not be a symlink")
    if not destination.exists():
        reserve = site.get("limits", {}).get("storage_reserve_bytes")
        if type(reserve) is not int or reserve < 0 or shutil.disk_usage(assets).free < before["size_bytes"] + reserve:
            raise ValueError("Insufficient declared storage for the pinned file asset")
        stage = Path(tempfile.mkdtemp(prefix=f".{basename}.materialize-", dir=assets))
        try:
            if (
                _read_regular(original, stage / basename) != before
                or _inspect_file(configured_name, site=site)[1] != before
            ):
                raise ValueError("Installed file source changed during materialization")
            descriptor = os.open(stage, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            try:
                _rename_unused(stage, destination)
            except FileExistsError:
                pass
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    if {path.name for path in destination.iterdir()} != {basename} or (destination / basename).is_symlink():
        raise ValueError("Pinned file asset has unexpected contents")
    if _read_regular(destination / basename) != before:
        raise ValueError("Pinned file asset differs from its installed source")
    manifest_identity = {**identity, "kind": "file", "content_sha256": before["sha256"], "filename": basename}
    manifest = artifact_manifest(destination, [basename], identity=manifest_identity)
    manifest_path = (
        assets
        / ".manifests"
        / destination.name
        / identity["attempt_uid"]
        / f"file-{identity['term']}-{identity['generation']}.json"
    )
    atomic_json(manifest_path, manifest, immutable=True)
    return {
        "schema_version": 1,
        **manifest_identity,
        "path": str(destination),
        "manifest_path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "configured_name": configured_name,
    }
