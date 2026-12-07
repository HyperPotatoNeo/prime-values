"""Verify immutable source inventories and normalize resolved checkpoint requests."""

import contextlib
import copy
import hashlib
import json
import sys
from pathlib import Path

from prime_rl.utils.elastic_execution.storage import MAX_JSON_BYTES, read_verified_json, verify_artifact_manifest


class NativeLaunchError(ValueError):
    """An intentionally public diagnostic containing no raw parser values."""


def validate_resume_source(previous, current):
    if not isinstance(previous, dict) or previous.get("runtime_id") != current.get("runtime_id"):
        raise NativeLaunchError("Resume runtime identity differs or is unproved; no compatibility adapter is installed")
    old_science = previous.get("identity", {}).get("science_source_id")
    new_science = current.get("identity", {}).get("science_source_id")
    if old_science and new_science:
        compatible = old_science == new_science
    else:
        compatible = isinstance(previous.get("inventory_sha256"), str) and previous["inventory_sha256"] == current.get(
            "inventory_sha256"
        )
    if not compatible:
        raise NativeLaunchError(
            "Resume scientific source identity differs or is unproved; no compatibility adapter is installed"
        )


def _pinned_json(path, digest, description, *, max_bytes=MAX_JSON_BYTES):
    try:
        return read_verified_json(path, digest, max_bytes=max_bytes)
    except ValueError as error:
        raise NativeLaunchError(f"{description}: {error}") from error


def parse_native(argv, *, private_root):
    from prime_rl.configs.rl import RLConfig
    from prime_rl.utils.config import cli

    old_argv = sys.argv
    try:
        sys.argv = ["rl", *argv]
        # Native parser diagnostics can quote raw values. Keep them in the
        # caller-provided diagnostic directory.
        with (Path(private_root) / "native-parser.log").open("w") as diagnostic:
            with contextlib.redirect_stdout(diagnostic), contextlib.redirect_stderr(diagnostic):
                return cli(RLConfig)
    finally:
        sys.argv = old_argv


def _source_proof(site):
    if not isinstance(site.get("runtime_id"), str) or not site["runtime_id"].strip():
        raise NativeLaunchError("Supply a nonempty runtime identity for the checkpoint consumer")
    reference = site.get("source_manifest")
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise NativeLaunchError("Install the immutable reviewed source_manifest path and SHA256 before launch")
    path = Path(reference["path"])
    if not path.is_absolute() or path.is_symlink():
        raise NativeLaunchError("Installed source manifest identity changed")
    manifest = _pinned_json(
        path, reference.get("sha256"), "Installed source manifest identity changed", max_bytes=4 << 20
    )
    if "identity" in reference and reference["identity"] != manifest.get("identity"):
        raise NativeLaunchError("Installed source reference identity differs from its verified manifest")
    verify_artifact_manifest(site["source_root"], manifest, required_identity=("source_sha256", "revision"))
    source_root = Path(site["source_root"])
    actual = set()
    for candidate in source_root.rglob("*"):
        if candidate.is_symlink():
            raise NativeLaunchError("Installed source tree contains an unpinned symlink")
        if candidate.is_file():
            actual.add(candidate.relative_to(source_root).as_posix())
            if len(actual) > site.get("source_max_files", 100000):
                raise NativeLaunchError("Installed source tree exceeds its bounded file inventory")
    if actual != {entry["path"] for entry in manifest["files"]}:
        raise NativeLaunchError("Installed source tree has missing or unmanifested files")
    from .source import source_ids

    identities = source_ids(manifest["files"])
    declared = manifest["identity"]
    if any(key in declared for key in ("source_classification_version", "science_source_id", "control_source_id")):
        if any(declared.get(key) != value for key, value in identities.items()):
            raise NativeLaunchError("Declared source classification/content identity differs from actual pinned files")
    return {
        "path": str(path),
        "sha256": reference["sha256"],
        "runtime_id": site["runtime_id"],
        "inventory_sha256": hashlib.sha256(
            json.dumps(manifest["files"], sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        ).hexdigest(),
        "identity": manifest["identity"],
    }


def _bind_checkpoint_judge_sharing(data, source_request, ordinary_source):
    if data.judge_prefix_sharing == "auto":
        from .fixed_import import saved_judge_prefix_sharing

        data.judge_prefix_sharing = (
            source_request["trainer"]["data"].get("judge_prefix_sharing")
            if source_request is not None
            else saved_judge_prefix_sharing(ordinary_source)
        )


def _checkpoint_defaults():
    from prime_rl.configs.orchestrator import CheckpointConfig as OrchestratorCheckpointConfig
    from prime_rl.configs.rl import SharedCheckpointConfig
    from prime_rl.configs.trainer import CheckpointConfig
    from prime_rl.configs.value import ValueCheckpointConfig

    return {
        name: cls().model_dump(mode="json")
        for name, cls in (
            ("shared", SharedCheckpointConfig),
            ("trainer", CheckpointConfig),
            ("orchestrator", OrchestratorCheckpointConfig),
            ("value_function", ValueCheckpointConfig),
        )
    }


def normalize_checkpoint_request(source, candidate, defaults, *, selector, value_version):
    from .recovery import checkpoint_comparison_request

    comparison = copy.deepcopy(candidate)
    # The ordinary export adapter expects its explicit destination paths. Native
    # None/default output aliases are equivalent exact execution leaves here.
    for role in ("shared", "trainer", "orchestrator", "value_function"):
        before = source if role == "shared" else source.get(role)
        after = comparison if role == "shared" else comparison.get(role)
        if (
            isinstance(before, dict)
            and before.get("ckpt") is None
            and isinstance(after, dict)
            and isinstance(after.get("ckpt"), dict)
        ):
            if "output_dir" in after["ckpt"]:
                after["ckpt"]["output_dir"] = after.get("output_dir")
    comparison = checkpoint_comparison_request(source, comparison, defaults, step=selector, value_version=value_version)
    before = (source.get("orchestrator") or {}).get("value_function")
    after = (comparison.get("orchestrator") or {}).get("value_function")
    if isinstance(before, dict) and before.get("ckpt") is None and isinstance(after, dict):
        after["ckpt"] = copy.deepcopy((comparison.get("value_function") or {}).get("ckpt"))
    return comparison
