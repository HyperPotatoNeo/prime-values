"""Content identities for an immutable installed component, with no Git dependency."""

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, sha256_file

SOURCE_CLASSIFICATION_VERSION = 1
_CONTROL = "internal/elastic_run/"


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def source_ids(files):
    """Default every file to scientific; only the exact control directory differs.

    No caller-provided paths can exempt scientific code. All training, serving,
    metrics hooks, task code and typed configuration remain in the scientific pin.
    Classification changes require a new explicit format version.
    """
    if not isinstance(files, list) or not files:
        raise ValueError("Source inventory must be a nonempty list")
    seen, normalized = set(), []
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "size_bytes", "sha256"}:
            raise ValueError("Unsupported source inventory entry")
        name = entry["path"]
        if (
            not isinstance(name, str)
            or not name
            or PurePosixPath(name).is_absolute()
            or any(part in (".", "..", "") for part in name.split("/"))
            or "\\" in name
            or name in seen
        ):
            raise ValueError("Invalid/duplicate source path")
        if (
            type(entry["size_bytes"]) is not int
            or entry["size_bytes"] < 0
            or not isinstance(entry["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError("Invalid source content identity")
        seen.add(name)
        normalized.append(dict(entry))
    normalized.sort(key=lambda entry: entry["path"])
    scientific = [entry for entry in normalized if not entry["path"].startswith(_CONTROL)]
    control = [entry for entry in normalized if entry["path"].startswith(_CONTROL)]
    return {
        "source_classification_version": SOURCE_CLASSIFICATION_VERSION,
        "source_sha256": _digest(normalized),
        "science_source_id": _digest({"classification_version": SOURCE_CLASSIFICATION_VERSION, "files": scientific}),
        "control_source_id": _digest({"classification_version": SOURCE_CLASSIFICATION_VERSION, "files": control}),
    }


def write_manifest(source_root, output, *, revision, max_files=100000):
    source_root, output = Path(source_root), Path(output)
    if source_root.is_symlink() or not source_root.is_dir():
        raise ValueError("Installed source must be a regular directory")
    source_root = source_root.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(source_root):
        raise ValueError("Source manifest must be outside its immutable source tree")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("An explicit reviewed source revision is required")
    paths = []
    for candidate in source_root.rglob("*"):
        if candidate.is_symlink():
            raise ValueError("Source snapshots must not contain symlinks")
        relative = candidate.relative_to(source_root)
        if any(part in (".git", ".venv", "__pycache__", ".pytest_cache") for part in relative.parts):
            raise ValueError("Stage source without repository metadata, environments or generated caches")
        if candidate.is_file():
            paths.append(relative.as_posix())
            if len(paths) > max_files:
                raise ValueError("Source snapshot exceeds its installed file bound")
    manifest = artifact_manifest(
        source_root,
        sorted(paths),
        identity={"source_sha256": "pending", "revision": revision},
        required_identity=("source_sha256", "revision"),
    )
    manifest["identity"].update(source_ids(manifest["files"]))
    atomic_json(output, manifest, immutable=True, max_bytes=4 << 20)
    return {"path": str(output), "sha256": sha256_file(output), "identity": manifest["identity"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print(json.dumps(write_manifest(args.source_root, args.output, revision=args.revision), sort_keys=True))


if __name__ == "__main__":
    main()
