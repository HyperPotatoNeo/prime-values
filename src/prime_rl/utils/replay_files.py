"""Immutable, run-private artifacts shared by the sampler, rollout sink and trainer."""

import json
import os
import struct
import time
from pathlib import Path
from uuid import UUID, uuid4

# The worker writes the capture geometry before the little-endian int32 predictor IDs.
ID_HEADER = struct.Struct("<4sII")
FORMAT = b"SR01"
FIXED_CONSUMER_ENV = "PROXIMAX_FIXED_REPLAY_CONSUMER"


def _uuid_hex(value: str | UUID) -> str:
    if isinstance(value, UUID):
        return value.hex
    if not isinstance(value, str) or len(value) != 32 or UUID(value).hex != value:
        raise ValueError("Sampler replay requires canonical UUID hex identifiers")
    return value


def replay_key(group: str | UUID, request: str | UUID) -> str:
    return f"{_uuid_hex(group)}-{_uuid_hex(request)}"


def validate_key(key: str) -> str:
    if not isinstance(key, str) or len(key) != 65 or key[32] != "-":
        raise ValueError("Invalid sampler replay key")
    return replay_key(key[:32], key[33:])


def record_path(root: Path | str, key: str) -> Path:
    validate_key(key)
    return Path(root) / key[:32] / key[33:]


def replay_capture_valid(root: Path | str, key: str, *, timeout: float = 120.0) -> bool:
    """Wait for the worker verdict before admitting a physical request for training."""
    from prime_rl.utils.pathing import path_exists_fresh

    path = record_path(root, key)
    deadline = time.monotonic() + timeout
    while True:
        # This lookup refreshes the group listing on shared filesystems if
        # the worker has not published its atomic result yet.
        ready = path_exists_fresh(path)
        if path.with_suffix(".invalid").exists() or path.with_suffix(".retired").exists():
            return False
        if ready:
            return True
        decision = path.parent / "settled.json"
        if decision.exists() and path.name not in json.loads(decision.read_bytes()):
            return False
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Sampler failed to finalize replay {key}")
        time.sleep(0.2)


def _publish_json(target: Path, value) -> None:
    """Concurrent identical publications are idempotent. A conflicting one is an error."""
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(f".{target.name}.{uuid4().hex}")
    try:
        pending.write_text(json.dumps(value, separators=(",", ":")))
        try:
            target.hardlink_to(pending)
        except FileExistsError:
            if json.loads(target.read_bytes()) != value:
                raise ValueError(f"Conflicting sampler replay artifact {target.name}")
    finally:
        pending.unlink(missing_ok=True)


def write_metadata(root: Path | str, key: str, prompt: int, tokens: list[int]) -> None:
    if not 0 < prompt < len(tokens):
        raise ValueError("Sampler replay requires a nonempty prompt and response")
    path = record_path(root, key)
    _publish_json(path.with_suffix(".json"), {"tokens": list(tokens), "prompt": prompt})
    discard_if_settled(path)


def _discard(path: Path) -> None:
    # A visible data file means both worker streams have closed. Metadata is
    # independently atomic and the API checks settlement after publishing it.
    if path.is_file():
        path.with_suffix(".ids").unlink(missing_ok=True)
        path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)


def discard_if_settled(path: Path) -> None:
    if path.with_suffix(".retired").is_file():
        _discard(path)
        return
    try:
        keep = json.loads((path.parent / "settled.json").read_bytes())
    except FileNotFoundError:
        return
    if path.name not in keep:
        _discard(path)


def _collect_group(folder: Path, keep: set[str]) -> None:
    for entry in folder.iterdir():
        request = entry.stem
        if len(request) == 32 and (entry.suffix == ".retired" or request not in keep and entry.suffix in ("", ".json")):
            _discard(folder / request)


def settle_group(root: Path | str, group: UUID | str, keep: list[str]) -> None:
    """The sink determines survivors; finalizing workers reread this decision for late requests."""
    group = _uuid_hex(group)
    requests = set()
    for key in keep:
        if validate_key(key)[:32] != group:
            raise ValueError("Replay survivor belongs to another rollout group")
        requests.add(key[33:])
    folder = Path(root) / group
    _publish_json(folder / "settled.json", sorted(requests))
    _collect_group(folder, requests)


def bind_fixed_consumer(root: Path, output_dir: Path) -> dict[str, str]:
    """Install fresh ownership after the combined launcher has cleaned its exchange queues."""
    root.mkdir(exist_ok=True, parents=True)
    launch = uuid4().hex
    pending = root / f".consumer-{launch}"
    pending.write_text(json.dumps([launch, str(root.resolve()), str(output_dir.resolve())]))
    pending.replace(root / ".fixed-consumer.json")
    return {FIXED_CONSUMER_ENV: launch}


def require_fixed_consumer(root: Path | None, output_dir: Path) -> None:
    launch = os.environ.get(FIXED_CONSUMER_ENV)
    if root is not None and launch and "PRIME_ELASTIC_CONTEXT" not in os.environ:
        try:
            owner = json.loads((root / ".fixed-consumer.json").read_bytes())
        except FileNotFoundError:
            owner = None
        if owner == [launch, str(root.resolve()), str(output_dir.resolve())]:
            return
    raise ValueError("Consumed sampler replay requires its owning single-run combined fixed launcher")


def retire_records(root: Path, keys) -> None:
    """Retire final records, including a late worker write for a fully truncated sample."""
    for key in set(keys):
        path = record_path(root, key)
        # Publish first so an interruption or delayed finalizer cannot resurrect the record.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".retired").touch()
        _discard(path)
