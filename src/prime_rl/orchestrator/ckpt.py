"""Checkpoint manager for ``Progress`` and small per-env algorithm state. Layout:
``<output_dir>/checkpoints/step_N/orchestrator/progress.pt``."""

from __future__ import annotations

import json
import os
import tempfile
import time
import zipfile
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from pickle import UnpicklingError
from typing import Any
from uuid import uuid4

import torch

from prime_rl.configs.orchestrator import CheckpointConfig
from prime_rl.orchestrator.types import Progress
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import (
    DISCOVERY_ERROR_PREFIX,
    adapter_checkpoint_lock,
    adapter_resume_step,
    check_checkpoint_attempt,
    clean_exchange_steps,
    discovery_error_header,
    get_broadcast_dir,
    get_ckpt_dir,
    get_committed_adapter_steps,
    get_rollout_dir,
    get_step_path,
    open_adapter_lease,
    validate_fixed_resume_target,
    write_shared_checkpoint_file,
)


class CheckpointManager:
    def __init__(self, output_dir: Path, config: CheckpointConfig) -> None:
        self.config = config
        self.ckpt_dir = get_ckpt_dir(output_dir)
        self.attempt_id = uuid4().hex
        self.registered_attempt = False
        self.next_admission_check = 0.0
        self._producer_lease = None
        config.attempt_id = None  # Only register_attempt may advertise a live shared writer.

    def register_attempt(
        self, discovery: bytes | Callable[[int | None], bytes] | None = None, *, max_steps: int | None = None
    ) -> int | None:
        """Fence the previous orchestrator before exposing this attempt to the trainer."""
        from prime_rl.utils.elastic_execution.storage import fsync_directory

        run_dir = self.ckpt_dir.parent
        run_dir.mkdir(parents=True, exist_ok=True)
        control = run_dir / "control"
        control.mkdir(exist_ok=True)
        with adapter_checkpoint_lock(run_dir, create=True, timeout=2) as lock, ExitStack() as rollback:
            try:
                producer = open_adapter_lease(run_dir, orchestrator=True)
            except BlockingIOError as exc:
                raise ValueError(
                    f"Another live orchestrator already owns {run_dir}. Stop it or use a fresh run_<id>."
                ) from exc
            rollback.callback(producer.close)
            selector = self.config.resume_step
            stable = get_committed_adapter_steps(self.ckpt_dir)
            if selector is None and stable:
                raise ValueError(f"Fresh adapter would reuse a committed checkpoint at {run_dir}. Resume it or fork.")
            cut = adapter_resume_step(self.ckpt_dir, stable, -1 if selector is None else selector)
            validate_fixed_resume_target(cut, max_steps)
            if callable(discovery):
                discovery = discovery(cut)
            try:
                lease = open_adapter_lease(run_dir)
            except BlockingIOError as exc:
                reason = (
                    "This adapter is still admitted by the shared trainer. An in-place orchestrator restart cannot "
                    "reuse its buffered batches or weights. Stop this tenant, copy its last joint STABLE checkpoint "
                    "into a fresh run_<id>/checkpoints, and resume there."
                )
                write_shared_checkpoint_file(control / "evicted.txt", reason.encode())
                lock.seek(0)
                lock.write(b"evicted")
                lock.truncate()
                lock.flush()
                os.fsync(lock.fileno())
                raise ValueError(reason) from exc
            lease.close()  # Trainer acquisition uses the same outer registration lock.
            if (control / "evicted.txt").is_file():
                raise ValueError(f"Adapter tenant was evicted: {(control / 'evicted.txt').read_text()}")
            # Both old roles have stopped. Remove their uncommitted exchanges
            # before any trainer can discover this producer, including on Slurm.
            clean_exchange_steps((get_rollout_dir(run_dir), get_broadcast_dir(run_dir)), cut if cut is not None else -1)
            lock.seek(0)
            lock.write(self.attempt_id.encode())
            lock.truncate()
            lock.flush()
            os.fsync(lock.fileno())
            fsync_directory(run_dir)
            if discovery is not None:
                (control / "config_validation_error.txt").unlink(missing_ok=True)
                write_shared_checkpoint_file(control / "orch.toml", discovery)
            self.config.attempt_id = self.attempt_id
            self._producer_lease = producer
            self.registered_attempt = True
            rollback.pop_all()
            return cut

    def close(self) -> None:
        if self._producer_lease is not None:
            self._producer_lease.close()

    def trainer_admitted(self) -> bool:
        """A short tenant keeps its producer lease until the trainer has claimed its queued work."""
        if not self.registered_attempt:
            return True
        return (self.ckpt_dir.parent / ".adapter-rank-checkpoints").read_bytes() == self.attempt_id.encode()

    def check_admission(self) -> None:
        """Surface third-party or older trainer rejection even while waiting for weights."""
        now = time.monotonic()
        if now < self.next_admission_check:
            return
        self.next_admission_check = now + 1.0
        control = self.ckpt_dir.parent / "control"
        for name in ("evicted.txt", "config_validation_error.txt"):
            try:
                reason = (control / name).read_text()
                if name == "config_validation_error.txt" and reason.startswith(DISCOVERY_ERROR_PREFIX):
                    header, _, reason = reason.partition("\n")
                    if header != discovery_error_header((control / "orch.toml").read_bytes()):
                        continue  # Validation of the previous discovery completed after its replacement.
            except FileNotFoundError:
                continue
            raise RuntimeError(f"Trainer rejected this run: {reason}")

    def get_ckpt_path(self, step: int) -> Path:
        return get_step_path(self.ckpt_dir, step) / "orchestrator"

    def save(
        self,
        progress: Progress,
        step: int,
        *,
        algorithm_states: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        path = self.get_ckpt_path(step)
        run_dir = self.ckpt_dir.parent
        if not self.registered_attempt:
            save_progress(path, progress, algorithm_states=algorithm_states)
            return
        # A potentially slow admission can hold the exclusive lock. Only this
        # producer waits; concurrent tenant saves take compatible shared locks.
        with adapter_checkpoint_lock(run_dir, read_only=True, timeout=None) as lock:
            check_checkpoint_attempt(lock, self.attempt_id)
            if self._producer_lease.closed or (run_dir / "control/evicted.txt").exists():
                raise RuntimeError(f"Adapter checkpoint registration is no longer active at {run_dir}")
            stable = path.parent / "STABLE"
            if stable.is_file():
                if (path / "progress.pt").is_file():
                    return
                stable.unlink()
            target = path / "progress.pt"
            try:
                previous = torch.load(target, weights_only=False, map_location="cpu")
            except (FileNotFoundError, EOFError, UnpicklingError, RuntimeError):
                previous = None
            # A forced final save can repeat the interval save at this step.
            # Keep this attempt's sealed payload immutable while the trainer promotes it.
            if not isinstance(previous, dict) or previous.get("attempt_id") != self.attempt_id:
                save_progress(path, progress, algorithm_states=algorithm_states, attempt_id=self.attempt_id)
            publish_adapter_if_complete(path.parent, step, self.attempt_id)

    def load(self, progress: Progress, step: int) -> dict[str, dict[str, Any]]:
        return load_progress(self.get_ckpt_path(step), progress, skip_progress=self.config.skip_progress)


def save_progress(
    ckpt_path: Path,
    progress: Progress,
    *,
    algorithm_states: dict[str, dict[str, Any]] | None = None,
    attempt_id: str | None = None,
) -> None:
    ckpt_path.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if attempt_id is None:
        fd, temporary = tempfile.mkstemp(dir=ckpt_path, prefix="progress.pt.", suffix=".tmp")
    else:
        temporary = ckpt_path / f"progress.pt.{uuid4().hex}.tmp"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            state = {"progress": progress, "algorithm_states": algorithm_states or {}}
            if attempt_id is not None:
                state["attempt_id"] = attempt_id
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, ckpt_path / "progress.pt")
        from prime_rl.utils.elastic_execution.storage import fsync_directory

        fsync_directory(ckpt_path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    get_logger().debug(f"Orchestrator checkpoint saved to {ckpt_path} in {format_time(time.perf_counter() - start)}")


def publish_adapter_if_complete(directory: Path, step: int, attempt_id: str) -> None:
    """Under a shared attempt lock, either publisher can certify both sealed payloads once."""
    from prime_rl.utils.elastic_execution.storage import fsync_directory

    ready = directory / "trainer/READY"
    progress = directory / "orchestrator/progress.pt"
    try:
        if ready.read_text() != attempt_id:
            return
        state = torch.load(progress, weights_only=False, map_location="cpu")
    except FileNotFoundError:
        return
    if state.get("attempt_id") != attempt_id:
        return
    if state["progress"].step not in (step, step + 1) or not isinstance(state.get("algorithm_states", {}), dict):
        raise ValueError(f"Invalid adapter orchestrator checkpoint at {progress}")
    try:
        (directory / "STABLE").touch(exist_ok=False)
    except FileExistsError:
        return
    fsync_directory(directory)


def load_progress(ckpt_path: Path, progress: Progress, *, skip_progress: bool) -> dict[str, dict[str, Any]]:
    state_file = ckpt_path / "progress.pt"
    if not state_file.exists():
        raise FileNotFoundError(f"Orchestrator checkpoint not found at {state_file}")
    get_logger().debug(f"Loading checkpoint from {state_file}")
    start = time.perf_counter()
    with open(state_file, "rb") as f:
        state = torch.load(f, weights_only=False)
    if skip_progress:
        get_logger().info("Skipping progress loading from checkpoint")
    else:
        saved: Progress = state["progress"]
        for key, value in asdict(saved).items():
            if hasattr(progress, key):
                setattr(progress, key, value)
    get_logger().debug(f"Orchestrator checkpoint loaded in {format_time(time.perf_counter() - start)}")
    return state.get("algorithm_states", {})


def setup_ckpt_manager(output_dir: Path, config: CheckpointConfig | None) -> CheckpointManager | None:
    if config is None:
        return None
    return CheckpointManager(output_dir, config)


def validate_serving_weights(directory: Path, *, adapter: bool) -> None:
    """Check a fixed filesystem publication's tensor inventory without gathering model weights."""
    from safetensors import SafetensorError, safe_open
    from transformers.utils import ADAPTER_SAFE_WEIGHTS_NAME, ADAPTER_WEIGHTS_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_NAME

    names = (ADAPTER_SAFE_WEIGHTS_NAME, ADAPTER_WEIGHTS_NAME) if adapter else (SAFE_WEIGHTS_NAME, WEIGHTS_NAME)
    if adapter:
        # The evaluator's adapter loader reads this alongside the adapter weights.
        config = json.loads((directory / "adapter_config.json").read_bytes())
        if not isinstance(config, dict) or not config:
            raise ValueError(f"Missing adapter configuration in {directory}")
    # Ordinary sharded adapters use the same index filename as policy weights.
    indices = dict.fromkeys(directory / (name + ".index.json") for name in (*names, SAFE_WEIGHTS_NAME, WEIGHTS_NAME))
    expected = defaultdict(set)
    for index in indices:
        if index.exists():
            weight_map = json.loads(index.read_bytes())["weight_map"]
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Missing serving shard inventory in {index}")
            for key, shard in weight_map.items():
                if (
                    not isinstance(shard, str)
                    or Path(shard).name != shard
                    or not shard.endswith((".safetensors", ".bin"))
                ):
                    raise ValueError(f"Invalid serving shard name in {index}")
                expected[shard].add(key)
            break
    else:
        for name in names:
            if (directory / name).is_file():
                expected[name] = set()
                break
        if not expected:
            raise ValueError(f"Missing serving weights in {directory}")

    for name, expected_keys in expected.items():
        path = directory / name
        try:
            if name.endswith(".safetensors"):
                # The safetensors reader validates header-declared byte ranges against the file.
                with safe_open(path, framework="pt", device="cpu") as shard:
                    keys = set(shard.keys())
            else:
                # Standard torch.save shards can be inspected from mapped storage on the meta device.
                # Preserve older torch archives that predate the zipfile container.
                state = torch.load(path, weights_only=True, map_location="meta", mmap=zipfile.is_zipfile(path))
                if not isinstance(state, dict) or not all(isinstance(t, torch.Tensor) for t in state.values()):
                    raise ValueError(f"Invalid serving state dictionary at {path}")
                keys = set(state)
        except (SafetensorError, RuntimeError, EOFError, UnpicklingError) as error:
            raise ValueError(f"Incomplete serving weights at {path}") from error
        if not keys or (expected_keys and keys != expected_keys):
            raise ValueError(f"Serving shard tensor inventory disagrees with its index at {path}")
