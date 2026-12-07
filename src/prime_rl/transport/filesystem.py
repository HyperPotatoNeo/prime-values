import asyncio
import os
from collections import defaultdict
from functools import partial
from itertools import repeat
from pathlib import Path
from time import time
from typing import Literal

import msgspec

from prime_rl.trainer.runs import get_multi_run_manager
from prime_rl.transport.base import MicroBatchReceiver, MicroBatchSender, TrainingBatchReceiver, TrainingBatchSender
from prime_rl.transport.fast_batch_decode import TrainingBatchDecoder
from prime_rl.transport.token_streams import encode_hook
from prime_rl.transport.types import MicroBatch, TrainingBatch
from prime_rl.utils.pathing import get_rollout_dir, get_step_path, path_exists_fresh, sync_wait_for_path

BATCH_FILE_TMP_NAME = "train_rollouts.bin.tmp"
BATCH_FILE_NAME = "train_rollouts.bin"
LOG_FREQ_SECONDS = 10


def _elastic_context(role: str):
    if "PRIME_ELASTIC_CONTEXT" not in os.environ:
        return None
    from prime_rl.utils.elastic_execution.context import load_context

    return load_context(role)


class FileSystemTrainingBatchSender(TrainingBatchSender):
    """Filesystem-based training batch sender that writes batches to disk."""

    def __init__(self, output_dir: Path):
        super().__init__(output_dir)
        self.rollout_dir = get_rollout_dir(output_dir)
        self._elastic = _elastic_context("orchestrator")
        if self._elastic is not None:
            self.rollout_dir = Path(self._elastic["canonical_dir"])

    async def send(self, batch: TrainingBatch) -> None:
        """Send a batch by writing it to disk. Encode + write run in a worker
        thread so the orch event loop stays responsive during step transitions."""
        step_path = get_step_path(self.rollout_dir, batch.step)
        step_path.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self._encode_and_write, batch, step_path)

    def _encode_and_write(self, batch: TrainingBatch, step_path: Path) -> None:
        buffer = self.encoder.encode(batch)
        if self._elastic is not None:
            import hashlib

            from prime_rl.utils.elastic_execution.context import identity
            from prime_rl.utils.elastic_execution.storage import atomic_bytes, atomic_json

            if type(batch.step) is not int or batch.step < 0:
                raise ValueError("Invalid canonical batch step")
            atomic_bytes(step_path / BATCH_FILE_NAME, buffer, immutable=True, max_bytes=max(1, len(buffer)))
            atomic_json(
                step_path / "batch.json",
                {
                    "schema_version": 1,
                    **identity(self._elastic, process=True),
                    "step": batch.step,
                    "path": BATCH_FILE_NAME,
                    "size_bytes": len(buffer),
                    "sha256": hashlib.sha256(buffer).hexdigest(),
                },
                immutable=True,
            )
            return
        tmp_path = step_path / BATCH_FILE_TMP_NAME
        with open(tmp_path, "wb") as f:
            f.write(buffer)
        tmp_path.rename(step_path / BATCH_FILE_NAME)


class FileSystemTrainingBatchReceiver(TrainingBatchReceiver):
    """Filesystem-based training batch receiver that reads batches from multiple run directories."""

    def __init__(self) -> None:
        super().__init__()
        self._batch_decoders: defaultdict[int, TrainingBatchDecoder] = defaultdict(TrainingBatchDecoder)
        self.multi_run_manager = get_multi_run_manager()
        self._last_logged_paths: list[Path] | None = None
        self._last_logged_time = time()
        self._waiting_since: float | None = None
        # Track received steps per run independently of multi_run_manager.progress[idx].step
        # This prevents duplicate reads when trainer step != orchestrator step
        self._received_steps: dict[int, int] = {}
        self._elastic = _elastic_context("trainer")
        # The consumption intent written from exactly the bytes decoded below; the
        # elastic lifecycle reuses this digest instead of re-reading the payload.
        self.verified_intent: dict | None = None

    def keep_token_streams(self) -> None:
        """Decode large eligible batches into ``TokenStream`` views of their bytes (see ``token_streams.py``).

        Each view keeps its whole batch alive, so only an owner that writes every received batch out
        before receiving the next may opt in, once, before the first ``receive``.
        """
        assert not self._batch_decoders, "keep_token_streams must precede the first receive"
        self._batch_decoders = defaultdict(partial(TrainingBatchDecoder, token_streams=True))

    def _get_received_step(self, idx: int) -> int:
        """Get the next step to receive for a run, initializing from progress if needed."""
        if idx not in self._received_steps:
            # Initialize from multi_run_manager.progress on first access (for checkpoint resume)
            self._received_steps[idx] = (
                self._elastic["restored_step"] + 1
                if self._elastic is not None
                else self.multi_run_manager.progress[idx].step
            )
        return self._received_steps[idx]

    def _get_batch_path(self, idx: int) -> Path:
        """Get the batch file path for a specific run at its next step to receive."""
        if self._elastic is not None:
            return get_step_path(Path(self._elastic["canonical_dir"]), self._get_received_step(idx)) / BATCH_FILE_NAME
        run_dir = self.multi_run_manager.get_run_dir(idx)
        rollout_dir = get_rollout_dir(run_dir)
        step = self._get_received_step(idx)
        return get_step_path(rollout_dir, step) / BATCH_FILE_NAME

    def can_receive(self) -> bool:
        """Check if any run has a batch file available."""
        for idx in self.multi_run_manager.used_idxs:
            if self.multi_run_manager.ready_to_update[idx]:
                continue
            path = self._get_batch_path(idx)
            if path_exists_fresh(path) and (self._elastic is None or path_exists_fresh(path.parent / "batch.json")):
                return True
        return False

    def receive(self) -> list[TrainingBatch]:
        """Read and return all available batches from all runs."""
        batches: list[TrainingBatch] = []
        now = time()

        # Track how long we've been waiting for any new batch to appear.
        if self.can_receive():
            self._waiting_since = None
        else:
            self._waiting_since = self._waiting_since or now

        current_paths = [self._get_batch_path(idx) for idx in self.multi_run_manager.used_idxs]
        if current_paths != self._last_logged_paths or now - self._last_logged_time > LOG_FREQ_SECONDS:
            if len(current_paths) == 0:
                self.logger.debug(
                    "Did you set the output dir of the orchestrator to a run_* subdirectory of the trainer output dir?"
                )
            waiting_suffix = ""
            if self._waiting_since is not None:
                waiting_suffix = f" (waiting {now - self._waiting_since:.1f}s)"
            self.logger.debug(f"Looking for batches in {current_paths}{waiting_suffix}")
            self._last_logged_paths = current_paths
            self._last_logged_time = now
        for idx in self.multi_run_manager.used_idxs:
            if self.multi_run_manager.ready_to_update[idx]:
                continue
            batch_path = self._get_batch_path(idx)
            if path_exists_fresh(batch_path) and (
                self._elastic is None or path_exists_fresh(batch_path.parent / "batch.json")
            ):
                try:
                    with open(batch_path, "rb") as f:
                        data = f.read()
                    if self._elastic is not None:
                        import hashlib

                        from prime_rl.utils.elastic_execution.context import identity
                        from prime_rl.utils.elastic_execution.storage import atomic_json, read_json, validate_record

                        manifest = validate_record(
                            read_json(batch_path.parent / "batch.json"),
                            required=("schema_version", "run_uid", "attempt_uid", "step", "size_bytes", "sha256"),
                            integer_fields=("size_bytes",),
                        )
                        digest = hashlib.sha256(data).hexdigest()
                        if (
                            manifest.get("schema_version") != 1
                            or manifest.get("run_uid") != self._elastic["run_uid"]
                            or manifest.get("attempt_uid") != self._elastic["attempt_uid"]
                            or type(manifest.get("step")) is not int
                            or manifest["step"] != self._get_received_step(idx)
                            or manifest.get("size_bytes") != len(data)
                            or manifest.get("path") != BATCH_FILE_NAME
                            or manifest.get("sha256") != digest
                        ):
                            raise ValueError("Canonical batch identity/content mismatch")
                        intent = {
                            "schema_version": 1,
                            **identity(self._elastic),
                            "step": manifest["step"],
                            "sha256": digest,
                            "size_bytes": len(data),
                            "path": str(batch_path),
                        }
                        self.verified_intent = None
                        atomic_json(Path(self._elastic["scratch_dir"]) / "consumption-intent.json", intent)
                        self.verified_intent = intent
                    batch = self._batch_decoders[idx].decode(data)
                    if self._elastic is not None and batch.step != self._get_received_step(idx):
                        raise ValueError("Canonical batch payload step disagrees with manifest")
                    batch.run_idx = idx
                    batches.append(batch)
                    # Increment received step to avoid reading the same file again
                    self._received_steps[idx] = self._get_received_step(idx) + 1
                except Exception as e:
                    if self._elastic is not None:
                        raise
                    self.logger.error(f"Error loading rollouts for run {idx}: {e}")
        return batches

    def reset_run(self, idx: int) -> None:
        """Reset received step tracking for a run index.

        Called when a run is deleted and a new run takes its place.
        The next access to _get_received_step will re-initialize from multi_run_manager.progress.
        """
        self._received_steps.pop(idx, None)
        self._batch_decoders.pop(idx, None)


_SequenceEnvRow = dict[Literal["seq_env_v1"], MicroBatch]
_rank_file_decoder = msgspec.msgpack.Decoder(type=list[MicroBatch | _SequenceEnvRow])


def _pack_rank_row(batch: MicroBatch) -> MicroBatch | _SequenceEnvRow:
    names, lengths = batch.env_names, batch.sequence_lengths
    # The map wrapper costs 12 bytes. Each omitted string saves at least one byte.
    if len(names) != len(batch.input_ids) or len(names) - len(lengths) < 16:
        return batch

    per_sequence = []
    start = 0
    for length in lengths:
        end = start + length
        if length <= 0 or end > len(names):
            return batch
        name = names[start]
        span = names if length == len(names) else names[start:end]
        if span.count(name) != length:
            return batch
        per_sequence.append(name)
        start = end
    if start != len(names):
        return batch
    return {"seq_env_v1": msgspec.structs.replace(batch, env_names=per_sequence)}


def decode_rank_file(data: bytes) -> list[MicroBatch]:
    """Read historical dense and compact filesystem rank files into ordinary per-token batches."""
    batches = []
    for row in _rank_file_decoder.decode(data):
        if isinstance(row, MicroBatch):
            batches.append(row)
            continue
        batch = row.get("seq_env_v1")
        if batch is None:
            raise msgspec.ValidationError("Missing seq_env_v1 in compact rank row")
        names, lengths = batch.env_names, batch.sequence_lengths
        if len(names) != len(lengths) or any(n <= 0 for n in lengths) or sum(lengths) != len(batch.input_ids):
            raise msgspec.ValidationError("Compact environment names and sequence lengths must cover input_ids")
        dense = []
        for name, length in zip(names, lengths, strict=True):
            dense.extend(repeat(name, length))
        batch.env_names = dense
        batches.append(batch)
    return batches


class FileSystemMicroBatchSender(MicroBatchSender):
    """Filesystem-based micro batch sender that writes micro batches to disk."""

    def __init__(self, output_dir: Path, data_world_size: int, current_step: int = 0):
        super().__init__(output_dir, data_world_size)
        # TokenStream lists from SinglePacker are written as the bytes msgspec writes for their values.
        self.encoder = msgspec.msgpack.Encoder(enc_hook=encode_hook)
        self.rollout_dir = get_rollout_dir(output_dir)
        self.current_step = current_step

    def send(self, micro_batch_grid: list[list[MicroBatch]]) -> None:
        """Send grid of micro batches to the trainers."""
        # Validation
        assert len(micro_batch_grid) == self.data_world_size, "Number of micro batch lists must match data world size"
        for micro_batch_list in micro_batch_grid:
            assert len(micro_batch_list) == len(micro_batch_grid[0]), "All micro batch lists must have the same length"

        step_path = get_step_path(self.rollout_dir, self.current_step)
        step_path.mkdir(parents=True, exist_ok=True)

        for data_rank in range(self.data_world_size):
            buffer = self.encoder.encode([_pack_rank_row(batch) for batch in micro_batch_grid[data_rank]])
            tmp_path = step_path / f"rank_{data_rank}.bin.tmp"
            with open(tmp_path, "wb") as f:
                f.write(buffer)
            tmp_path.rename(step_path / f"rank_{data_rank}.bin")
        self.current_step += 1


class FileSystemMicroBatchReceiver(MicroBatchReceiver):
    """Filesystem-based micro batch receiver that reads micro batches from disk."""

    def __init__(self, output_dir: Path, data_rank: int, current_step: int = 0):
        super().__init__(output_dir, data_rank)
        self.rollout_dir = get_rollout_dir(output_dir)
        self.current_step = current_step

    def _get_micro_batch_path(self) -> Path:
        return get_step_path(self.rollout_dir, self.current_step) / f"rank_{self.data_rank}.bin"

    def wait(self) -> None:
        """Wait for the micro batch file to appear on disk."""
        sync_wait_for_path(self._get_micro_batch_path())

    def can_receive(self) -> bool:
        """Check if the micro batch file exists."""
        return path_exists_fresh(self._get_micro_batch_path())

    def receive(self) -> list[MicroBatch]:
        """Read and return the micro batches from disk."""
        with open(self._get_micro_batch_path(), "rb") as f:
            micro_batches = decode_rank_file(f.read())
        self.current_step += 1
        return micro_batches
