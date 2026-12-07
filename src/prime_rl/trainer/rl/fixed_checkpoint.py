"""Resolve ordinary single-run checkpoint selectors before writing child configurations."""

import errno
import io
import json
import os
import zipfile
from pathlib import Path
from pickle import UnpicklingError
from uuid import UUID, uuid4

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import (
    get_all_ckpt_steps,
    get_ckpt_dir,
    get_step_path,
    get_weights_dir,
    guard_unmanaged_paths,
    validate_fixed_resume_target,
)


class _CheckpointRecord(io.RawIOBase):
    """Seekable view of one torch.save archive inside a concatenated DCP shard."""

    def __init__(self, stream, offset, length):
        self.stream, self.offset, self.length = stream, offset, length
        self.seek(0)

    def seekable(self):
        return True

    def tell(self):
        return self.stream.tell() - self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.tell(), os.SEEK_END: self.length}[whence]
        if base + offset < 0:
            raise OSError("Seek before DCP record")
        return self.stream.seek(self.offset + base + offset) - self.offset

    def read(self, size=-1):
        remaining = max(0, self.length - self.tell())
        return self.stream.read(remaining if size < 0 else min(size, remaining))


def _check_relocated_shard(shard: Path, ranges: list[tuple[int, int]]) -> None:
    """Validate the native torch.save ZIP records without materializing tensors."""
    with shard.open("rb") as stream:
        for offset, length in ranges:
            try:
                with zipfile.ZipFile(_CheckpointRecord(stream, offset, length)) as archive:
                    members = archive.infolist()
                    if (
                        not members
                        or min(item.header_offset for item in members) != 0
                        or not any(item.filename.endswith("/data.pkl") for item in members)
                        or archive.testzip() is not None
                    ):
                        raise ValueError(f"Incomplete torch.save record in relocated SFT shard {shard}")
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Corrupt torch.save record in relocated SFT shard {shard}") from exc


def validate_checkpoint_shards(path: Path, metadata, *, allow_relocated_sft: bool = False) -> None:
    """Check every referenced DCP chunk against the committed filesystem shard inventory."""
    from torch.distributed.checkpoint.metadata import BytesStorageMetadata, MetadataIndex, TensorStorageMetadata

    storage = metadata.storage_data
    if not isinstance(storage, dict):
        raise ValueError("Ordinary checkpoint lacks its complete filesystem shard inventory")
    sizes, ends = {}, {}
    root = Path(path).resolve(strict=True)
    committed_at = (root / ".metadata").stat().st_mtime_ns
    origin = getattr(getattr(metadata, "storage_meta", None), "checkpoint_id", None)
    # Relative writer paths carry no working-directory identity. Their new
    # timestamps are ambiguous even when the displayed relative path matches.
    relocated = allow_relocated_sft and isinstance(origin, (Path, str)) and Path(origin) not in (path.absolute(), root)
    ambiguous = {}
    for name, entry in metadata.state_dict_metadata.items():
        if isinstance(entry, TensorStorageMetadata):
            indices = [MetadataIndex(name, chunk.offsets, index=index) for index, chunk in enumerate(entry.chunks)]
        elif isinstance(entry, BytesStorageMetadata):
            indices = [MetadataIndex(name)]
        else:
            raise ValueError("Ordinary checkpoint contains unsupported storage metadata")
        for index in indices:
            item = storage.get(index)
            relative, offset, length = (
                getattr(item, "relative_path", None),
                getattr(item, "offset", None),
                getattr(item, "length", None),
            )
            if (
                not isinstance(relative, str)
                or Path(relative).is_absolute()
                or ".." in Path(relative).parts
                or type(offset) is not int
                or type(length) is not int
                or offset < 0
                or length < 0
            ):
                raise ValueError("Ordinary checkpoint has an invalid or missing shard reference")
            if relative not in sizes:
                shard = root / relative
                if not shard.resolve().is_relative_to(root) or not shard.is_file():
                    raise ValueError("Ordinary checkpoint has a missing or incomplete checkpoint shard")
                status = shard.stat()
                if status.st_mtime_ns > committed_at:
                    if not relocated:
                        raise ValueError("Ordinary checkpoint shard was modified after its metadata commit")
                    ambiguous[relative] = []
                sizes[relative] = status.st_size
            if relative in ambiguous:
                if length == 0:
                    raise ValueError("Empty record in relocated SFT shard")
                ambiguous[relative].append((offset, length))
            ends[relative] = max(ends.get(relative, 0), offset + length)
            if offset + length > sizes[relative]:
                raise ValueError("Ordinary checkpoint has a truncated or incomplete checkpoint shard")
    if any(sizes[relative] != end for relative, end in ends.items()):
        raise ValueError("Ordinary checkpoint shard has uncommitted or truncated bytes")
    for relative, ranges in ambiguous.items():
        _check_relocated_shard(root / relative, ranges)


def _check_training_state(directory: Path, step: int, *, trainer: TrainerConfig | None, sft: bool = False) -> None:
    from torch.distributed.checkpoint import FileSystemReader, load

    from prime_rl.trainer.checkpoint_owners import (
        OWNER_FILE,
        REQUIRED_CHECKPOINT_STATES,
        configured_owner_inventory,
        read_committed_owner_inventory,
        validate_portable_owner_file,
    )

    reader = FileSystemReader(directory)
    metadata = reader.read_metadata()
    # The normal DCP reader supports legacy planners without planner_data.
    owners = {name.split(".", 2)[1] for name in metadata.state_dict_metadata if name.startswith("app.")}
    if not REQUIRED_CHECKPOINT_STATES <= owners:
        raise ValueError("Incomplete model, optimizer, scheduler or progress in ordinary checkpoint")
    validate_checkpoint_shards(directory, metadata, allow_relocated_sft=sft)
    state = {"app": {"progress": {"step": -1}}}
    encoded = "app.optimizer_codec" in metadata.state_dict_metadata
    if encoded:
        state["app"]["optimizer_codec"] = b""
    load(state, storage_reader=reader, no_dist=True)
    if encoded and json.loads(state["app"]["optimizer_codec"]).get("schema_version") != 1:
        raise ValueError("Unsupported ordinary optimizer checkpoint encoding")
    committed_inventory = read_committed_owner_inventory(reader, metadata) if trainer is not None else None
    if trainer is not None and (encoded or committed_inventory is not None or (directory / OWNER_FILE).exists()):
        if encoded and trainer.model.optim_cpu_offload and not trainer.ckpt.skip_optimizer:
            raise ValueError("Managed optimizer checkpoint codec requires parameter-resident optimizer state")
        validate_portable_owner_file(
            directory,
            reader,
            metadata,
            expected_inventory=configured_owner_inventory(trainer.loss),
            committed_inventory=committed_inventory,
        )
    cursor = state["app"]["progress"]["step"]
    if type(cursor) is not int or cursor != step:
        raise ValueError(f"Trainer progress {cursor!r} disagrees with checkpoint step {step}")


def _pending_rewind(root: Path, orchestrator: OrchestratorConfig | None, value: bool):
    from prime_rl.utils.elastic_execution.storage import read_json

    marker = get_ckpt_dir(root) / (".fixed-value-rewind.json" if value else ".fixed-policy-rewind.json")
    if not marker.exists():
        return marker, None
    record = read_json(marker)
    orch_root = str(orchestrator.output_dir.resolve()) if orchestrator is not None else None
    if (
        record.get("orchestrator_root") != orch_root
        or type(record.get("cutoff")) is not int
        or record["cutoff"] < -1
        or UUID(record["archive"]).hex != record["archive"]
    ):
        raise ValueError(f"Invalid or differently configured pending fixed rewind at {marker}")
    return marker, record


def _archive_after(root: Path, cutoff: int, *, orchestrator: OrchestratorConfig | None = None, value: bool = False):
    """Retire superseded role files. Keep the selection bound durable across a crash between renames."""
    from prime_rl.utils.elastic_execution.storage import _mkdirs, atomic_json, fsync_directory

    marker, pending = _pending_rewind(root, orchestrator, value)
    sources = [(get_ckpt_dir(root), ("trainer", "STABLE") if value else ("trainer",))]
    if orchestrator is not None:
        sources.append((get_ckpt_dir(orchestrator.output_dir), ("orchestrator", "weight", "STABLE")))
    if not value:
        # The trainer also exposes portable HF snapshots independently of the live policy broadcast.
        sources.append((get_weights_dir(root), ("",)))
    cutoff = min(cutoff, pending["cutoff"]) if pending else cutoff
    moves = []
    for directory, roles in sources:
        for step in get_all_ckpt_steps(directory):
            if step > cutoff:
                for role in roles:
                    source = get_step_path(directory, step) / role
                    if source.exists() or source.is_symlink():
                        moves.append((source, directory))
    if moves:
        archive = pending["archive"] if pending else uuid4().hex
        guard_unmanaged_paths(marker)
        guard_unmanaged_paths(*(path for path, _ in moves), recursive=True)
        atomic_json(
            marker,
            {
                "cutoff": cutoff,
                "archive": archive,
                "orchestrator_root": str(orchestrator.output_dir.resolve()) if orchestrator is not None else None,
            },
        )
        for source, directory in moves:
            # Rename only role-owned entries on their existing filesystem. Unrelated files stay put.
            target = directory / "fixed-history" / archive / source.relative_to(directory)
            guard_unmanaged_paths(target)
            _mkdirs(target.parent)
            if target.exists():
                raise FileExistsError(f"Conflicting fixed checkpoint archive at {target}")
            source.rename(target)
            fsync_directory(target.parent)
            fsync_directory(source.parent)
            if source.parent == directory:
                continue  # a complete portable weights directory was renamed
            try:
                source.parent.rmdir()
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
            else:
                fsync_directory(directory)
        get_logger().info(f"Archived superseded checkpoints after step {cutoff} in fixed-history/{archive}")
    if marker.exists():
        marker.unlink()
        fsync_directory(marker.parent)


def _check_orchestrator_state(config: OrchestratorConfig, step: int, *, wait_for_weights: bool) -> None:
    from prime_rl.orchestrator.ckpt import load_progress
    from prime_rl.orchestrator.types import Progress

    progress = Progress(step=-1)
    directory = get_step_path(get_ckpt_dir(config.output_dir), step) / "orchestrator"
    states = load_progress(directory, progress, skip_progress=False)
    # Interval saves carry the next shipment cursor; final saves carry the last shipment.
    if type(progress.step) is not int or progress.step not in (step, step + 1) or not isinstance(states, dict):
        raise ValueError("Invalid orchestrator progress or algorithm state")
    if config.weight_broadcast.type != "nccl":
        from prime_rl.orchestrator.utils import get_weight_dir

        timeout = config.ckpt.wait_for_weights_timeout if wait_for_weights else None
        get_weight_dir(config.output_dir, step, wait_timeout=timeout, adapter=config.model.lora is not None)


def validate_standalone_resume_target(config: TrainerConfig | OrchestratorConfig, step: int | None) -> None:
    """A step directory alone cannot establish that this role reached its training target."""
    if step is None or config.max_steps is None or step < config.max_steps:
        return
    from torch.distributed.checkpoint import CheckpointException

    try:
        if isinstance(config, OrchestratorConfig):
            _check_orchestrator_state(config, step, wait_for_weights=False)
        else:
            root = config.ckpt.output_dir or config.output_dir
            _check_training_state(get_step_path(get_ckpt_dir(root), step) / "trainer", step, trainer=config)
    except (Exception, CheckpointException) as error:
        raise ValueError(
            f"Cannot verify terminal checkpoint step {step}: {error}. "
            "Use the combined fixed RL launcher to select a complete cut and archive newer output."
        ) from error
    validate_fixed_resume_target(step, config.max_steps)


def _resolve_step(
    root: Path,
    selector: int,
    *,
    orchestrator: OrchestratorConfig | None = None,
    value: bool = False,
    trainer: TrainerConfig | None = None,
    require_dataloader: bool = False,
    sft: bool = False,
) -> int | None:
    from torch.distributed.checkpoint import CheckpointException

    checkpoints = get_ckpt_dir(root)
    marker, pending = _pending_rewind(root, orchestrator, value)
    if selector == -1:
        steps = set(get_all_ckpt_steps(checkpoints))
        if orchestrator is not None:
            steps.update(get_all_ckpt_steps(get_ckpt_dir(orchestrator.output_dir)))
        if (not steps and not pending) or (pending and pending["cutoff"] == -1):
            get_logger().info(f"No checkpoints in {checkpoints}. Starting from scratch.")
            return None
        candidates = sorted((step for step in steps if not pending or step <= pending["cutoff"]), reverse=True)
    else:
        if pending and selector > pending["cutoff"]:
            raise ValueError(f"Checkpoint step {selector} was superseded by the pending rewind at {marker}")
        candidates = [selector]

    for step in candidates:
        directory = get_step_path(checkpoints, step)
        try:
            if value and not (directory / "STABLE").is_file():
                raise ValueError("Missing value checkpoint STABLE marker")
            if require_dataloader and not (directory / "trainer" / "dataloader" / "rank_0.pt").is_file():
                raise ValueError("Missing SFT dataloader checkpoint for rank zero")
            _check_training_state(directory / "trainer", step, trainer=trainer, sft=sft)
            if orchestrator is not None:
                _check_orchestrator_state(orchestrator, step, wait_for_weights=selector != -1)
            return step
        except (
            FileNotFoundError,
            EOFError,
            UnpicklingError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            RuntimeError,
            CheckpointException,
        ) as error:
            if selector != -1:
                raise ValueError(f"Cannot resume fixed checkpoint {directory}: {error}") from error
            get_logger().warning(f"Skipping incomplete fixed checkpoint {directory}: {error}")
    raise ValueError(f"No complete fixed checkpoint found in {checkpoints}")


def _policy_orchestrator(config: RLConfig) -> OrchestratorConfig | None:
    if config.deployment.type == "single_node" or config.deployment.total_infer_nodes > 0:
        return config.orchestrator
    return None


def bind_fixed_resume(config: RLConfig) -> int | None:
    """Freeze all ordinary single-run selectors before cleanup, config serialization and process startup."""
    from prime_rl.configs.head_resume import use_fresh_head_defaults
    from prime_rl.trainer.rl.head_checkpoint import bind_fixed_head

    trainer = config.trainer
    critic = config.value_function
    guard_unmanaged_paths(
        trainer.output_dir,
        trainer.ckpt.output_dir if trainer.ckpt else None,
        config.orchestrator.output_dir,
        critic.output_dir if critic is not None else None,
    )
    if trainer.ckpt is not None and critic is not None and critic.ckpt is not None:
        policy_sources = [trainer.ckpt.output_dir or trainer.output_dir]
        if _policy_orchestrator(config) is not None:
            policy_sources.append(config.orchestrator.output_dir)
        if get_ckpt_dir(critic.output_dir).resolve() in {get_ckpt_dir(source).resolve() for source in policy_sources}:
            raise ValueError("Value checkpoints need storage separate from the policy trainer and orchestrator")
    value_checkpoint = critic.ckpt if critic is not None else None
    value_requested = value_checkpoint is not None and value_checkpoint.resume_step is not None
    version = _resolve_step(critic.output_dir, value_checkpoint.resume_step, value=True) if value_requested else None
    if version is not None and critic.model is not None:
        from prime_rl.trainer.gradient_checkpoint import check_checkpoint_gradient_clipping

        value_path = get_step_path(get_ckpt_dir(critic.output_dir), version) / "trainer"
        check_checkpoint_gradient_clipping(value_path, critic.model.ep_comm_backend, critic.optim.max_norm)
    if trainer.ckpt is not None and trainer.ckpt.resume_step is not None:
        step = _resolve_step(
            trainer.ckpt.output_dir or trainer.output_dir,
            trainer.ckpt.resume_step,
            orchestrator=_policy_orchestrator(config),
            trainer=trainer,
        )
        validate_fixed_resume_target(step, trainer.max_steps)
        if step is None:
            use_fresh_head_defaults(config)
        for ckpt in (config.ckpt, trainer.ckpt, config.orchestrator.ckpt):
            if ckpt is not None:
                ckpt.resume_step = step
    step = bind_fixed_head(config, trainer)

    if value_requested:
        value_checkpoint.resume_step = version
        config.orchestrator.value_function.ckpt.resume_step = version
    return step


def archive_superseded_checkpoints(config: RLConfig) -> None:
    """Run after preflight, before any child can write new checkpoints at the same step names."""
    ckpt = config.trainer.ckpt
    if ckpt is not None:
        _archive_after(
            ckpt.output_dir or config.trainer.output_dir,
            ckpt.resume_step if ckpt.resume_step is not None else -1,
            orchestrator=_policy_orchestrator(config),
        )
    value = config.value_function
    if value is not None and value.ckpt is not None:
        _archive_after(
            value.output_dir, value.ckpt.resume_step if value.ckpt.resume_step is not None else -1, value=True
        )
