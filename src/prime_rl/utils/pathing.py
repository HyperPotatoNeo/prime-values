import asyncio
import fcntl
import hashlib
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from prime_rl.utils.logger import get_logger

ELASTIC_ROOT_MARKER = ".prime-values-elastic.json"
DISCOVERY_ERROR_PREFIX = "# orch.toml sha256="


def discovery_error_header(discovery: bytes) -> str:
    return f"{DISCOVERY_ERROR_PREFIX}{hashlib.sha256(discovery).hexdigest()}"


def guard_unmanaged_paths(*paths: Path | None, recursive: bool = False) -> None:
    """Protect owned elastic artifacts before ordinary launcher writes/cleanup.

    This small filesystem guard deliberately has no elastic-runtime dependency.
    An ordinary run cannot reuse an elastic root, including through a symlink.
    """
    for value in paths:
        if value is None:
            continue
        path = Path(value).resolve()
        for parent in (path, *path.parents):
            marker = parent / ELASTIC_ROOT_MARKER
            if marker.exists() or marker.is_symlink():
                raise ValueError(
                    f"Managed elastic namespace {parent}: use its receipt controls or export-fixed into a new root"
                )
        if recursive and path.is_dir():
            pending = [path]
            while pending:
                directory = pending.pop()
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.name == ELASTIC_ROOT_MARKER:
                            raise ValueError(f"Managed elastic namespace {directory}: recursive cleanup is forbidden")
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(Path(entry.path))


def get_log_dir(output_dir: Path) -> Path:
    return output_dir / "logs"


def format_log_message(
    log_dir: Path,
    trainer: bool = False,
    orchestrator: bool = False,
    inference: bool = False,
    job_log: bool = False,
    train_env_names: list[str] | None = None,
    eval_env_names: list[str] | None = None,
    num_train_nodes: int = 1,
    num_infer_nodes: int = 0,
) -> str:
    """Format a log message showing where to find all log files."""
    col = 18
    i1 = " " * 2
    i2 = " " * 3
    i3 = " " * 4
    max_name = col - 4

    log_lines: list[str] = []
    if job_log:
        log_lines.append(f"{i1}{'Job:':<{col}}tail -F {log_dir.parent}/job_*.log")
    if trainer:
        log_lines.append(f"{i1}{'Trainer:':<{col}}tail -F {log_dir}/trainer.log")
        if num_train_nodes > 1:
            log_lines.append(f"{i2}{'All nodes:':<{col - 1}}tail -F {log_dir}/trainer/node_*.log")
        log_lines.append(f"{i2}{'All ranks:':<{col - 1}}tail -F {log_dir}/trainer/torchrun/*/*/*/*.log")
    if orchestrator:
        log_lines.append(f"{i1}{'Orchestrator:':<{col}}tail -F {log_dir}/orchestrator.log")
    if inference:
        log_lines.append(f"{i1}{'Inference:':<{col}}tail -F {log_dir}/inference.log")
        if num_infer_nodes > 1:
            log_lines.append(f"{i2}{'All nodes:':<{col - 1}}tail -F {log_dir}/inference/node_*.log")
    if train_env_names:
        env_log_dir = log_dir / "envs"
        log_lines.append(f"{i1}{'Envs:':<{col}}tail -F {env_log_dir}/*/*.log")
        log_lines.append(f"{i2}{'Train:':<{col - 1}}tail -F {env_log_dir}/train/*.log")
        for name in train_env_names:
            short = name if len(name) <= max_name else name[: max_name - 3] + "..."
            log_lines.append(f"{i3}{f'{short}:':<{col - 2}}tail -F {env_log_dir}/train/{name}.log")
        if eval_env_names:
            log_lines.append(f"{i2}{'Eval:':<{col - 1}}tail -F {env_log_dir}/eval/*.log")
            for name in eval_env_names:
                short = name if len(name) <= max_name else name[: max_name - 3] + "..."
                log_lines.append(f"{i3}{f'{short}:':<{col - 2}}tail -F {env_log_dir}/eval/{name}.log")
    return "Logs:\n" + "\n".join(log_lines)


def get_config_dir(output_dir: Path) -> Path:
    return output_dir / "configs"


def get_ckpt_dir(output_dir: Path) -> Path:
    return output_dir / "checkpoints"


def get_weights_dir(output_dir: Path) -> Path:
    return output_dir / "weights"


def get_rollout_dir(output_dir: Path) -> Path:
    return output_dir / "rollouts"


def get_eval_dir(output_dir: Path) -> Path:
    return output_dir / "evals"


def get_broadcast_dir(output_dir: Path) -> Path:
    return output_dir / "broadcasts"


def get_step_path(path: Path, step: int) -> Path:
    return path / f"step_{step}"


def get_all_ckpt_steps(ckpt_dir: Path) -> list[int]:
    """Gets all checkpoint steps from the checkpoint directory, sorted in ascending order."""
    steps = []
    try:
        entries = os.scandir(ckpt_dir)
    except FileNotFoundError:
        return steps
    with entries:
        for entry in entries:
            if not entry.name.startswith("step_"):
                continue
            suffix = entry.name.removeprefix("step_")
            if suffix.isascii() and suffix.isdecimal() and str(int(suffix)) == suffix and entry.is_dir():
                steps.append(int(suffix))
    return sorted(steps)


def get_stable_ckpt_steps(ckpt_dir: Path) -> list[int]:
    """Gets checkpoint steps that have STABLE file, sorted in ascending order."""
    steps = get_all_ckpt_steps(ckpt_dir)
    return [s for s in steps if (ckpt_dir / f"step_{s}" / "STABLE").exists()]


@contextmanager
def adapter_checkpoint_lock(run_dir: Path, *, create: bool = False, read_only: bool = False, timeout: float | None = 0):
    """Lock the run's checkpoint attempt across registration, publication and repair.

    The inode stays in place across attempts. Its contents are the registered
    orchestrator ID. The two publishers share the lock, while registration,
    admission and retirement take it exclusively.
    """
    lock = run_dir / ".checkpoint-attempt"
    try:
        flags = os.O_RDONLY if read_only else os.O_RDWR
        stream = os.fdopen(os.open(lock, flags | (os.O_CREAT if create else 0), 0o666), "rb" if read_only else "r+b")
    except FileNotFoundError:
        if create:
            raise
        yield None
        return
    with stream:
        mode = fcntl.LOCK_SH if read_only else fcntl.LOCK_EX
        if timeout is None:
            fcntl.flock(stream, mode)
            yield stream
            return
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(stream, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError as error:
                if time.monotonic() >= deadline:
                    if timeout:
                        raise TimeoutError(f"Timed out acquiring the adapter checkpoint lock at {run_dir}") from error
                    raise
                time.sleep(0.05)
        yield stream


def open_adapter_lease(run_dir: Path, *, orchestrator: bool = False):
    """One lifetime lease per role. Acquisition and liveness checks run under the attempt lock."""
    name = ".adapter-orchestrator" if orchestrator else ".adapter-rank-checkpoints"
    stream = (run_dir / name).open("a+b")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def require_live_adapter_orchestrator(run_dir: Path) -> None:
    try:
        lease = open_adapter_lease(run_dir, orchestrator=True)
    except BlockingIOError:
        return
    lease.close()
    raise BlockingIOError(f"Waiting for a live shared orchestrator at {run_dir}")


def write_shared_checkpoint_file(path: Path, data: bytes) -> None:
    """Publish a small shared run file with the creating process's normal umask and ACLs."""
    from prime_rl.utils.elastic_execution.storage import fsync_directory

    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        fsync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def check_checkpoint_attempt(lock, expected: str | None) -> None:
    if lock is None or expected is None:
        raise BlockingIOError("Shared checkpoint registration is missing")
    lock.seek(0)
    if lock.read(33) != expected.encode():
        raise BlockingIOError("Checkpoint attempt was superseded by another orchestrator")


def get_committed_adapter_steps(root: Path) -> list[int]:
    # Older trainers wrote STABLE before checking that the orchestrator had
    # finished its half. A trainer-only marker cannot bind either owner's resume.
    return [s for s in get_stable_ckpt_steps(root) if (get_step_path(root, s) / "orchestrator/progress.pt").is_file()]


def archive_adapter_trainer_files(directory: Path, archive: str) -> None:
    """Retire the trainer half under the adapter lock, preserving live orchestrator writes."""
    from prime_rl.utils.elastic_execution.storage import _mkdirs, fsync_directory

    for role in ("STABLE", "trainer", "weight"):
        source = directory / role
        if source.exists() or source.is_symlink():
            target = directory.parent / "fixed-history" / archive / directory.name / role
            guard_unmanaged_paths(source, target, recursive=True)
            _mkdirs(target.parent)
            source.rename(target)
            fsync_directory(target.parent)
            fsync_directory(directory)


def archive_pending_adapter_writes(root: Path, step: int | None) -> None:
    archive = uuid4().hex
    for n in get_all_ckpt_steps(root):
        if step is None or n > step:
            archive_adapter_trainer_files(get_step_path(root, n), archive)


def select_adapter_checkpoint(run_dir: Path, selector: int, world_size: int) -> int | None:
    """Read a stable cut for launcher preflight without claiming or changing any writer state."""
    with adapter_checkpoint_lock(run_dir, read_only=True):
        root = get_ckpt_dir(run_dir)
        return adapter_resume_step(root, get_committed_adapter_steps(root), selector, world_size)


def adapter_resume_step(root: Path, stable: list[int], selector: int, world_size: int | None = None) -> int | None:
    if selector == -1:
        if not stable:
            return None
        step = stable[-1]
    elif selector not in stable:
        raise ValueError(f"Multi-run checkpoint step {selector} has no completed STABLE cut with orchestrator progress")
    else:
        step = selector
    if stable[-1] > step:
        raise ValueError(
            f"Multi-run checkpoint history extends past step {step}; resume the latest cut or fork the selected cut into a new run directory"
        )
    if world_size is not None:
        directory = get_step_path(root, step) / "trainer"
        files = {p.name for p in directory.glob("rank_*.pt") if p.is_file()}
        if files != {f"rank_{rank}.pt" for rank in range(world_size)}:
            raise ValueError(
                f"Multi-run checkpoint step {step} needs one saved rank file per trainer rank ({world_size})"
            )
    return step


def validate_fixed_resume_target(completed_step: int | None, max_steps: int | None) -> None:
    """A fixed producer and learner resume at the update after the selected cut."""
    if completed_step is not None and max_steps is not None and completed_step >= max_steps:
        raise ValueError(f"Checkpoint step {completed_step} already reaches max_steps={max_steps}")


def resolve_latest_ckpt_step(ckpt_dir: Path) -> int | None:
    """Gets the latest checkpoint step from the checkpoint directory. Returns None if no checkpoints are found."""
    steps = get_all_ckpt_steps(ckpt_dir)
    if len(steps) == 0:
        logger = get_logger()
        logger.warning(f"No checkpoints found in {ckpt_dir}. Starting from scratch.")
        return None
    latest_step = steps[-1]
    logger = get_logger()
    logger.info(f"Found latest checkpoint in {ckpt_dir}: {latest_step}")
    return latest_step


def has_adapter_checkpoint_layout(ckpt_dir: Path) -> bool:
    return (ckpt_dir.parent / ".adapter-rank-checkpoints").is_file() or any(
        any((get_step_path(ckpt_dir, step) / "trainer").glob("rank_*.pt")) for step in get_all_ckpt_steps(ckpt_dir)
    )


def resolve_orchestrator_latest(ckpt_dir: Path) -> int | None:
    """Run-local LoRA rank files and orchestrator progress commit at STABLE."""
    if has_adapter_checkpoint_layout(ckpt_dir):
        with adapter_checkpoint_lock(ckpt_dir.parent, read_only=True):
            return max(get_committed_adapter_steps(ckpt_dir), default=None)
    return resolve_latest_ckpt_step(ckpt_dir)


def has_checkpoints(output_dir: Path) -> bool:
    """Check if the output directory contains any checkpoints."""
    ckpt_dir = get_ckpt_dir(output_dir)
    return ckpt_dir.exists() and any(ckpt_dir.iterdir())


def prepare_dry_run_output_dir(output_dir: Path) -> Path:
    """Reserve a directory for preview artifacts without modifying an existing run."""
    guard_unmanaged_paths(output_dir)
    if not output_dir.exists() or (output_dir.is_dir() and not any(output_dir.iterdir())):
        try:
            get_config_dir(output_dir).mkdir(parents=True)
        except FileExistsError:
            # A concurrent preview can reserve the config directory first.
            pass
        else:
            return output_dir
    target = output_dir.resolve()
    if target == target.parent:
        raise ValueError(f"Cannot create a sibling dry-run directory for {output_dir}")
    preview_dir = Path(mkdtemp(prefix="proximax-dry-run-", dir=target.parent))
    get_logger().info(f"Writing dry-run files to {preview_dir}. Configured runtime output is {output_dir}.")
    return preview_dir


def validate_output_dir(
    output_dir: Path, *, resuming: bool, clean: bool, ckpt_output_dir: Path | None = None, dry_run: bool = False
) -> None:
    """Validate the output directory before training starts.

    Raises if the directory contains checkpoints from a previous run, unless
    explicitly resuming or opting into cleaning. Other artifacts (logs,
    rollouts, configs) are fine and don't trigger the error.

    When ckpt_output_dir is set, checkpoints live there instead of under
    output_dir, so the guard and clean logic check both locations.
    Dry runs report checkpoint collisions without scanning for or deleting
    artifacts that an explicit cleanup would remove.
    """
    dirs_to_check = [output_dir]
    if ckpt_output_dir is not None and ckpt_output_dir != output_dir:
        dirs_to_check.append(ckpt_output_dir)

    guard_unmanaged_paths(*dirs_to_check, recursive=clean and not (resuming or dry_run))
    if resuming or (clean and dry_run):
        return
    if clean:
        logger = get_logger()
        for d in dirs_to_check:
            if d.exists():
                logger.warning(f"Cleaning existing directory: {d}")
                shutil.rmtree(d)
        return
    for d in dirs_to_check:
        if has_checkpoints(d):
            message = (
                f"Directory '{d}' already contains checkpoints from a previous run. "
                f"To resume the latest step of the previous run, set ckpt.resume_step=-1 or --ckpt.resume-step -1 via CLI. "
                f"To delete the existing directory and start fresh, set clean_output_dir=true or --clean-output-dir via CLI. "
                f"Otherwise use a unique output_dir for this experiment."
            )
            if dry_run:
                get_logger().warning(f"A training launch with this configuration would stop. {message}")
                return
            raise FileExistsError(message)


def clean_future_steps(output_dir: Path, resume_step: int, *, orchestrator_output_dir: Path | None = None) -> None:
    """Remove stale rollouts and broadcasts past ``resume_step``.

    Pass ``resume_step=-1`` to wipe every step directory (fresh runs).
    """
    run_dir = orchestrator_output_dir or output_dir / "run_default"
    clean_exchange_steps(
        (get_rollout_dir(output_dir), get_rollout_dir(run_dir), get_broadcast_dir(run_dir)), resume_step
    )


def clean_exchange_steps(directories: tuple[Path, ...], resume_step: int) -> None:
    """Retire fixed rollout or broadcast steps above their owner's selected cursor."""
    guard_unmanaged_paths(*directories)
    pending = [
        (directory, [step for step in get_all_ckpt_steps(directory) if step > resume_step])
        for directory in dict.fromkeys(directories)
    ]
    guard_unmanaged_paths(
        *(get_step_path(directory, step) for directory, steps in pending for step in steps), recursive=True
    )
    for directory, steps_to_delete in pending:
        if not steps_to_delete:
            continue
        get_logger().info(
            f"Deleting {len(steps_to_delete)} step directories in {directory} ({','.join(map(str, steps_to_delete))})"
        )
        for step in steps_to_delete:
            shutil.rmtree(get_step_path(directory, step))


def path_exists_fresh(path: Path) -> bool:
    """Refresh missing producer paths without waiting for NFS negative-cache expiry.

    Existing files keep the stat fast path. Refresh missing ancestors first:
    a producer may publish atomically into a newly created step directory.
    """
    if path.exists():
        return True
    parent = path.parent
    if parent == path:
        return False
    if not parent.exists() and not path_exists_fresh(parent):
        return False
    try:
        os.listdir(parent)
    except FileNotFoundError:
        return False
    return path.exists()


def sync_wait_for_path(path: Path, interval: float = 1, log_interval: float = 10, timeout: float | None = None) -> None:
    """Block until ``path`` exists, using a fresh NFS lookup on every poll.

    ``timeout=None`` keeps the historic wait-forever behaviour. With a timeout the path is
    always checked at least once, and ``TimeoutError`` is raised once ``timeout`` monotonic
    seconds have elapsed (overshoot is at most one ``interval``).
    """
    logger = get_logger()
    start = time.monotonic()
    last_log = start
    logger.debug(f"Waiting for path `{path}`")
    while True:
        if path_exists_fresh(path):
            logger.debug(f"Found path `{path}`")
            return
        now = time.monotonic()
        if timeout is not None and now - start >= timeout:
            raise TimeoutError(f"Path `{path}` did not appear within {timeout}s")
        if now - last_log >= log_interval:  # monotonic: float intervals such as 0.1 still log
            logger.debug(f"Waiting for path `{path}` for {now - start:.0f} seconds")
            last_log = now
        time.sleep(interval)


async def wait_for_path(path: Path, interval: int = 1, log_interval: int = 10) -> None:
    logger = get_logger()
    wait_time = 0
    logger.debug(f"Waiting for path `{path}`")
    while True:
        if path_exists_fresh(path):
            logger.debug(f"Found path `{path}`")
            break
        if wait_time % log_interval == 0 and wait_time > 0:  # Every log_interval seconds
            logger.debug(f"Waiting for path `{path}` for {wait_time} seconds")
        await asyncio.sleep(interval)
        wait_time += interval
