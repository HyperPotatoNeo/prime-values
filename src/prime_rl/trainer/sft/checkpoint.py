"""Select the SFT checkpoint source before writing into the destination."""

from prime_rl.utils.pathing import (
    get_all_ckpt_steps,
    get_ckpt_dir,
    get_step_path,
    get_weights_dir,
    guard_unmanaged_paths,
)


def preflight_sft_destination(config, *, selected_step=None):
    """Check destination ownership using directory entries only. Repeat after source validation before any archive."""
    from prime_rl.trainer.rl.fixed_checkpoint import _pending_rewind

    ckpt = config.ckpt
    if ckpt is None:
        return None, -1
    destination = ckpt.output_dir or config.output_dir
    source = ckpt.resume_from or destination
    guard_unmanaged_paths(source, destination)
    marker, pending = _pending_rewind(destination, None, False)
    if ckpt.resume_step is None:
        if pending:
            raise ValueError(f"SFT has an unfinished checkpoint rewind at {marker}. Resume the latest cut to finish it")
        return None, -1
    fork = source.resolve() != destination.resolve()
    if fork and pending:
        raise ValueError(f"SFT fork destination has an unfinished checkpoint rewind at {marker}")
    checkpoints = get_ckpt_dir(destination)
    weights = get_weights_dir(destination)
    trainer_history = get_all_ckpt_steps(checkpoints)
    weight_history = get_all_ckpt_steps(weights)
    latest = -1
    for directory, history in ((checkpoints, trainer_history), (weights, weight_history)):
        if not history:
            continue
        latest = max(latest, history[-1])
        if fork:
            raise ValueError(
                f"Existing SFT history at {directory} would overlap this fork. To continue the destination, "
                "remove ckpt.resume_from, set ckpt.resume_step=-1, and disable any one-time resets. "
                "To fork again, choose an empty destination."
            )
        if ckpt.resume_step != -1 and history[-1] > ckpt.resume_step:
            raise ValueError(
                f"Existing SFT history at {directory} would overlap this restart. Use ckpt.resume_from and an empty destination"
            )
    if not pending and not trainer_history and weight_history:
        raise ValueError("SFT found weight exports but no resumable trainer checkpoint. Choose a fresh destination")
    if selected_step is None:
        if ckpt.resume_step != -1:
            selected_step = ckpt.resume_step
            trainer = get_step_path(get_ckpt_dir(source), selected_step) / "trainer"
            if not (trainer / ".metadata").is_file():
                raise ValueError(f"Cannot resume SFT checkpoint without DCP metadata at {trainer}")
        elif ckpt.resume_from is not None and not get_all_ckpt_steps(get_ckpt_dir(source)):
            raise FileNotFoundError(f"No SFT checkpoints found at explicit source {get_ckpt_dir(source)}")
    if ckpt.skip_progress and not fork and (selected_step is not None or (trainer_history and not pending)):
        raise ValueError("Resetting SFT progress needs ckpt.resume_from and a distinct, empty checkpoint destination")
    if (
        selected_step is not None
        and not ckpt.skip_progress
        and config.max_steps is not None
        and selected_step >= config.max_steps
    ):
        raise ValueError(f"Checkpoint step {selected_step} already reaches max_steps={config.max_steps}")
    return pending, latest


def resolve_sft_checkpoint(config, *, archive_incomplete=False):
    from prime_rl.trainer.gradient_checkpoint import check_checkpoint_gradient_clipping
    from prime_rl.trainer.rl.fixed_checkpoint import _archive_after, _resolve_step

    ckpt = config.ckpt
    if ckpt is None or ckpt.resume_step is None:
        preflight_sft_destination(config)
        return None, None
    destination = ckpt.output_dir or config.output_dir
    source = ckpt.resume_from or destination
    guard_unmanaged_paths(source, destination)
    step = _resolve_step(source, ckpt.resume_step, sft=True, require_dataloader=not ckpt.skip_dataloader)
    pending, latest = preflight_sft_destination(config, selected_step=step)
    if step is None:
        if ckpt.resume_from is not None:
            raise FileNotFoundError(f"No SFT checkpoints found at explicit source {get_ckpt_dir(source)}")
        if pending and archive_incomplete:
            _archive_after(destination, -1)
        return None, None
    path = get_step_path(get_ckpt_dir(source), step) / "trainer"
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint not found at {path}")
    check_checkpoint_gradient_clipping(path, config.model.ep_comm_backend, config.optim.max_norm)
    if (latest > step or pending) and archive_incomplete:
        _archive_after(destination, step)
    return step, path


def distributed_sft_checkpoint(config):
    """Select once on rank zero, outside timed collectives while verifying a possibly relocated checkpoint."""
    import torch.distributed as dist

    from prime_rl.trainer.world import wait_for_rank_zero_io

    if dist.get_world_size() == 1:
        return resolve_sft_checkpoint(config, archive_incomplete=True)

    master = dist.get_rank() == 0
    waiting = config.ckpt is not None and config.ckpt.resume_step is not None
    checkpoint = [None]
    with wait_for_rank_zero_io(
        "sft-checkpoint", enabled=waiting, poll_interval=min(1.0, config.dist_timeout_seconds / 4)
    ):
        if master:
            try:
                checkpoint[0] = resolve_sft_checkpoint(config, archive_incomplete=True)
            except Exception as error:
                checkpoint[0] = f"{type(error).__name__}: {error}"
    dist.broadcast_object_list(checkpoint, src=0)
    if isinstance(checkpoint[0], str):
        raise ValueError(checkpoint[0])
    return checkpoint[0]


def restart_sft_scheduler(optimizer, config, checkpoint_step):
    from prime_rl.trainer.scheduler import setup_scheduler

    steps = config.max_steps
    if steps is not None and not config.ckpt.skip_progress:
        steps -= checkpoint_step
    if steps is not None:
        phases = getattr(config.scheduler, "warmup_steps", 0) + getattr(config.scheduler, "decay_steps", 0)
        if phases > steps:
            raise ValueError(
                f"Restarted SFT scheduler requests {phases} warmup and decay steps but only {steps} updates remain"
            )
    # Loading the optimizer also restores its last and initial learning rates.
    for group in optimizer.param_groups:
        group["lr"] = config.optim.lr
        group.pop("initial_lr", None)
    return setup_scheduler(optimizer, config.scheduler, steps, config.optim.lr)


def validate_retained_sft_scheduler(scheduler, max_steps):
    """A new progress origin may continue through the remaining saved cosine decay, never cycle up."""
    from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR

    last = scheduler._schedulers[-1] if isinstance(scheduler, SequentialLR) else scheduler
    if isinstance(last, CosineAnnealingLR):
        start = scheduler._milestones[-1] if isinstance(scheduler, SequentialLR) else 0
        remaining = start + last.T_max - scheduler.last_epoch
        if max_steps is None or max_steps > remaining:
            raise ValueError(
                f"The restored cosine schedule has {remaining} updates left. Set ckpt.skip_scheduler=true for the new SFT progress origin or reduce max_steps"
            )
