"""Vocabulary-head provenance for ordinary RL checkpoints and launcher records."""

import json
from pathlib import Path

from prime_rl.configs.head_resume import (
    HEAD_BACKEND_FIELD,
    bind_checkpoint_heads,
    saved_head_backends,
    use_fresh_head_defaults,
)
from prime_rl.trainer.checkpoint_owners import HEAD_BACKEND_PATH
from prime_rl.trainer.gradient_checkpoint import check_checkpoint_gradient_clipping
from prime_rl.trainer.rl.fixed_checkpoint import validate_standalone_resume_target
from prime_rl.utils.pathing import get_ckpt_dir, get_step_path, resolve_latest_ckpt_step


def fixed_checkpoint_heads(run_root: Path, checkpoint_root: Path):
    """Read an ordinary launcher's modes only when its saved trainer owns the selected storage root."""
    config_root = run_root / "configs"
    full = config_root / "rl.json"
    trainer_path = config_root / "trainer.json"
    path = full if full.is_file() else trainer_path
    if not path.is_file():
        return None
    try:
        config = json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError):
        if run_root == checkpoint_root:
            raise
        return None  # The destination has no readable record associating it with this cut.
    request = config if path == full else {"trainer": config}
    trainer = request.get("trainer") if isinstance(request, dict) else None
    if not isinstance(trainer, dict) or (trainer.get("ckpt") is not None and not isinstance(trainer["ckpt"], dict)):
        return None
    configured_root = (trainer.get("ckpt") or {}).get("output_dir") or trainer.get("output_dir")
    if not isinstance(configured_root, str) or Path(configured_root).resolve() != checkpoint_root:
        return None
    if path == trainer_path:
        for key, filename in (("value_function", "value.json"), ("orchestrator", "orchestrator.json")):
            path = config_root / filename
            if path.is_file():
                request[key] = json.loads(path.read_bytes())
    return saved_head_backends(request)


def checkpoint_head(reader, metadata):
    """Load the optional ordinary configuration leaf from the committed DCP cut."""
    from torch.distributed.checkpoint import load

    # The ordinary loader also supports foreign planners without optional planner_data.
    if ".".join(HEAD_BACKEND_PATH) not in metadata.state_dict_metadata:
        return None
    template = {"training_config": {HEAD_BACKEND_FIELD: ""}}
    load(template, storage_reader=reader, no_dist=True)
    backend = template["training_config"][HEAD_BACKEND_FIELD]
    if backend not in ("torch", "auto"):
        raise ValueError(f"Invalid ordinary checkpoint {HEAD_BACKEND_FIELD}")
    return {"trainer": backend}


def bind_fixed_head(request, trainer) -> int | None:
    """Bind the source backend and return the exact ordinary step examined for the worker to restore."""
    ckpt = trainer.ckpt
    if ckpt is None or ckpt.resume_step is None:
        return
    checkpoint_root = (ckpt.output_dir or trainer.output_dir).resolve()
    checkpoints = get_ckpt_dir(checkpoint_root)
    step = resolve_latest_ckpt_step(checkpoints) if ckpt.resume_step == -1 else ckpt.resume_step
    if step is None:
        use_fresh_head_defaults(request)
        return
    validate_standalone_resume_target(trainer, step)
    path = get_step_path(checkpoints, step) / "trainer"
    if not (path / ".metadata").is_file():
        return step  # The ordinary loader reports a missing or incomplete explicit cut.
    from torch.distributed.checkpoint import FileSystemReader

    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    check_checkpoint_gradient_clipping(
        path, trainer.model.ep_comm_backend, trainer.optim.max_norm, reader=reader, metadata=metadata
    )
    record = checkpoint_head(reader, metadata)
    saved = fixed_checkpoint_heads(checkpoint_root, checkpoint_root)
    run_root = trainer.output_dir.resolve()
    if saved is None and run_root != checkpoint_root:
        # A separately stored checkpoint may have its only record in the original launcher output.
        # A different destination's config has no authority unless it positively names this storage root.
        saved = fixed_checkpoint_heads(run_root, checkpoint_root)
    if saved is None:
        # A bare cut proves policy settings only. Untagged historical cuts used torch.
        bind_checkpoint_heads({"trainer": trainer}, record or {})
    else:
        if record is not None and saved.get("trainer") != record["trainer"]:
            raise ValueError(f"Saved run configuration and selected checkpoint disagree on {HEAD_BACKEND_FIELD}")
        bind_checkpoint_heads(request, saved)
    return step
