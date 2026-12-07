"""Discover independent observer journals from a native training configuration."""

import posixpath

DUEL_ENV, DUEL_TASKSET = "nemotron_duel_rl", "nemotron_duel_buckets"
NEMOTRON_ENVS = (DUEL_ENV, "nemotron_rl")
NEMOTRON_TASKSETS = (DUEL_TASKSET, "nemotron_rl", "nemotron_buckets")


def _get(node, *keys):
    for key in keys:
        node = node.get(key) if isinstance(node, dict) else None
    return node


def canon(value, what, inside=None):
    """Lexically canonical absolute POSIX path (no `..`), optionally strictly below `inside`."""
    if not isinstance(value, str) or value[:1] != "/" or ".." in value.split("/") or set(value) & set("\0\r\n"):
        raise ValueError(f"{what} must be an absolute POSIX path without '..': {value!r}")
    path = "/" + posixpath.normpath(value).lstrip("/")
    if inside is not None and not path.startswith(inside.rstrip("/") + "/"):
        raise ValueError(f"{what} must lie strictly inside {inside}: {path}")
    return path


def nemotron_tasks(orchestrator):
    """Yield the raw task configs in the native orchestrator's train and eval sections."""
    for section in ("train", "eval"):
        entries = _get(orchestrator, section, "env")
        for i, entry in enumerate(entries if isinstance(entries, list) else []):
            task, where = _get(entry, "env", "taskset", "task"), f"orchestrator.{section}.env[{i}].env.taskset.task"
            if _get(entry, "env", "id") in NEMOTRON_ENVS or _get(entry, "env", "taskset", "id") in NEMOTRON_TASKSETS:
                yield task, where


def _select(config, mount, field, mode_of, wanted):
    """Sorted canonical journals where each Nemotron train/eval task has the requested mode."""
    found = [
        (mode_of(task), _get(task, "journal_dir"), where + ".journal_dir")
        for task, where in nemotron_tasks(_get(config, "orchestrator"))
    ]
    if not any(mode == wanted for mode, _, _ in found):
        return []  # no observer requested: stale (even relative) journal_dir values are not ours to judge
    modes = {}
    for mode, journal, where in found:
        if journal is not None or mode == wanted:
            modes.setdefault(canon(journal, where, mount), set()).add(mode)
    for journal, seen in modes.items():
        if wanted in seen and len(seen) > 1:
            raise ValueError(f"Conflicting {field} values share journal {journal}: {sorted(map(str, seen))}")
        if any(o.startswith(journal + "/") and wanted in seen | s for o, s in modes.items()):
            raise ValueError(f"Nested journals alias each other under {journal}")
    return sorted(j for j, seen in modes.items() if seen == {wanted})


def journals(config, mount=None):
    """Sorted canonical `journal_dir`s of Batch-only Nemotron train/eval producers."""
    return _select(config, mount, "sol_mode", lambda task: _get(task, "sol_mode"), "batch_only")


def secondary_journals(config, mount=None):
    """Sorted canonical journals where Sol-reward arrivals also get an independent Qwen grade."""

    def mode(task):
        p = _get(task, "sol_reward_probability")
        online = p > 0 if p is not None else _get(task, "reward_judge") == "sol"
        return _get(task, "secondary_judge") == "qwen" and online

    return _select(config, mount, "secondary_judge", mode, True)
