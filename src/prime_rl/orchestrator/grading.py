"""Bind task-owned grading settings before an ordinary checkpoint continuation."""

import json
import tomllib
from pathlib import Path


def _tasks(config):
    for section in ("train", "eval"):
        group = getattr(config, section)
        for entry in group.env if group else ():
            taskset = entry.env.taskset
            task = getattr(taskset, "task", None)
            if (
                hasattr(task, "inherit_saved_grading")
                or hasattr(task, "require_grading_model")
                or hasattr(taskset, "validate_saved_dataset")
            ):
                yield section, entry, task


def require_grading_models(config):
    """Pin enabled task-owned graders before serializing a child or starting a worker."""
    for _, _, task in _tasks(config):
        require_model = getattr(task, "require_grading_model", None)
        if require_model is not None:
            require_model()


def bind_saved_grading(config, saved, *, normalize_saved=False):
    """Match the original environment by role and identity, independent of list order."""
    tasks = list(_tasks(config))
    if not tasks:
        return
    records = {}
    for section in ("train", "eval"):
        for entry in ((saved or {}).get(section) or {}).get("env", []):
            env = entry["env"]
            taskset = env["taskset"]
            records.setdefault((section, env.get("id", ""), taskset["id"]), {})[entry.get("name")] = taskset

    unmatched = []
    for section, entry, task in tasks:
        key = (section, entry.env.id, entry.env.taskset.id)
        prior = records.get(key, {})
        record = prior.pop(entry.resolved_name, None)
        if record is None and entry.resolved_name == entry.env_id:
            record = prior.pop(None, None)
        validate_dataset = getattr(entry.env.taskset, "validate_saved_dataset", None)
        if validate_dataset is not None:
            dataset_digest = validate_dataset(record)
            if normalize_saved and record is not None:
                record["dataset_sha256"] = dataset_digest
        bind_grading = getattr(task, "inherit_saved_grading", None)
        if bind_grading is None:
            continue
        if record is None:
            unmatched.append((bind_grading, key))
            continue
        restored = bind_grading(record.get("task", {}))
        if normalize_saved and "task" in record:
            record["task"] = restored
    for bind_grading, key in unmatched:
        if saved is None or records.get(key):  # A bare checkpoint or a renamed environment has no unambiguous match.
            bind_grading(None)
    require_grading_models(config)


def bind_fixed_grading(config, step, *, run_root=None):
    if step is None:
        return require_grading_models(config)
    if not any(_tasks(config)):
        return
    output = config.output_dir
    if step == -1:
        from prime_rl.utils.pathing import get_ckpt_dir, resolve_orchestrator_latest

        if resolve_orchestrator_latest(get_ckpt_dir(output)) is None:
            return require_grading_models(config)
    discovery = output / "control/orch.toml"
    if discovery.is_file():
        with discovery.open("rb") as stream:
            return bind_saved_grading(config, tomllib.load(stream))

    root = run_root or output.parent
    for path in (root / "configs/orchestrator.json", root / "configs/rl.json", root / "request.json"):
        if path.is_file() and (path.name != "request.json" or (root / "export-receipt.json").is_file()):
            raw = json.loads(path.read_bytes())
            saved = raw.get("orchestrator", raw)
            if saved.get("output_dir") and Path(saved["output_dir"]).resolve() == output.resolve():
                return bind_saved_grading(config, saved)
    bind_saved_grading(config, None)
