"""Resolve only the transport envelope; the Linux native parser owns the schema."""

import hashlib
import tomllib
from pathlib import Path

from prime_rl.entrypoints.elastic import operation_key
from prime_rl.utils.elastic_execution.storage import decode_json

_BOOLEANS = {"elastic_execution": False, "dry_run": False}
_FLAGS = {
    "--elastic-execution": ("elastic_execution", True),
    "--no-elastic-execution": ("elastic_execution", False),
    "--dry-run": ("dry_run", True),
    "--no-dry-run": ("dry_run", False),
}
_SECTIONS = {
    # Nested @-file keys use Python field spelling; scalar CLI flags use hyphens.
    "--elastic_allocation",
    "--trainer",
    "--orchestrator",
    "--inference",
    "--value_function",
    "--model",
    "--tokenizer",
    "--ckpt",
    "--wandb",
    "--log",
    "--deployment",
    "--slurm",
    "--weight_broadcast",
    "--env_vars",
}
MAX_INPUT_BYTES = 4 << 20


def resolve_envelope(argv: list[str], *, cwd: Path | None = None) -> dict:
    """Files merge left to right; CLI envelope fields override all files.

    No native experiment validation, staging, API request or output write occurs.
    Nested section files are transported intact but cannot set parent options.
    """
    cwd = (cwd or Path.cwd()).resolve()
    values = {**_BOOLEANS, "execution_time_limit_seconds": None}
    overrides = {}
    files = []
    transported = list(argv)
    help_requested = any(arg in ("-h", "--help") for arg in argv)
    index = 0
    while index < len(argv):
        arg = argv[index]
        option = arg.split("=", 1)[0].replace("_", "-")
        if option in (*_FLAGS, "--execution-time-limit-seconds") and arg != option:
            raise ValueError(f"Use exact envelope option {option}, with separate option values")
        if arg.startswith("@") and arg != "@":
            raise ValueError("Use native config syntax '@ path', with a space")
        if arg == "@":
            if index + 1 >= len(argv):
                raise ValueError("Missing config path after @")
            source = Path(argv[index + 1])
            source = (cwd / source).resolve() if not source.is_absolute() else source.resolve()
            with source.open("rb") as stream:
                content = stream.read(MAX_INPUT_BYTES + 1)
            if len(content) > MAX_INPUT_BYTES:
                raise ValueError(f"Config exceeds transport input bound: {source}")
            if source.suffix.lower() == ".json":
                data = decode_json(content, max_bytes=MAX_INPUT_BYTES)
            elif source.suffix.lower() == ".toml":
                data = tomllib.loads(content.decode())
            else:
                raise ValueError(f"Unsupported transport config encoding: {source.suffix}")
            if not isinstance(data, dict):
                raise ValueError("Native config input must be an object/table")
            previous = argv[index - 1] if index else None
            section = previous if previous in _SECTIONS else None
            if previous and previous.startswith("--") and previous not in _SECTIONS:
                raise ValueError(f"Unsupported transport section encoding before @: {previous}")
            if section is None:
                for key in values:
                    if key in data:
                        values[key] = data[key]
            target = f"inputs/{len(files):04d}{source.suffix.lower()}"
            files.append(
                {
                    "source": str(source),
                    "target": target,
                    "section": section,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "content": content.decode(),
                }
            )
            transported[index + 1] = target
            index += 2
            continue
        if arg in _FLAGS:
            # The native parser binds a following value (true/false/0/1) or a
            # following '@ file' to this option. Never guess either reading.
            if index + 1 < len(argv) and not argv[index + 1].startswith("-"):
                raise ValueError("Use paired boolean flags alone; no value or config file may follow one")
            key, value = _FLAGS[arg]
            overrides[key] = value
        elif arg == "--execution-time-limit-seconds":
            if index + 1 >= len(argv):
                raise ValueError("Missing execution time limit")
            raw = argv[index + 1]
            if raw == "None":
                overrides["execution_time_limit_seconds"] = None
            else:
                # Exactly the native field rule: int() would also accept 6_00/+600.
                if not (raw.isascii() and raw.isdecimal()):
                    raise ValueError("Execution time limit must be an integer or None")
                overrides["execution_time_limit_seconds"] = int(raw)
            index += 2
            continue
        index += 1
    values.update(overrides)
    for key in _BOOLEANS:
        if type(values[key]) is not bool:
            raise ValueError(f"Transport envelope {key} must be a boolean")
    budget = values["execution_time_limit_seconds"]
    if budget == "None":
        budget = None
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise ValueError("Execution time limit must be a positive integer or None")
    values["execution_time_limit_seconds"] = budget
    return {"schema_version": 1, **values, "help": help_requested, "argv": transported, "files": files}


OPERATION_OPTION = "--operation-id"


def split_operation_id(argv):
    """Remove the launcher's idempotency key before the envelope sees argv.

    The operator adapter receives the key separately from the native training settings.
    """
    remaining, operation_id, index = [], None, 0
    while index < len(argv):
        arg = argv[index]
        if arg == "@":  # The following token is a config path, never an option.
            remaining.extend(argv[index : index + 2])
            index += 2
            continue
        if arg.split("=", 1)[0].replace("_", "-") == OPERATION_OPTION:
            if arg != OPERATION_OPTION:
                raise ValueError(f"Use exact option {OPERATION_OPTION}, with a separate value")
            if operation_id is not None:
                raise ValueError(f"Pass {OPERATION_OPTION} at most once")
            if index + 1 >= len(argv):
                raise ValueError(f"Missing value after {OPERATION_OPTION}")
            operation_id = argv[index + 1]
            operation_key(operation_id)
            index += 2
            continue
        remaining.append(arg)
        index += 1
    return operation_id, remaining
