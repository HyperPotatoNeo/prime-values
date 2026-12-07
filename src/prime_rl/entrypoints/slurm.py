"""Shared quoting rules for the bundled batch scripts and their scheduler directives."""

import re
import shlex
from pathlib import Path

from jinja2 import Environment, FileSystemLoader


def _sbatch_argument(value: object) -> str:
    # sbatch parses its own directive lines before Bash runs the script.
    value = str(value)
    if any(c in value for c in "\n\r\0"):
        raise ValueError("A Slurm directive must fit on one line")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _shell_assignment(key: str, value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", key):
        raise ValueError(f"Invalid shell environment variable name {key!r}")
    return f"{key}={shlex.quote(str(value))}"


def load_slurm_template(path: Path):
    env = Environment(loader=FileSystemLoader(path.parent), keep_trailing_newline=True)
    env.globals["submit_dir"] = Path.cwd()
    env.filters.update(
        sbatch_argument=_sbatch_argument,
        shell_quote=lambda value: shlex.quote(str(value)),
        shell_assignment=_shell_assignment,
    )
    return env.get_template(path.name)
