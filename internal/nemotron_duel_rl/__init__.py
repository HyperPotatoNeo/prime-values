"""Expose the installed task plugin to checkouts using PYTHONPATH=internal."""

from pathlib import Path

__path__.insert(0, str(Path(__file__).resolve().parents[2] / "tasks/nemotron/nemotron_duel_rl"))

from .plugin import __all__ as __all__
from .plugin import __getattr__ as __getattr__
