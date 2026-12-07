"""Native Verifiers task with optional checkout-local operator commands."""

from pathlib import Path

from .plugin import __all__ as __all__
from .plugin import __getattr__ as __getattr__

_package = Path(__file__).resolve().parent
if _package.parent.parts[-2:] == ("tasks", "nemotron"):
    __path__.append(str(_package.parents[2] / "internal" / _package.name))
