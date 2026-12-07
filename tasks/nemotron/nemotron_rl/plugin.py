"""Native taskset plugin with dependency-light protocol and journal utilities."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .taskset import NemotronTaskset

__all__ = ["NemotronTaskset"]


def __getattr__(name):
    if name == "NemotronTaskset":
        from .taskset import NemotronTaskset

        return NemotronTaskset
    raise AttributeError(name)
