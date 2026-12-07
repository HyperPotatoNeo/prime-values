"""Native Nemotron duel_rl taskset and in-process harness plugins."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .env import DuelEnv
    from .harness import DuelRLHarness
    from .taskset import DuelRLTaskset

__all__ = ["DuelRLTaskset", "DuelRLHarness", "DuelEnv"]


def __getattr__(name):
    if name == "DuelRLTaskset":
        from .taskset import DuelRLTaskset

        return DuelRLTaskset
    if name == "DuelRLHarness":
        from .harness import DuelRLHarness

        return DuelRLHarness
    if name == "DuelEnv":
        from .env import DuelEnv

        return DuelEnv
    raise AttributeError(name)
