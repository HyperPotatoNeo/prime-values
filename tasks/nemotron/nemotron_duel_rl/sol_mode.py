"""Duel RL Sol evaluator modes. Values are the persisted wire strings."""

from enum import StrEnum


class SolMode(StrEnum):
    BATCH_ONLY = "batch_only"  # Fresh default: keyless ticket producer; a CPU worker owns the key.
    BATCH = "batch"  # Legacy Batch.
    SYNC = "sync"  # Historical synchronous observer; also the absent-field default.
    OFF = "off"

    @property
    def spooled(self):
        return self in (SolMode.BATCH, SolMode.BATCH_ONLY)

    @property
    def admits(self):
        """Modes that historically gate episode admission on Sol input size."""
        return self in (SolMode.SYNC, SolMode.BATCH)
