"""Single-flight weight adoption, independent of the HTTP connection lifetime."""

import asyncio
from collections.abc import Awaitable, Callable


class WeightUpdateConflict(ValueError):
    pass


class WeightUpdateCoordinator:
    def __init__(self):
        self.key: tuple[str | None, int] | None = None
        self.task: asyncio.Task | None = None

    async def run(self, path: str | None, version: int, operation: Callable[[], Awaitable[None]]) -> None:
        key = (path, version)
        if self.task is not None and key != self.key:
            if not self.task.done() or version <= self.key[1]:
                raise WeightUpdateConflict("Another weight update is active, or the version is not increasing")
            # Never advance past an unsuccessful adoption.
            if self.task.cancelled() or self.task.exception() is not None:
                raise WeightUpdateConflict("Previous weight adoption failed; recovery is required")
        if self.task is None or key != self.key:
            self.key = key
            self.task = asyncio.create_task(operation())
            # Retrieve failures even if every disconnected caller was cancelled.
            self.task.add_done_callback(lambda task: None if task.cancelled() else task.exception())
        # A disconnected/cancelled request must not cancel an in-progress load.
        # Retries of the same identity join this task, including its final result.
        await asyncio.shield(self.task)
