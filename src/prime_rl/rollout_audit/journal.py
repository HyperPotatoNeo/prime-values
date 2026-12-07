"""Single-writer audit journals. Each process incarnation gets a new session."""

import asyncio
import json
import os
import re
from pathlib import Path

from prime_rl.utils.elastic_execution.storage import fsync_directory


class AuditJournal:
    def __init__(self, directory: Path, session: str, owner: str):
        if not re.fullmatch(r"[\w-]+", session) or not re.fullmatch(r"source|rank-[0-9]+", owner):
            raise ValueError("Invalid rollout audit session or writer")
        self.session = session
        self.path = Path(directory) / session / f"{owner}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Refuse to append a restarted process's evidence to an earlier incarnation.
        self._file = self.path.open("x", encoding="utf-8", buffering=1)
        self._directory_synced = False
        self._sync_task: asyncio.Task | None = None

    def write(self, event: dict) -> None:
        record = {**event, "schema_version": 1, "session": self.session}
        self._file.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")

    def sync(self) -> None:
        self._file.flush()
        self._sync_descriptor(self._file.fileno())

    async def sync_async(self) -> None:
        if self._sync_task is not None:
            raise RuntimeError("A rollout audit sync is already owned by this journal")
        self._file.flush()
        self._sync_task = asyncio.create_task(asyncio.to_thread(self._sync_descriptor, self._file.fileno()))
        await self.wait_for_sync()

    async def wait_for_sync(self) -> None:
        if self._sync_task is not None:
            # The source can be cancelled while awaiting durability. Its
            # teardown still owns this task and must join it before closing.
            await asyncio.shield(self._sync_task)
            self._sync_task = None

    def _sync_descriptor(self, descriptor: int) -> None:
        os.fsync(descriptor)
        if not self._directory_synced:
            for directory in self.path.parents[:3]:
                fsync_directory(directory)
            self._directory_synced = True

    def close(self) -> None:
        self._file.close()


def read_journal(path: Path, *, on_torn_tail=None):
    """Read complete records up to a torn final write, reporting that boundary."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith("\n"):
                if on_torn_tail is None:
                    raise ValueError(f"{path}:{number}: incomplete audit record")
                on_torn_tail({"file": str(path), "line": number})
                return
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Expected an audit event object")
                yield event
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid audit record") from error
