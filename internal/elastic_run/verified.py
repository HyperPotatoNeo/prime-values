"""Owner-local memo of byte-verified immutable artifacts; never an integrity proof by itself.

``verify`` has the contract of ``storage.verify_artifact_manifest``: it returns only
after every declared file has been read in full and matched its size and SHA-256.
It only skips re-reading a file that this process already verified against the
same manifest at the same resolved root, and only while ``lstat`` still reports
the same device, inode, mode, size, mtime and ctime. A rewrite, truncation or
replacement changes that identity and forces a full re-read. A file whose ctime
was within ``racy_seconds`` of the start of its read is never memoized
(timestamp-granularity race, as in git's racy-clean rule).

Every call still runs the full manifest/path validation (schema, safe relative
paths, no symlinks, no escape). Load-time verification in the trainer and the
serving engines is separate and unaffected.

Inside ``budget(seconds)`` a pass that runs out of time raises
``VerificationDeferred`` after saving resumable progress (completed files and the
running digest of the current file). It is not a ValueError/OSError, so a caller
that does not handle it cannot mistake it for evidence. Outside a budget a call
never defers. State is bounded by ``max_entries`` manifests, LRU.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import os
import stat
import threading
import time
from pathlib import Path

from prime_rl.utils.elastic_execution.storage import (
    MAX_JSON_BYTES,
    ArtifactCtimeChanged,
    _encode,
    _manifest_entries,
    check_hash_snapshot,
    release_read_pages,
)
from prime_rl.utils.elastic_execution.storage import transient_storage_error as transient_storage_error


class VerificationDeferred(Exception):
    """The current pass ran out of its budget; nothing was certified."""

    manifest_sha256 = None
    resumable_bytes = 0


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _State:
    __slots__ = ("files", "failed", "current")

    def __init__(self):
        self.files = {}  # relative path -> identity of a non-racy fully verified file
        self.failed = {}  # relative path -> (identity, message) of a non-racy mismatching file
        self.current = None  # (relative path, identity, offset, hasher, started_wall)


class VerificationMemo:
    def __init__(
        self,
        *,
        max_entries=64,
        chunk_bytes=8 << 20,
        racy_seconds=2.0,
        clock=time.time,
        monotonic=time.monotonic,
    ):
        if type(max_entries) is not int or max_entries < 1 or type(chunk_bytes) is not int or chunk_bytes < 1:
            raise ValueError("Verification memo bounds must be positive integers")
        self.max_entries, self.chunk_bytes, self.racy_seconds = max_entries, chunk_bytes, racy_seconds
        self.clock, self.monotonic = clock, monotonic
        self._entries = collections.OrderedDict()
        self._lock = threading.Lock()
        self._local = threading.local()

    @contextlib.contextmanager
    def budget(self, seconds):
        if type(seconds) not in (int, float) or not seconds > 0:
            raise ValueError("Verification budget must be positive seconds")
        previous = getattr(self._local, "deadline", None)
        deadline = self.monotonic() + seconds
        self._local.deadline = deadline if previous is None else min(previous, deadline)
        try:
            yield
        finally:
            self._local.deadline = previous

    def _expired(self):
        deadline = getattr(self._local, "deadline", None)
        return deadline is not None and self.monotonic() >= deadline

    def _key(self, root, manifest):
        digest = hashlib.sha256(_encode(manifest, MAX_JSON_BYTES)).hexdigest()
        return str(Path(root).resolve(strict=True)), digest

    def _take(self, key):
        with self._lock:
            state = self._entries.pop(key, None)
        return state or _State()

    def _put(self, key, state):
        with self._lock:
            self._entries[key] = state
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def verify(self, root, manifest, *, required_identity=("run_uid", "attempt_uid"), integer_identity=()):
        entries = list(_manifest_entries(root, manifest, required_identity, integer_identity))
        key = self._key(root, manifest)
        state = self._take(key)
        completed_bytes = 0
        try:
            for entry, path in entries:
                relative = entry["path"]
                info = os.lstat(path)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("Artifact must be a regular file")
                identity = _identity(info)
                if state.files.get(relative) == identity:
                    completed_bytes += entry["size_bytes"]
                    continue
                state.files.pop(relative, None)
                failed = state.failed.get(relative)
                if failed is not None and failed[0] == identity:
                    raise ValueError(failed[1])
                state.failed.pop(relative, None)
                try:
                    self._hash(path, entry, state)
                except ArtifactCtimeChanged as error:
                    # The orchestrator can link/unlink its reader pin on these exact policy bytes.
                    # Discard the read. A budgeted owner retries on its next tick so it can
                    # service stop or loss first. A blocking verifier retries the file just once.
                    if getattr(self._local, "deadline", None) is not None:
                        raise VerificationDeferred(str(error)) from error
                    self._hash(path, entry, state)
                if relative in state.files:
                    completed_bytes += entry["size_bytes"]
            return manifest
        except VerificationDeferred as error:
            # Only bytes whose digest state can actually be resumed count toward a wait.
            error.manifest_sha256 = key[1]
            error.resumable_bytes = completed_bytes + (state.current[2] if state.current else 0)
            raise
        except BaseException:
            # Every remembered file is still revalidated by identity on the next
            # pass; only an unfinished read is discarded after a fault.
            state.current = None
            raise
        finally:
            self._put(key, state)

    def _hash(self, path, entry, state):
        relative = entry["path"]
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Artifact must be a regular file")
            identity = _identity(before)
            current = state.current
            if current is not None and current[0] == relative and current[1] == identity:
                _, _, offset, hasher, started = current
                stream.seek(offset)
            else:
                offset, hasher, started = 0, hashlib.sha256(), self.clock()
            state.current = None
            # Only a file already old at the start of its read can carry a digest
            # across passes; otherwise a same-granule rewrite could be invisible.
            durable = started - before.st_ctime_ns / 1e9 >= self.racy_seconds
            while True:
                chunk = stream.read(self.chunk_bytes)
                if not chunk:
                    break
                hasher.update(chunk)
                release_read_pages(stream, offset, len(chunk))
                offset += len(chunk)
                if self._expired():
                    if durable:
                        state.current = (relative, identity, offset, hasher, started)
                    raise VerificationDeferred(f"Verification budget exhausted at {relative}")
            after = os.fstat(stream.fileno())
            now = os.stat(path, follow_symlinks=False)
        check_hash_snapshot(before, after, now)
        if entry["size_bytes"] != offset or entry["sha256"] != hasher.hexdigest():
            message = f"Artifact size/hash mismatch: {relative}"
            if durable:
                state.failed[relative] = (identity, message)
            raise ValueError(message)
        if durable:
            state.files[relative] = identity


MEMO = VerificationMemo()


def verify(root, manifest, **kwargs):
    """Module-level entry point; resolves ``MEMO`` at call time so owners and tests share one bound."""
    return MEMO.verify(root, manifest, **kwargs)
