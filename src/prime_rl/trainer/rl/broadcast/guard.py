"""Bound NCCL policy publication, including GPU completion after host enqueue."""

from __future__ import annotations

import collections
import contextlib
import os
import threading
import time
from typing import Any, Callable

import torch

from prime_rl.utils.elastic_execution import transfer
from prime_rl.utils.logger import get_logger
from prime_rl.utils.policy_nccl import PolicyCommunicator


class GuardedPolicySend:
    """One transfer's view of the epoch communicator, passed to `stream_policy` as its communicator.

    Each broadcast is enqueued under `lock` on the current (training) stream and followed by an event.
    The watchdog thread, alive only inside `with`, aborts the communicator (vLLM's `destroy`) once the
    oldest pending event has made no progress for `op_timeout`; later broadcasts are skipped. When the
    stream has not drained `abort_grace` after the abort, or a blocked enqueue holds the abort off, the
    device is unsafe for training: `on_wedged` runs and the process exits for supervisor recovery.
    """

    # nccl._to_device: framing copies go pinned and non-blocking, so a stall behind a trainer collective (a peer
    # rank that raised) leaves a pending event for the watchdog instead of blocking the host in a copy.
    pinned_framing = True

    def __init__(
        self, comm: Any, op_timeout: float, abort_grace: float, on_wedged: Callable[[str], None] | None = None
    ):
        self.comm, self.op_timeout, self.abort_grace, self.on_wedged = comm, op_timeout, abort_grace, on_wedged
        if isinstance(comm, PolicyCommunicator):
            comm.payload_timeout = op_timeout  # This publication owns all submits on its epoch.
        self.device = torch.cuda.current_device()
        self.lock = threading.Lock()
        self.pending: collections.deque = collections.deque()  # (recorded at, event); the watchdog pops
        self.posting_since: float | None = None
        self.aborted_at: float | None = None
        self.bytes = self.collectives = 0
        self._stop = threading.Event()
        self._watchdog = threading.Thread(target=self._watch, name="policy-transfer-watchdog", daemon=True)

    def __enter__(self) -> GuardedPolicySend:
        self._watchdog.start()
        return self

    def __exit__(self, kind: Any, value: Any, traceback: Any) -> None:
        try:
            if kind is not None:
                self.abort(f"transfer interrupted by {kind.__name__}")
                self.drain()
        finally:
            self._stop.set()
            self._watchdog.join()

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> None:
        with self.lock:
            if self.aborted_at is not None:
                return
            # A peer can disappear before the first native submission returns. In that case
            # there is no recorded CUDA event for the watchdog to observe yet.
            self.posting_since = time.monotonic()
            try:
                self.comm.broadcast(tensor, src=src)
                event = torch.cuda.Event()
                event.record()
                self.pending.append((time.monotonic(), event))
            finally:
                self.posting_since = None
            self.bytes += tensor.numel() * tensor.element_size()
            self.collectives += 1

    def drain(self) -> None:
        """Wait until every enqueued send finished or was aborted; the watchdog bounds this wait."""
        event = torch.cuda.Event()
        event.record()
        self.pending.append((time.monotonic(), event))
        event.synchronize()

    def abort(self, reason: str) -> None:
        if not self.lock.acquire(timeout=self.abort_grace):
            self._wedged(f"{reason}; a blocked enqueue held the abort off for {self.abort_grace:.0f}s")
        try:
            if self.aborted_at is None:
                self.aborted_at = time.monotonic()
                get_logger().error(f"Aborting the policy-transfer communicator: {reason}")
                transfer.release_communicator(self.comm)
        finally:
            self.lock.release()

    def _watch(self) -> None:
        torch.cuda.set_device(self.device)
        progress = time.monotonic()
        while not self._stop.wait(0.05):
            now = time.monotonic()
            try:
                while self.pending and self.pending[0][1].query():
                    self.pending.popleft()
                    progress = now
            except RuntimeError as error:
                self._wedged(f"could not confirm CUDA completion: {error}")
            if not self.pending:
                posting_since = self.posting_since
                if posting_since is not None and now - posting_since > self.op_timeout:
                    self.abort("native policy submission did not return before its deadline")
                continue
            if self.aborted_at is None:
                if now - max(progress, self.pending[0][0]) > self.op_timeout:
                    self.abort(f"no transfer progress for {self.op_timeout:.0f}s")
            elif now - self.aborted_at > self.abort_grace:
                self._wedged(f"the stream did not drain {self.abort_grace:.0f}s after ncclCommAbort")

    def _wedged(self, reason: str) -> None:
        message = f"Policy transfer wedged the trainer's device: {reason}"
        get_logger().error(f"{message}; exiting for bounded supervisor recovery")
        if self.on_wedged is not None:
            with contextlib.suppress(BaseException):
                self.on_wedged(message)
        os._exit(1)
