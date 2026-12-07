"""Elastic live (NCCL) policy delivery: the trainer's producer side of the policy-transfer channel.

One communicator ("epoch") spans each committed serving fanout. Rank zero forms it at an update
boundary, entering ncclCommInitRank only once the whole cohort reached the rendezvous store, and
reuses it until the fanout changes. A live update runs the fixed NCCL sender's own conversion, FP32
rule and bucket framing (`nccl.stream_policy`) on the training stream through `_GuardedComm`, so the
caching allocator orders every buffer's reuse after its NCCL kernel and nothing is staged.

The wrapped filesystem exporter stays the only recovery and certification path: checkpoint, final,
transition and failed steps go through it, and a park materializes a live-only step through it
(TrainerLifecycle.materialize_live_policy). Channel records: prime_rl.utils.elastic_execution.transfer.
"""

from __future__ import annotations

import collections
import contextlib
import secrets
import time
from pathlib import Path
from typing import Any, Callable, NamedTuple

import torch
import torch.nn as nn

from prime_rl.trainer.rl.broadcast.guard import GuardedPolicySend as _GuardedComm
from prime_rl.trainer.rl.broadcast.nccl import stream_policy
from prime_rl.trainer.runs import get_multi_run_manager
from prime_rl.utils.elastic_execution import transfer
from prime_rl.utils.elastic_execution.storage import atomic_json, read_json
from prime_rl.utils.logger import get_logger
from prime_rl.utils.nccl import disable_nccl_p2p_if_unavailable

# Updates skipped after a failed formation for one fanout: 1, 2, 4, ... capped here.
MAX_FORMATION_BACKOFF = 64


class _Epoch(NamedTuple):
    descriptor: dict
    comm: Any

    @property
    def number(self) -> int:
        return self.descriptor["epoch"]

    @property
    def key(self) -> str:
        return self.descriptor["cohort_key"]


class ElasticLiveWeightBroadcast:
    """Live policy delivery around the elastic filesystem exporter (`file_broadcast`).

    Per update rank zero decides NCCL or FILE and every rank follows that one decision. Anything not
    modelled here is delegated to the exporter.
    """

    def __init__(
        self,
        file_broadcast: Any,
        lifecycle: Any,
        binding: dict,
        *,
        file_step: Callable[[int], bool],
        collective_timeout: float,
    ):
        self.file_broadcast, self.lifecycle, self.file_step = file_broadcast, lifecycle, file_step
        self.logger = get_logger()
        self.multi_run_manager = get_multi_run_manager()
        self.is_master = lifecycle.rank == 0
        self.dtype = getattr(torch, binding["dtype"])
        # Peer ranks wait inside trainer collectives meanwhile: through formation plus readiness (the
        # decision broadcast) and through a stalled send plus its abort (the layer gathers).
        shares = {"formation_timeout": 0.25, "ready_timeout": 0.25, "op_timeout": 0.5, "abort_grace": 0.25}
        self.binding = {
            **binding,
            **{key: min(float(binding[key]), share * float(collective_timeout)) for key, share in shares.items()},
        }
        record = lifecycle.context.record
        self.identity = {**transfer.branch_identity(record), "term": record["term"], "generation": record["generation"]}
        self.control_root = Path(record["control_dir"])
        self.channel = transfer.channel_dir(self.control_root, record["generation"])
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.store: Any = None
        self.epoch: _Epoch | None = None
        self.cohort: transfer.Cohort | None = None
        self.offer: dict | None = None
        self.artifact: dict | None = None
        self.backoff: dict[str, tuple[int, int]] = {}
        self.offered: collections.deque[int] = collections.deque()
        self.epoch_counter = 0
        self.last_live: int | None = None  # newest step delivered live, until serving proves it settled
        if self.is_master:
            disable_nccl_p2p_if_unavailable()
            self.channel.mkdir(parents=True, exist_ok=True)
            self.epoch_counter = transfer.last_epoch(self.channel)

    def __getattr__(self, name: str) -> Any:
        file_broadcast = self.__dict__.get("file_broadcast")
        if file_broadcast is None:
            raise AttributeError(name)
        return getattr(file_broadcast, name)

    @torch.no_grad()
    def broadcast_weights(self, model: nn.Module, step: int) -> None:
        runs = self.multi_run_manager
        started = time.perf_counter()
        decision = self.lifecycle.broadcast(self._decide(step) if self.is_master else None)
        if decision["mode"] != "NCCL":
            if self.is_master:
                self.logger.debug(f"Policy v{step} publishes by file: {decision['reason']}")
            self.file_broadcast.broadcast_weights(model, step)
            return
        ready = [idx for idx in runs.used_idxs if runs.ready_to_update[idx]]
        outcome = None
        if self.is_master:
            outcome = self._send(model, step, started)
        else:
            stream_policy(model, None, dtype=self.dtype)
        outcome = self.lifecycle.broadcast(outcome)
        for idx in runs.used_idxs:
            runs.ready_to_update[idx] = False
        if outcome["status"] == "COMPLETE":
            self.lifecycle.note_live_delivery(step, self.artifact if self.is_master else None)
            self.last_live = step
            if self.is_master:
                self.logger.debug(f"Policy v{step} delivered live in {time.perf_counter() - started:.2f}s")
            return
        if self.is_master:
            self.logger.warning(f"Live delivery of policy v{step} failed ({outcome['error']}); publishing it by file")
            # Should serving hold this step live after all (a result record whose write raised but
            # landed), the same-step file publication names that identity and is never a conflict.
            for earlier in [s for s in self.lifecycle.materializes if s < step]:
                del self.lifecycle.materializes[earlier]  # bounded: older bindings were taken at submission
            self.lifecycle.materializes[step] = {key: self.artifact[key] for key in ("transfer_id", "sha256")}
        for idx in ready:
            runs.ready_to_update[idx] = True
        self.file_broadcast.broadcast_weights(model, step)

    def close_live_transfer(self) -> None:
        self._drop_epoch()
        self.store = None

    # --- rank zero -------------------------------------------------------------------------------

    def _decide(self, step: int) -> dict:
        """Never raises: NCCL once the pool is READY and SEND is recorded, else FILE with its reason."""
        offer = None
        try:
            reason = self._file_reason(step)
            if reason is None:
                offer = self._write_offer(step)
                reason = self._await_ready(offer)
                if reason is None and time.time() >= offer["decision_deadline"] - 1.0:
                    reason = "serving became ready at the decision deadline"
                if reason is None:
                    # Serving paused meanwhile and the fence may have moved: never SEND above a hold,
                    # a closed writer range, another revision or fanout, or a superseded grant.
                    reason = self._fence_moved(offer)
            if reason is None:
                self._write_step(offer, "decision", "SEND")
                return {"mode": "NCCL", "transfer_id": offer["transfer_id"]}
        except Exception as error:
            reason = f"live transfer unavailable: {type(error).__name__}: {str(error)[:300]}"
            if offer is not None and self._decided(offer) == "SEND":
                return {"mode": "NCCL", "transfer_id": offer["transfer_id"]}
        if offer is not None:
            try:  # no SEND by the decision deadline is a withdrawal
                self._write_step(offer, "decision", "WITHDRAWN", reason=str(reason)[:500])
            except Exception:
                # The immutable record keeps whichever write landed first. A SEND that landed binds
                # this update to NCCL: serving is paused in its receive and must not be stranded.
                if self._decided(offer) == "SEND":
                    return {"mode": "NCCL", "transfer_id": offer["transfer_id"]}
        return {"mode": "FILE", "reason": reason}

    def _file_reason(self, step: int) -> str | None:
        runs = self.multi_run_manager
        if self.file_step(step):
            return "checkpoint or final step"
        if not any(runs.ready_to_update[idx] for idx in runs.used_idxs):
            return "no run is ready to update"
        cohort = transfer.committed_cohort(
            self.control_root, self.identity, term=self.lifecycle.context.authority_term()
        )
        if cohort is None:
            return "no committed transfer-capable serving fanout"
        if cohort.generation != self.identity["generation"]:
            return "membership addresses another writer generation"
        if cohort.transitional:
            return "membership change in progress"
        if cohort.publication_hold or cohort.closed_step is not None:
            return "publication hold or closed writer range"
        if self.last_live is not None and (cohort.settled_step is None or cohort.settled_step < self.last_live):
            # A live update stacks only on serving's proof that the previous one was adopted. After
            # a failed adoption the next policy goes by file: the loadable artifact recovery needs.
            return f"serving has not settled live policy v{self.last_live}"
        if self.epoch is None or self.epoch.key != cohort.key:
            self._form(cohort, step)
            if self.epoch is None or self.epoch.key != cohort.key:
                return "no communicator epoch for the committed fanout"
        self.cohort = cohort
        return None

    def _form(self, cohort: transfer.Cohort, step: int) -> None:
        failures, not_before = self.backoff.get(cohort.key, (0, 0))
        if step < not_before:
            return
        self._drop_epoch()  # its fanout is gone: one communicator at a time
        self.epoch_counter += 1
        number, descriptor = self.epoch_counter, None
        self._prune_epoch(number - transfer.EPOCH_RETENTION)
        timeout = self.binding["formation_timeout"]
        try:
            if self.store is None:
                self.store = transfer.open_store(self.binding["host"], self.binding["port"], timeout, is_master=True)
            descriptor = transfer.epoch_descriptor(
                writer=self.identity,
                cohort=cohort,
                epoch=number,
                host=self.binding["host"],
                port=self.binding["port"],
                binding=self.binding,
                nonce=secrets.token_hex(8),
            )
            atomic_json(transfer.epoch_path(self.channel, number), descriptor, immutable=True)
            self.logger.info(f"Forming policy-transfer epoch {number} over {len(cohort.members)} units")
            # Register every rank before native initialization. Scoped policy groups also bound GPU bootstrap.
            comm = transfer.form_communicator(
                self.store,
                descriptor["namespace"],
                0,
                cohort.world_size,
                self.device,
                timeout,
                abort_grace=self.binding["abort_grace"],
            )
        except Exception as error:
            message = f"{type(error).__name__}: {str(error)[:500]}"
            self.backoff = {cohort.key: (failures + 1, step + min(2**failures, MAX_FORMATION_BACKOFF))}
            self.logger.warning(f"Policy-transfer epoch {number} not formed ({message}); updates publish by file")
            if descriptor is not None:
                with contextlib.suppress(Exception):
                    self._write(transfer.epoch_path(self.channel, number, "failed"), epoch=number, error=message)
            return
        self.backoff = {}
        self.epoch = _Epoch(descriptor, comm)
        with contextlib.suppress(Exception):
            self._write(transfer.epoch_path(self.channel, number, "ready"), epoch=number, status="READY")
        self.logger.info(f"Policy-transfer epoch {number} formed")

    def _drop_epoch(self) -> None:
        epoch, self.epoch = self.epoch, None
        if epoch is not None:
            transfer.release_communicator(epoch.comm)  # no-op once aborted

    def _prune_epoch(self, number: int) -> None:
        """Keep the newest EPOCH_RETENTION formations' records: O(1) per formation, no scan."""
        if number < 1:
            return
        for status in (None, "ready", "failed"):
            with contextlib.suppress(OSError):
                transfer.epoch_path(self.channel, number, status).unlink(missing_ok=True)

    def _write_offer(self, step: int) -> dict:
        runs, epoch, cohort = self.multi_run_manager, self.epoch, self.cohort
        assert epoch is not None and cohort is not None
        ready = [idx for idx in runs.used_idxs if runs.ready_to_update[idx]]
        offer = {
            "schema_version": transfer.SCHEMA_VERSION,
            "protocol": transfer.PROTOCOL,
            "wire": transfer.WIRE,
            **self.identity,
            "step": step,
            "transfer_id": secrets.token_hex(16),
            "epoch": epoch.number,
            "namespace": epoch.descriptor["namespace"],
            "cohort_key": epoch.key,
            "membership_term": cohort.term,
            "membership_revision": cohort.revision,
            "members": [uid for uid, *_ in cohort.members],
            "base_model": runs.config[ready[0]].model.name,
            "dtype": self.binding["dtype"],
            "decision_deadline": time.time() + self.binding["ready_timeout"],
            "op_timeout": self.binding["op_timeout"],
            "abort_grace": self.binding["abort_grace"],
        }
        atomic_json(transfer.step_path(self.channel, step, "offer"), offer, immutable=True)
        self.offer, self.artifact = offer, transfer.live_artifact(offer)
        self.offered.append(step)
        while len(self.offered) > transfer.RECORD_RETENTION:
            old = self.offered.popleft()
            for kind in transfer.STEP_RECORDS:
                with contextlib.suppress(OSError):
                    transfer.step_path(self.channel, old, kind).unlink(missing_ok=True)
        return offer

    def _await_ready(self, offer: dict) -> str | None:
        path = transfer.step_path(self.channel, offer["step"], "ready")
        deadline = time.monotonic() + self.binding["ready_timeout"]
        pause = 0.002  # answers usually land within milliseconds; back off to bound the NFS polling
        while True:
            try:
                ready = read_json(path)
            except FileNotFoundError:
                if time.monotonic() >= deadline:
                    return f"serving was not ready within {self.binding['ready_timeout']:.0f}s"
                time.sleep(pause)
                pause = min(2 * pause, 0.05)
                continue
            status = transfer.record_status(ready, offer, "ready")
            if status is None:
                return "serving readiness does not match the offer"
            if status == "DECLINED":
                return f"serving declined: {str(ready.get('reason'))[:300]}"
            if sorted(ready.get("members") or []) != sorted(offer["members"]):
                return "serving readiness does not cover the epoch's fanout"
            return None

    def _send(self, model: nn.Module, step: int, started: float) -> dict:
        epoch, offer = self.epoch, self.offer
        assert epoch is not None and offer is not None

        def wedged(message: str) -> None:
            self._write_step(offer, "result", "ABORTED", epoch=epoch.number, wedged=True, error=message[:500])

        comm = _GuardedComm(epoch.comm, self.binding["op_timeout"], self.binding["abort_grace"], wedged)

        def result(status: str, reason: str | None) -> None:
            self._write_step(
                offer,
                "result",
                status,
                epoch=epoch.number,
                wedged=False,
                collectives=comm.collectives,
                bytes=comm.bytes,
                seconds=round(time.perf_counter() - started, 3),
                error=reason,
            )

        try:
            with comm:
                error = stream_policy(model, comm, dtype=self.dtype)
                if error is not None:
                    comm.abort(f"{type(error).__name__}: {error}")
                comm.drain()
        except BaseException as fatal:
            # A gather, conversion or stream error raised here ends the process: peer ranks are left in
            # unmatched trainer collectives, so there is no file fallback. The guard aborted and drained
            # the communicator on exit; release serving, paused on SEND, before the same error propagates.
            with contextlib.suppress(Exception):
                result("ABORTED", f"{type(fatal).__name__}: {str(fatal)[:500]}")
            raise
        reason = None
        if error is not None:
            reason = f"{type(error).__name__}: {str(error)[:500]}"
        elif comm.aborted_at is not None:
            reason = f"no transfer progress for {self.binding['op_timeout']:.0f}s; communicator aborted"
        status = "COMPLETE" if reason is None else "ABORTED"
        try:
            result(status, reason)
        except Exception as write_error:
            # Serving resumes only on COMPLETE; the same step's file publication supersedes it.
            if status == "COMPLETE":
                status, reason = "ABORTED", f"result record not written: {type(write_error).__name__}: {write_error}"
        if status != "COMPLETE":
            self._drop_epoch()
        return {"status": status, "error": reason}

    def _write(self, path: Path, **fields: Any) -> None:
        atomic_json(path, {"schema_version": transfer.SCHEMA_VERSION, **self.identity, **fields}, immutable=True)

    def _write_step(self, offer: dict, kind: str, value: str, **fields: Any) -> None:
        """The trainer's decision or result for `offer`, in the one wire shape serving reads."""
        record = transfer.step_record(kind, offer, value, **fields)
        atomic_json(transfer.step_path(self.channel, offer["step"], kind), record, immutable=True)

    def _fence_moved(self, offer: dict) -> str | None:
        """Re-read right before SEND: the offer's committed fanout, revision, grant and fence."""
        cohort = transfer.committed_cohort(
            self.control_root, self.identity, term=self.lifecycle.context.authority_term()
        )
        if (
            cohort is None
            or cohort.transitional
            or cohort.key != offer["cohort_key"]
            or cohort.revision != offer["membership_revision"]
        ):
            return "the committed serving fanout changed before the decision"
        if cohort.publication_hold or cohort.closed_step is not None:
            return "publication hold or closed writer range before the decision"
        return None

    def _decided(self, offer: dict) -> str | None:
        with contextlib.suppress(Exception):
            return transfer.record_status(
                read_json(transfer.step_path(self.channel, offer["step"], "decision")), offer, "decision"
            )
        return None
