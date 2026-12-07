"""Receive an elastic policy inside each native SGLang tensor-parallel process.

A host thread prepares the next epoch while the current policy is serving. Only the
native scheduler activates the NCCL communicator or installs weights, in the same
order across the TP group. The node-local FileStore carries descriptors and receipts.
"""

import json
import logging
import os
import threading
import time
from pathlib import Path

import torch

from prime_rl.inference.sglang import receiver
from prime_rl.inference.sglang.elastic import local_store
from prime_rl.utils.policy_nccl import guard_receive


class RankTransfers:
    def __init__(self, model, rank, tp_size, device, store):
        self.model = model
        self.rank = rank
        self.tp_size = tp_size
        self.device = device
        self.store = store
        self.routes = {}
        self._order = threading.Lock()
        # Bound host rendezvous even when a remote peer disappears before publishing its UID.
        self._forming = {}
        self._prepared = {}
        self._newest = 0
        self._namespace = None
        self._communicator = None

    def listen(self):
        number = 1
        try:
            while True:
                request = json.loads(self.store.get(f"join/{number}"))
                self.start_join(request, number)
                number += 1
        except Exception:
            # The listener is the only path for future epochs into this scheduler.
            # Its supervisor must replace the rank if the local control store fails.
            logging.getLogger(__name__).exception("SGLang lost its policy epoch listener on TP rank %s", self.rank)
            os._exit(1)

    def start_join(self, request, number):
        with self._order:
            self._newest = number
            activating = int(self.store.get("activating")) if self.store.check(["activating"]) else None
            self._prepared = {k: v for k, v in self._prepared.items() if k == activating}
            if len(self._forming) >= 2:
                stalled = time.time() > max(self._forming.values())
                self.store.set(
                    f"prepared/{number}/{self.rank}",
                    json.dumps({"error": "Previous communicator joins are pending", "restart_required": stalled}),
                )
                return
            self._forming[number] = request["descriptor"]["deadline"]
        threading.Thread(target=self.form, args=(request, number), name="sgl-policy-join", daemon=True).start()

    def form(self, request, number):
        descriptor, unit = request["descriptor"], request["unit_uid"]
        try:
            member = next(m for m in descriptor["members"] if m["unit_uid"] == unit)
            if member["ranks"] != self.tp_size:
                raise ValueError(f"Epoch requires {member['ranks']} ranks but this unit has {self.tp_size}")
            deadline = descriptor["deadline"]
            remaining = min(descriptor["formation_timeout"], deadline - time.time())
            if remaining <= 0:
                raise TimeoutError("Expired policy-transfer epoch")
            plan = receiver.prepare_join(descriptor, unit, self.rank, self.device, timeout=remaining)
            with self._order:
                if number != self._newest or time.time() >= deadline:
                    raise ValueError("Superseded or expired policy-transfer epoch")
                self._prepared[number] = (descriptor["namespace"], deadline, plan)
            result = {"rank": 1 + member["rank_offset"] + self.rank}
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        finally:
            with self._order:
                del self._forming[number]
        self.store.set(f"prepared/{number}/{self.rank}", json.dumps(result))

    def receive(self, namespace, bound, before_first_write):
        comm = self._communicator
        if self._namespace != namespace or comm is None or comm.closed.is_set():
            raise RuntimeError("No usable communicator for this policy-transfer epoch")
        with guard_receive(comm, bound):
            receiver.receive_and_load(self.model, comm, self.routes, before_first_write=before_first_write)


_rank_transfers = None


def initialize(model, named_tensors):
    global _rank_transfers
    receiver._require_empty(named_tensors, "elastic initialize")
    if _rank_transfers is not None:
        if _rank_transfers.model is not model:
            raise RuntimeError("Elastic policy receiver already owns a different model")
        return
    rank, tp_size = receiver._tp_rank_and_size()
    receiver.check_supported_model(model, tp_size, int(os.environ["PV_SGL_TP"]))
    _rank_transfers = RankTransfers(
        model, rank, tp_size, receiver._local_device(), local_store(Path(os.environ[receiver.GROUP_FILE_ENV]))
    )
    threading.Thread(target=_rank_transfers.listen, name="sgl-policy-epochs", daemon=True).start()


def activate(number, vote):
    """Run on the native scheduler between inference batches, in TP request order."""
    transfers = _rank_transfers
    error = None
    try:
        if transfers is None:
            raise RuntimeError("Policy receiver has not been initialized")
        with transfers._order:
            namespace, deadline, plan = transfers._prepared.pop(number)
        if deadline <= time.time():
            raise TimeoutError("Expired policy-transfer epoch")
        # An overlapped decode may still have work queued on a different CUDA stream.
        torch.cuda.synchronize(transfers.device)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    result = vote(error)
    if not result.success:
        return result

    communicator = None
    try:
        communicator = plan.activate(timeout=deadline - time.time())
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        result = vote(error)
        if result.success:
            previous = transfers._communicator
            transfers._communicator, communicator = communicator, None
            transfers._namespace = namespace
            if previous is not None:
                previous.close()
            # The old handle can fail-stop a peer during retirement. TP0 may
            # acknowledge the new epoch only after all schedulers reached this point.
            return vote(None)
        return result
    finally:
        if communicator is not None:
            communicator.close()


def apply(model, named_tensors):
    receiver._require_empty(named_tensors, "elastic apply")
    if _rank_transfers is None or _rank_transfers.model is not model:
        raise RuntimeError("Elastic policy receiver not initialized for this model")
    transfer = json.loads(_rank_transfers.store.get("apply"))
    wrote = False

    def before_first_write():
        nonlocal wrote
        wrote = True

    try:
        _rank_transfers.receive(transfer["namespace"], transfer["bound"], before_first_write)
        result = {"state": "applied"}
    except Exception as error:
        # All callbacks must return to the scheduler, even a rank whose communicator
        # disappeared before receiving any weights. The parent checks every rank's
        # operation-scoped result after the native session (including flush) closes.
        result = {"state": "uncertain" if wrote else "unmodified", "error": f"{type(error).__name__}: {error}"}
    _rank_transfers.store.set(f"applied/{transfer['id']}/{_rank_transfers.rank}", json.dumps(result))
