"""Elastic policy worker: the filesystem loader plus a live (NCCL) policy-transfer receiver.

One extension serves both paths of an allocation-owned unit. Until an epoch is joined it behaves
exactly as FileSystemWeightUpdateWorker; NCCL and the transfer contract are imported only on use.

Teardown is pinned vLLM's own PyNcclCommunicator.destroy(): ncclCommAbort on a bounded daemon thread
under the communicator's device, after which the object is `disabled` and its collectives return
without receiving anything. Every receive below therefore checks the communicator before a buffer
may reach the model. The extension adds no `shutdown`: vLLM refuses extension attributes that clash
with Worker, so communicators end here on supersession or failure, or with the process.
"""

import threading
import time

import torch

from prime_rl.inference.vllm.worker.filesystem import FileSystemWeightUpdateWorker

_LOCK = threading.Lock()


def _usable(communicator) -> bool:
    return (
        communicator is not None
        and getattr(communicator, "available", True)
        and not getattr(communicator, "disabled", False)
    )


def _finalize(model, model_config, vllm_config, device) -> None:
    """Finish an interrupted layerwise reload on the model's real device (never a meta one)."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

    with torch.device(device), set_current_vllm_config(vllm_config):
        finalize_layerwise_reload(model, model_config)


def _materialized(model) -> bool:
    return not any(tensor.device.type == "meta" for tensor in (*model.parameters(), *model.buffers()))


class ElasticWeightUpdateWorker(FileSystemWeightUpdateWorker):
    """Filesystem adoption, plus receiving on the trainer's current policy-transfer epoch."""

    transfer_current = None  # the promoted epoch: {"namespace", "status", "communicator"}
    transfer_pending = None  # the newest join, promoted by transfer_join_status once formed

    def transfer_join(self, descriptor: dict, unit_uid: str) -> int:
        """Start joining one epoch off the engine thread; returns this worker's global rank."""
        from prime_rl.utils.elastic_execution.transfer import join_communicator, release_communicator
        from prime_rl.utils.nccl import disable_nccl_p2p_if_unavailable

        member = next((m for m in descriptor["members"] if m["unit_uid"] == unit_uid), None)
        local_rank = self.device.index
        if member is None or type(local_rank) is not int or not 0 <= local_rank < member["ranks"]:
            raise ValueError(f"Worker device {self.device} has no transfer rank in unit {unit_uid}")
        disable_nccl_p2p_if_unavailable()
        state = {"namespace": descriptor["namespace"], "status": "JOINING", "communicator": None}
        with _LOCK:
            superseded, self.transfer_pending = self.transfer_pending, state
        if (
            superseded is not None
            and superseded is not self.transfer_current
            and superseded["communicator"] is not None
        ):
            release_communicator(superseded["communicator"])
            superseded["communicator"] = None
        timeout = max(1.0, min(float(descriptor["formation_timeout"]), descriptor["deadline"] - time.time()))
        device = self.device

        def form():
            try:
                communicator = join_communicator(descriptor, unit_uid, local_rank, device, timeout=timeout)
                if not _usable(communicator):
                    # A disabled communicator "receives" nothing and reports no error.
                    raise RuntimeError("the formed communicator is disabled (NCCL unavailable)")
            except BaseException as error:
                state["status"] = f"FAILED: {error!r}"
                return
            with _LOCK:
                if self.transfer_pending is state:
                    state["communicator"], state["status"], communicator = communicator, "JOINED", None
            if communicator is not None:
                release_communicator(communicator)  # superseded while forming

        threading.Thread(target=form, name="policy-transfer-join", daemon=True).start()
        return 1 + member["rank_offset"] + local_rank

    def transfer_join_status(self, namespace: str) -> str:
        """JOINING, JOINED or FAILED. A formed epoch is promoted here, on the engine thread, and
        only then is the previous epoch's communicator released."""
        from prime_rl.utils.elastic_execution.transfer import release_communicator

        with _LOCK:
            state = self.transfer_pending
            if state is None or state["namespace"] != namespace:
                return "FAILED: superseded by another epoch"
            previous = None
            if state["status"] == "JOINED" and self.transfer_current is not state:
                previous, self.transfer_current = self.transfer_current, state
        if previous is not None and previous["communicator"] is not None:
            release_communicator(previous["communicator"])
            previous["communicator"] = None
        return state["status"]

    def update_weights_from_transfer(self, namespace: str, bound: float) -> str:
        """Receive one policy on the joined epoch with the unchanged layerwise wire protocol.

        "ok": every receive returned and the loader finished (the trainer's result still decides).
        "failed: ...": this worker can still load a file. Either nothing reached the model, or the
        interrupted reload was finalized and every tensor is back on a real device. The model may
        then mix old and new layers: the gate keeps it paused and unattested until a file reload.
        "quarantined: ...": a half-loaded layer cannot be restored here (no progress within `bound`
        inside the reload, finalize refused, or tensors were left on meta). This incarnation must
        not load or serve again; the unit is replaced.
        """
        from prime_rl.inference.vllm.worker import nccl as wire
        from prime_rl.inference.vllm.worker import weight_transfer
        from prime_rl.utils.elastic_execution.transfer import release_communicator

        state = self.transfer_current
        communicator = None if state is None or state["namespace"] != namespace else state["communicator"]
        if not _usable(communicator):
            return "failed: this worker holds no usable communicator of the offered policy-transfer epoch"
        model = self.model_runner.model
        model = getattr(model, "runnable", model)
        device = next(model.parameters()).device  # before the reload can move anything to meta
        whole = _materialized(model)
        watch = {"at": time.monotonic(), "expired": False}
        finished = threading.Event()

        def watchdog():
            while not finished.wait(min(1.0, bound / 4)):
                if time.monotonic() - watch["at"] > bound:
                    watch["expired"] = True
                    release_communicator(communicator)
                    return

        def progressed():
            # After an abort the communicator's collectives return without filling their buffers.
            if watch["expired"] or not _usable(communicator):
                raise TimeoutError("the policy-transfer communicator was aborted")
            watch["at"] = time.monotonic()

        def stream(count):
            for _ in range(count):
                for key, value in wire.receive_state_dict(communicator):
                    progressed()
                    yield key, value

        threading.Thread(target=watchdog, name="policy-transfer-watchdog", daemon=True).start()
        loading = False
        try:
            with torch.no_grad():
                count = wire.receive_integer(communicator)  # the model is untouched until this returns
                progressed()
                if count < 1:
                    raise ValueError(f"policy transfer announced {count} state dicts")
                loading = True
                weight_transfer.load_weights_checkpoint_layerwise(
                    model, stream(count), self.model_runner.model_config, self.vllm_config
                )
                torch.cuda.synchronize(self.device)
            progressed()
            return "ok"
        except Exception as error:
            finished.set()
            state["communicator"] = None  # this epoch is spent on this worker
            release_communicator(communicator)
            if not loading:
                return f"failed: nothing reached the model ({error!r})"
            if watch["expired"]:
                return f"quarantined: no receive progress within {bound}s inside a layerwise reload ({error!r})"
            try:
                _finalize(model, self.model_runner.model_config, self.vllm_config, device)
            except Exception as unfinished:
                return f"quarantined: interrupted reload could not be finalized ({unfinished!r}; {error!r})"
            if whole and not _materialized(model):
                return f"quarantined: interrupted reload left tensors on the meta device ({error!r})"
            return f"failed: {error!r}"
        finally:
            finished.set()
