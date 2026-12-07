"""SGLang policy operations under the shared elastic membership gate."""

import asyncio
import json
import time
import uuid
from datetime import timedelta
from pathlib import Path

from prime_rl.utils.elastic_execution.serving import ServingOperationGate
from prime_rl.utils.elastic_execution.transfer import PROTOCOL

ELASTIC_INIT_LOADER = "prime_rl.inference.sglang.elastic_receiver.initialize"
ELASTIC_APPLY_LOADER = "prime_rl.inference.sglang.elastic_receiver.apply"
ACTIVATE_RPC = "prime_rl_activate_policy_epoch"


def local_store(group_file: Path):
    from torch.distributed import FileStore

    store = FileStore(str(group_file.with_name("elastic-epochs.store")), -1)
    store.set_timeout(timedelta(0))  # Rank listeners live until their engine process exits.
    return store


class ElasticPolicy:
    """Translate verified membership operations into native SGLang mutations."""

    def __init__(self, context, controller):
        self.controller = controller
        self.gate = ServingOperationGate(
            context, controller.settings.model, start_operation=controller.start_elastic_operation
        )
        self.store = None
        self._next_join = 1
        if context.get("transfer_protocol") == PROTOCOL:
            self.gate.transfer_protocol = PROTOCOL

    async def join(self, descriptor, unit_uid):
        if self.controller.poison is not None:
            raise self.controller._unavailable()
        if self.store is None:
            raise ValueError("Policy-transfer ranks must be initialized by the first adoption")
        tp = self.controller.settings.tp_size
        member = next(m for m in descriptor["members"] if m["unit_uid"] == unit_uid)
        if member["ranks"] != tp:
            raise ValueError(f"Unit has {tp} TP ranks but the epoch names {member['ranks']}")
        number = self._next_join
        try:
            self.store.set(f"join/{number}", json.dumps({"descriptor": descriptor, "unit_uid": unit_uid}))
        except Exception as error:
            # The write may have reached only some readers. Reusing or skipping its
            # number would leave the native schedulers on different epoch streams.
            self.controller._fail(None, "Cannot publish the policy epoch to the local ranks")
            raise RuntimeError("Failed to publish the local SGLang join") from error
        self._next_join += 1

        keys = [f"prepared/{number}/{rank}" for rank in range(tp)]
        # Rendezvous with the trainer on the host while the current policy serves.
        while True:
            remaining = descriptor["deadline"] - time.time()
            if remaining <= 0:
                raise ValueError("Expired policy-transfer join")
            if number + 1 != self._next_join:
                raise ValueError("Superseded policy-transfer join")
            if self.store.check(keys):
                break
            await asyncio.sleep(min(0.1, remaining))
        results = [json.loads(self.store.get(key)) for key in keys]
        if any(result.get("restart_required") for result in results):
            self.controller._fail(None, "Expired policy rendezvous still occupy a rank")
            raise RuntimeError("Stalled policy rendezvous requires a new incarnation")
        for offset, result in enumerate(results):
            if result.get("rank") != 1 + member["rank_offset"] + offset:
                raise ValueError(f"SGLang rank {offset} failed to join epoch: {result}")
        async with self.controller._lock:
            self.controller._guard()
            remaining = descriptor["deadline"] - time.time()
            if number + 1 != self._next_join or remaining <= 0:
                raise ValueError("Superseded or expired policy-transfer join")
            try:
                # Keep this prepared plan alive if a newer epoch arrives during the RPC.
                self.store.set("activating", str(number))
                async with asyncio.timeout(remaining + self.controller.settings.session_timeout_s):
                    success, message = await self.controller.native.activate_epoch(number)
            except BaseException:
                # The scheduler may still be using its GPU or an unread reply may be on
                # the RPC socket. Only a fresh engine can acknowledge another operation.
                self.controller._fail(None, "SGLang policy bootstrap did not return its TP result")
                raise
            if not success:
                raise ValueError(f"SGLang could not form the policy communicator: {message}")

    async def _loader(self, name, *, flush=False):
        controller = self.controller
        args = dict(load_format=name, flush_cache=flush, abort_all_requests=False)
        success, message = await controller.native.weight_session(
            args,
            transfer_timeout=controller.settings.update_timeout_s,
            session_timeout=controller.settings.session_timeout_s,
        )
        if success is not True:
            raise RuntimeError(f"SGLang weight session failed: {message}")

    async def _receive(self, transfer):
        operation = uuid.uuid4().hex
        self.store.set("apply", json.dumps({**transfer, "id": operation}))
        await self._loader(ELASTIC_APPLY_LOADER, flush=self.controller.settings.flush_on_weight_update)
        keys = [f"applied/{operation}/{rank}" for rank in range(self.controller.settings.tp_size)]
        if not self.store.check(keys):
            raise RuntimeError("A native SGLang rank did not report its policy update")
        results = [json.loads(self.store.get(key)) for key in keys]
        states = {result["state"] for result in results}
        if states == {"applied"}:
            return None
        errors = "; ".join(f"rank {i}: {r.get('error', r['state'])}" for i, r in enumerate(results))
        if states == {"unmodified"}:
            return errors  # Still paused. The shared gate permits a certified file fallback.
        raise RuntimeError(f"Uncertain SGLang weight update: {errors}")

    async def mutate(self, data):
        controller = self.controller
        action = data["action"]
        if action == "pause":
            await controller.pause()
            return
        if action == "resume":
            if self.gate.attestation.get("artifact") != data["artifact"]:
                raise ValueError("Only the attested policy may resume")
            await controller.resume()
            return
        artifact = data["artifact"]
        step = artifact["step"]
        controller._guard()
        async with controller._lock:
            controller._guard()
            if controller.gate != "paused":
                raise ValueError("Elastic adoption requires a settled pause")
            if artifact["kind"] not in {"base", "full"}:
                raise ValueError("SGLang requires a full policy publication")
            controller.inflight = (step, artifact["sha256"])
            try:
                if self.gate.transfer_protocol is not None and self.store is None:
                    self.store = local_store(controller.settings.group_file)
                    await self._loader(ELASTIC_INIT_LOADER)
                if artifact["kind"] != "base" and artifact.get("transport") != "nccl":
                    await asyncio.wait_for(
                        controller.native.load_weights(
                            data["load_path"], str(step), flush_cache=controller.settings.flush_on_weight_update
                        ),
                        controller.settings.update_timeout_s,
                    )
                else:
                    # For base, the gate already verified the engine's immutable startup file.
                    if artifact.get("transport") == "nccl":
                        failure = await self._receive(data["transfer"])
                        if failure is not None:
                            return failure
                    await asyncio.wait_for(
                        controller.native.label_weights(str(step)), controller.settings.session_timeout_s
                    )
                controller.step = step
                controller.step_dir = artifact["sha256"]
                if controller.versions[-1] != str(step):
                    controller.versions.append(str(step))
                    controller.retire_versions()
            except BaseException:
                # A native or one-rank failure may leave part of the model replaced. A new
                # incarnation reloads a verified file before the pool can route to it again.
                controller._fail(step, f"Elastic adoption of policy {step} did not complete")
                raise
            finally:
                controller.inflight = None
