"""Exercise per-rank acknowledgements using the same node-local store as the native workers."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from prime_rl.inference.sglang.elastic import ELASTIC_APPLY_LOADER, ELASTIC_INIT_LOADER, local_store
from prime_rl.inference.sglang.protocol import ProtocolError
from prime_rl.inference.sglang.server import Controller, Settings
from prime_rl.utils.elastic_execution.transfer import PROTOCOL


@pytest.fixture
def replica(tmp_path, request):
    options = getattr(request, "param", {})
    settings = Settings(tmp_path / "nccl-group.json", tp_size=2, model="policy", **options)
    store = local_store(settings.group_file)
    ranks = []

    async def session(payload, **_):
        if payload["load_format"] == ELASTIC_INIT_LOADER:
            assert payload["flush_cache"] is False
            return True, ""
        assert payload == {
            "load_format": ELASTIC_APPLY_LOADER,
            "flush_cache": settings.kv_on_update == "retract",
            "abort_all_requests": False,
        }
        operation = json.loads(store.get("apply"))["id"]
        for rank, state in enumerate(ranks):
            store.set(f"applied/{operation}/{rank}", json.dumps({"state": state}))
        return True, ""

    native = SimpleNamespace(
        accepting=lambda: True,
        pause=AsyncMock(),
        weight_session=session,
        label_weights=AsyncMock(),
        load_weights=AsyncMock(),
    )
    context = {
        "run_uid": "run",
        "attempt_uid": "attempt",
        "term": 1,
        "generation": 0,
        "pod_uid": "pod",
        "incarnation": "unit",
        "serving_identity": {},
        "transfer_protocol": PROTOCOL,
    }
    return Controller(settings, native, elastic_context=context), ranks


def adoption(kind, step, transport):
    return {
        "action": "adopt",
        "artifact": {"kind": kind, "step": step, "sha256": f"manifest-{step}", "transport": transport},
        "transfer": {"namespace": "epoch-1", "bound": 5},
        "load_path": f"/checkpoints/step-{step}",
    }


@pytest.mark.parametrize("stalled", [False, True])
def test_only_exhausted_expired_joins_quarantine_the_unit(replica, stalled):
    async def check():
        controller, _ = replica
        await controller.pause()
        await controller.elastic.mutate(adoption("base", 0, "filesystem"))
        store = controller.elastic.store
        store.set("prepared/1/0", json.dumps({"rank": 1}))
        store.set("prepared/1/1", json.dumps({"error": "pending", "restart_required": stalled}))
        descriptor = {"deadline": time.time() + 10, "members": [{"unit_uid": "a", "ranks": 2, "rank_offset": 0}]}
        with pytest.raises(RuntimeError if stalled else ValueError):
            await controller.elastic.join(descriptor, "a")
        assert (controller.poison is not None) == stalled
        assert not controller.elastic.gate.routable.is_set()

    asyncio.run(check())


@pytest.mark.parametrize("routable", [True, False])
def test_epoch_activation_preserves_pause_state_and_policy_version(replica, routable):
    async def check():
        controller, _ = replica
        await controller.pause()
        await controller.elastic.mutate(adoption("base", 0, "filesystem"))
        controller.native.resume = AsyncMock()
        if routable:
            await controller.resume()
        previous = (controller.gate, controller.step, list(controller.versions))
        controller.native.activate_epoch = AsyncMock(return_value=(True, ""))
        descriptor = {"deadline": time.time() + 5, "members": [{"unit_uid": "a", "ranks": 2, "rank_offset": 0}]}
        for rank in range(2):
            controller.elastic.store.set(f"prepared/1/{rank}", json.dumps({"rank": rank + 1}))
        await controller.elastic.join(descriptor, "a")
        controller.native.activate_epoch.assert_awaited_once_with(1)
        assert (controller.gate, controller.step, list(controller.versions)) == previous

    asyncio.run(check())


def test_local_epoch_write_failure_requires_a_fresh_incarnation(replica):
    async def check():
        controller, _ = replica
        await controller.pause()
        await controller.elastic.mutate(adoption("base", 0, "filesystem"))

        def fail_write(key, payload):
            raise OSError("local store I/O failed")

        controller.elastic.store = SimpleNamespace(set=fail_write)
        descriptor = {"members": [{"unit_uid": "a", "ranks": 2, "rank_offset": 0}]}
        with pytest.raises(RuntimeError, match="local SGLang join"):
            await controller.elastic.join(descriptor, "a")
        assert controller.weight_info()["state"] == "failed"
        assert controller.weight_info()["elastic_execution"]["artifact"] is None

    asyncio.run(check())


@pytest.mark.parametrize("states", [("applied", "uncertain"), ("unmodified", "applied"), ("applied",)])
def test_partial_or_missing_rank_result_prevents_adoption(replica, states):
    async def check():
        controller, ranks = replica
        await controller.pause()
        await controller.elastic.mutate(adoption("base", 0, "filesystem"))
        ranks.extend(("applied", "applied"))
        await controller.elastic.mutate(adoption("full", 1, "nccl"))
        controller.native.label_weights.assert_awaited_with("1")
        ranks[:] = states
        with pytest.raises(RuntimeError, match="Uncertain|did not report"):
            await controller.elastic.mutate(adoption("full", 2, "nccl"))
        assert controller.weight_info()["weight_version"] is None
        assert controller.failed_step == 2
        controller.native.label_weights.assert_awaited_with("1")

    asyncio.run(check())


@pytest.mark.parametrize(
    "replica,policy,flush_cache",
    [({}, "keep", False), ({"kv_on_update": "retract"}, "retract", True)],
    indirect=["replica"],
)
def test_all_unmodified_ranks_leave_room_for_verified_full_file(replica, policy, flush_cache):
    async def check():
        controller, ranks = replica
        await controller.pause()
        controller.native.pause.assert_awaited_once_with(kv_on_update=policy)
        await controller.elastic.mutate(adoption("base", 0, "filesystem"))
        ranks.extend(("unmodified", "unmodified"))
        failure = await controller.elastic.mutate(adoption("full", 1, "nccl"))
        assert "rank 0" in failure and "rank 1" in failure
        assert controller.step == 0 and controller.poison is None
        assert controller.gate == "paused"
        controller.native.label_weights.assert_awaited_once_with("0")
        assert await controller.elastic.mutate(adoption("full", 1, "filesystem")) is None
        controller.native.load_weights.assert_awaited_once_with("/checkpoints/step-1", "1", flush_cache=flush_cache)
        assert controller.step == 1

    asyncio.run(check())


def test_shutdown_settles_disconnected_mutation_and_superseded_epoch_joins(replica, monkeypatch):
    async def check():
        controller, _ = replica
        policy = controller.elastic
        gate = policy.gate
        policy.store = local_store(controller.settings.group_file)
        monkeypatch.setattr(gate, "validate", lambda command: None)
        monkeypatch.setattr(gate, "_epoch", lambda command: command["transfer_epoch"])
        artifact = {"step": 0, "sha256": "base", "kind": "base"}
        gate.loaded_artifact = artifact
        pausing = asyncio.Event()

        async def pause(*, kv_on_update):
            assert kv_on_update == controller.settings.kv_on_update
            pausing.set()
            await asyncio.Future()

        controller.native.pause.side_effect = pause
        command = {"action": "pause", "source": "pool", "sequence": 1, "artifact": artifact}
        waiters = [asyncio.create_task(gate.run(command, policy.mutate))]
        await asyncio.wait_for(pausing.wait(), 2)
        operations = [gate.last_task]
        for epoch in (1, 2):
            descriptor = {
                "generation": 0,
                "epoch": epoch,
                "namespace": f"epoch-{epoch}",
                "sha256": f"digest-{epoch}",
                "members": [{"unit_uid": "unit", "ranks": 2, "rank_offset": 0}],
                "deadline": time.time() + 300,
            }
            join = {"action": "transfer_join", "source": "pool", "unit_uid": "unit", "transfer_epoch": descriptor}
            waiters.append(asyncio.create_task(gate.join(join, policy.join)))
            async with asyncio.timeout(2):
                while not policy.store.check([f"join/{epoch}"]):
                    await asyncio.sleep(0.001)
            operations.append(gate.join_task)

        for waiter in waiters:
            waiter.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)
        # A newer join may have already superseded the older host rendezvous.
        assert not operations[0].done() and not operations[-1].done()
        await asyncio.wait_for(controller.shutdown(), 2)
        assert all(operation.done() for operation in operations)
        assert operations[0].cancelled() and operations[-1].cancelled()
        assert gate.transfer is None and not gate.routable.is_set()
        with pytest.raises(ProtocolError, match="shutting down"):
            controller.start_elastic_operation(pause)

    asyncio.run(check())
