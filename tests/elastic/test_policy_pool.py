"""Real pool/gate protocol with fake engines; no training stack or GPU imports."""

import asyncio
import copy
import errno
import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool
from prime_rl.utils.elastic_execution.serving import (
    ServingFenceError,
    ServingMembershipPending,
    ServingOperationGate,
    ServingOwnerSuperseded,
    validate_serving_config,
)
from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, read_json, sha256_file


async def wait_for_barrier(event, operation):
    """Surface an operation's early failure instead of hanging on its test hook."""
    waiting = asyncio.create_task(event.wait())
    try:
        done, _ = await asyncio.wait((waiting, operation), timeout=3, return_when=asyncio.FIRST_COMPLETED)
        if waiting not in done:
            if operation in done:
                await operation
                raise AssertionError("Operation completed before reaching its expected test barrier")
            raise TimeoutError("Operation did not reach its expected test barrier")
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)


@pytest.fixture
def serving(tmp_path):
    context = dict(
        run_uid="run",
        attempt_uid="attempt",
        term=1,
        generation=0,
        control_dir=str(tmp_path / "control"),
        canonical_dir=str(tmp_path / "canonical"),
        scratch_dir=str(tmp_path / "scratch"),
        deadline=time.time() + 60,
    )
    Path(context["control_dir"]).mkdir()
    atomic_json(
        Path(context["control_dir"]) / "authority.json",
        dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1),
    )
    calls, endpoints = [], {}

    def artifact(step, kind="full", extra_shards=()):
        root = tmp_path / f"artifact-{kind}-{step}"
        root.mkdir(exist_ok=True)
        (root / "weights.bin").write_bytes(f"weights-{step}".encode())
        for name in extra_shards:
            (root / name).write_bytes(name.encode())
        identity = dict(
            run_uid="run", attempt_uid="attempt", term=1, generation=0, step=step, kind=kind, base_model="model"
        )
        manifest_path = tmp_path / f"manifest-{kind}-{step}.json"
        manifest = artifact_manifest(root, ["weights.bin", *extra_shards], identity=identity)
        atomic_json(manifest_path, manifest, immutable=True)
        return dict(
            schema_version=1,
            **identity,
            path=str(root),
            manifest_path=str(manifest_path),
            sha256=sha256_file(manifest_path),
        )

    initial = artifact(0, "base")

    def member(uid, state="routable"):
        return dict(
            unit_uid=uid,
            pod_uid=f"pod-{uid}",
            incarnation=f"process-{uid}",
            base_url=f"http://{uid}/v1",
            admin_url=f"http://{uid}",
            base_model="model",
            tokenizer="tokenizer",
            dtype="bfloat16",
            runtime="runtime-digest",
            state=state,
            artifact=initial,
        )

    def request(members, revision=0, **extra):
        record = dict(
            schema_version=1,
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            revision=revision,
            operation_id=f"membership-{revision}",
            members=members,
            publication_hold=False,
            closed_step=None,
            **extra,
        )
        atomic_json(Path(context["control_dir"]) / "policy-membership.json", record)
        return record

    class Response:
        status_code = 200

        def __init__(self, payload=None):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    class Endpoint:
        def __init__(self, record):
            self.uid, self.paused, self.closed, self.fail = record["unit_uid"], False, False, False
            self.operation_hook = None
            self.base_url = record["admin_url"]
            self.train_clients = [SimpleNamespace(base_url=record["base_url"])]
            self.eval_clients = self.train_clients
            self.admin_clients = [self]
            self.gate = ServingOperationGate(
                {
                    **context,
                    "pod_uid": record["pod_uid"],
                    "incarnation": record["incarnation"],
                    "serving_identity": {key: record[key] for key in ("base_model", "tokenizer", "dtype", "runtime")},
                },
                initial["path"],
            )

        async def post(self, path, *, json, timeout):
            assert path == "/elastic_control"

            async def operate(command):
                calls.append((self.uid, command["action"]))
                if command["action"] == "pause":
                    self.paused = True
                elif command["action"] == "resume":
                    self.paused = False
                else:
                    assert self.paused
                    if self.fail:
                        raise RuntimeError("candidate load failed")
                if self.operation_hook is not None:
                    await self.operation_hook(command)

            await self.gate.run(json, operate)
            return Response()

        async def get(self, path, *, timeout):
            if path == "/health":
                return Response()
            assert path == "/weight_info"
            return Response({"elastic_execution": self.gate.attestation})

        async def stop(self):
            self.closed = True

    def factory(record):
        endpoint = Endpoint(record)
        endpoints[record["unit_uid"]] = endpoint
        return endpoint

    pool = PolicyMembershipPool(context, "model", factory)
    return SimpleNamespace(
        context=context,
        pool=pool,
        member=member,
        request=request,
        artifact=artifact,
        calls=calls,
        endpoints=endpoints,
        root=tmp_path,
    )


def test_retirement_drains_pinned_groups_and_keeps_fanout_until_removal(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a"), s.member("b")])
        await pool.reconcile()
        pool.pin_group("open-group", pool.train_clients[0])
        s.request([s.member("a", "retiring"), s.member("b")], revision=1)
        await pool.reconcile()
        assert [client.base_url for client in pool.train_clients] == ["http://b/v1"]
        assert len(pool.admin_clients) == 2
        assert read_json(pool.ack_path)["pins"] == {"a": 1}

        s.calls.clear()
        publication = s.artifact(1)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", publication, immutable=True)
        async with pool.publication_lock:
            await pool.update_weights(None, step=1)
        assert [set(s.calls[offset : offset + 2]) for offset in (0, 2, 4)] == [
            {("a", "pause"), ("b", "pause")},
            {("a", "adopt"), ("b", "adopt")},
            {("a", "resume"), ("b", "resume")},
        ]
        assert {uid: value["step"] for uid, value in pool.adopted.items()} == {"a": 1, "b": 1}

        s.request([s.member("b")], revision=2)
        with pytest.raises(RuntimeError, match="zero pinned groups"):
            await pool.reconcile()
        pool.release_group("open-group")
        await pool.reconcile()
        assert s.endpoints["a"].closed
        assert read_json(pool.ack_path)["routable"] == ["b"]

    asyncio.run(check())


def test_probationary_failure_never_enters_active_fanout(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("healthy")])
        await pool.reconcile()
        original_factory = pool.endpoint_factory

        def failing(record):
            endpoint = original_factory(record)
            endpoint.fail = True
            return endpoint

        pool.endpoint_factory = failing
        s.calls.clear()
        s.request([s.member("healthy"), s.member("new", "prepared")], revision=1)
        await pool.reconcile()
        assert [client.base_url for client in pool.train_clients] == ["http://healthy/v1"]
        assert read_json(pool.ack_path)["status"] == "REJECTED"
        assert s.calls == [("new", "pause"), ("new", "adopt")]
        assert s.endpoints["new"].paused

    asyncio.run(check())


@pytest.mark.parametrize("unready", ["connect", "503"])
def test_candidate_waits_for_health_without_control_or_publication_lock(serving, unready):
    async def check():
        s = serving
        probing, ready = asyncio.Event(), asyncio.Event()
        factory = s.pool.endpoint_factory

        def delayed(record):
            endpoint = factory(record)
            get = endpoint.get

            async def health(path, *, timeout):
                if path == "/health" and not ready.is_set():
                    probing.set()
                    if unready == "connect":
                        raise httpx.ConnectError("Engine not listening yet")
                    return httpx.Response(503, request=httpx.Request("GET", "http://engine/health"))
                return await get(path, timeout=timeout)

            endpoint.get = health
            return endpoint

        s.pool.endpoint_factory = delayed
        s.request([s.member("a")])
        reconciling = asyncio.create_task(s.pool.reconcile())
        await wait_for_barrier(probing, reconciling)
        async with s.pool.publication_lock:
            assert s.calls == [] and s.pool.members == {}
            assert not s.pool.ack_path.exists()
        ready.set()
        await reconciling
        assert read_json(s.pool.ack_path)["status"] == "ACK"

    asyncio.run(check())


def test_healthy_candidate_bad_attestation_is_rejected_without_mutation_retry(serving):
    async def check():
        s = serving
        factory = s.pool.endpoint_factory

        def incompatible(record):
            endpoint = factory(record)
            get = endpoint.get

            async def bad_info(path, *, timeout):
                response = await get(path, timeout=timeout)
                if path == "/weight_info":
                    response.payload["elastic_execution"] = {**endpoint.gate.attestation, "incarnation": "wrong"}
                return response

            endpoint.get = bad_info
            return endpoint

        s.pool.endpoint_factory = incompatible
        s.request([s.member("a")])
        await s.pool.reconcile()
        assert read_json(s.pool.ack_path)["status"] == "REJECTED"
        calls = list(s.calls)
        await s.pool.reconcile()
        assert s.calls == calls == [("a", "pause"), ("a", "adopt")]

    asyncio.run(check())


@pytest.mark.parametrize("ending", ["readiness_timeout", "deadline", "new_grant"])
def test_unready_candidate_is_bounded_and_never_mutates_after_grant_advance(serving, ending):
    async def check():
        s, probing = serving, asyncio.Event()
        factory = s.pool.endpoint_factory

        def unready(record):
            endpoint = factory(record)

            async def health(path, *, timeout):
                assert path == "/health"
                probing.set()
                return httpx.Response(503, request=httpx.Request("GET", "http://engine/health"))

            endpoint.get = health
            return endpoint

        s.pool.endpoint_factory = unready
        s.request([s.member("a")])
        if ending == "readiness_timeout":
            s.pool.ready_timeout = 0.02
        elif ending == "deadline":
            s.pool.context["deadline"] = time.time() + 0.02
        reconciling = asyncio.create_task(s.pool.reconcile())
        await wait_for_barrier(probing, reconciling)
        if ending == "new_grant":
            atomic_json(
                Path(s.context["control_dir"]) / "authority.json",
                dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
            )
        await asyncio.wait_for(reconciling, timeout=1)
        assert s.calls == [] and s.pool.members == {}
        if ending == "new_grant":
            assert not s.pool.ack_path.exists()
        else:
            assert "bounded wait" in read_json(s.pool.ack_path)["error"]

    asyncio.run(check())


@pytest.mark.parametrize(
    "change", ["same_revision", "future_term", "reused_incarnation", "runtime_change", "duplicate_process"]
)
def test_membership_conflicts_reject_before_engine_mutation(serving, change):
    async def check():
        s, pool = serving, serving.pool
        request = s.request([s.member("a")])
        await pool.reconcile()
        s.calls.clear()
        changed = copy.deepcopy(request)
        if change == "same_revision":
            changed["members"].append(s.member("new"))
        elif change == "future_term":
            changed["term"] = 2
        elif change == "reused_incarnation":
            changed["revision"] = 1
            changed["members"][0]["incarnation"] = "replacement-process"
        elif change == "runtime_change":
            changed["revision"] = 1
            changed["members"][0]["runtime"] = "different-runtime"
        else:
            changed["revision"] = 1
            duplicate = s.member("alias")
            duplicate.update(pod_uid="pod-a", incarnation="process-a")
            changed["members"].append(duplicate)
        atomic_json(pool.membership_path, changed)
        with pytest.raises(ValueError):
            await pool.reconcile()
        assert s.calls == []

    asyncio.run(check())


def test_active_partial_adoption_never_resumes_any_engine_or_claims_settlement(serving):
    async def check():
        s = serving
        s.request([s.member("a"), s.member("b")])
        await s.pool.reconcile()
        s.endpoints["b"].fail = True
        s.calls.clear()
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", s.artifact(1), immutable=True)
        async with s.pool.publication_lock:
            with pytest.raises(RuntimeError, match="candidate load failed"):
                await s.pool.update_weights(None, step=1)
        assert [set(s.calls[:2]), set(s.calls[2:])] == [
            {("a", "pause"), ("b", "pause")},
            {("a", "adopt"), ("b", "adopt")},
        ]
        assert s.endpoints["a"].paused and s.endpoints["b"].paused
        assert read_json(s.pool.ack_path)["settled_policy_step"] == 0

    asyncio.run(check())


def test_cancelled_http_owner_cannot_release_a_live_mutation_or_repeat_it(serving):
    async def check():
        s = serving
        request = s.request([s.member("a")])
        await s.pool.reconcile()
        endpoint = s.endpoints["a"]
        artifact = s.artifact(1)
        pin = await s.pool._get_pin(artifact)
        command = dict(
            schema_version=2,
            source=s.pool.control_source,
            sequence=s.pool.control_sequence + 1,
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            operation_id="publish-1",
            membership_revision=request["revision"],
            publication_hold=False,
            closed_step=None,
            unit_uid="a",
            pod_uid="pod-a",
            incarnation="process-a",
            serving_identity=endpoint.gate.context["serving_identity"],
            action="adopt",
            artifact=artifact,
            load_path=str(pin),
        )
        started, finish = asyncio.Event(), asyncio.Event()
        loads = []

        async def load(_):
            loads.append("loaded")
            started.set()
            await finish.wait()

        first = asyncio.create_task(endpoint.gate.run(command, load))
        await wait_for_barrier(started, first)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        retry = asyncio.create_task(endpoint.gate.run(command, load))
        await asyncio.sleep(0)
        assert not retry.done() and endpoint.gate.lock.locked()
        finish.set()
        await retry
        assert loads == ["loaded"]
        assert endpoint.gate.attestation["artifact"]["step"] == 1

        request["term"] = 2
        atomic_json(s.pool.membership_path, request)
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        with pytest.raises(ServingFenceError, match="current API owner grant"):
            await endpoint.gate.run(command, load)

    asyncio.run(check())


def test_queued_different_operations_cannot_resume_after_intervening_load_failure(serving):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        endpoint = s.endpoints["a"]
        command = json.loads(endpoint.gate.last_key)
        artifact = s.artifact(1)
        pin = await s.pool._get_pin(artifact)
        command.update(artifact=artifact, load_path=str(pin), inventory_path=str(pin.parent / "manifest.json"))
        entered, finish = asyncio.Event(), asyncio.Event()
        actions = []

        async def operate(data):
            actions.append(data["action"])
            if data["action"] == "pause":
                entered.set()
                await finish.wait()
            elif data["action"] == "adopt":
                raise RuntimeError("intervening load failed")

        def numbered(offset, action):
            return {**command, "sequence": command["sequence"] + offset, "action": action, "operation_id": action}

        pause = asyncio.create_task(endpoint.gate.run(numbered(1, "pause"), operate))
        await wait_for_barrier(entered, pause)
        load = asyncio.create_task(endpoint.gate.run(numbered(2, "adopt"), operate))
        resume = asyncio.create_task(endpoint.gate.run(numbered(3, "resume"), operate))
        await asyncio.sleep(0)
        finish.set()
        await pause
        with pytest.raises(RuntimeError, match="intervening load failed"):
            await load
        with pytest.raises(ServingFenceError, match="previous serving mutation failed"):
            await resume
        assert actions == ["pause", "adopt"]

    asyncio.run(check())


def test_first_branch_checks_membership_identity_before_warming_engines(serving):
    serving.request([serving.member("a")], branch_id="attempt.b1")
    with pytest.raises(ValueError, match="attempt identity"):
        asyncio.run(serving.pool.reconcile())
    assert serving.endpoints == {} and not serving.pool.ack_path.exists()


def test_closed_generation_rejects_late_visible_publication(serving):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        request = s.request([s.member("a")], revision=1)
        request.update(publication_hold=True, closed_step=0)
        atomic_json(s.pool.membership_path, request)
        await s.pool.reconcile()
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", s.artifact(1), immutable=True)
        with pytest.raises(ValueError, match="committed step range"):
            s.pool.publication(1)
        assert read_json(s.pool.ack_path)["closed_step"] == 0

    asyncio.run(check())


def test_bounded_hold_allows_required_pending_adoption_without_extra_step(serving):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        request = s.request([s.member("a")], revision=1)
        request.update(publication_hold=True, closed_step=1)
        atomic_json(s.pool.membership_path, request)
        await s.pool.reconcile()
        assert s.pool.permits_publication(1) is True
        assert s.pool.permits_publication(2) is False
        request.update(revision=2, operation_id="freeze-now", closed_step=None)
        atomic_json(s.pool.membership_path, request)
        await s.pool.reconcile()
        assert s.pool.permits_publication(1) is False

    asyncio.run(check())


def test_latest_adoption_skips_intermediate_versions_and_respects_closed_cut(serving):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        for step in (1, 2, 3):
            atomic_json(
                Path(s.context["canonical_dir"]) / f"policy-publications/step_{step}.json",
                s.artifact(step),
                immutable=True,
            )
        assert s.pool.latest_publication(0)["step"] == 3
        request = s.request([s.member("a")], revision=1)
        request.update(publication_hold=True, closed_step=2)
        atomic_json(s.pool.membership_path, request)
        await s.pool.reconcile()
        assert s.pool.latest_publication(0)["step"] == 2
        assert s.pool.latest_publication(2) is None

    asyncio.run(check())


def test_reader_pin_keeps_inventory_and_payload_after_original_collection(serving):
    async def check():
        s = serving
        request = s.request([s.member("a")])
        await s.pool.reconcile()
        original = s.member("a")["artifact"]
        shutil.rmtree(original["path"])
        Path(original["manifest_path"]).unlink()
        request.update(term=2, revision=1, operation_id="new-owner")
        atomic_json(s.pool.membership_path, request)
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        await s.pool.reconcile()
        assert s.endpoints["a"].gate.attestation["term"] == 2
        pin = read_json(s.pool.ack_path)["reader_pins"][original["sha256"]]
        assert (Path(pin["path"]) / "weights.bin").read_bytes() == b"weights-0"
        assert sha256_file(pin["manifest_path"]) == original["sha256"]

    asyncio.run(check())


def test_takeover_waits_for_matching_membership_without_ack_or_mutation(serving):
    async def check():
        s = serving
        request = s.request([s.member("a")])
        await s.pool.reconcile()
        ack = s.pool.ack_path.read_bytes()
        s.calls.clear()
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        await s.pool.reconcile()
        assert s.calls == [] and s.pool.ack_path.read_bytes() == ack
        assert await s.pool.update_weights(None, step=1) is False
        request.update(term=3, revision=1, operation_id="not-granted")
        atomic_json(s.pool.membership_path, request)
        with pytest.raises(ValueError, match="current owner grant"):
            await s.pool.reconcile()
        request.update(term=2, writer_term=1, operation_id="new-owner")
        atomic_json(s.pool.membership_path, request)
        await s.pool.reconcile()
        assert read_json(s.pool.ack_path)["term"] == 2
        assert s.endpoints["a"].gate.attestation["term"] == 2
        # An old owner's delayed filesystem write cannot crash the retained
        # orchestrator or overwrite the current acknowledgement.
        current_ack = s.pool.ack_path.read_bytes()
        s.calls.clear()
        request.update(term=1, revision=0, operation_id="delayed-old-owner")
        atomic_json(s.pool.membership_path, request)
        await s.pool.reconcile()
        assert s.calls == [] and s.pool.ack_path.read_bytes() == current_ack

    asyncio.run(check())


@pytest.mark.parametrize("interrupted_action", ["pause", "adopt", "resume"])
def test_takeover_settles_inflight_mutation_before_exact_current_owner_readoption(serving, interrupted_action):
    async def check():
        s = serving
        request = s.request([s.member("a"), s.member("b")])
        await s.pool.reconcile()
        old_ack = s.pool.ack_path.read_bytes()
        artifact = s.artifact(1)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", artifact, immutable=True)
        entered, finish = asyncio.Event(), asyncio.Event()

        async def hold(command):
            if command["term"] == 1 and command["action"] == interrupted_action:
                entered.set()
                await finish.wait()

        s.endpoints["a"].operation_hook = hold

        async def update():
            async with s.pool.publication_lock:
                return await s.pool.update_weights(None, step=1)

        updating = asyncio.create_task(update())
        await wait_for_barrier(entered, updating)
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        request.update(term=2, writer_term=1, revision=1, operation_id="new-owner")
        atomic_json(s.pool.membership_path, request)
        reconciling = asyncio.create_task(s.pool.reconcile())
        await asyncio.sleep(0)
        assert s.endpoints["a"].gate.lock.locked()
        assert not updating.done() and not reconciling.done()
        assert s.pool.ack_path.read_bytes() == old_ack
        finish.set()
        assert await updating is False
        await reconciling
        ack = read_json(s.pool.ack_path)
        assert ack["term"] == 2 and ack["settled_policy_step"] == 0
        assert ack["adopted"] == {"a": artifact, "b": artifact}
        assert all(endpoint.paused for endpoint in s.endpoints.values())
        assert all(endpoint.gate.attestation["term"] == 2 for endpoint in s.endpoints.values())
        async with s.pool.publication_lock:
            assert await s.pool.update_weights(None, step=1) is True
        s.pool.publication_settled(1)
        assert read_json(s.pool.ack_path)["settled_policy_step"] == 1
        assert all(not endpoint.paused for endpoint in s.endpoints.values())
        old_pin = s.pool.pins[artifact["sha256"]]
        _publish(s, 2)
        async with s.pool.publication_lock:
            assert await s.pool.update_weights(None, step=2)
        s.pool.publication_settled(2)
        assert read_json(s.pool.ack_path)["uncertain_pins"] == []
        assert not old_pin.exists()

    asyncio.run(check())


@pytest.mark.parametrize("kind", ["full", "lora"])
def test_superseded_successful_load_cannot_reattest_or_resume_the_previous_artifact(serving, kind):
    async def check():
        s = serving
        request = s.request([s.member("a")])
        await s.pool.reconcile()
        gate = s.endpoints["a"].gate
        template = json.loads(gate.last_key)
        artifacts = [s.artifact(step, kind) for step in (1, 2)]
        commands = []
        for artifact in artifacts:
            pin = await s.pool._get_pin(artifact)
            commands.append(
                {
                    **template,
                    "sequence": template["sequence"] + artifact["step"],
                    "action": "adopt",
                    "operation_id": f"load-{artifact['step']}",
                    "artifact": artifact,
                    "load_path": str(pin),
                    "inventory_path": str(pin.parent / "manifest.json"),
                }
            )
        engine, loads, entered, finish = {}, [], asyncio.Event(), asyncio.Event()

        async def load(command):
            loads.append(command["artifact"]["step"])
            if command["artifact"]["step"] == 2:
                entered.set()
                await finish.wait()
            engine["artifact"] = command["artifact"]

        await gate.run(commands[0], load)
        assert gate.attestation["artifact"] == artifacts[0]
        loading = asyncio.create_task(gate.run(commands[1], load))
        await wait_for_barrier(entered, loading)
        assert gate.attestation["artifact"] is None
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        request.update(term=2, revision=1, operation_id="new-owner")
        atomic_json(s.pool.membership_path, request)
        finish.set()
        with pytest.raises(ServingOwnerSuperseded):
            await loading
        assert engine["artifact"] == gate.loaded_artifact == artifacts[1]
        assert gate.attestation["artifact"] is None
        # The new owner speaks through the retained pool: later numbers of the same sequence.
        current = {"term": 2, "membership_revision": 1}
        for sequence, action in enumerate(("adopt", "resume"), commands[1]["sequence"] + 1):
            with pytest.raises(ServingFenceError, match="rollback"):
                await gate.run(
                    {
                        **commands[0],
                        **current,
                        "sequence": sequence,
                        "action": action,
                        "operation_id": f"incorrect-{action}-old-artifact",
                    },
                    load,
                )
        assert engine["artifact"] == artifacts[1] and gate.attestation["artifact"] is None
        readopt = {**commands[1], **current, "operation_id": "readopt-current"}
        readopt["sequence"] += 3
        await gate.run(readopt, load)
        assert loads == [1, 2]  # Readoption of actual B performs no redundant GPU load.
        assert gate.attestation["term"] == 2 and gate.attestation["artifact"] == engine["artifact"] == artifacts[1]

    asyncio.run(check())


def test_takeover_cannot_hide_an_actual_load_failure(serving):
    async def check():
        s = serving
        request = s.request([s.member("a")])
        await s.pool.reconcile()
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", s.artifact(1), immutable=True)

        async def fail(command):
            if command["action"] == "adopt":
                atomic_json(
                    Path(s.context["control_dir"]) / "authority.json",
                    dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
                )
                raise RuntimeError("GPU load failed")

        s.endpoints["a"].operation_hook = fail
        async with s.pool.publication_lock:
            with pytest.raises(RuntimeError, match="GPU load failed"):
                await s.pool.update_weights(None, step=1)
        request.update(term=2, writer_term=1, revision=1, operation_id="new-owner")
        atomic_json(s.pool.membership_path, request)
        with pytest.raises(ServingFenceError, match="previous serving mutation failed"):
            await s.pool.reconcile()
        assert read_json(s.pool.ack_path)["term"] == 1
        assert s.endpoints["a"].paused
        assert s.endpoints["a"].gate.loaded_artifact is None
        assert s.endpoints["a"].gate.attestation["artifact"] is None

    asyncio.run(check())


@pytest.mark.parametrize("load_fails", [False, True])
def test_takeover_readoption_keeps_all_active_engines_paused_until_every_load_settles(serving, load_fails):
    async def check():
        s = serving
        request = s.request([s.member("a"), s.member("b")])
        await s.pool.reconcile()
        old_ack = s.pool.ack_path.read_bytes()
        artifact = s.artifact(1)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", artifact, immutable=True)
        old_load, finish_old = asyncio.Event(), asyncio.Event()
        new_load, finish_new = asyncio.Event(), asyncio.Event()

        async def first(command):
            if command["term"] == 1 and command["action"] == "adopt":
                old_load.set()
                await finish_old.wait()

        async def second(command):
            if command["term"] == 2 and command["action"] == "adopt":
                new_load.set()
                await finish_new.wait()
                if load_fails:
                    raise RuntimeError("second engine load failed")

        post = s.endpoints["b"].post

        async def delayed_old_adopt(path, *, json, timeout):
            if json["term"] == 1 and json["action"] == "adopt":
                # This old request reaches the gate only after takeover. B
                # genuinely still needs its term2 load; A has already loaded.
                await finish_old.wait()
            return await post(path, json=json, timeout=timeout)

        s.endpoints["a"].operation_hook = first
        s.endpoints["b"].operation_hook = second
        s.endpoints["b"].post = delayed_old_adopt

        async def update():
            async with s.pool.publication_lock:
                return await s.pool.update_weights(None, step=1)

        updating = asyncio.create_task(update())
        reconciling = None
        try:
            await wait_for_barrier(old_load, updating)
            atomic_json(
                Path(s.context["control_dir"]) / "authority.json",
                dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
            )
            request.update(term=2, writer_term=1, revision=1, operation_id="new-owner")
            atomic_json(s.pool.membership_path, request)
            finish_old.set()
            assert await asyncio.wait_for(updating, timeout=3) is False
            s.calls.clear()
            reconciling = asyncio.create_task(s.pool.reconcile())
            await wait_for_barrier(new_load, reconciling)
            assert all(endpoint.paused for endpoint in s.endpoints.values())
            assert not any(action == "resume" for _, action in s.calls)
            assert s.pool.ack_path.read_bytes() == old_ack
            finish_new.set()
            if load_fails:
                with pytest.raises(RuntimeError, match="second engine load failed"):
                    await asyncio.wait_for(reconciling, timeout=3)
                assert all(endpoint.paused for endpoint in s.endpoints.values())
                assert not any(action == "resume" for _, action in s.calls)
                assert s.pool.ack_path.read_bytes() == old_ack
            else:
                await asyncio.wait_for(reconciling, timeout=3)
                assert all(endpoint.paused for endpoint in s.endpoints.values())
                assert read_json(s.pool.ack_path)["adopted"] == {"a": artifact, "b": artifact}
                async with s.pool.publication_lock:
                    assert await s.pool.update_weights(None, step=1) is True
                s.pool.publication_settled(1)
                assert all(not endpoint.paused for endpoint in s.endpoints.values())
        finally:
            finish_old.set()
            finish_new.set()
            operations = [task for task in (updating, reconciling) if task is not None]
            for task in operations:
                task.cancel()
            await asyncio.gather(*operations, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("superseded", [False, True])
def test_http_409_requires_positive_local_supersession_before_waiting(serving, superseded):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        ack = s.pool.ack_path.read_bytes()
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", s.artifact(1), immutable=True)

        class Rejected:
            status_code = 409

            def raise_for_status(self):
                raise RuntimeError("HTTP 409 rejected")

        async def reject(*args, **kwargs):
            if superseded:
                atomic_json(
                    Path(s.context["control_dir"]) / "authority.json",
                    dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
                )
            return Rejected()

        s.endpoints["a"].post = reject
        async with s.pool.publication_lock:
            if superseded:
                assert await s.pool.update_weights(None, step=1) is False
            else:
                with pytest.raises(RuntimeError, match="HTTP 409 rejected"):
                    await s.pool.update_weights(None, step=1)
        assert s.pool.ack_path.read_bytes() == ack
        assert s.pool.settled_policy_step == 0

    asyncio.run(check())


def wire_serving_errors(endpoint, observed):
    post = endpoint.post

    async def wire(path, *, json, timeout):
        try:
            return await post(path, json=json, timeout=timeout)
        except (ServingOwnerSuperseded, ServingMembershipPending) as error:
            observed.set()
            return httpx.Response(
                409, json={"detail": error.detail}, request=httpx.Request("POST", f"http://engine{path}")
            )

    endpoint.post = wire


@pytest.mark.parametrize("local_advances", [False, True])
def test_remote_supervisor_advance_waits_for_positive_local_grant(serving, local_advances):
    async def check():
        s = serving
        request = s.request([s.member("a")])
        await s.pool.reconcile()
        ack = s.pool.ack_path.read_bytes()
        endpoint = s.endpoints["a"]
        remote = s.root / "serving-authority.json"
        endpoint.gate.context["authority_path"] = str(remote)
        atomic_json(remote, dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2))
        observed = asyncio.Event()
        wire_serving_errors(endpoint, observed)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", s.artifact(1), immutable=True)
        s.calls.clear()
        s.pool.ready_timeout = 1 if local_advances else 0.02

        async def update():
            async with s.pool.publication_lock:
                return await s.pool.update_weights(None, step=1)

        updating = asyncio.create_task(update())
        await wait_for_barrier(observed, updating)
        assert s.calls == [] and not updating.done()
        assert s.pool.ack_path.read_bytes() == ack
        if not local_advances:
            with pytest.raises(TimeoutError, match="bounded wait"):
                await updating
            assert s.pool.term == 1
            return
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        assert await updating is False
        request.update(term=2, writer_term=1, revision=1, operation_id="new-owner")
        atomic_json(s.pool.membership_path, request)
        await s.pool.reconcile()
        assert read_json(s.pool.ack_path)["term"] == 2

    asyncio.run(check())


@pytest.mark.parametrize("stale_after_load", [False, True])
def test_current_owner_publication_waits_for_reasserted_membership_before_exact_retry(serving, stale_after_load):
    async def check():
        s = serving
        old = s.request([s.member("a")])
        await s.pool.reconcile()
        request = {**old, "term": 2, "writer_term": 1, "revision": 1, "operation_id": "new-owner"}
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        atomic_json(s.pool.membership_path, request)
        await s.pool.reconcile()
        endpoint, observed = s.endpoints["a"], asyncio.Event()
        wire_serving_errors(endpoint, observed)
        if stale_after_load:

            async def delayed_write(command):
                if command["action"] == "adopt":
                    endpoint.operation_hook = None
                    atomic_json(s.pool.membership_path, old)

            endpoint.operation_hook = delayed_write
        else:
            atomic_json(s.pool.membership_path, old)
        artifact = s.artifact(1)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", artifact, immutable=True)

        async def update():
            async with s.pool.publication_lock:
                return await s.pool.update_weights(None, step=1)

        updating = asyncio.create_task(update())
        await wait_for_barrier(observed, updating)
        assert not updating.done()
        assert read_json(s.pool.ack_path)["settled_policy_step"] == 0
        atomic_json(s.pool.membership_path, request)  # Exact current Authority record, as Owner.tick reasserts.
        assert await updating is True
        assert endpoint.gate.attestation["artifact"] == artifact
        assert endpoint.gate.attestation["term"] == 2 and not endpoint.paused

    asyncio.run(check())


@pytest.mark.parametrize("phase", ["join", "generation"])
def test_same_owner_serving_projection_waits_for_exact_new_membership_revision(serving, phase):
    async def check():
        s = serving
        old = s.request([s.member("a")])
        await s.pool.reconcile()
        old_ack = s.pool.ack_path.read_bytes()
        remote = s.root / "serving-projection"
        remote.mkdir()
        atomic_json(remote / "authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1))
        atomic_json(remote / "policy-membership.json", old)
        observed = asyncio.Event()

        def lag(endpoint):
            endpoint.gate.context.update(control_dir=str(remote), authority_path=str(remote / "authority.json"))
            wire_serving_errors(endpoint, observed)
            return endpoint

        if phase == "join":
            factory = s.pool.endpoint_factory
            s.pool.endpoint_factory = lambda record: lag(factory(record))
            request = s.request([s.member("a"), s.member("b")], revision=1)
            target = "b"
        else:
            lag(s.endpoints["a"])
            request = {**old, "generation": 1, "revision": 1, "operation_id": "restored-generation"}
            atomic_json(s.pool.membership_path, request)
            target = "a"
        reconciling = asyncio.create_task(s.pool.reconcile())
        try:
            await wait_for_barrier(observed, reconciling)
            assert s.pool.ack_path.read_bytes() == old_ack
            atomic_json(remote / "policy-membership.json", request)
            await asyncio.wait_for(reconciling, timeout=3)
            assert read_json(s.pool.ack_path)["revision"] == 1
            assert s.endpoints[target].gate.attestation["membership_revision"] == 1
            assert s.endpoints[target].gate.attestation["generation"] == request["generation"]
        finally:
            reconciling.cancel()
            await asyncio.gather(reconciling, return_exceptions=True)

    asyncio.run(check())


def hold_candidate_health(pool, probing, healthy):
    factory = pool.endpoint_factory

    def candidate(record):
        endpoint = factory(record)
        get = endpoint.get

        async def health(path, *, timeout):
            if path == "/health" and not healthy.is_set():
                probing.set()
                return httpx.Response(503, request=httpx.Request("GET", "http://engine/health"))
            return await get(path, timeout=timeout)

        endpoint.get = health
        return endpoint

    pool.endpoint_factory = candidate


@pytest.mark.parametrize("proposal_timing", ["before_publication", "during_pause"])
def test_unhealthy_join_candidate_does_not_block_committed_fanout_publication(serving, proposal_timing):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        probing, healthy = asyncio.Event(), asyncio.Event()
        paused, finish_pause = asyncio.Event(), asyncio.Event()
        hold_candidate_health(s.pool, probing, healthy)

        async def hold_pause(command):
            if command["action"] == "pause" and command["artifact"]["step"] == 1:
                paused.set()
                await finish_pause.wait()

        s.endpoints["a"].operation_hook = hold_pause
        wire_serving_errors(s.endpoints["a"], asyncio.Event())
        first = s.artifact(1)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", first, immutable=True)

        async def update(step):
            async with s.pool.publication_lock:
                return await s.pool.update_weights(None, step=step)

        updating, reconciling = None, None
        try:
            if proposal_timing == "during_pause":
                updating = asyncio.create_task(update(1))
                await wait_for_barrier(paused, updating)
            s.request([s.member("a"), s.member("b")], revision=1)
            reconciling = asyncio.create_task(s.pool.reconcile())
            await wait_for_barrier(probing, reconciling)
            if updating is None:
                updating = asyncio.create_task(update(1))
                await wait_for_barrier(paused, updating)
            finish_pause.set()
            assert await asyncio.wait_for(updating, timeout=3) is True
            assert s.pool.revision == 0 and not s.endpoints["a"].paused
            second = s.artifact(2)
            atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_2.json", second, immutable=True)
            assert await asyncio.wait_for(update(2), timeout=3) is True
            assert s.endpoints["a"].gate.attestation["artifact"] == second
            assert not s.endpoints["a"].paused and not reconciling.done()
            healthy.set()
            await asyncio.wait_for(reconciling, timeout=3)
            assert read_json(s.pool.ack_path)["revision"] == 1
            assert s.pool.adopted == {"a": second, "b": second}
        finally:
            finish_pause.set()
            healthy.set()
            operations = [task for task in (updating, reconciling) if task is not None]
            for task in operations:
                task.cancel()
            await asyncio.gather(*operations, return_exceptions=True)

    asyncio.run(check())


def test_takeover_refences_paused_committed_engine_before_waiting_for_join_candidate(serving):
    async def check():
        s = serving
        committed = s.request([s.member("a")])
        await s.pool.reconcile()
        old_ack = s.pool.ack_path.read_bytes()
        initial = s.pool.adopted["a"]
        await s.pool._control("a", s.pool.members["a"], initial, committed, "pause", await s.pool._get_pin(initial))
        assert s.endpoints["a"].paused
        probing, healthy = asyncio.Event(), asyncio.Event()
        hold_candidate_health(s.pool, probing, healthy)
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        request = s.request([s.member("a"), s.member("b")], revision=1)
        request.update(term=2, writer_term=1)
        atomic_json(s.pool.membership_path, request)
        reconciling = asyncio.create_task(s.pool.reconcile())
        try:
            await wait_for_barrier(probing, reconciling)
            assert (s.pool.term, s.pool.writer_term, s.pool.revision) == (2, 1, 0)
            assert set(s.pool.members) == {"a"} and s.pool.ack_path.read_bytes() == old_ack
            assert not s.endpoints["a"].paused
            assert s.endpoints["a"].gate.attestation["term"] == 2
            assert s.endpoints["a"].gate.attestation["membership_revision"] == 0
            publication = s.artifact(1)
            atomic_json(
                Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", publication, immutable=True
            )
            assert s.pool.publication(1) == publication and s.pool.latest_publication(0) == publication
            async with s.pool.publication_lock:
                assert await s.pool.update_weights(None, step=1) is True
            assert not s.endpoints["a"].paused and not reconciling.done()
            assert s.pool.ack_path.read_bytes() == old_ack
            healthy.set()
            await asyncio.wait_for(reconciling, timeout=3)
            assert read_json(s.pool.ack_path)["revision"] == 1
            assert s.pool.adopted == {"a": publication, "b": publication}
        finally:
            healthy.set()
            reconciling.cancel()
            await asyncio.gather(reconciling, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("interrupted_action", ["adopt", "resume"])
def test_same_term_fencing_keeps_pending_publication_paused_until_watcher_retry(serving, interrupted_action):
    async def check():
        s = serving
        members = [s.member("a"), s.member("b")]
        s.request(members)
        await s.pool.reconcile()
        artifact = s.artifact(1)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", artifact, immutable=True)
        entered, finish = asyncio.Event(), asyncio.Event()
        policy = SimpleNamespace(version=0)

        async def held(command):
            if command["membership_revision"] == 0 and command["action"] == interrupted_action:
                entered.set()
                await finish.wait()

        s.endpoints["a"].operation_hook = held
        for endpoint in s.endpoints.values():
            wire_serving_errors(endpoint, asyncio.Event())

        async def update():
            async with s.pool.publication_lock:
                return await s.pool.update_weights(None, step=1)

        updating = asyncio.create_task(update())
        try:
            await wait_for_barrier(entered, updating)
            request = s.request(members, revision=1)
            request.update(publication_hold=True, closed_step=1)
            atomic_json(s.pool.membership_path, request)  # Owner PARKING → FENCING; no new member or owner.
            finish.set()
            assert await asyncio.wait_for(updating, 3) is False
            s.calls.clear()
            await asyncio.wait_for(s.pool.reconcile(), 3)
            ack = read_json(s.pool.ack_path)
            assert (ack["term"], ack["generation"], ack["revision"]) == (1, 0, 1)
            assert ack["adopted"] == {"a": artifact, "b": artifact}
            assert all(endpoint.gate.attestation["membership_revision"] == 1 for endpoint in s.endpoints.values())
            assert all(endpoint.paused for endpoint in s.endpoints.values())
            assert not any(action == "resume" for _, action in s.calls)
            assert policy.version == ack["settled_policy_step"] == 0
            assert s.pool.pending_artifact == artifact and s.pool.permits_publication(1)
            # This is the watcher's existing retry order, not an atomic token-version claim.
            async with s.pool.publication_lock:
                assert await s.pool.update_weights(None, step=1) is True
                policy.version = 1
                s.pool.publication_settled(1)
            assert read_json(s.pool.ack_path)["settled_policy_step"] == policy.version == 1
            assert s.pool.pending_artifact is None
            assert all(not endpoint.paused for endpoint in s.endpoints.values())
        finally:
            finish.set()
            updating.cancel()
            await asyncio.gather(updating, return_exceptions=True)

    asyncio.run(check())


def test_new_membership_fence_during_locked_publication_releases_for_reconciliation_without_losing_pending_cut(serving):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        artifact = s.artifact(1)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", artifact, immutable=True)
        entered, finish = asyncio.Event(), asyncio.Event()

        async def held(command):
            if command["membership_revision"] == 0 and command["action"] == "adopt":
                entered.set()
                await finish.wait()

        s.endpoints["a"].operation_hook = held
        wire_serving_errors(s.endpoints["a"], asyncio.Event())

        async def update():
            async with s.pool.publication_lock:
                return await s.pool.update_weights(None, step=1)

        updating = asyncio.create_task(update())
        reconciling = None
        try:
            await wait_for_barrier(entered, updating)
            assert s.pool.publication_lock.locked()
            request = s.request([s.member("a"), s.member("b")], revision=1)
            request.update(publication_hold=True, closed_step=1)
            atomic_json(s.pool.membership_path, request)
            reconciling = asyncio.create_task(s.pool.reconcile())
            finish.set()
            assert await asyncio.wait_for(updating, timeout=3) is False
            await asyncio.wait_for(reconciling, timeout=3)
            assert s.pool.pending_artifact == artifact
            ack = read_json(s.pool.ack_path)
            assert ack["revision"] == 1 and ack["settled_policy_step"] == 0
            assert ack["adopted"] == {"a": artifact, "b": artifact}
            assert all(endpoint.paused for endpoint in s.endpoints.values())
            async with s.pool.publication_lock:
                assert await s.pool.update_weights(None, step=1) is True
            s.pool.publication_settled(1)
            assert read_json(s.pool.ack_path)["settled_policy_step"] == 1
        finally:
            finish.set()
            operations = [task for task in (updating, reconciling) if task is not None]
            for task in operations:
                task.cancel()
            await asyncio.gather(*operations, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("mismatch", ["future_term", "identity", "generation", "unit"])
def test_matching_revision_or_future_owner_mismatch_is_not_a_retryable_projection(serving, mismatch):
    async def check():
        s = serving
        request = s.request([s.member("a")])
        await s.pool.reconcile()
        endpoint = s.endpoints["a"]
        remote = s.root / "serving-projection"
        remote.mkdir()
        atomic_json(remote / "authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1))
        invalid = copy.deepcopy(request)
        if mismatch == "future_term":
            invalid["term"] = 2
        elif mismatch == "identity":
            invalid["attempt_uid"] = "another-attempt"
        elif mismatch == "generation":
            invalid["generation"] = 1
        else:
            invalid["members"] = []
        atomic_json(remote / "policy-membership.json", invalid)
        endpoint.gate.context.update(control_dir=str(remote), authority_path=str(remote / "authority.json"))
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", s.artifact(1), immutable=True)
        s.calls.clear()
        with pytest.raises(ServingFenceError):
            await s.pool.update_weights(None, step=1)
        assert s.calls == []

    asyncio.run(check())


def test_grant_advance_between_update_and_publication_reads_waits_without_false_missing_artifact(serving):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        publication = s.pool.publication

        def race(step):
            atomic_json(
                Path(s.context["control_dir"]) / "authority.json",
                dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
            )
            return publication(step)

        s.pool.publication = race
        assert await s.pool.update_weights(None, step=1) is False
        s.pool.publication = publication
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1),
        )
        with pytest.raises(RuntimeError, match="lacks an immutable publication"):
            await s.pool.update_weights(None, step=1)

    asyncio.run(check())


def test_pin_churn_waits_for_heartbeat_but_retirement_revision_publishes_fresh_counts(serving, monkeypatch):
    from prime_rl.utils.elastic_execution import pool as pool_module

    async def check():
        s = serving
        clock, writes = [time.monotonic()], []
        monkeypatch.setattr(pool_module, "time", SimpleNamespace(time=time.time, monotonic=lambda: clock[0]))
        write = pool_module.atomic_json

        def observed_write(path, record, **kwargs):
            if path == s.pool.ack_path:
                writes.append(record)
            return write(path, record, **kwargs)

        monkeypatch.setattr(pool_module, "atomic_json", observed_write)
        reads = []
        lock_requested = asyncio.Event()
        original_read = pool_module.read_json
        original_acquire = s.pool.publication_lock.acquire

        def observe_read(path, *args, **kwargs):
            reads.append(Path(path).name)
            return original_read(path, *args, **kwargs)

        async def observe_acquire():
            lock_requested.set()
            return await original_acquire()

        monkeypatch.setattr(pool_module, "read_json", observe_read)
        monkeypatch.setattr(s.pool.publication_lock, "acquire", observe_acquire)
        s.request([s.member("a"), s.member("b")])
        await s.pool.reconcile()
        client = s.pool.train_clients[0]
        reads.clear()
        lock_requested.clear()
        for index in range(50):
            s.pool.pin_group(f"group-{index}", client)
            clock[0] += 0.05
            await s.pool.reconcile()
        assert len(writes) == 1 and read_json(s.pool.ack_path)["pins"] == {}
        # An unchanged committed membership costs one file read and two grant reads, no lock.
        assert (
            reads.count("policy-membership.json") == 50
            and reads.count("authority.json") == 100
            and not lock_requested.is_set()
        )
        s.request([s.member("a", "retiring"), s.member("b")], revision=1)
        await s.pool.reconcile()
        ack = read_json(s.pool.ack_path)
        assert len(writes) == 2 and ack["revision"] == 1 and ack["pins"] == {"a": 50}
        for index in range(50):
            s.pool.release_group(f"group-{index}")
        await s.pool.reconcile()
        assert len(writes) == 2 and read_json(s.pool.ack_path)["pins"] == {"a": 50}
        clock[0] += 5
        await s.pool.reconcile()
        assert len(writes) == 3 and read_json(s.pool.ack_path)["pins"] == {}
        s.request([s.member("b")], revision=2)
        await s.pool.reconcile()
        assert len(writes) == 4 and read_json(s.pool.ack_path)["revision"] == 2
        # While a publication holds the lock, even the stable heartbeat waits for it.
        clock[0] += 5
        async with s.pool.publication_lock:
            lock_requested.clear()
            stable = asyncio.create_task(s.pool.reconcile())
            await asyncio.wait_for(lock_requested.wait(), timeout=2)
            assert not stable.done() and len(writes) == 4
        await stable
        assert len(writes) == 5 and read_json(s.pool.ack_path)["revision"] == 2

    asyncio.run(check())


@pytest.mark.parametrize("mismatch", [None, "dtype", "parsed_tokenizer", "multiple_api"])
def test_normal_vllm_resolution_must_match_opaque_serving_identity(mismatch):
    parsed = dict(
        model="/pinned/model", tokenizer=None, dtype="auto", revision=None, tokenizer_revision=None, enable_lora=False
    )
    context = {
        "serving_config": parsed,
        "resolved_serving_config": {"model": "/pinned/model", "tokenizer": "/pinned/model", "dtype": "bfloat16"},
    }
    args = SimpleNamespace(**parsed, headless=False, api_server_count=1)
    model_config = SimpleNamespace(model="/pinned/model", tokenizer="/pinned/model", dtype="torch.bfloat16")
    if mismatch == "dtype":
        model_config.dtype = "torch.float16"
    elif mismatch == "parsed_tokenizer":
        args.tokenizer = "/different/tokenizer"
    elif mismatch == "multiple_api":
        args.api_server_count = 2
    if mismatch is None:
        assert validate_serving_config(context, args, model_config) == context["resolved_serving_config"]
    else:
        with pytest.raises(ServingFenceError):
            validate_serving_config(context, args, model_config)


def _publish(s, step, mutate=None):
    publication = s.artifact(step)
    if mutate is not None:
        mutate(Path(publication["path"]) / "weights.bin")
    atomic_json(Path(s.context["canonical_dir"]) / f"policy-publications/step_{step}.json", publication, immutable=True)
    return publication


@pytest.mark.parametrize("fault", ["authority", "shard", "persistent_shard", "pin_churn", "engine", "after_pause"])
def test_serving_retries_one_pre_mutation_read_and_keeps_uncertain_mutations_fenced(serving, monkeypatch, fault):
    from prime_rl.utils.elastic_execution import storage

    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        endpoint = s.endpoints["a"]
        s.calls.clear()
        artifact = _publish(s, 1)
        failures = 0

        def stale():
            nonlocal failures
            failures += 1
            raise OSError(errno.ESTALE, "injected stale handle")

        validate, digest = endpoint.gate.validate, storage._digest_once

        def validate_command(command):
            if fault == "authority" and not failures or fault == "after_pause" and endpoint.paused:
                stale()
            return validate(command)

        def read_shard(path):
            nonlocal failures
            if Path(path).name == "weights.bin":
                if fault == "pin_churn":
                    failures += 1
                    raise storage.ArtifactCtimeChanged(errno.EAGAIN, "injected pin churn")
                if fault == "persistent_shard" or fault == "shard" and not failures:
                    stale()
            return digest(path)

        async def engine(command):
            if fault == "engine" and command["action"] == "pause":
                stale()  # pause already changed the engine

        monkeypatch.setattr(endpoint.gate, "validate", validate_command)
        monkeypatch.setattr(storage, "_digest_once", read_shard)
        endpoint.operation_hook = engine
        async with pool.publication_lock:
            if fault in ("authority", "shard"):
                assert await pool.update_weights(None, step=1)
                pool.publication_settled(1)
                assert endpoint.gate.attestation["artifact"] == artifact and failures == 1
                second = _publish(s, 2)
                assert await pool.update_weights(None, step=2)
                pool.publication_settled(2)
                assert endpoint.gate.attestation["artifact"] == second and pool.settled_policy_step == 2
                assert s.calls == [("a", action) for action in ("pause", "adopt", "resume")] * 2
            else:
                with pytest.raises(OSError, match="pin churn" if fault == "pin_churn" else "stale handle"):
                    await pool.update_weights(None, step=1)
                monkeypatch.setattr(endpoint.gate, "validate", validate)
                with pytest.raises(ServingFenceError, match="previous serving mutation failed"):
                    await pool.update_weights(None, step=1)
                assert pool.adopted["a"]["step"] == 0 and pool.settled_policy_step == 0
                assert (failures, s.calls) == (
                    (2, []) if fault in ("persistent_shard", "pin_churn") else (1, [("a", "pause")])
                )

    asyncio.run(check())


def test_each_engine_byte_verifies_each_publication_once_and_before_it_pauses(serving, monkeypatch):
    from prime_rl.utils.elastic_execution import serving as serving_module
    from prime_rl.utils.elastic_execution import storage

    original = serving_module.verify_weight_manifest
    payload_hashes = []

    def counted(root, manifest, *args, **kwargs):
        serving.calls.append(("verify", str(root)))
        return original(root, manifest, *args, **kwargs)

    monkeypatch.setattr(serving_module, "verify_weight_manifest", counted)
    digest = storage._digest
    monkeypatch.setattr(storage, "_digest", lambda path: payload_hashes.append(Path(path).name) or digest(path))

    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a"), s.member("b")])
        await pool.reconcile()
        for step in (1, 2):
            _publish(s, step)  # the producer's own manifest pass is not counted
            s.calls.clear(), payload_hashes.clear()
            async with pool.publication_lock:
                assert await pool.update_weights(None, step=step) is True
            assert {uid: value["step"] for uid, value in pool.adopted.items()} == {"a": step, "b": step}
            # One payload pass per engine (none by the orchestrator-side pin), none at adopt.
            assert payload_hashes.count("weights.bin") == 2
            assert len([call for call in s.calls if call[0] == "verify"]) == 2
            first_adopt = min(s.calls.index((uid, "adopt")) for uid in ("a", "b"))
            assert all(index < first_adopt for index, call in enumerate(s.calls) if call[0] == "verify")

    asyncio.run(check())


def test_single_engine_hashes_before_pause_and_not_inside_the_pause_window(serving, monkeypatch):
    from prime_rl.utils.elastic_execution import serving as serving_module

    original = serving_module.verify_weight_manifest

    def counted(root, manifest, *args, **kwargs):
        serving.calls.append(("a", "verify", serving.endpoints["a"].paused))
        return original(root, manifest, *args, **kwargs)

    monkeypatch.setattr(serving_module, "verify_weight_manifest", counted)

    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        s.calls.clear()
        _publish(s, 1)
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=1) is True
        assert s.calls == [("a", "verify", False), ("a", "pause"), ("a", "adopt"), ("a", "resume")]

    asyncio.run(check())


def test_corrupt_publication_bytes_fail_before_any_engine_pauses(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        before = dict(pool.adopted)
        s.calls.clear()
        # Same size, different bytes: the pin's stat inventory passes; the engine's hash must not.
        _publish(s, 1, mutate=lambda path: path.write_bytes(b"X" + path.read_bytes()[1:]))
        async with pool.publication_lock:
            with pytest.raises(Exception, match="mismatch"):
                await pool.update_weights(None, step=1)
        assert s.calls == [] and not s.endpoints["a"].paused and pool.adopted == before

    asyncio.run(check())


@pytest.mark.parametrize(("cpus", "corrupt"), [(2, False), (2, True), (1, False)])
def test_engine_bounds_shard_verification_and_fails_before_pause(serving, monkeypatch, cpus, corrupt):
    from prime_rl.utils.elastic_execution import storage

    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        before = dict(pool.adopted)
        s.calls.clear()
        shards = ("first-shard.bin", "other-shard.bin")
        publication = s.artifact(1, extra_shards=shards)
        if corrupt:
            (Path(publication["path"]) / shards[0]).write_bytes(b"x" * len(shards[0]))
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", publication, immutable=True)

        together = threading.Barrier(cpus)
        readers = set()
        finished = []
        digest = storage.artifact_digest

        def read(root, name):
            if name in shards:
                readers.add(threading.get_ident())
                together.wait(timeout=5)
            result = digest(root, name)
            finished.append(name)
            return result

        monkeypatch.setattr(storage, "_MIN_PARALLEL_SHARD", len(shards[0]))
        monkeypatch.setattr(storage.os, "sched_getaffinity", lambda _: set(range(cpus)), raising=False)
        monkeypatch.setattr(storage, "artifact_digest", read)
        async with pool.publication_lock:
            if corrupt:
                with pytest.raises(Exception, match="mismatch"):
                    await pool.update_weights(None, step=1)
                assert s.calls == [] and not s.endpoints["a"].paused and pool.adopted == before
            else:
                assert await pool.update_weights(None, step=1)
                assert s.calls == [("a", "pause"), ("a", "adopt"), ("a", "resume")]
        assert len(readers) == cpus
        assert all(finished.count(shard) == 1 for shard in shards)

    asyncio.run(check())


@pytest.mark.parametrize("tamper", ["size", "extra"])
def test_reader_pin_inventory_rejects_changed_size_or_extra_files(serving, tamper):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        publication = s.artifact(1)
        root = Path(publication["path"])
        if tamper == "size":
            (root / "weights.bin").write_bytes(b"weights-1 but longer")
        else:
            (root / "unverified.bin").write_bytes(b"x")
            # The manifest names one file; the pin links only named files, so add it to the pin.
        if tamper == "extra":
            pin = Path(s.context["scratch_dir"]) / "policy-reader-pins" / publication["sha256"] / "payload"
            pin.mkdir(parents=True)
            (pin / "unverified.bin").write_bytes(b"x")
        with pytest.raises(ValueError, match="inventory"):
            await pool._get_pin(publication)
        assert not (Path(s.context["scratch_dir"]) / "policy-reader-pins" / publication["sha256"]).exists()

    asyncio.run(check())


def test_owner_superseded_during_pause_hash_never_pauses_the_engine(serving, monkeypatch):
    from prime_rl.utils.elastic_execution import serving as serving_module

    original = serving_module.verify_weight_manifest

    def slow_hash_while_owner_advances(root, manifest, *args, **kwargs):
        result = original(root, manifest, *args, **kwargs)
        atomic_json(
            Path(serving.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        return result

    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        _publish(s, 1)
        s.calls.clear()
        monkeypatch.setattr(serving_module, "verify_weight_manifest", slow_hash_while_owner_advances)
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=1) is False  # superseded, not paused
        assert s.calls == [] and not s.endpoints["a"].paused

    asyncio.run(check())


def test_branch_fence_refuses_another_branchs_publication_and_commands(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        record = s.artifact(1)
        atomic_json(Path(s.context["canonical_dir"]) / "policy-publications/step_1.json", record, immutable=True)
        assert pool.publication(1)["step"] == 1  # branch 0: today's identity
        pool.context = {**pool.context, "branch_id": "attempt.b1"}
        with pytest.raises(ValueError, match="different attempt"):
            pool.publication(1)  # a branch-0 record cannot feed branch 1, even if it were visible
        gate = s.endpoints["a"].gate
        gate.context = {**gate.context, "branch_id": "attempt.b1"}
        command = {"artifact": {**record, "branch_id": "attempt.b1"}, "branch_id": "attempt"}
        with pytest.raises(ServingFenceError, match="execution branch"):
            gate.validate({**_command_shell(gate), **command})
        with pytest.raises(ServingFenceError, match="execution branch"):
            gate.validate({**_command_shell(gate), "branch_id": "attempt.b1", "artifact": record})

    asyncio.run(check())


def _command_shell(gate):
    context = gate.context
    return {
        "schema_version": 2,
        "source": "probe",
        "sequence": 0,
        **{key: context[key] for key in ("run_uid", "attempt_uid", "pod_uid", "incarnation", "serving_identity")},
        "term": 1,
        "generation": 0,
        "operation_id": "probe",
        "membership_revision": 0,
        "publication_hold": False,
        "closed_step": None,
    }


def _unreachable(endpoint):
    """The pod is gone: every request to this engine fails in transport."""

    async def gone(*args, **kwargs):
        raise httpx.ConnectError("Engine is gone")

    endpoint.post = endpoint.get = gone


@pytest.mark.parametrize("leaves", ["retiring", "omitted"])
def test_prepared_unit_is_outside_the_publication_fanout_and_leaves_without_contact(serving, leaves):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        pool.pin_group("open-group", pool.train_clients[0])
        s.request([s.member("a"), s.member("new", "prepared")], revision=1)
        await pool.reconcile()
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["fanout"], ack["prepared"], sorted(ack["adopted"])) == (
            "ACK",
            ["a"],
            ["new"],
            ["a", "new"],
        )
        assert [client.base_url for client in pool.train_clients + pool.eval_clients] == ["http://a/v1"] * 2
        assert pool.admin_clients == [s.endpoints["a"]]
        with pytest.raises(RuntimeError, match="unattested/retiring"):
            pool.pin_group("stray", s.endpoints["new"].train_clients[0])

        _unreachable(s.endpoints["new"])
        s.calls.clear()
        _publish(s, 1)
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=1) is True
        pool.publication_settled(1)
        assert s.calls == [("a", "pause"), ("a", "adopt"), ("a", "resume")] and not s.endpoints["a"].paused

        s.request([s.member("a")] + ([s.member("new", "retiring")] if leaves == "retiring" else []), revision=2)
        await pool.reconcile()
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["revision"], ack["fanout"], ack["prepared"]) == ("ACK", 2, ["a"], [])
        assert ack["withdrawn"] == (["new"] if leaves == "retiring" else []) and "new" not in ack["adopted"]
        assert ack["settled_policy_step"] == 1 and ack["pins"] == {"a": 1}
        assert s.endpoints["new"].closed and "new" not in pool.endpoints and set(pool.members) == {"a"}
        assert s.calls == [("a", "pause"), ("a", "adopt"), ("a", "resume")]  # nothing was asked of either engine

    asyncio.run(check())


def test_prepared_unit_is_never_caught_up_under_the_publication_lock_before_it_is_routed(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        factory = pool.endpoint_factory

        def racing(record):
            endpoint = factory(record)

            async def publish_during_first_load(command):
                # The next step is published and settled before this reconcile reaches the lock.
                if command["action"] == "resume" and pool.latest_artifact is None:
                    _publish(s, 1)
                    async with pool.publication_lock:
                        assert await pool.update_weights(None, step=1) is True

            endpoint.operation_hook = publish_during_first_load
            return endpoint

        pool.endpoint_factory = racing
        s.calls.clear()
        s.request([s.member("a"), s.member("new", "prepared")], revision=1)
        await pool.reconcile()
        # Committed one step behind: staying prepared costs the publication lock nothing.
        assert [call for call in s.calls if call[0] == "new"] == [("new", "pause"), ("new", "adopt"), ("new", "resume")]
        assert {uid: ref["step"] for uid, ref in pool.adopted.items()} == {"a": 1, "new": 0}
        assert read_json(pool.ack_path)["prepared"] == ["new"] and pool.members["new"]["state"] == "prepared"

        s.endpoints["new"].operation_hook = None
        s.calls.clear()
        s.request([s.member("a"), s.member("new")], revision=2)
        await pool.reconcile()
        # Routed only once it serves what the fanout serves; the committed unit is not touched.
        assert s.calls == [("new", "pause"), ("new", "adopt"), ("new", "resume")]
        assert {uid: ref["step"] for uid, ref in pool.adopted.items()} == {"a": 1, "new": 1}
        ack = read_json(pool.ack_path)
        assert (ack["revision"], ack["routable"], ack["prepared"]) == (2, ["a", "new"], [])
        s.request([s.member("a"), s.member("new", "prepared")], revision=3)
        with pytest.raises(ValueError, match="cannot return to prepared"):
            await pool.reconcile()

    asyncio.run(check())


def test_withdrawal_during_final_resume_keeps_prepared_unit_out_of_routing(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a"), s.member("b", "prepared")])
        await pool.reconcile()
        _publish(s, 1)
        async with pool.publication_lock:
            await pool.update_weights(None, step=1)

        async def withdraw(command):
            if command["action"] == "resume":
                s.request([s.member("a"), s.member("b", "retiring")], revision=2)

        s.endpoints["b"].operation_hook = withdraw
        s.request([s.member("a"), s.member("b")], revision=1)
        await pool.reconcile()
        assert read_json(pool.ack_path)["revision"] == 0
        assert [client.base_url for client in pool.train_clients] == ["http://a/v1"]
        await pool.reconcile()
        ack = read_json(pool.ack_path)
        assert (ack["revision"], ack["withdrawn"], ack["routable"]) == (2, ["b"], ["a"])
        assert s.endpoints["b"].closed and "b" not in pool.adopted

    asyncio.run(check())


def test_prepared_units_catch_up_together_and_one_failure_rejects_the_route_without_touching_the_fanout(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        s.request([s.member("a"), s.member("b", "prepared"), s.member("c", "prepared")], revision=1)
        await pool.reconcile()
        _publish(s, 1)
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=1) is True
        loading, both = set(), asyncio.Event()

        async def overlap(command):
            if command["action"] == "pause":
                loading.add(command["unit_uid"])
                if loading == {"b", "c"}:
                    both.set()
                await asyncio.wait_for(both.wait(), 3)  # a sequential catch-up would time out here

        for uid in ("b", "c"):
            s.endpoints[uid].operation_hook = overlap
        s.endpoints["c"].fail = True
        s.calls.clear()
        route = s.request([s.member("a"), s.member("b"), s.member("c")], revision=2)
        await pool.reconcile()
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["revision"], ack["unit_uid"]) == ("REJECTED", 2, "c") and "load failed" in ack[
            "error"
        ]
        assert (ack["committed_revision"], ack["fanout"], ack["prepared"]) == (1, ["a"], ["b", "c"])
        assert {uid: member["state"] for uid, member in pool.members.items()} == {
            "a": "routable",
            "b": "prepared",
            "c": "prepared",
        }
        assert [call for call in s.calls if call[0] == "a"] == [] and not s.endpoints["a"].paused
        # The fanout it serves keeps publishing while the owner decides.
        _publish(s, 2)
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=2) is True
        assert [call for call in s.calls if call[0] == "a"] == [("a", "pause"), ("a", "adopt"), ("a", "resume")]

        # Fresh engines for the same units, prepared again and one step behind when they are routed.
        for uid in ("b", "c"):
            s.endpoints.pop(uid)
            pool.endpoints.pop(uid)
            pool.adopted.pop(uid, None)
        s.request([s.member("a"), s.member("b", "prepared"), s.member("c", "prepared")], revision=3)
        await pool.reconcile()
        assert read_json(pool.ack_path)["prepared"] == ["b", "c"] and route != pool.last_request
        _publish(s, 3)
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=3) is True
        loading.clear()
        both.clear()
        for uid in ("b", "c"):
            s.endpoints[uid].operation_hook = overlap
        s.request([s.member("a"), s.member("b"), s.member("c")], revision=4)
        await pool.reconcile()
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["revision"], ack["routable"]) == ("ACK", 4, ["a", "b", "c"]) and loading == {
            "b",
            "c",
        }
        assert {ref["step"] for ref in pool.adopted.values()} == {3}

    asyncio.run(check())


@pytest.mark.parametrize("candidate", ["healthy", "gone"])
def test_takeover_refences_a_prepared_unit_before_it_can_be_routed_and_never_through_the_fanout(serving, candidate):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        request = s.request([s.member("a"), s.member("new", "prepared")], revision=1)
        await pool.reconcile()
        assert s.endpoints["new"].gate.attestation["term"] == 1
        if candidate == "gone":
            _unreachable(s.endpoints["new"])
        s.calls.clear()
        atomic_json(
            Path(s.context["control_dir"]) / "authority.json",
            dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
        )
        request = {**request, "term": 2, "writer_term": 1, "revision": 2, "operation_id": "new-owner"}
        atomic_json(pool.membership_path, request)
        await pool.reconcile()
        ack = read_json(pool.ack_path)
        # The committed unit is re-fenced and serving under the new owner either way.
        assert s.endpoints["a"].gate.attestation["term"] == 2 and not s.endpoints["a"].paused
        assert ("a", "pause") in s.calls and s.calls[-1][1] == "resume"
        assert (ack["fanout"], ack["prepared"]) == (["a"], ["new"])
        if candidate == "gone":
            assert (ack["status"], ack["unit_uid"], ack["committed_term"], ack["committed_revision"]) == (
                "REJECTED",
                "new",
                2,
                1,
            )
            assert [call for call in s.calls if call[0] == "new"] == []
            return
        assert (ack["status"], ack["term"], ack["revision"]) == ("ACK", 2, 2)
        assert s.endpoints["new"].gate.attestation["term"] == 2 and pool.fenced == {"a": (2, 0), "new": (2, 0)}
        # Already under this owner's fence and current: routing it now loads nothing.
        s.calls.clear()
        request = {**request, "revision": 3, "operation_id": "route"}
        request["members"] = [s.member("a"), s.member("new")]
        atomic_json(pool.membership_path, request)
        await pool.reconcile()
        assert s.calls == [] and read_json(pool.ack_path)["routable"] == ["a", "new"]

    asyncio.run(check())


def test_evaluation_clients_rotate_on_their_own_cursor_and_each_group_keeps_its_client(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a"), s.member("b")])
        await pool.reconcile()
        a, b = (s.endpoints[uid].eval_clients[0] for uid in ("a", "b"))

        async def group(name, hold=False):
            client = await pool.get_eval_client()
            pool.pin_group(name, client)
            if not hold:
                pool.release_group(name)
            return client

        # Sequential groups release their pin before the next selection: the pin count is always 0.
        assert [await group(f"sequential-{index}") for index in range(4)] == [a, b, a, b]
        # A steady number of pinned groups: the pin count never changes either.
        pool.pin_group("train-1", pool.train_clients[0])
        pool.pin_group("train-2", pool.train_clients[0])
        assert [await group(f"steady-{index}") for index in range(4)] == [a, b, a, b]
        # A held group keeps the unit it was given, whatever is selected afterwards.
        held = await group("held", hold=True)
        assert [await group(f"later-{index}") for index in range(3)] == [b, a, b]
        assert pool.group_pins["held"] == "a" and held is a
        # The cursor follows the routable set as it is now.
        s.request([s.member("a", "retiring"), s.member("b")], revision=1)
        await pool.reconcile()
        assert [await group(f"after-{index}") for index in range(3)] == [b, b, b]
        assert pool.group_pins["held"] == "a"  # the retiring unit still serves its open group
        s.request([s.member("a", "retiring")], revision=2)
        with pytest.raises(RuntimeError, match="zero pinned groups|final routable"):
            await pool.reconcile()

    asyncio.run(check())


def lose_control(endpoint, action, error, when, *, losses=1, on_loss=None):
    """Drop the pool's connection on `losses` exchanges of one action: before the command arrives,
    during its operation or after it finished. The engine side runs on, as behind a real lost socket."""
    post, sent, served = endpoint.post, [], []
    entered, resent = asyncio.Event(), asyncio.Event()

    async def hold(command):
        if command["action"] == action:
            entered.set()
            await resent.wait()

    async def wire(path, *, json, timeout):
        if json["action"] != action:
            return await post(path, json=json, timeout=timeout)
        sent.append(json)
        if len(sent) > losses:
            resent.set()
            return await post(path, json=json, timeout=timeout)
        if when != "before":
            served.append(asyncio.ensure_future(post(path, json=json, timeout=timeout)))
            served[-1].add_done_callback(lambda task: task.cancelled() or task.exception())
            if when == "during":
                await wait_for_barrier(entered, served[-1])
            else:
                await asyncio.wait(served[-1:])
        if on_loss is not None:
            on_loss()
        raise error("connection lost")

    if when == "during":
        endpoint.operation_hook = hold
    endpoint.post = wire
    return sent


@pytest.mark.parametrize(
    "when, error",
    [("before", httpx.WriteError), ("during", httpx.ReadError), ("after", httpx.RemoteProtocolError)],
)
def test_lost_adopt_connection_resends_the_exact_command_onto_one_engine_mutation(serving, when, error):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        endpoint, artifact = s.endpoints["a"], _publish(s, 1)
        sent = lose_control(endpoint, "adopt", error, when)
        s.calls.clear()
        async with pool.publication_lock:
            assert await asyncio.wait_for(pool.update_weights(None, step=1), 3) is True
        assert len(sent) == 2 and sent[0] == sent[1]
        assert s.calls == [("a", "pause"), ("a", "adopt"), ("a", "resume")] and not endpoint.paused
        assert endpoint.gate.attestation["artifact"] == pool.adopted["a"] == artifact
        assert not pool.uncertain_pins

    asyncio.run(check())


@pytest.mark.parametrize("ending", ["outage", "owner_grant", "typed_refusal", "load_error"])
def test_lost_adopt_resend_is_bounded_and_refenced_and_an_unknown_outcome_fails_closed(serving, ending):
    async def check():
        s, pool = serving, serving.pool
        request = s.request([s.member("a")])
        await pool.reconcile()
        endpoint, artifact = s.endpoints["a"], _publish(s, 1)
        ack = pool.ack_path.read_bytes()

        def fence_moves():
            if ending == "owner_grant":
                atomic_json(
                    Path(s.context["control_dir"]) / "authority.json",
                    dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
                )
            elif ending == "typed_refusal":
                moved = {**request, "generation": 1, "revision": 1, "operation_id": "restored-generation"}
                atomic_json(pool.membership_path, moved)

        wire_serving_errors(endpoint, asyncio.Event())
        endpoint.fail = ending == "load_error"
        losses = 99 if ending == "outage" else 1
        sent = lose_control(endpoint, "adopt", httpx.ReadError, "after", losses=losses, on_loss=fence_moves)
        s.calls.clear()
        failure = {"outage": (httpx.ReadError, "connection lost"), "load_error": (RuntimeError, "load failed")}
        async with pool.publication_lock:
            if ending in failure:
                with pytest.raises(failure[ending][0], match=failure[ending][1]):
                    await pool.update_weights(None, step=1)
            else:
                # A moved local grant sends nothing more; the gate refuses its cached success by type.
                assert await asyncio.wait_for(pool.update_weights(None, step=1), 3) is False
        assert len(sent) == {"outage": 1 + pool.control_replays, "owner_grant": 1}.get(ending, 2)
        assert all(command == sent[0] for command in sent)
        # One engine mutation whatever the wire did; nothing is resumed, claimed or settled on it.
        assert s.calls == [("a", "pause"), ("a", "adopt")] and endpoint.paused
        assert pool.adopted["a"]["step"] == 0 and artifact["sha256"] in pool.uncertain_pins
        assert pool.settled_policy_step == 0 and pool.ack_path.read_bytes() == ack

    asyncio.run(check())


def test_uncertain_pin_requires_attestation_from_each_affected_reader(serving, monkeypatch):
    async def check():
        s, pool = serving, serving.pool
        a, b = s.member("a"), s.member("b")
        request = s.request([a, b])
        await pool.reconcile()
        artifact = _publish(s, 1)

        async def timeout(*args, **kwargs):
            raise httpx.ReadTimeout("attestation lost")

        with monkeypatch.context() as transient:
            for member in (a, b):
                uid = member["unit_uid"]
                transient.setattr(s.endpoints[uid], "get", timeout)
                with pytest.raises(httpx.ReadTimeout):
                    await pool._adopt(uid, member, artifact, request)
        await pool._adopt("a", a, artifact, request)
        assert artifact["sha256"] in pool.uncertain_pins
        await pool._adopt("b", b, artifact, request)
        assert not pool.uncertain_pins

    asyncio.run(check())


def test_lost_attestation_read_resends_only_the_get(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        endpoint, artifact = s.endpoints["a"], _publish(s, 1)
        get, post, wire = endpoint.get, endpoint.post, []

        async def lossy_get(path, *, timeout):
            wire.append(path)
            if wire.count(path) == 1:
                raise httpx.ReadError("connection lost")
            return await get(path, timeout=timeout)

        async def observed_post(path, *, json, timeout):
            wire.append(json["action"])
            return await post(path, json=json, timeout=timeout)

        endpoint.get, endpoint.post = lossy_get, observed_post
        s.calls.clear()
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=1) is True
        assert wire == ["pause", "adopt", "/weight_info", "/weight_info", "resume"]
        assert s.calls == [("a", "pause"), ("a", "adopt"), ("a", "resume")] and not endpoint.paused
        assert endpoint.gate.attestation["artifact"] == pool.adopted["a"] == artifact

    asyncio.run(check())


def _record_posts(endpoint):
    """Every command the pool posts to this engine, and a second delivery of any one of them: what
    the original of a resent request is when it arrives after its replacement and later commands."""
    post, seen = endpoint.post, []

    async def record(path, *, json, timeout):
        seen.append(json)
        return await post(path, json=json, timeout=timeout)

    async def again(command):
        return await post("/elastic_control", json=command, timeout=1.0)

    endpoint.post = record
    return seen, again


def test_late_copy_of_an_older_command_cannot_pause_or_resume_the_engine(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        endpoint = s.endpoints["a"]
        seen, again = _record_posts(endpoint)
        _publish(s, 1)
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=1) is True
        pause, adopt, resume = seen
        assert pause["sequence"] < adopt["sequence"] < resume["sequence"]
        assert {command["source"] for command in seen} == {pool.control_source}
        s.calls.clear()
        # The original pause arrives after the publication it belonged to was resumed.
        with pytest.raises(ServingFenceError, match="behind"):
            await again(pause)
        assert not endpoint.paused and pool.train_clients
        # The engine's newest command may arrive again: it joins the finished operation.
        await again(resume)
        assert s.calls == [] and not endpoint.paused
        # The original resume arrives inside the next publication's fenced window, before its load.
        second = _publish(s, 2)
        request = read_json(pool.membership_path)
        await pool._control("a", pool.members["a"], second, request, "pause", await pool._get_pin(second))
        with pytest.raises(ServingFenceError, match="behind"):
            await again(resume)
        assert endpoint.paused and s.calls == [("a", "pause")]

    asyncio.run(check())


def test_late_adopt_cannot_replace_a_newer_revisions_attestation(serving):
    async def check():
        s, pool = serving, serving.pool
        s.request([s.member("a")])
        await pool.reconcile()
        endpoint = s.endpoints["a"]
        seen, again = _record_posts(endpoint)
        artifact = _publish(s, 1)
        async with pool.publication_lock:
            assert await pool.update_weights(None, step=1) is True
        adopt = seen[1]
        # A compatible addition advances the revision and the same artifact is attested under it.
        # The old revision's adopt still passes every fence, so only its number can stop it.
        request = s.request([s.member("a"), s.member("b")], revision=1)
        await pool._control("a", pool.members["a"], artifact, request, "adopt", await pool._get_pin(artifact))
        attested = dict(endpoint.gate.attestation)
        assert (adopt["action"], adopt["membership_revision"], attested["membership_revision"]) == ("adopt", 0, 1)
        endpoint.gate.validate(adopt)
        with pytest.raises(ServingFenceError, match="behind"):
            await again(adopt)
        assert endpoint.gate.attestation == attested

    asyncio.run(check())


def test_gate_applies_one_pools_commands_in_issue_order_only(serving):
    async def check():
        s = serving
        s.request([s.member("a")])
        await s.pool.reconcile()
        gate = s.endpoints["a"].gate
        newest = json.loads(gate.last_key)
        entered, finish, applied = asyncio.Event(), asyncio.Event(), []

        def numbered(offset, **changed):
            return {**newest, "action": "pause", "sequence": newest["sequence"] + offset, **changed}

        async def operate(command):
            applied.append(command["sequence"] - newest["sequence"])
            if applied == [1]:
                entered.set()
                await finish.wait()

        running = asyncio.create_task(gate.run(numbered(1), operate))
        await wait_for_barrier(entered, running)
        # Two later commands reach the busy gate in the wrong order. Both pass every fence and
        # wait; the one accepted first decides, and the other is behind it when its wait ends.
        later = asyncio.create_task(gate.run(numbered(3), operate))
        earlier = asyncio.create_task(gate.run(numbered(2), operate))
        await asyncio.sleep(0)
        finish.set()
        await running
        await later
        with pytest.raises(ServingFenceError, match="behind"):
            await earlier
        unnumbered = {key: value for key, value in numbered(4).items() if key != "sequence"}
        for refused, reason in (
            (numbered(3, operation_id="reused-number"), "behind"),
            (numbered(4, source="another-pool"), "another orchestrator pool"),
            (numbered(4, schema_version=1), "schema"),
            (unnumbered, "source and sequence"),
        ):
            with pytest.raises(ServingFenceError, match=reason):
                await gate.run(refused, operate)
        assert applied == [1, 3]
        await gate.run(numbered(3), operate)  # the newest command again: joined, not applied twice
        await gate.run(numbered(4), operate)
        assert applied == [1, 3, 4]

    asyncio.run(check())
