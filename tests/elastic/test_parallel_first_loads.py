"""Concurrent first loads of joining policy units: the real pool/gate protocol of test_policy_pool, CPU only."""

import asyncio
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from prime_rl.utils.elastic_execution.storage import atomic_json, read_json

try:
    from tests.elastic import test_policy_pool as shared
except ImportError:  # collected by basename when this directory is not an importable package
    import test_policy_pool as shared

serving = shared.serving  # the real PolicyMembershipPool + ServingOperationGate fixture, shared rather than copied
_publish, wait_for_barrier = shared._publish, shared.wait_for_barrier


async def core(s, *, unready=(), bad=()):
    """Commit `healthy` as the routed core, then observe every later candidate at its real gate.

    `unready` units answer /health with a real 503 until `ready`; `bad` units fail their first load.
    `hold(uid)` keeps a candidate inside its started pause. `duplicates` records any command sent to
    a unit while another command to that unit was still in flight, whichever request sent it.
    """
    s.request([s.member("healthy")])
    await s.pool.reconcile()
    w = SimpleNamespace(
        ready=asyncio.Event(),
        failed=asyncio.Event(),
        probed=defaultdict(asyncio.Event),
        paused=defaultdict(asyncio.Event),
        loaded=defaultdict(asyncio.Event),
        hold=None,
        warming=set(),
        peak=0,
        posting=Counter(),
        duplicates=[],
    )
    factory = s.pool.endpoint_factory

    def candidate(record):
        endpoint, uid = factory(record), record["unit_uid"]
        get, post = endpoint.get, endpoint.post

        async def health(path, *, timeout):
            if path == "/health":
                w.probed[uid].set()
                if uid in unready and not w.ready.is_set():
                    return httpx.Response(503, request=httpx.Request("GET", f"http://{uid}/health"))
            return await get(path, timeout=timeout)

        async def one_at_a_time(path, *, json, timeout):
            if w.posting[uid]:
                w.duplicates.append((uid, json["action"]))
            w.posting[uid] += 1
            try:
                return await post(path, json=json, timeout=timeout)
            finally:
                w.posting[uid] -= 1

        async def engine(command):
            if command["action"] == "pause":
                w.warming.add(uid)
                w.peak = max(w.peak, len(w.warming))
                w.paused[uid].set()
                if w.hold is not None:
                    await w.hold(uid)
            elif command["action"] == "adopt" and uid in bad:
                w.failed.set()
                raise RuntimeError("candidate load failed")
            elif command["action"] == "resume":
                w.warming.discard(uid)
                w.loaded[uid].set()  # the adoption before this resume is already attested by the gate

        endpoint.get, endpoint.post, endpoint.operation_hook = health, one_at_a_time, engine
        return endpoint

    s.pool.endpoint_factory = candidate
    return w


def propose(s, revision, *candidates, state="prepared"):
    return s.request([s.member("healthy"), *(s.member(uid, state) for uid in candidates)], revision=revision)


def candidate_calls(calls):
    return [call for call in calls if call[0] != "healthy"]


def attested(s, uids=None):
    """What each engine's own gate attests, as the acknowledgement must record it."""
    return {uid: s.endpoints[uid].gate.attestation["artifact"] for uid in (s.endpoints if uids is None else uids)}


async def serve_group(s, name):
    """One ordinary group from selection to release."""
    client = await s.pool.get_eval_client()
    s.pool.pin_group(name, client)
    s.pool.release_group(name)
    return client


async def publish_to_core(s, step):
    """The routed core adopts and settles a real file publication, whatever the candidates are doing."""
    publication = _publish(s, step)
    async with s.pool.publication_lock:
        assert await asyncio.wait_for(s.pool.update_weights(None, step=step), 3) is True
    s.pool.publication_settled(step)
    incumbent = s.endpoints["healthy"]
    assert incumbent.gate.attestation["artifact"] == publication and not incumbent.paused
    assert [call for call in s.calls if call[0] == "healthy"][-3:] == [
        ("healthy", action) for action in ("pause", "adopt", "resume")
    ]
    return publication


async def drained():
    """Every task the pool started has ended: nothing is left probing, waiting or loading."""
    me, bound = asyncio.current_task(), time.monotonic() + 3
    while pending := asyncio.all_tasks() - {me}:
        assert time.monotonic() < bound, f"Orphaned pool work outlived its request: {pending}"
        await asyncio.sleep(0.01)


def assert_only_core_routes(s, *candidates):
    pool = s.pool
    assert [client.base_url for client in pool.train_clients + pool.eval_clients] == ["http://healthy/v1"] * 2
    assert pool.admin_clients == [s.endpoints["healthy"]]
    for uid in candidates:
        with pytest.raises((RuntimeError, KeyError)):  # KeyError until the unit is committed as prepared
            pool.pin_group(f"stray-{uid}", s.endpoints[uid].train_clients[0])
    assert set(pool.group_pins.values()) <= {"healthy"}


def test_slow_first_health_does_not_serialize_peer_loads_or_route_anything_early(serving):
    async def check():
        s, pool = serving, serving.pool
        w = await core(s, unready={"slow"})
        old, initial = pool.train_clients[0], s.member("healthy")["artifact"]
        pool.pin_group("old-group", old)
        propose(s, 1, "slow", "b", "c")
        reconciling = asyncio.create_task(pool.reconcile())
        await wait_for_barrier(w.probed["slow"], reconciling)
        for uid in ("b", "c"):  # a serial owner is still on slow's /health and never reaches these
            await wait_for_barrier(w.loaded[uid], reconciling)
            receipt = s.endpoints[uid].gate.attestation
            assert (receipt["artifact"], receipt["membership_revision"]) == (initial, 1)

        assert pool.revision == 0 and set(pool.members) == {"healthy"}
        assert_only_core_routes(s, "slow", "b", "c")
        assert await serve_group(s, "new-group") is old and pool.group_pins == {"old-group": "healthy"}
        publication = await publish_to_core(s, 1)
        assert attested(s, ("slow", "b", "c")) == {"slow": None, "b": initial, "c": initial}
        assert not [call for call in s.calls if call[0] == "slow"] and not reconciling.done()
        ack = read_json(pool.ack_path)
        assert (ack["revision"], ack["routable"], ack["prepared"]) == (0, ["healthy"], [])

        w.ready.set()
        await asyncio.wait_for(reconciling, 3)
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["term"], ack["revision"], ack["operation_id"]) == ("ACK", 1, 1, "membership-1")
        assert (ack["fanout"], ack["routable"], ack["retiring"], ack["withdrawn"]) == (["healthy"], ["healthy"], [], [])
        assert ack["prepared"] == ["slow", "b", "c"] and "unit_uid" not in ack
        assert (ack["pins"], ack["settled_policy_step"]) == ({"healthy": 1}, 1)
        # The acknowledgement records what each engine actually attested, not what was requested.
        assert ack["adopted"] == attested(s) and ack["adopted"]["healthy"] == publication
        assert_only_core_routes(s, "slow", "b", "c")

        propose(s, 2, "slow", "b", "c", state="routable")
        await asyncio.wait_for(pool.reconcile(), 3)
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["revision"], ack["prepared"]) == ("ACK", 2, [])
        assert ack["routable"] == ack["fanout"] == ["healthy", "slow", "b", "c"]
        assert attested(s) == dict.fromkeys(ack["routable"], publication)
        assert [client.base_url for client in pool.train_clients] == [f"http://{uid}/v1" for uid in ack["routable"]]
        assert s.calls.count(("healthy", "pause")) == 2  # its first load and the publication: promotion asked nothing
        pool.pin_group("fresh-group", s.endpoints["b"].train_clients[0])
        assert pool.group_pins == {"old-group": "healthy", "fresh-group": "b"}
        assert w.duplicates == []
        await drained()

    asyncio.run(check())


def test_bad_candidate_ends_an_unrelated_503_wait_and_rejects_its_exact_revision_once(serving):
    async def check():
        s, pool = serving, serving.pool
        w = await core(s, unready={"slow"}, bad={"bad"})

        async def hold(uid):  # the failure lands beside a live 503 waiter and a peer mutation already in flight
            barriers = {"bad": (w.probed["slow"], w.paused["ok"]), "ok": (w.failed,)}
            for event in barriers.get(uid, ()):
                await asyncio.wait_for(event.wait(), 3)

        w.hold = hold
        pool.pin_group("old-group", pool.train_clients[0])
        propose(s, 1, "slow", "bad", "ok")
        reconciling = asyncio.create_task(pool.reconcile())
        await wait_for_barrier(w.failed, reconciling)
        await asyncio.wait_for(reconciling, 3)  # slow answers 503 forever: only the rejection can end this
        await drained()
        settled = list(s.calls)

        def assert_rejected():
            ack = read_json(pool.ack_path)
            assert (ack["status"], ack["revision"], ack["unit_uid"]) == ("REJECTED", 1, "bad")
            assert "load failed" in ack["error"]
            assert (ack["committed_revision"], ack["fanout"], ack["prepared"]) == (0, ["healthy"], [])
            assert pool.revision == 0 and set(pool.members) == {"healthy"}

        assert_rejected()
        assert ("ok", "pause") in settled and ("bad", "resume") not in settled
        assert not [call for call in settled if call[0] == "slow"]
        assert s.endpoints["slow"].gate.attestation["artifact"] is None

        await asyncio.wait_for(pool.reconcile(), 3)  # the same revision again: no probe, no load, same answer
        await drained()
        assert s.calls == settled
        assert_rejected()

        assert_only_core_routes(s, "slow", "bad", "ok")
        assert await serve_group(s, "new-group") is pool.train_clients[0]
        await publish_to_core(s, 1)
        assert candidate_calls(s.calls) == candidate_calls(settled) and w.duplicates == []
        assert pool.group_pins == {"old-group": "healthy"}
        await drained()

    asyncio.run(check())


@pytest.mark.parametrize("ending", ["superseding_proposal", "new_grant", "owner_stop"])
def test_supersession_or_stop_ends_waiters_and_only_a_started_mutation_drains(serving, ending):
    async def check():
        s, pool = serving, serving.pool
        w = await core(s, unready={"slow"})
        finish = asyncio.Event()

        async def hold(uid):
            if uid == "peer":
                await finish.wait()

        w.hold = hold
        old = pool.train_clients[0]
        pool.pin_group("old-group", old)
        propose(s, 1, "slow", "peer")
        first = asyncio.create_task(pool.reconcile())
        await wait_for_barrier(w.probed["slow"], first)
        await wait_for_barrier(w.paused["peer"], first)  # a serial owner never starts peer behind slow
        # Old traffic and publication continue beside a 503 waiter and a candidate mutation in flight.
        assert await serve_group(s, "new-group") is old
        await publish_to_core(s, 1)
        assert pool.revision == 0 and set(pool.members) == {"healthy"} and not first.done()

        operations = [first]
        if ending == "superseding_proposal":
            propose(s, 2, "peer", "late")
            operations.append(asyncio.create_task(pool.reconcile()))  # concurrent with the request it supersedes
            await publish_to_core(s, 2)  # two requests in flight; peer's started pause is still the only one
            assert w.duplicates == [] and s.calls.count(("peer", "pause")) == 1
        elif ending == "new_grant":
            atomic_json(
                Path(s.context["control_dir"]) / "authority.json",
                dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
            )
        else:
            first.cancel()
        finish.set()
        if ending == "owner_stop":
            await asyncio.wait_for(pool.stop(), 3)
        await asyncio.wait_for(asyncio.gather(*operations, return_exceptions=ending == "owner_stop"), 3)
        if ending == "superseding_proposal":
            await asyncio.wait_for(pool.reconcile(), 3)  # the owner loop's next tick; idempotent once committed
        await drained()

        ack = read_json(pool.ack_path)
        assert w.duplicates == [] and not [call for call in s.calls if call[0] == "slow"]
        assert s.endpoints["slow"].gate.attestation["artifact"] is None
        assert not s.endpoints["healthy"].paused and pool.group_pins == {"old-group": "healthy"}
        if ending == "superseding_proposal":
            assert (ack["status"], ack["revision"], ack["fanout"], ack["prepared"]) == (
                "ACK",
                2,
                ["healthy"],
                ["peer", "late"],
            )
            assert ack["adopted"] == attested(s, pool.members)
            assert s.endpoints["slow"].closed and "slow" not in pool.endpoints
            assert_only_core_routes(s, "peer", "late")
        else:
            assert (ack["status"], ack["term"], ack["revision"]) == ("ACK", 1, 0)
            assert (ack["routable"], ack["prepared"]) == (["healthy"], [])
            assert pool.revision == 0 and set(pool.members) == {"healthy"}
            assert ending == "new_grant" or all(endpoint.closed for endpoint in s.endpoints.values())

    asyncio.run(check())


def test_repeated_cancellation_drains_a_started_first_load_before_a_disjoint_request_removes_its_endpoint(serving):
    async def check():
        s, pool = serving, serving.pool
        w = await core(s)
        finish = asyncio.Event()

        async def hold(uid):
            if uid == "peer":
                await finish.wait()

        w.hold = hold
        propose(s, 1, "peer")
        first = asyncio.create_task(pool.reconcile())
        await wait_for_barrier(w.paused["peer"], first)

        first.cancel()  # the owner gives up; peer's started pause is drained, not abandoned
        await asyncio.sleep(0.01)
        propose(s, 2, "late")  # no candidate in common: committing this removes peer's endpoint
        second = asyncio.create_task(pool.reconcile())
        for _ in range(2):  # cancelling the drain again neither ends it early nor releases the transition
            first.cancel()
            await asyncio.sleep(0.01)
        assert not first.done() and not second.done() and pool.transition_lock.locked()
        assert "peer" in pool.endpoints and not s.endpoints["peer"].closed
        assert "late" not in s.endpoints and pool.revision == 0

        finish.set()
        await asyncio.wait({first}, timeout=3)
        assert first.cancelled()
        await asyncio.wait_for(second, 3)
        await drained()

        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["revision"], ack["fanout"], ack["prepared"]) == ("ACK", 2, ["healthy"], ["late"])
        assert ack["adopted"] == attested(s, pool.members)
        # Peer's one command ended at its gate's own fence: never loaded, attested or resumed, then closed.
        assert [call for call in s.calls if call[0] == "peer"] == [("peer", "pause")]
        assert s.endpoints["peer"].gate.attestation["artifact"] is None
        assert s.endpoints["peer"].closed and "peer" not in pool.endpoints
        assert w.duplicates == [] and not pool.transition_lock.locked()
        assert_only_core_routes(s, "late")
        await publish_to_core(s, 1)  # the pool is not stuck: the core still adopts and settles
        await drained()

    asyncio.run(check())


def test_first_loads_are_bounded_at_eight_in_flight_while_the_core_keeps_adopting(serving):
    async def check():
        s, pool = serving, serving.pool
        w = await core(s)
        units = [f"u{index}" for index in range(10)]
        full, release = asyncio.Event(), asyncio.Event()

        async def hold(uid):
            if len(w.warming) >= 8:
                full.set()
            await release.wait()

        w.hold = hold
        propose(s, 1, *units)
        reconciling = asyncio.create_task(pool.reconcile())
        await wait_for_barrier(full, reconciling)  # a serial owner holds exactly one
        # A full publication cycle on the core is longer than the path any unbounded ninth load has left,
        # and shows the bound is on first loads only.
        await publish_to_core(s, 1)
        assert len(w.warming) == w.peak == 8 and not reconciling.done()
        release.set()
        await asyncio.wait_for(reconciling, 3)
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["revision"], ack["fanout"], ack["prepared"]) == ("ACK", 1, ["healthy"], units)
        assert ack["adopted"] == attested(s)
        assert w.peak == 8 and w.duplicates == [] and all(w.loaded[uid].is_set() for uid in units)
        assert_only_core_routes(s, *units)
        await drained()

    asyncio.run(check())
