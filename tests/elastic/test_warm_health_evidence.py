"""Shared read-only request/grant evidence across parallel 503 waiters: the real pool and gates, CPU only.

Polling candidates share observations of the proposed revision and owner grant. Waiters already
queued behind a slow read can use its result. Candidates must pass fresh checks after taking a
permit, and errors must pass fresh checks before rejection.
"""

import asyncio
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from prime_rl.utils.elastic_execution import storage
from prime_rl.utils.elastic_execution.storage import atomic_json, read_json

try:
    from tests.elastic import test_parallel_first_loads as first_loads
except ImportError:  # collected by basename when this directory is not an importable package
    import test_parallel_first_loads as first_loads

serving = first_loads.serving  # the real PolicyMembershipPool + ServingOperationGate fixture
core, propose, attested = first_loads.core, first_loads.propose, first_loads.attested
drained, publish_to_core = first_loads.drained, first_loads.publish_to_core
assert_only_core_routes, wait_for_barrier = first_loads.assert_only_core_routes, first_loads.wait_for_barrier

ROUNDS = 5
# Control-file opens allowed per file per round of 503s, whatever the number of waiters. One poll
# per waiter costs N (request) and 2N (grant) a round; shared evidence costs one or two.
READS_PER_ROUND = 4


def barrier(s, unready):
    """Hold every unready unit's real /health request until all of them are in flight together.

    A round is exact: `all_inside` returns only with each unit in `unready` inside its own GET, and
    `answer` ends that round for all of them at once. Removing a unit from `unready` (or adding it to
    `terminal`) while it is held decides what that same request returns.
    """
    b = SimpleNamespace(
        inside=set(), peak=0, probes=Counter(), answered={}, terminal=set(), full=asyncio.Event(), go=asyncio.Event()
    )
    factory = s.pool.endpoint_factory

    def held(record):
        endpoint, uid = factory(record), record["unit_uid"]
        get = endpoint.get

        async def health(path, *, timeout):
            if path == "/health" and uid in unready:
                b.probes[uid] += 1
                b.inside.add(uid)
                b.peak = max(b.peak, len(b.inside))
                if b.inside >= unready:
                    b.full.set()
                try:
                    await b.go.wait()
                finally:
                    b.inside.discard(uid)
                if uid in b.terminal:
                    return httpx.Response(500, request=httpx.Request("GET", f"http://{uid}/health"))
            response = await get(path, timeout=timeout)
            if path == "/health":
                b.answered[uid] = response.status_code
            return response

        endpoint.get = health
        return endpoint

    def answer():
        b.full.clear()
        go, b.go = b.go, asyncio.Event()
        go.set()

    async def all_inside(operation):
        await wait_for_barrier(b.full, operation)

    s.pool.endpoint_factory = held
    b.answer, b.all_inside = answer, all_inside
    return b


def control_reads(monkeypatch):
    """Every real open of a JSON artifact in this process, by file name, whoever the reader is."""
    reads, read = [], storage._read_bytes

    def counted(path, *args, **kwargs):
        reads.append(Path(path).name)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(storage, "_read_bytes", counted)
    return reads


@pytest.mark.parametrize("count", [8, 40])
def test_503_rounds_share_control_reads_whatever_the_waiter_count_and_serialize_no_probe_or_load(
    serving, monkeypatch, count
):
    async def check():
        s, pool = serving, serving.pool
        units = [f"u{index:02d}" for index in range(count)]
        first, unready = units[0], set(units)
        w = await core(s, unready=unready)
        b = barrier(s, unready)
        initial = s.member("healthy")["artifact"]

        async def hold(uid):  # the one ready unit mutates only while every slow peer is inside /health
            if uid == first:
                await asyncio.wait_for(b.full.wait(), 3)

        w.hold = hold
        reads = control_reads(monkeypatch)
        propose(s, 1, *units)
        reconciling = asyncio.create_task(pool.reconcile())
        await b.all_inside(reconciling)
        reads.clear()
        for _ in range(ROUNDS):
            b.answer()  # a real 503 to every waiter at once
            await b.all_inside(reconciling)
        window = Counter(reads)

        # Every endpoint was probed in every round, and all of them were in HTTP at the same time.
        assert b.probes == dict.fromkeys(units, ROUNDS + 1) and b.peak == count
        # The same absolute ceiling for 8 and for 40 waiters; and never zero: evidence is refreshed.
        for name in ("policy-membership.json", "authority.json"):
            assert 1 <= window[name] <= READS_PER_ROUND * ROUNDS, (count, window)
        assert not first_loads.candidate_calls(s.calls)  # 503s sent no command

        unready.discard(first)
        b.answer()  # 200 to `first`, 503 to the rest
        await wait_for_barrier(w.loaded[first], reconciling)
        # Its pause, load, attestation and resume all ran while the others were held inside /health.
        assert b.inside == unready and len(unready) == count - 1
        receipt = s.endpoints[first].gate.attestation
        assert (receipt["artifact"], receipt["membership_revision"]) == (initial, 1)
        assert [call for call in s.calls if call[0] == first] == [(first, a) for a in ("pause", "adopt", "resume")]
        assert not pool.publication_lock.locked() and not reconciling.done()
        assert pool.revision == 0 and set(pool.members) == {"healthy"}
        await publish_to_core(s, 1)  # the core adopts beside the open transition and its held probes
        assert b.inside == unready

        unready.clear()
        b.answer()
        await asyncio.wait_for(reconciling, 20)
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["revision"], ack["fanout"], ack["prepared"]) == ("ACK", 1, ["healthy"], units)
        assert ack["adopted"] == attested(s) and w.duplicates == []
        await drained()

    asyncio.run(check())


@pytest.mark.parametrize("change", ["term_advance", "new_proposal"])
@pytest.mark.parametrize("stage", ["answers_ready", "answers_terminal", "observed_healthy"])
def test_fresh_positive_evidence_never_lets_a_stale_worker_pause_adopt_or_reject(serving, stage, change):
    async def check():
        s, pool = serving, serving.pool
        unready, finish = {"seen", "slow"}, asyncio.Event()
        w = await core(s, unready=unready)
        b = barrier(s, unready)

        async def hold(uid):
            if uid == "busy" and stage == "observed_healthy":
                await finish.wait()

        w.hold = hold
        if stage == "observed_healthy":
            pool.warm_permits = 1  # `busy` keeps the only permit inside its started pause
        propose(s, 1, "busy", "seen", "slow")
        reconciling = asyncio.create_task(pool.reconcile())
        await b.all_inside(reconciling)
        assert b.peak == 2  # both probes in flight at once: no shared mutex is held across HTTP
        if stage == "observed_healthy":
            await wait_for_barrier(w.paused["busy"], reconciling)
            unready.discard("seen")  # this probe answers 200 under a current request and grant
        else:
            await wait_for_barrier(w.loaded["busy"], reconciling)
        b.answer()
        # Whoever still polls has just observed revision 1 and term 1 as current, and is now held
        # inside /health: the shared evidence is positive and as fresh as it can be.
        await b.all_inside(reconciling)
        if stage == "observed_healthy":
            assert b.answered["seen"] == 200 and not w.paused["seen"].is_set()
            assert s.calls.count(("busy", "pause")) == 1 and not reconciling.done()
        before = pool.ack_path.read_bytes()

        if change == "term_advance":
            atomic_json(
                Path(s.context["control_dir"]) / "authority.json",
                dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
            )
        else:
            propose(s, 2, "busy", "late")
        if stage == "answers_ready":
            unready.discard("seen")
        elif stage == "answers_terminal":
            b.terminal.add("seen")
        b.answer()
        finish.set()
        assert await asyncio.wait_for(reconciling, 3) is None  # ends quietly: no stale error either
        await drained()

        def assert_seen_untouched():
            assert not [call for call in s.calls if call[0] == "seen"]
            assert s.endpoints["seen"].gate.attestation["artifact"] is None
            assert not [call for call in s.calls if call[0] == "slow"]

        assert_seen_untouched()
        assert pool.revision == 0 and set(pool.members) == {"healthy"}
        ack = read_json(pool.ack_path)
        assert (ack["status"], ack["term"], ack["revision"]) == ("ACK", 1, 0)
        assert "unit_uid" not in ack and "error" not in ack and pool.ack_path.read_bytes() == before

        await asyncio.wait_for(pool.reconcile(), 3)  # the owner loop's next tick
        await drained()
        assert_seen_untouched()
        ack = read_json(pool.ack_path)
        assert "unit_uid" not in ack and "error" not in ack
        if change == "term_advance":
            assert pool.ack_path.read_bytes() == before and pool.revision == 0
        else:
            assert (ack["status"], ack["revision"], ack["fanout"], ack["prepared"]) == (
                "ACK",
                2,
                ["healthy"],
                ["busy", "late"],
            )
            assert ack["adopted"] == attested(s, pool.members)
            assert s.endpoints["seen"].closed and "seen" not in pool.endpoints
            assert_only_core_routes(s, "busy", "late")
        assert w.duplicates == []

    asyncio.run(check())


def test_terminal_health_on_the_current_grant_rejects_exactly_that_endpoint_beside_a_503_peer(serving):
    async def check():
        s, pool = serving, serving.pool
        unready = {"broken", "slow"}
        w = await core(s, unready=unready)
        b = barrier(s, unready)
        propose(s, 1, "slow", "broken", "ok")
        reconciling = asyncio.create_task(pool.reconcile())
        await b.all_inside(reconciling)
        await wait_for_barrier(w.loaded["ok"], reconciling)
        b.answer()  # one shared round of 503s first
        await b.all_inside(reconciling)
        b.terminal.add("broken")
        b.answer()  # 500 to broken, 503 to slow: the request and the grant are still current
        await asyncio.wait_for(reconciling, 3)  # slow answers 503 forever: only the rejection ends this
        await drained()
        settled, probes = list(s.calls), dict(b.probes)

        def assert_rejected():
            ack = read_json(pool.ack_path)
            assert (ack["status"], ack["term"], ack["revision"], ack["unit_uid"]) == ("REJECTED", 1, 1, "broken")
            assert "500" in ack["error"]
            assert (ack["committed_revision"], ack["fanout"], ack["prepared"]) == (0, ["healthy"], [])
            assert pool.revision == 0 and set(pool.members) == {"healthy"}

        assert_rejected()
        assert not [call for call in settled if call[0] in ("broken", "slow")]
        assert attested(s, ("broken", "slow")) == {"broken": None, "slow": None}

        await asyncio.wait_for(pool.reconcile(), 3)  # the same revision again: no probe, same answer
        await drained()
        assert s.calls == settled and b.probes == probes and w.duplicates == []
        assert_rejected()
        assert_only_core_routes(s, "slow", "broken", "ok")

    asyncio.run(check())


@pytest.mark.parametrize("count", [8, 40])
def test_one_slow_membership_read_answers_every_waiter_queued_behind_it(serving, monkeypatch, count):
    """A slow disk: the cohort's first read of the unchanged pending membership blocks while every
    other unhealthy newcomer queues behind it, and each control read costs 200ms of the pool's
    monotonic clock, so shared evidence is already stale by age when the read returns. The queued
    waiters must take that one result straight to their first /health; a serialized re-read per
    waiter (one per waiter on this clock) fails here.
    """
    import threading
    import time

    from prime_rl.utils.elastic_execution import pool as pool_module

    name = "policy-membership.json"
    entered, release = threading.Event(), threading.Event()  # the held read, in its worker thread
    clock, ticking, created, reads = [1000.0], [True], [], []

    async def check():
        s, pool = serving, serving.pool
        units = [f"u{index:02d}" for index in range(count)]
        unready = set(units)
        await core(s, unready=unready)
        b = barrier(s, unready)
        held_factory = pool.endpoint_factory

        def counting_factory(record):  # _warm creates the newcomers' endpoints, then starts its waiters
            created.append(record["unit_uid"])
            return held_factory(record)

        pool.endpoint_factory = counting_factory
        read = storage._read_bytes

        def slow_disk(path, *args, **kwargs):
            if len(created) < count or Path(path).name != name:
                return read(path, *args, **kwargs)  # before the cohort exists, or another file
            reads.append(name)
            if len(reads) == 1:
                entered.set()
                release.wait(5)  # bounded: a broken test ends as a failed assertion, not a hang
            data = read(path, *args, **kwargs)
            if ticking[0]:
                clock[0] += 0.2  # the read took longer than the 0.1s evidence lifetime
            return data

        monkeypatch.setattr(storage, "_read_bytes", slow_disk)
        monkeypatch.setattr(pool_module, "time", SimpleNamespace(time=time.time, monotonic=lambda: clock[0]))
        propose(s, 1, *units)
        reconciling = asyncio.create_task(pool.reconcile())
        try:
            assert await asyncio.to_thread(entered.wait, 3), "No waiter reached the shared membership read"
            await asyncio.sleep(0.15)  # really slow as well: the other count - 1 waiters are queued by now
            assert created == units and len(reads) == 1 and not b.probes  # nobody probes without evidence
            release.set()
            await b.all_inside(reconciling)  # every waiter is inside its first /health, together
            assert b.probes == dict.fromkeys(units, 1) and b.peak == count
            assert len(reads) == 1, f"{len(reads)} membership reads before {count} first probes"

            ticking[0] = False  # evidence now ages once (the 200ms above) and then stays fresh
            b.answer()  # a real 503 to all: the next poll may refresh the stale evidence, once
            await b.all_inside(reconciling)
            assert b.probes == dict.fromkeys(units, 2) and len(reads) <= 2, len(reads)
            assert not first_loads.candidate_calls(s.calls)  # reads and 503s sent no command

            unready.clear()
            b.answer()
            await asyncio.wait_for(reconciling, 20)
            ack = read_json(pool.ack_path)
            assert (ack["status"], ack["revision"], ack["prepared"]) == ("ACK", 1, units)
            await drained()
        finally:
            release.set()  # never leave the worker thread parked
            if not reconciling.done():
                reconciling.cancel()  # _warm cancels its health waiters and drains them
                await asyncio.wait({reconciling}, timeout=5)

    asyncio.run(check())
