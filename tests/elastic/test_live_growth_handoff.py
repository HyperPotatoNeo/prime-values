"""A growth's PREPARED proposal that lands while an accepted live (NCCL) receive is in flight.

The real pool, publication lock and serving gates over the real channel records (CPU only). The
old fanout finishes its receive untouched, the candidate never loads the stale base, and only the
next genuine step file admits it; the grown fanout then completes a live step on a new epoch.
"""

import asyncio

from prime_rl.utils.elastic_execution.transfer import live_artifact
from tests.unit.utils.test_elastic_live_membership import BOTH, Harness

GROWN = {"a": "routable", "b": "prepared"}


def test_prepared_proposal_during_an_accepted_receive_waits_for_the_next_step_file(tmp_path):
    s = Harness(tmp_path)

    async def check():
        first = await s.joined_fanout({"a": "routable"})
        engine, receiving, release = s.engines["a"], asyncio.Event(), asyncio.Event()
        operate = engine.operate

        async def held(data):
            if data["action"] not in ("pause", "resume"):
                receiving.set()
                await release.wait()
            return await operate(data)  # the engine's real invocation, after the hold

        engine.operate = held
        race = asyncio.create_task(s.live(1, first))  # SEND and COMPLETE are written on READY
        await asyncio.wait_for(receiving.wait(), 10)
        assert s.pool.publication_lock.locked() and engine.paused and ("a", "receive") not in s.calls

        # The proposal arrives mid-receive. It returns without the lock and without an ACK.
        await asyncio.wait_for(s.commit(GROWN, 1), 10)
        assert not race.done() and s.pool.publication_lock.locked()
        assert s.ack()["revision"] == 0 and "b" not in s.pool.members
        assert not any(uid == "b" for uid, _ in s.calls)  # the stale base was never loaded

        release.set()
        offer, adopted = await race
        assert adopted is True and ("a", "receive") in s.calls
        assert not engine.paused and s.attested("a") == live_artifact(offer)

        # Replaying the same proposal over the live-only policy changes nothing.
        await s.pool.reconcile()
        assert s.ack()["revision"] == 0 and "b" not in s.pool.members
        assert not any(uid == "b" for uid, _ in s.calls)

        # The next genuine step file is what the candidate loads; the same proposal is then ACKed.
        published = s.publish(2)
        async with s.pool.publication_lock:
            assert await s.pool.update_weights(None, step=2) is True
        await s.pool.reconcile()
        ack = s.ack()
        assert (ack["revision"], ack["prepared"], ack["fanout"]) == (1, ["b"], ["a"])
        assert s.attested("b") == published and ("b", "label") not in s.calls

        # Promotion, then a new epoch of the same writer completes NCCL over the larger fanout.
        await s.commit(BOTH, 2)
        second = s.form_epoch(2)
        await s.join()
        s.calls.clear()
        offer, adopted = await s.live(3, second)
        assert adopted is True
        assert sorted(uid for uid, action in s.calls if action == "receive") == ["a", "b"]
        assert all(not s.engines[uid].paused and s.attested(uid) == live_artifact(offer) for uid in "ab")

    asyncio.run(check())
