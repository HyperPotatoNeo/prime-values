"""An accepted SEND whose membership request moves between the trainer's last fence read and the
serving gate's own validation of the live adopt.

The real pool and serving gate over the real channel records (CPU only, macOS and Linux). The pool
is driven through pause, READY and the trainer's SEND for the old cohort and parked on its own live
adopt command, before the gate has seen it. The request file is then replaced, and that exact
command is put to the gate's `validate` and `_live_offer`, then to `run`.

A later revision that adds PREPARED units beside an unchanged old cohort may still receive (retiring
an outsider the old cohort never held is covered in test_live_withdrawn_send.py). Every change to
the old cohort, and every forged or moved durable record the proof rests on, is refused before the
engine is touched; undoing it lets the same parked command through.
"""

import asyncio
import json

import pytest

from prime_rl.utils.elastic_execution.serving import ServingFenceError
from prime_rl.utils.elastic_execution.storage import atomic_json, read_json
from prime_rl.utils.elastic_execution.transfer import epoch_path, live_artifact, step_path
from tests.unit.utils.test_elastic_live_membership import BOTH, WRITER, Harness

OLD = {"a": "routable"}
GROWING = {"a": "routable", "b": "prepared"}
STEP = 1


class Accepted:
    """The pool parked on its live adopt of an accepted SEND: READY, SEND and COMPLETE are durable,
    the ACK is still the old revision's, and the gate has not yet validated the adopt."""

    def __init__(self, s, old=OLD):
        self.s, self.old, self.release, self.background = s, old, asyncio.Event(), []

    async def reach(self, **live):
        s = self.s
        descriptor = await s.joined_fanout(self.old)
        self.engine = engine = s.engines["a"]
        self.gate, post, reached = engine.gate, engine.post, asyncio.Event()

        async def parked(path, *, json, timeout):
            if json["action"] == "adopt" and json["artifact"].get("transport") == "nccl" and not reached.is_set():
                self.sent = json
                reached.set()
                await self.release.wait()
            return await post(path, json=json, timeout=timeout)  # the engine's real dispatch

        engine.post = parked
        self.race = asyncio.create_task(s.live(STEP, descriptor, **live))  # SEND and COMPLETE are written on READY
        await asyncio.wait_for(reached.wait(), 10)
        self.command = json.loads(json.dumps(self.sent))  # as the gate receives it
        self.paths = {
            "authority": s.control / "authority.json",
            "ack": s.pool.ack_path,
            "epoch": epoch_path(s.channel, descriptor["epoch"]),
            **{kind: step_path(s.channel, STEP, kind) for kind in ("offer", "ready", "decision", "result")},
        }
        self.durable = {name: read_json(path) for name, path in self.paths.items()}
        self.offer = self.durable["offer"]
        return self

    def request(self, states=GROWING, revision=1, a=None, **changes):
        """The supervisor's next request alone: no reconcile, so no ACK and no engine for a newcomer."""
        members = [self.s.member(uid, state) for uid, state in states.items()]
        for member in members:
            if member["unit_uid"] == "a":
                member.update(a or {})
        record = dict(
            schema_version=1,
            **WRITER,
            revision=revision,
            operation_id=f"membership-{revision}",
            members=members,
            publication_hold=False,
            closed_step=None,
        )
        record.update(changes)
        atomic_json(self.s.control / "policy-membership.json", record)

    def rewrite(self, name, **changes):
        record = {**self.durable[name], **changes}
        atomic_json(self.paths[name], record)
        return record

    def restore(self):
        for name, record in self.durable.items():
            atomic_json(self.paths[name], record)

    def proof(self):
        """The gate's own two reads of the parked command: the proven offer, or its refusal."""
        try:
            self.gate.validate(self.command)
            return self.gate._live_offer(self.command)
        except ServingFenceError as error:
            return error

    async def finish(self):
        self.release.set()
        return await asyncio.wait_for(self.race, 20)

    async def abandon(self):
        tasks = [self.race, *self.background]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _delivered(t, offer, adopted):
    s, delivered = t.s, live_artifact(t.offer)
    assert offer == t.offer and adopted is True
    assert s.calls == [("a", "pause"), ("a", "receive"), ("a", "resume")]
    assert not t.engine.paused and s.attested("a") == delivered and s.pool.latest_artifact == delivered
    # Attested at the revision the SEND was decided for; the newcomer was never contacted or ACKed.
    assert t.gate.attestation["membership_revision"] == s.ack()["revision"] == 0
    assert list(s.engines) == ["a"] and s.ack()["fanout"] == ["a"] and "b" not in s.pool.members


@pytest.mark.parametrize(
    ("states", "revision"),
    [(GROWING, 1), ({**GROWING, "c": "prepared"}, 4)],
    ids=["one_prepared_unit", "two_prepared_units_at_a_later_revision"],
)
def test_accepted_send_survives_a_prepared_only_add_landing_before_the_gate(tmp_path, states, revision):
    s = Harness(tmp_path)

    async def check():
        t = await Accepted(s).reach()
        try:
            # What the trainer's fence read saw: the old revision, committed, READY and SEND durable.
            assert (t.command["membership_revision"], t.command["artifact"]) == (0, live_artifact(t.offer))
            assert (t.durable["ready"]["status"], t.durable["ready"]["members"]) == ("READY", ["a"])
            assert (t.durable["ack"]["revision"], t.durable["ack"]["fanout"]) == (0, ["a"])
            assert t.proof() == t.offer
            assert s.calls == [("a", "pause")]

            t.request(states, revision)
            assert read_json(s.control / "policy-membership.json")["revision"] == revision
            assert t.gate.validate(t.command) is None
            assert t.gate._live_offer(t.command) == t.offer  # the regression: refused as an undecided offer
            _delivered(t, *await t.finish())
        finally:
            await t.abandon()

    asyncio.run(check())


def _forged_offer_at_the_proposal(t):
    """The step's offer and READY rewritten to claim the uncommitted revision, artifact to match."""
    forged = t.rewrite("offer", membership_revision=1)
    t.rewrite("ready", membership_revision=1)
    t.command = {**t.command, "artifact": live_artifact(forged)}


# Each runs after the valid prepared-only request has landed, and changes one thing.
MUTATIONS = {
    # The old cohort is no longer exactly who the SEND was decided for.
    "old_member_removed": lambda t: t.request({"b": "prepared"}),
    "old_member_retiring": lambda t: t.request({"a": "retiring", "b": "prepared"}),
    "old_member_demoted": lambda t: t.request({"a": "prepared", "b": "prepared"}),
    "old_member_replaced": lambda t: t.request(a={"pod_uid": "pod-a2", "incarnation": "process-a2"}),
    "old_member_new_incarnation": lambda t: t.request(a={"incarnation": "process-a2"}),
    "old_member_new_pod": lambda t: t.request(a={"pod_uid": "pod-a2"}),
    "old_member_new_ranks": lambda t: t.request(a={"transfer_ranks": 2}),
    # The newcomer is routable (a fanout this epoch never spanned) or in no known membership state.
    "newcomer_routable": lambda t: t.request(BOTH),
    "newcomer_unknown_state": lambda t: t.request({"a": "routable", "b": "draining"}),
    # The publication fence, owner or writer generation moved with the request.
    "publication_hold": lambda t: t.request(publication_hold=True),
    "closed_step": lambda t: t.request(closed_step=STEP),
    "membership_term": lambda t: t.request(term=2, writer_term=1),
    "membership_generation": lambda t: t.request(generation=1),
    "owner_grant": lambda t: t.s.grant(2),
    # The pool's ACK is not the old revision's committed, transfer-capable fanout any more.
    "ack_past_the_offer": lambda t: t.rewrite("ack", revision=1, operation_id="membership-1", prepared=["b"]),
    "ack_withheld_old_member": lambda t: t.rewrite("ack", withdrawn=["a"]),
    "ack_other_fanout": lambda t: t.rewrite("ack", fanout=["a", "b"]),
    "ack_not_transfer_capable": lambda t: t.rewrite("ack", transfer_protocol=None),
    "ack_rejected": lambda t: t.rewrite("ack", status="REJECTED"),
    # The pool's READY is not its answer to this offer over exactly the joined fanout.
    "ready_missing": lambda t: t.paths["ready"].unlink(),
    "ready_declined": lambda t: t.rewrite("ready", status="DECLINED"),
    "ready_other_members": lambda t: t.rewrite("ready", members=["a", "b"]),
    "ready_other_transfer": lambda t: t.rewrite("ready", transfer_id="transfer-0"),
    "ready_other_revision": lambda t: t.rewrite("ready", membership_revision=1),
    "ready_other_epoch": lambda t: t.rewrite("ready", epoch=2),
    # The trainer's records are not a SEND of the offer the artifact names, on the epoch joined.
    "decision_withdrawn": lambda t: t.rewrite("decision", decision="WITHDRAWN", status="WITHDRAWN"),
    "decision_other_transfer": lambda t: t.rewrite("decision", transfer_id="transfer-0"),
    "offer_rewritten": lambda t: t.rewrite("offer", members=["a", "b"]),
    "offer_forged_at_the_proposal": _forged_offer_at_the_proposal,
    "epoch_rewritten": lambda t: t.rewrite("epoch", port=2),
}


@pytest.mark.parametrize("mutation", list(MUTATIONS))
def test_anything_but_a_prepared_only_add_is_refused_before_the_engine_is_touched(tmp_path, mutation):
    s = Harness(tmp_path)

    async def check():
        t = await Accepted(s).reach()
        try:
            t.request()
            MUTATIONS[mutation](t)
            refusal = t.proof()
            assert isinstance(refusal, ServingFenceError), f"{mutation} was proven as the accepted SEND"
            with pytest.raises(ServingFenceError):
                await t.gate.run(t.command, t.engine.operate)
            # Refused before any receive: still paused on the old attested policy, the transfer unspent.
            assert s.calls == [("a", "pause")] and t.engine.paused
            assert s.attested("a") == t.gate.loaded_artifact == s.base and t.gate.spent is None
            assert t.gate.attestation["membership_revision"] == 0 and list(s.engines) == ["a"]

            # The mutation alone was the reason: with the durable records back and a prepared-only
            # request (one revision on), the pool's own parked command is the accepted SEND again.
            t.restore()
            t.request(revision=2)
            t.command = json.loads(json.dumps(t.sent))
            assert t.proof() == t.offer
            _delivered(t, *await t.finish())
        finally:
            await t.abandon()

    asyncio.run(check())


# --- the request moves after the gate's first proof, inside the adopt itself ---------------------
# Two original routable peers (a, b) on one joined epoch. The newer revision lands either as a's
# gate takes its mutation lock (after `run`'s unlocked proof, before the receive) or while both
# receives are in flight (before the post-receive COMPLETE attestation). It always adds prepared c;
# what it does to the REMOTE peer b decides the outcome. a's own record never changes, so the
# general `validate` of a's command stays satisfied throughout: only the cohort proof can refuse.


class _Tripwire(asyncio.Lock):
    """The gate's mutation lock, calling `fire` each time it is taken (before the under-lock reads)."""

    def __init__(self, fire):
        super().__init__()
        self.fire = fire

    async def acquire(self):
        await super().acquire()
        self.fire()
        return True


def _peers(s, b):
    """a unchanged and routable, prepared c added, and b as given (None: removed)."""
    members = [s.member("a", "routable"), s.member("c", "prepared")]
    return members if b is None else [members[0], {**s.member("b", "routable"), **b}, members[1]]


REMOTE_PEER = {
    "removed": None,
    "retiring": {"state": "retiring"},
    "replaced": {"pod_uid": "pod-b2", "incarnation": "process-b2"},
}
MOMENTS = ["under_the_lock_before_the_receive", "during_the_receive"]


async def _moved_inside_the_adopt(s, moment, members):
    """One live step over (a, b) through the pool's public path, with revision 1 published at
    `moment`. Returns the pool's outcome (its result or its error), a's adopt command as its gate
    received it, and the live artifact."""
    descriptor = await s.joined_fanout()
    sent, fired, release = {}, [], asyncio.Event()
    receiving = {uid: asyncio.Event() for uid in "ab"}

    def publish():
        Accepted(s).request(revision=1, members=members)
        fired.append(read_json(s.control / "policy-membership.json")["revision"])

    def hook(engine):
        post, operate = engine.post, engine.operate

        async def recorded(path, *, json, timeout):
            if json["action"] == "adopt":
                sent[engine.uid] = json
            return await post(path, json=json, timeout=timeout)  # the engine's real dispatch

        async def held(data):
            if data["action"] == "adopt" and "transfer" in data:  # validated, locked, unattested
                receiving[engine.uid].set()
                await release.wait()
            return await operate(data)  # the engine's real receive, after the hold

        engine.post = recorded
        if moment == "during_the_receive":
            engine.operate = held

    for uid in "ab":
        hook(s.engines[uid])
    if moment == "under_the_lock_before_the_receive":
        # Pauses take the lock before READY; the first acquisition after SEND is the adopt's own.
        decision = step_path(s.channel, STEP, "decision")
        s.engines["a"].gate.lock = _Tripwire(lambda: decision.exists() and not fired and publish())

    race = asyncio.create_task(s.live(STEP, descriptor))  # SEND and COMPLETE are written on READY
    try:
        if moment == "during_the_receive":
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in receiving.values())), 10)
            assert all(s.engines[uid].gate.lock.locked() and s.attested(uid) is None for uid in "ab")
            assert read_json(step_path(s.channel, STEP, "result"))["status"] == "COMPLETE"
            assert not any(action == "receive" for _, action in s.calls)
            publish()
            release.set()
        try:
            outcome = await asyncio.wait_for(race, 20)
        except (RuntimeError, ValueError) as error:  # the pool's or a gate's refusal, never a timeout
            outcome = error
    finally:
        release.set()
        race.cancel()
        await asyncio.gather(race, return_exceptions=True)
    assert fired == [1], "the newer revision was never published inside the adopt"
    command = json.loads(json.dumps(sent["a"]))
    return outcome, command, live_artifact(read_json(step_path(s.channel, STEP, "offer")))


@pytest.mark.parametrize("moment", MOMENTS)
@pytest.mark.parametrize("remote", list(REMOTE_PEER))
def test_remote_peer_leaving_inside_the_adopt_leaves_the_local_peer_unattested(tmp_path, moment, remote):
    s = Harness(tmp_path)

    async def check():
        outcome, command, live = await _moved_inside_the_adopt(s, moment, _peers(s, REMOTE_PEER[remote]))
        engine = s.engines["a"]
        # a is individually still a member in good standing of the newer revision: the general gate
        # alone would attest it. The SEND was decided for (a, b), and b is no longer that peer.
        assert (command["unit_uid"], command["membership_revision"], command["artifact"]) == ("a", 0, live)
        assert engine.gate.validate(command) is None
        assert not (isinstance(outcome, tuple) and outcome[1]), f"b {remote}: the partial transfer was adopted"
        assert engine.paused and s.attested("a") != live
        if moment == "during_the_receive":
            # Received, never attested: the gate records the bytes physically on the GPU before the
            # post-receive fence refuses, so loaded is the live artifact while the attestation is None.
            assert ("a", "receive") in s.calls and s.attested("a") is None
            assert engine.gate.loaded_artifact == live
        else:
            assert ("a", "receive") not in s.calls  # refused under the lock, before the engine
            assert engine.gate.loaded_artifact != live
        # Nothing of the partial transfer is resumed, recorded as adopted, or routed to the newcomer.
        assert not any(action == "resume" for _, action in s.calls)
        assert s.pool.latest_artifact is None
        assert s.ack()["revision"] == 0 and sorted(s.engines) == ["a", "b"] and "c" not in s.pool.members

    asyncio.run(check())


@pytest.mark.parametrize("moment", MOMENTS)
def test_prepared_only_add_inside_the_adopt_still_attests_and_resumes_both_peers(tmp_path, moment):
    s = Harness(tmp_path)

    async def check():
        members = [s.member(uid, state) for uid, state in {**BOTH, "c": "prepared"}.items()]
        outcome, command, live = await _moved_inside_the_adopt(s, moment, members)
        assert isinstance(outcome, tuple), f"a prepared-only add refused the accepted SEND: {outcome!r}"
        offer, adopted = outcome
        assert adopted is True and live_artifact(offer) == live == command["artifact"]
        assert [action for _, action in s.calls] == ["pause"] * 2 + ["receive"] * 2 + ["resume"] * 2
        assert all(not s.engines[uid].paused and s.attested(uid) == live for uid in "ab")
        # Attested at the revision the SEND was decided for; the newcomer was never contacted or ACKed.
        assert all(s.engines[uid].gate.attestation["membership_revision"] == 0 for uid in "ab")
        assert s.pool.latest_artifact == live and s.ack()["revision"] == 0 and s.ack()["fanout"] == ["a", "b"]
        assert sorted(s.engines) == ["a", "b"] and "c" not in s.pool.members

    asyncio.run(check())


# --- the proposed candidate is rejected by the pool while the accepted SEND is in flight ---------
# Prepared c is proposed (revision 1) straight after the trainer's SEND, and the pool's own
# reconcile starts its seed adoption before the pool has acted on that SEND: outside the publication
# lock, which the live step holds throughout. c's engine serves another base model, so its real gate
# refuses the seed, and the pool's own `_reject` replaces the ACK with REJECTED for (revision 1, c)
# beside the still-committed revision 0. The old cohort's parked adopt must still be the accepted SEND.

FAILED = "c"
SUBJECT = ("term", "generation", "revision", "operation_id")


async def _rejected_during_the_send(s, old):
    t, fail = Accepted(s, old), asyncio.Event()

    def factory(record):
        engine = s.engine(record)
        if record["unit_uid"] == FAILED:
            engine.gate.loaded_model_path = str(s.root / "another-base")  # not the seed it is asked to attest
            post = engine.post

            async def held(path, *, json, timeout):
                if json["action"] == "adopt":
                    await fail.wait()  # paused and loading since before the SEND was acted on
                return await post(path, json=json, timeout=timeout)  # the candidate's real gate

            engine.post = held
        return engine

    async def candidate():
        # Scheduled on READY, so this first step runs right after the trainer wrote SEND and COMPLETE
        # and before the pool's poll can read them: the catch-up target is still the seed file.
        assert read_json(step_path(s.channel, STEP, "decision"))["decision"] == "SEND"
        assert s.pool.pending_artifact is None and s.pool.publication_lock.locked()
        t.request({**old, FAILED: "prepared"})
        # `reconcile` on the record it would read; its read would yield to the pool's SEND poll.
        await s.pool._reconcile(read_json(s.control / "policy-membership.json"))

    s.pool.endpoint_factory = factory
    await t.reach(on_ready=lambda: t.background.append(asyncio.create_task(candidate())))
    # SEND is irrevocable and the old cohort's adopt is parked; the candidate has not failed yet.
    assert t.durable["ack"]["status"] == "ACK" and s.pool.rejection is None
    assert read_json(s.control / "policy-membership.json")["revision"] == 1
    assert t.proof() == t.offer
    fail.set()
    await asyncio.wait_for(t.background[0], 10)
    assert s.pool.publication_lock.locked(), "the candidate did not fail inside the live step"
    t.rejected = s.ack()
    return t


def _old_cohort_delivered(t, offer, adopted):
    s, live, uids = t.s, live_artifact(t.offer), sorted(t.old)
    assert offer == t.offer and adopted is True and s.pool.latest_artifact == live
    for uid in uids:
        gate = s.engines[uid].gate
        assert [action for unit, action in s.calls if unit == uid] == ["pause", "receive", "resume"]
        assert not s.engines[uid].paused and s.attested(uid) == live
        # Received on the epoch joined for the old cohort, attested at the revision the SEND was decided for.
        assert gate.transfer == {"epoch": offer["epoch"], "namespace": offer["namespace"]}
        assert gate.attestation["membership_revision"] == offer["membership_revision"] == 0
    # The failed candidate: paused for its seed, never loaded, attested, joined, committed or routed.
    failed = s.engines[FAILED]
    assert [action for unit, action in s.calls if unit == FAILED] == ["pause"]
    assert failed.gate.loaded_artifact is None and failed.gate.attestation.get("artifact") is None
    assert failed.joined == [] and FAILED not in s.pool.adopted and FAILED not in s.pool.transfer_capable
    assert s.pool.revision == 0 and sorted(s.pool.members) == uids
    assert s.pool.train_clients == [client for uid in uids for client in s.engines[uid].train_clients]


@pytest.mark.parametrize("old", [OLD, BOTH], ids=["one_old_peer", "two_old_peers"])
def test_accepted_send_survives_the_pool_rejecting_the_candidate_during_it(tmp_path, old):
    s = Harness(tmp_path)

    async def check():
        t = await _rejected_during_the_send(s, old)
        try:
            ack, committed, uids = t.rejected, t.durable["ack"], sorted(old)
            # The pool's own REJECTED: the failed candidate and its request, beside exactly the
            # (term, generation, revision) of the ACK the SEND was decided under.
            fence = {key: WRITER[key] for key in ("term", "generation")}
            assert committed["status"] == "ACK"
            assert {key: committed[key] for key in SUBJECT} == dict(**fence, revision=0, operation_id="membership-0")
            assert (ack["status"], ack["unit_uid"]) == ("REJECTED", FAILED)
            assert "does not attest the engine's loaded model" in ack["error"]
            assert {key: ack[key] for key in SUBJECT} == dict(**fence, revision=1, operation_id="membership-1")
            assert {key: ack[f"committed_{key}"] for key in SUBJECT[:3]} == dict(**fence, revision=0)
            assert ack["fanout"] == ack["routable"] == uids and ack["prepared"] == []
            assert FAILED not in ack["adopted"]
            assert t.gate.validate(t.command) is None
            assert t.gate._live_offer(t.command) == t.offer  # refused while only a plain ACK is provable
            _old_cohort_delivered(t, *await t.finish())
            after = s.ack()
            assert (after["status"], after["unit_uid"], after["committed_revision"]) == ("REJECTED", FAILED, 0)
        finally:
            await t.abandon()

    asyncio.run(check())


# Each starts from the pool's genuine REJECTED record (and the pre-rejection ACK) and changes one thing.
FORGED = {
    # The rejected unit is not a prepared newcomer of the request on disk.
    "rejected_old_peer": lambda ack, was: {**ack, "unit_uid": "a"},
    "rejected_unknown_unit": lambda ack, was: {**ack, "unit_uid": "z"},
    "rejected_unit_missing": lambda ack, was: {key: value for key, value in ack.items() if key != "unit_uid"},
    # The rejection is not of the request on disk.
    "subject_revision_later": lambda ack, was: {**ack, "revision": 2},
    "subject_revision_committed": lambda ack, was: {**ack, "revision": 0},
    "subject_operation": lambda ack, was: {**ack, "operation_id": "membership-9"},
    # What stays committed beside it is not what the SEND was decided under.
    "committed_term": lambda ack, was: {**ack, "committed_term": 0},
    "committed_generation": lambda ack, was: {**ack, "committed_generation": 1},
    "committed_revision": lambda ack, was: {**ack, "committed_revision": 1},
    "committed_tuple_missing": lambda ack, was: {k: v for k, v in ack.items() if not k.startswith("committed_")},
    # The committed fanout is not exactly the joined cohort.
    "fanout_with_the_candidate": lambda ack, was: {**ack, "fanout": ["a", FAILED], "routable": ["a", FAILED]},
    "fanout_empty": lambda ack, was: {**ack, "fanout": [], "routable": []},
    "candidate_prepared": lambda ack, was: {**ack, "prepared": [FAILED]},
    # A REJECTED status alone, on the old ACK: no subject, no candidate, no committed tuple.
    "bare_rejected": lambda ack, was: {**was, "status": "REJECTED"},
}


@pytest.mark.parametrize("forgery", list(FORGED))
def test_only_the_pools_own_rejection_of_the_candidate_keeps_the_accepted_send(tmp_path, forgery):
    s = Harness(tmp_path)

    async def check():
        t = await _rejected_during_the_send(s, OLD)
        try:
            atomic_json(t.paths["ack"], FORGED[forgery](t.rejected, t.durable["ack"]))
            refusal = t.proof()
            assert isinstance(refusal, ServingFenceError), f"{forgery} was proven as the accepted SEND"
            with pytest.raises(ServingFenceError):
                await t.gate.run(t.command, t.engine.operate)
            # Refused before any receive: still paused on the old attested policy, the transfer unspent.
            assert [call for call in s.calls if call[0] == "a"] == [("a", "pause")] and t.engine.paused
            assert s.attested("a") == t.gate.loaded_artifact == s.base and t.gate.spent is None

            # The forgery alone was the reason: the pool's own record lets the parked command through.
            atomic_json(t.paths["ack"], t.rejected)
            assert t.proof() == t.offer
            _old_cohort_delivered(t, *await t.finish())
        finally:
            await t.abandon()

    asyncio.run(check())
