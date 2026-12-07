"""An accepted SEND over committed `a` while the controller withdraws a candidate that never committed.

Same parked adopt as test_live_accepted_send.py (its `Accepted`, unchanged). The PREPARED request for
`c` lands first and is then replaced by its withdrawal: `c` retiring, or every extra unit gone. The
pool never ACKed `c`; at most it REJECTED the PREPARED request over it, which leaves `committed_*`
at the old revision. The old cohort is untouched, so the SEND must still receive, attest and resume
on `a` alone. Anything that touches an original peer, the fence, or what the REJECTED claims is
refused before the engine is touched.
"""

import asyncio
import json

import pytest

from prime_rl.utils.elastic_execution.serving import ServingFenceError
from prime_rl.utils.elastic_execution.storage import atomic_json, read_json
from prime_rl.utils.elastic_execution.transfer import live_artifact
from tests.elastic.test_live_accepted_send import OLD, STEP, Accepted
from tests.unit.utils.test_elastic_live_membership import Harness

CANDIDATE = {"a": "routable", "c": "prepared"}
RETIRING = {"a": "routable", "c": "retiring"}
A2 = {"pod_uid": "pod-a2", "incarnation": "process-a2"}


def _rejected(t, then=RETIRING, **forged):
    """The pool's own REJECTED of the current (PREPARED) request over `c`, optionally with fields
    forged, followed by the controller's withdrawal at revision 2."""
    t.s.pool._reject(read_json(t.s.control / "policy-membership.json"), "c", "candidate never became ready")
    if forged:
        atomic_json(t.paths["ack"], {**t.s.ack(), **forged})
    t.request(then, 2)


def _old_only(t, offer, adopted):
    # `_delivered` of the accepted-send tests, reading the committed revision through a REJECTED too.
    s, delivered, ack = t.s, live_artifact(t.offer), t.s.ack()
    assert offer == t.offer and adopted is True
    assert s.calls == [("a", "pause"), ("a", "receive"), ("a", "resume")]
    assert not t.engine.paused and s.attested("a") == delivered and s.pool.latest_artifact == delivered
    assert t.gate.attestation["membership_revision"] == ack.get("committed_revision", ack["revision"]) == 0
    assert list(s.engines) == ["a"] and ack["fanout"] == ack["routable"] == ["a"] and "c" not in s.pool.members


@pytest.mark.parametrize("rejected", [False, True], ids=["old_ack", "old_rejected_for_c"])
@pytest.mark.parametrize("withdrawal", [RETIRING, OLD], ids=["c_retiring", "extras_removed"])
def test_accepted_send_survives_the_withdrawal_of_a_never_committed_candidate(tmp_path, rejected, withdrawal):
    s = Harness(tmp_path)

    async def check():
        t = await Accepted(s).reach()
        try:
            t.request(CANDIDATE, 1)
            assert t.proof() == t.offer  # the baseline: a prepared-only add
            if rejected:
                _rejected(t, withdrawal)
            else:
                t.request(withdrawal, 2)
            ack = s.ack()
            if rejected:  # the pool's real envelope: the proposal's fields, the old commit beside them
                assert (ack["status"], ack["revision"], ack["operation_id"], ack["unit_uid"]) == (
                    "REJECTED",
                    1,
                    "membership-1",
                    "c",
                )
                assert (ack["committed_term"], ack["committed_generation"], ack["committed_revision"]) == (1, 0, 0)
            else:
                assert t.durable["ack"] == ack and (ack["status"], ack["revision"]) == ("ACK", 0)
            assert read_json(s.control / "policy-membership.json")["revision"] == 2
            assert t.gate.validate(t.command) is None
            assert t.gate._live_offer(t.command) == t.offer
            assert s.calls == [("a", "pause")]
            _old_only(t, *await t.finish())
            assert s.ack()["status"] == ack["status"]
        finally:
            await t.abandon()

    asyncio.run(check())


# Each runs after the PREPARED request for c (revision 1) has landed, and is one step off a valid withdrawal.
FORBIDDEN = {
    # An original peer leaves or changes with the withdrawal.
    "original_retiring_with_the_candidate": lambda t: t.request({"a": "retiring", "c": "retiring"}, 2),
    "original_retiring_as_the_extras_go": lambda t: t.request({"a": "retiring"}, 2),
    "original_replaced_with_the_candidate_retiring": lambda t: t.request(RETIRING, 2, a=A2),
    "original_replaced_as_the_extras_go": lambda t: t.request(OLD, 2, a=A2),
    # The candidate did commit: its retirement belongs to a fanout this epoch never spanned.
    "candidate_was_committed": lambda t: (
        t.rewrite("ack", revision=1, operation_id="membership-1", prepared=["c"]),
        t.request(RETIRING, 2),
    ),
    # A REJECTED that is not the pool's refusal of an older request of this fence.
    "rejected_newer_than_the_request": lambda t: _rejected(t, revision=3, operation_id="membership-3"),
    "rejected_at_the_request_for_another_operation": lambda t: _rejected(
        t, revision=2, operation_id="membership-other"
    ),
    "rejected_other_generation": lambda t: _rejected(t, generation=1),
    "rejected_other_term": lambda t: _rejected(t, term=2),
    "rejected_past_the_old_commit": lambda t: _rejected(t, committed_revision=1),
    "rejected_without_the_old_commit": lambda t: _rejected(t, committed_revision=None),
    # The failed unit is not a candidate.
    "failed_unit_is_an_original": lambda t: _rejected(t, unit_uid="a"),
    "failed_unit_is_an_original_as_the_extras_go": lambda t: _rejected(t, OLD, unit_uid="a"),
    "failed_unit_missing": lambda t: _rejected(t, unit_uid=None),
    "failed_unit_empty": lambda t: _rejected(t, unit_uid=""),
    # The owner or publication fence genuinely moved with the withdrawal.
    "owner_grant": lambda t: (t.request(RETIRING, 2), t.s.grant(2)),
    "publication_hold": lambda t: t.request(RETIRING, 2, publication_hold=True),
    "closed_step_as_the_extras_go": lambda t: t.request(OLD, 2, closed_step=STEP),
    "rejected_under_a_hold": lambda t: _rejected(t, publication_hold=True),
}


@pytest.mark.parametrize("mutation", list(FORBIDDEN))
def test_a_withdrawal_that_moves_more_than_the_candidate_is_refused_before_the_engine(tmp_path, mutation):
    s = Harness(tmp_path)

    async def check():
        t = await Accepted(s).reach()
        try:
            t.request(CANDIDATE, 1)
            FORBIDDEN[mutation](t)
            refusal = t.proof()
            assert isinstance(refusal, ServingFenceError), f"{mutation} was proven as the accepted SEND"
            with pytest.raises(ServingFenceError):
                await t.gate.run(t.command, t.engine.operate)
            assert s.calls == [("a", "pause")] and t.engine.paused
            assert s.attested("a") == t.gate.loaded_artifact == s.base and t.gate.spent is None
            assert t.gate.attestation["membership_revision"] == 0 and list(s.engines) == ["a"]

            # The mutation alone was the reason: the old records back and a plain removal one revision on.
            t.restore()
            t.request(OLD, 3)
            t.command = json.loads(json.dumps(t.sent))
            assert t.proof() == t.offer
            _old_only(t, *await t.finish())
        finally:
            await t.abandon()

    asyncio.run(check())
