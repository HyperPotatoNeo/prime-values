"""CPU checks of the live-transfer consumer's pool-side decisions (no engines, no GPUs)."""

import time

from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool, is_live, materializes, transfer_status
from prime_rl.utils.elastic_execution.storage import atomic_json, read_json
from prime_rl.utils.elastic_execution.transfer import channel_dir, live_artifact, step_path, step_record


def _offer(**changes):
    offer = dict(
        run_uid="run",
        attempt_uid="attempt",
        term=1,
        generation=0,
        step=3,
        base_model="model",
        transfer_id="transfer-3",
        epoch=1,
        namespace="ns",
        membership_revision=0,
        dtype="bfloat16",
        members=["unit"],
        decision_deadline=time.time() + 60,
        op_timeout=1.0,
        abort_grace=1.0,
    )
    offer.update(changes)
    return offer


def _published(live, **changes):
    record = dict(
        schema_version=1,
        run_uid="run",
        attempt_uid="attempt",
        term=1,
        generation=0,
        step=3,
        kind="full",
        base_model="model",
        path="/p",
        manifest_path="/m",
        sha256="file",
        materializes={"transfer_id": live["transfer_id"], "sha256": live["sha256"]},
    )
    record.update(changes)
    return record


def _pool(tmp_path):
    atomic_json(tmp_path / "authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1))
    context = dict(
        run_uid="run",
        attempt_uid="attempt",
        term=1,
        generation=0,
        control_dir=str(tmp_path),
        canonical_dir=str(tmp_path / "canonical"),
        deadline=time.time() + 600,
        transfer_protocol=1,
    )
    return PolicyMembershipPool(context, "model", lambda member: None)


def test_materialization_needs_the_exact_binding_of_the_same_writer():
    live = live_artifact(_offer())
    assert is_live(live) and not is_live(_published(live))
    assert materializes(_published(live), live)
    assert not materializes(_published(live, branch_id="attempt.b1"), live)
    assert not materializes(_published(live, materializes={"transfer_id": "transfer-3", "sha256": "other"}), live)
    assert not materializes(_published(live, term=2), live)
    recovery = _published(live)
    del recovery["materializes"]  # a same-step recovery artifact is a different artifact
    assert not materializes(recovery, live)
    assert not materializes(live, live)


def test_transfer_status_answers_only_its_own_transfer():
    offer = _offer()
    send = step_record("decision", offer, "SEND")
    assert transfer_status(send, offer, "decision") == "SEND"
    assert transfer_status({**send, "transfer_id": "older"}, offer, "decision") is None
    assert transfer_status({"transfer_id": "transfer-3", "status": "SEND"}, offer, "decision") is None
    assert transfer_status(None, offer, "decision") is None


def test_joiner_waits_for_a_file_and_takes_the_bound_materialization(tmp_path):
    pool = _pool(tmp_path)
    live = live_artifact(_offer())
    pool.latest_artifact, pool.adopted = live, {"holder": live}
    assert pool._catchup("holder", None) == live  # re-fenced in place, never reloaded
    assert pool._catchup("joiner", {"step": 0}) is None
    publications = tmp_path / "canonical" / "policy-publications"
    publications.mkdir(parents=True)
    # The file can explicitly name the first branch even if the live receipt omitted it.
    published = _published(live, branch_id=live["attempt_uid"])
    atomic_json(publications / "step_3.json", published)
    assert pool._catchup("joiner", {"step": 0}) == pool.latest_artifact == published


def test_unjoinable_offer_is_declined_once_and_never_left_waiting(tmp_path):
    pool = _pool(tmp_path)
    channel = channel_dir(tmp_path, 0)
    channel.mkdir(parents=True)
    atomic_json(step_path(channel, 3, "offer"), _offer())
    assert pool.transfer_offer() is None
    answer = read_json(step_path(channel, 3, "ready"))
    assert answer["status"] == "DECLINED" and answer["transfer_id"] == "transfer-3" and answer["reason"]
    assert pool.transfer_offer() is None and pool._offered() is None
