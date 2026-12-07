"""CPU: one live policy delivery end to end through the production producer (trainer rank zero)
and the production receiver protocol (pool, serving gate), plus the file-only and recovery rules."""

import asyncio
import collections
import threading
import time
from types import SimpleNamespace

import pytest

from prime_rl.utils.elastic_execution import pool as pool_module
from prime_rl.utils.elastic_execution import transfer
from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool, materializes, transfer_status
from prime_rl.utils.elastic_execution.serving import ServingOperationGate
from prime_rl.utils.elastic_execution.storage import atomic_json, read_json
from prime_rl.utils.elastic_execution.trainer import TrainerLifecycle

live_module = pytest.importorskip("prime_rl.trainer.rl.broadcast.live")

IDENTITY = {"run_uid": "run", "attempt_uid": "attempt"}
MEMBER = {
    "unit_uid": "u",
    "pod_uid": "p",
    "incarnation": "i",
    "state": "routable",
    "transfer_ranks": 1,
    "base_url": "http://h:1/v1",
    "admin_url": "http://h:1",
    "base_model": "model",
    "tokenizer": "model",
    "dtype": "bfloat16",
    "runtime": "rt",
}


def _request(root, revision=0, closed_step=None, **member):
    record = {
        "schema_version": 1,
        **IDENTITY,
        "term": 1,
        "generation": 0,
        "revision": revision,
        "operation_id": f"op{revision}",
        "publication_hold": False,
        "closed_step": closed_step,
        "members": [{**MEMBER, **member}],
    }
    atomic_json(root / "policy-membership.json", record)
    return record


def _pool(root, **context):
    atomic_json(root / "authority.json", {"schema_version": 1, **IDENTITY, "term": 1})
    context = {
        **IDENTITY,
        "term": 1,
        "generation": 0,
        "control_dir": str(root),
        "canonical_dir": str(root / "canonical"),
        "deadline": time.time() + 600,
        **context,
    }
    return PolicyMembershipPool(context, "model", lambda member: None)


def _commit(pool, root, revision=0, **member):
    """The supervisor's request and the pool's own production ACK for it."""
    member = {**MEMBER, **member}
    pool.last_request = _request(root, revision, **member)
    pool.members = {member["unit_uid"]: member}
    pool.transfer_capable = {member["unit_uid"]: True}
    pool.revision, pool.operation_id = revision, f"op{revision}"
    pool._write_ack()


def _producer(root):
    """Rank zero's production producer; only its CUDA, store and communicator members stay unset."""
    record = {**IDENTITY, "term": 1, "generation": 0, "control_dir": str(root)}
    runs = SimpleNamespace(
        used_idxs=[0], ready_to_update={0: True}, config={0: SimpleNamespace(model=SimpleNamespace(name="model"))}
    )
    lifecycle = SimpleNamespace(
        rank=0, context=SimpleNamespace(record=record, authority_term=lambda: 1), materializes={}
    )
    binding = {"host": "127.0.0.1", "port": 29999, "dtype": "bfloat16", **transfer.DEFAULTS}
    binding["ready_timeout"] = 20.0
    live = object.__new__(live_module.ElasticLiveWeightBroadcast)
    live.__dict__.update(
        file_broadcast=None,
        lifecycle=lifecycle,
        file_step=lambda step: False,
        logger=SimpleNamespace(info=print, warning=print, debug=print),
        multi_run_manager=runs,
        is_master=True,
        binding=binding,
        identity={**transfer.branch_identity(record), "term": 1, "generation": 0},
        control_root=root,
        channel=transfer.channel_dir(root, 0),
        store=None,
        epoch=None,
        cohort=None,
        offer=None,
        artifact=None,
        backoff={},
        offered=collections.deque(),
        epoch_counter=1,
        last_live=None,
    )
    live.channel.mkdir(parents=True, exist_ok=True)
    return live


def test_live_sequence_matches_the_wire_end_to_end(tmp_path):
    pool = _pool(tmp_path, transfer_protocol=transfer.PROTOCOL)
    _commit(pool, tmp_path)
    assert read_json(tmp_path / "policy-membership-ack.json")["transfer_protocol"] == transfer.PROTOCOL
    live = _producer(tmp_path)
    cohort = transfer.committed_cohort(tmp_path, IDENTITY, term=1)
    assert cohort is not None and cohort.world_size == 2 and cohort.rank_offsets() == {"u": 0}
    descriptor = transfer.epoch_descriptor(
        writer=live.identity, cohort=cohort, epoch=1, host="127.0.0.1", port=29999, binding=live.binding, nonce="n"
    )
    assert descriptor["members"] == [
        {"unit_uid": "u", "pod_uid": "p", "incarnation": "i", "ranks": 1, "rank_offset": 0}
    ]
    live.epoch = live_module._Epoch(descriptor, None)  # formed; the store and NCCL part needs GPUs
    pool.transfer_epoch = {"epoch": 1, "namespace": descriptor["namespace"], "cohort_key": cohort.key}

    decided = {}
    producer = threading.Thread(target=lambda: decided.update(live._decide(3)), daemon=True)
    producer.start()
    channel = transfer.channel_dir(tmp_path, 0)
    bound = time.monotonic() + 10
    while not transfer.step_path(channel, 3, "offer").exists():
        assert time.monotonic() < bound, "the producer wrote no offer"
        time.sleep(0.01)
    offer = pool.transfer_offer()  # the watcher's production discovery and refusal checks
    assert offer == read_json(transfer.step_path(channel, 3, "offer"))
    pool._answer(channel, 3, offer, "READY")
    producer.join(10)
    assert decided == {"mode": "NCCL", "transfer_id": offer["transfer_id"]}

    decision = read_json(transfer.step_path(channel, 3, "decision"))
    assert transfer_status(decision, offer, "decision") == "SEND"
    assert asyncio.run(pool._transfer_record(channel, offer, "decision", 0.0)) == "SEND"
    gate = object.__new__(ServingOperationGate)
    gate.context, gate.branch = {**IDENTITY, "control_dir": str(tmp_path)}, "attempt"
    gate.transfer = {"epoch": 1, "namespace": descriptor["namespace"]}
    artifact = transfer.live_artifact(offer)
    command = {
        "artifact": artifact,
        "generation": 0,
        "membership_revision": 0,
        "publication_hold": False,
        "closed_step": None,
    }
    assert gate._live_offer(command) == offer

    live._write_step(
        offer, "result", "COMPLETE", epoch=1, wedged=False, collectives=0, bytes=0, seconds=0.0, error=None
    )
    assert asyncio.run(pool._transfer_record(channel, offer, "result", 0.0)) == "COMPLETE"
    assert asyncio.run(gate._transfer_result(offer)) is None

    # Fail closed: the old consumer shape and foreign, older or malformed records answer nothing.
    for bad in (
        {"transfer_id": offer["transfer_id"], "status": "SEND"},
        {**decision, "schema_version": 2},
        {**decision, "decision": "MAYBE"},
        {**decision, "step": 4},
        {**decision, "term": 2},
        {**decision, "branch_id": "other"},
        [decision],
    ):
        assert transfer.record_status(bad, offer, "decision") is None
    with pytest.raises(ValueError):
        transfer.step_record("decision", offer, "COMPLETE")

    # The next live update stacks only on serving's proof that v3 settled.
    live.last_live = 3
    assert live._file_reason(4) == "serving has not settled live policy v3"
    pool.latest_artifact = artifact
    pool.publication_settled(3)
    assert live._file_reason(4) is None

    # A fence that moves while serving pauses withdraws; a pending proposal keeps updates on file.
    _request(tmp_path, revision=1, closed_step=3)
    assert live._fence_moved(offer) == "the committed serving fanout changed before the decision"
    assert live._file_reason(4) == "no committed transfer-capable serving fanout"

    # A changed member is another cohort: the old epoch is never reused for it.
    _commit(pool, tmp_path, revision=2, unit_uid="u2", pod_uid="p2", incarnation="i2", base_url="http://h:2/v1")
    live._form = lambda cohort, step: None  # formation itself needs a store and GPUs
    assert transfer.committed_cohort(tmp_path, IDENTITY, term=1).key != cohort.key
    assert live._file_reason(5) == "no communicator epoch for the committed fanout"


def test_park_materializes_the_live_step_and_a_checkpoint_without_it_is_refused(tmp_path):
    lifecycle = object.__new__(TrainerLifecycle)
    captured = []
    exporter = SimpleNamespace(
        broadcast_weights=lambda model, step: captured.append((step, dict(lifecycle.materializes)))
    )
    lifecycle.__dict__.update(
        completed_step=3,
        live_steps=set(),
        live_artifacts={},
        materializes={},
        _weight_broadcast=SimpleNamespace(file_broadcast=exporter),
        _multi_run_manager=SimpleNamespace(ready_to_update={0: False}),
        settle_publication=lambda: None,
        _publication=None,
        context=SimpleNamespace(record={**IDENTITY}, path=lambda name: tmp_path / name),
    )
    artifact = transfer.live_artifact(
        {**IDENTITY, "term": 1, "generation": 0, "step": 3, "base_model": "model", "transfer_id": "t3", "epoch": 1}
    )
    lifecycle.note_live_delivery(3, artifact)
    with pytest.raises(ValueError, match="delivered live"):
        lifecycle.publication_ref(3)  # missing file publication for a live-only cut: refused
    lifecycle.materialize_live_policy(model=None)
    binding = {"transfer_id": "t3", "sha256": artifact["sha256"]}
    assert captured == [(3, {3: binding})]
    assert lifecycle._multi_run_manager.ready_to_update[0] is True
    assert (lifecycle.live_steps, lifecycle.live_artifacts, lifecycle.materializes) == (set(), {}, {})
    published = {
        "schema_version": 1,
        **IDENTITY,
        "term": 1,
        "generation": 0,
        "step": 3,
        "kind": "full",
        "base_model": "model",
        "path": "/p",
        "manifest_path": "/m",
        "sha256": "file",
        "materializes": binding,
    }
    assert materializes(published, artifact)
    lifecycle.materialize_live_policy(model=None)  # nothing live is left: no second export
    assert len(captured) == 1


def test_file_only_never_touches_the_transfer_channel(tmp_path, monkeypatch):
    def scanned(*args, **kwargs):
        raise AssertionError("a file-only branch touched the policy-transfer channel")

    monkeypatch.setattr(pool_module, "channel_dir", scanned)
    monkeypatch.setattr(pool_module, "last_epoch", scanned)
    pool = _pool(tmp_path)  # orchestrator ctx without transfer_protocol
    _commit(pool, tmp_path)  # even a fanout that looks capable
    assert "transfer_protocol" not in read_json(tmp_path / "policy-membership-ack.json")
    pool._poll_transfer_epoch()
    assert pool.transfer_offer() is None and pool.transfer_task is None
    asyncio.run(pool.wait_offer(0.01))  # the ordinary sleep, no offer polling

    exporter = object()
    lifecycle = object.__new__(TrainerLifecycle)
    lifecycle.__dict__.update(rank=1, context=SimpleNamespace(record={**IDENTITY, "term": 1, "generation": 0}))
    wrapped = lifecycle.wrap_weight_broadcast(
        exporter, model_config=SimpleNamespace(lora=None), file_step=lambda step: False, collective_timeout=60.0
    )
    assert wrapped is exporter


def test_fatal_master_stream_error_records_aborted_and_propagates(tmp_path, monkeypatch):
    live = _producer(tmp_path)
    live.dtype = None
    live.epoch = live_module._Epoch({"epoch": 1, "cohort_key": "k"}, None)
    live.offer = offer = {**live.identity, "step": 3, "transfer_id": "t3"}
    exits = []

    class Guard:  # the real guard aborts and drains in __exit__; that needs a GPU
        collectives = bytes = 0
        aborted_at = None

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, kind, value, traceback):
            exits.append(kind)

        def abort(self, reason):
            pass

        def drain(self):
            pass

    def gather_fails(model, comm, *, dtype):
        raise RuntimeError("layer gather failed")

    monkeypatch.setattr(live_module, "_GuardedComm", Guard)
    monkeypatch.setattr(live_module, "stream_policy", gather_fails)
    with pytest.raises(RuntimeError, match="layer gather failed"):
        live._send(None, 3, time.perf_counter())
    assert exits == [RuntimeError]  # recorded only after the guard's abort and drain
    record = read_json(transfer.step_path(live.channel, 3, "result"))
    assert transfer.record_status(record, offer, "result") == "ABORTED"
    assert record["wedged"] is False and "layer gather failed" in record["error"]

    # An unwritable channel never masks the error that ends the process.
    live.offer = {**offer, "step": 4, "transfer_id": "t4"}

    def unwritable(*args, **kwargs):
        raise OSError("control volume gone")

    monkeypatch.setattr(live, "_write_step", unwritable)
    with pytest.raises(RuntimeError, match="layer gather failed"):
        live._send(None, 4, time.perf_counter())
