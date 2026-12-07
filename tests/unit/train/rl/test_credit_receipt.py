from struct import pack
from types import SimpleNamespace
from zlib import crc32

import msgspec
import pytest

from prime_rl.trainer.batch import prepare_batch
from prime_rl.trainer.binary_batch import BinaryPrefixBudget, BinaryStep, fuse_rank_records
from prime_rl.trainer.rl.credit_receipt import PolicyCreditReceipt
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.normalization import count_loss_tokens
from prime_rl.transport.filesystem import FileSystemMicroBatchReceiver, FileSystemMicroBatchSender, decode_rank_file
from prime_rl.transport.token_streams import decode_stream_batch, encode_hook
from prime_rl.transport.types import (
    CreditSpan,
    MicroBatch,
    PackedAuditIdentity,
    TrainingBatch,
    TrainingSample,
)


def make_sample(**fields):
    return TrainingSample(
        token_ids=[10, 11, 12, 13, 14, 15],
        logprobs=[-1.0] * 6,
        temperatures=[1.0] * 6,
        env_name="duel",
        **fields,
    )


def tensor_row(row):
    loader = object.__new__(DataLoader)
    return loader._micro_batch_to_tensor(row)


def commit_record(receipt):
    records = []
    receipt.commit(
        SimpleNamespace(write=records.append),
        optimizer_step=7,
        rank=0,
        world_size=2,
        cp_size=2,
        denominators=(6, 2, 2),
    )
    return records[0]


@pytest.mark.parametrize("stream", [False, True], ids=["ordinary-wire", "filesystem-fast-wire"])
def test_packed_credit_uses_actual_loss_members_masks_and_surviving_turns(stream):
    sample = make_sample(
        mask=[False, True, True, True, True, True],
        advantages=[0.0, 0.25, -0.5, 0.0, -0.75, 1.0],
        rl_weights=[-2.0, 0.5, 0.0, 1.0, -1.0, 1.0],
        ce_weights=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ref_kl_weights=[0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        credit_spans=[
            CreditSpan(1, 4, "2:0:0"),
            CreditSpan(4, 5, "2:0:1"),
            CreditSpan(5, 6, "2:0:2"),
        ],
    )
    payload = msgspec.msgpack.encode(TrainingBatch([sample], 7, audit_source="source", audit_shipment="shipment"))
    batch = decode_stream_batch(payload) if stream else msgspec.msgpack.decode(payload, type=TrainingBatch)
    assert batch is not None
    grid = prepare_batch(batch.examples, 5, 2, [0], 1, sum, pad_to_multiple_of=2, pack_max_tokens=6)
    receipts = []
    for rank in grid:
        (row,) = rank
        row.run_step, row.audit_identity = (
            batch.step,
            PackedAuditIdentity(batch.audit_source, batch.audit_shipment),
        )
        data = msgspec.msgpack.encode([row], enc_hook=encode_hook)
        (received,) = decode_rank_file(data) if stream else msgspec.msgpack.decode(data, type=list[MicroBatch])
        receipt = PolicyCreditReceipt()
        receipt.observe(tensor_row(received))
        receipts.append(commit_record(receipt))
    live, dummy = sorted(receipts, key=lambda r: len(r["roles"]), reverse=True)
    assert sorted(live["roles"], key=lambda r: r["id"]) == [
        dict(
            id="2:0:0",
            positive=1,
            negative=0,
            zero=1,
            adv_sum=0.25,
            truncated=0,
            token_crc32=crc32(pack("<3q", 11, 12, 13)),
            adv_crc32=crc32(pack("<2f", 0.25, 0.0)),
        ),
        dict(
            id="2:0:1",
            positive=0,
            negative=1,
            zero=0,
            adv_sum=-0.75,
            truncated=0,
            token_crc32=crc32(pack("<q", 14)),
            adv_crc32=crc32(pack("<f", -0.75)),
        ),
        dict(id="2:0:2", positive=0, negative=0, zero=0, adv_sum=0.0, truncated=1, token_crc32=0, adv_crc32=0),
    ]
    assert (live["nonunit_rl"], dummy["nonunit_rl"]) == (2, 0)
    assert [live["untagged_rl"], live["local_ce"], live["local_ref_kl"]] == [0, 1, 1]
    assert [
        dummy["roles"],
        dummy["untagged_rl"],
        dummy["local_ce"],
        dummy["local_ref_kl"],
    ] == [[], 0, 0, 0]
    assert live["source"] == dummy["source"] == "source"
    assert live["shipment"] == dummy["shipment"] == "shipment"


@pytest.mark.parametrize("judge_weight", [None, 0.25])
def test_binary_credit_keeps_both_logical_losses_and_detects_an_unowned_live_action(tmp_path, judge_weight):
    samples = []
    header = PackedAuditIdentity("producer", "shipment")
    for member, token, signed in [("2:0:0", 2, 1.0), ("2:1:0", 3, -1.0)]:
        sample = TrainingSample(
            token_ids=[1] * 520 + [token, token],
            mask=[False] * 520 + [True, True],
            logprobs=[-0.5] * 522,
            temperatures=[1.0] * 522,
            env_name="duel",
            advantages=[0.0] * 520 + [signed, signed],
            credit_spans=[CreditSpan(521, 522, member)],
            judge_loss_weight=judge_weight if signed < 0 else None,
        )
        samples.append(sample)
    budget = BinaryPrefixBudget(570, 1100, 64, 4, 1024**2)
    grid = prepare_batch(samples, 522, 1, [0, 0], 1, sum, binary_budget=budget, pack_max_tokens=570)
    for row in grid[0]:
        row.run_step, row.audit_identity = 7, header
    FileSystemMicroBatchSender(tmp_path, 1, 7).send(grid)
    encoded = (tmp_path / "rollouts/step_7/rank_0.bin").read_bytes()
    assert all("seq_env_v1" in packed for packed in msgspec.msgpack.decode(encoded))
    rows = [tensor_row(row) for row in FileSystemMicroBatchReceiver(tmp_path, 0, 7).receive()]
    (joined,) = fuse_rank_records(rows, budget, device="cpu")
    assert isinstance(joined, BinaryStep)
    merged = joined.materialize()
    assert count_loss_tokens(rows) == count_loss_tokens([merged]) == (4, 0, 0)
    receipt = PolicyCreditReceipt()
    receipt.observe(merged)
    assert receipt.untagged_rl == 2
    assert list(receipt.roles.values()) == [
        dict(
            id="2:0:0",
            positive=1,
            negative=0,
            zero=0,
            adv_sum=1.0,
            truncated=0,
            token_crc32=crc32(pack("<q", 2)),
            adv_crc32=crc32(pack("<f", 1.0)),
        ),
        dict(
            id="2:1:0",
            positive=0,
            negative=1,
            zero=0,
            adv_sum=-1.0,
            truncated=0,
            token_crc32=crc32(pack("<q", 3)),
            adv_crc32=crc32(pack("<f", -1.0)),
            **({"judge_loss_weight": judge_weight} if judge_weight is not None else {}),
        ),
    ]
    ((ordinary,),) = prepare_batch(samples, 522, 1, [0, 0], 1, sum, pack_max_tokens=1100)
    ordinary.run_step, ordinary.audit_identity = 7, header
    direct = PolicyCreditReceipt()
    direct.observe(tensor_row(ordinary))
    assert commit_record(direct) == commit_record(receipt)
    rows[0]["audit_identity"] = PackedAuditIdentity("producer", "other-shipment")
    with pytest.raises(ValueError, match="mixed rollout credit shipments"):
        receipt.observe(rows[0])
    rows[0]["audit_identity"] = None
    with pytest.raises(ValueError, match="Missing rollout credit identity"):
        receipt.observe(rows[0])


def test_cp_replicas_observe_a_single_full_logical_shard_per_dp_rank(tmp_path, monkeypatch):
    import prime_rl.trainer.rl.data as data

    manager = SimpleNamespace(elastic_lifecycle=None, max_runs=1)
    monkeypatch.setattr(data, "get_multi_run_manager", lambda: manager)
    monkeypatch.setattr(data, "setup_packer", lambda **kwargs: None)
    monkeypatch.setattr(data, "setup_micro_batch_receiver", lambda path, rank, step, config: rank)
    observed = []
    for rank in range(4):
        world = SimpleNamespace(is_master=rank == 0, rank=rank, world_size=4)
        monkeypatch.setattr(data, "get_world", lambda: world)
        loader = DataLoader(tmp_path, 1, 2, 8, 2, sum, SimpleNamespace(type="filesystem"))
        observed.append((loader.receiver, loader.dp_rank, loader.dp_representative))
    assert observed == [(0, 0, True), (0, 0, False), (1, 1, True), (1, 1, False)]


def test_elastic_receipt_cannot_certify_mismatched_optimizer_cut():
    sample = make_sample(mask=[False] * 6, advantages=None, credit_spans=[])
    ((row,),) = prepare_batch([sample], 6, 1, [0], 1, sum)
    row.run_step, row.audit_identity = 7, PackedAuditIdentity("source", "payload")
    loader = object.__new__(DataLoader)
    loader.elastic_lifecycle = None
    loader.receiver = SimpleNamespace(receive=lambda: [row])
    with pytest.raises(ValueError, match="next optimizer step"):
        loader.get_batch(audit_step=8)
    receipt = PolicyCreditReceipt()
    receipt.observe(tensor_row(row))
    committed = []
    journal = SimpleNamespace(write=committed.append)
    digest = "91" * 32
    intent = dict(run_uid="run", attempt_uid="attempt", term=2, generation=3, step=7, sha256=digest)
    kwargs = dict(rank=0, world_size=1, cp_size=1, denominators=[1, 1, 1], elastic_batch=intent, branch_id="branch-1")
    for context in (kwargs, {**kwargs, "elastic_batch": None}):
        with pytest.raises(ValueError, match="completed optimizer cursor"):
            receipt.commit(journal, optimizer_step=8, **context)
    with pytest.raises(ValueError, match="canonical cursor"):
        receipt.commit(journal, optimizer_step=7, **{**kwargs, "elastic_batch": {**intent, "step": 6}})
    assert committed == []
    receipt.commit(journal, optimizer_step=7, **kwargs)
    assert {key: committed[0][key] for key in ("attempt_uid", "generation", "branch_id", "batch_sha256")} == {
        "attempt_uid": "attempt",
        "generation": 3,
        "branch_id": "branch-1",
        "batch_sha256": digest,
    }


def test_ordered_checks_catch_equal_length_roles_and_permuted_learned_actions():
    sample = make_sample(
        mask=[False, True, True, True, True, True],
        advantages=[10.0, 1.5, 0.5, 1.5, 0.5, -0.0],
        credit_spans=[CreditSpan(1, 3, "A"), CreditSpan(3, 5, "B"), CreditSpan(5, 6, "A")],
    )
    ((row,),) = prepare_batch([sample], 6, 1, [0], 1, sum)
    row.run_step, row.audit_identity = 7, PackedAuditIdentity("source", "shipment")
    inputs = tensor_row(row)

    def read_back():
        receipt = PolicyCreditReceipt()
        receipt.observe(inputs)
        return receipt.roles

    original = read_back()
    assert original["A"]["token_crc32"] == crc32(pack("<3q", 11, 12, 15))
    assert original["A"]["adv_crc32"] == crc32(pack("<3f", 1.5, 0.5, +0.0))
    assert inputs["advantages"][0, -1].signbit().item()  # receipt normalized its own copy
    inputs["input_ids"] = inputs["input_ids"][:, [0, 3, 4, 1, 2, 5]]
    inputs["advantages"] = inputs["advantages"][:, [0, 1, 2, 4, 3, 5]]
    swapped = read_back()
    for owner in ("A", "B"):
        assert swapped[owner]["token_crc32"] != original[owner]["token_crc32"]
        assert {k: v for k, v in swapped[owner].items() if k not in ("token_crc32", "adv_crc32")} == {
            k: v for k, v in original[owner].items() if k not in ("token_crc32", "adv_crc32")
        }
    assert swapped["A"]["adv_crc32"] == original["A"]["adv_crc32"]
    assert swapped["B"]["adv_crc32"] != original["B"]["adv_crc32"]


def test_elastic_checkpoint_requires_durable_optimizer_shard_before_native_cursor(tmp_path, monkeypatch):
    import torch.distributed as dist

    from prime_rl.rollout_audit.journal import read_journal
    from prime_rl.trainer.rl.credit_receipt import trainer_audit_journal
    from prime_rl.utils.elastic_execution.storage import read_json, read_verified_json
    from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle

    context = TrainerContext(
        dict(
            run_uid="run",
            attempt_uid="attempt",
            slot_uid="slot",
            pod_uid="pod",
            incarnation="process",
            role="trainer",
            term=1,
            generation=0,
            restored_step=0,
            control_dir=str(tmp_path / "control"),
            canonical_dir=str(tmp_path / "canonical"),
        )
    )
    lifecycle = TrainerLifecycle(context, rank=0, world_size=1)
    progress = SimpleNamespace(step=1)
    batch = {**context.identity, "step": 1, "sha256": "32" * 32}
    lifecycle.current_batch = batch
    path = tmp_path / "dcp"
    path.mkdir()
    (path / "__0_0.distcp").write_bytes(b"shard")
    (path / ".metadata").write_bytes(b"index")
    manifest = path / "elastic_manifest.json"
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        journal = trainer_audit_journal(
            tmp_path, SimpleNamespace(dp_rank=0, dp_representative=True), SimpleNamespace(is_master=True), lifecycle
        )
        # A save attempted before the optimizer evidence or after a failed flush
        # cannot publish even though DCP has already written the payload files.
        with pytest.raises(ValueError, match="incompatible cut"):
            lifecycle.certify_ordinary_checkpoint(path, progress)
        assert not manifest.exists()
        receipt = PolicyCreditReceipt()
        receipt.identity, receipt.source_step = PackedAuditIdentity("source", "shipment"), 1
        receipt.commit(
            journal, optimizer_step=1, rank=0, world_size=1, cp_size=1, denominators=(1, 1, 1), elastic_batch=batch
        )

        lifecycle.current_batch = {**batch, "sha256": "42" * 32}
        with pytest.raises(ValueError, match="receipt differs"):
            lifecycle.certify_ordinary_checkpoint(path, progress)
        assert not manifest.exists()
        lifecycle.current_batch = batch

        def fail_sync():
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(journal, "sync", fail_sync)
            with pytest.raises(ValueError, match="disk full"):
                lifecycle.certify_ordinary_checkpoint(path, progress)
        assert not manifest.exists()
        lifecycle.certify_ordinary_checkpoint(path, progress)
        ref = read_json(context.control / "checkpoint_periodic_1.json")
        assert read_verified_json(manifest, ref["sha256"])["consumed_batch"] == batch
        assert [r["kind"] for r in read_journal(journal.path)] == ["optimizer"]

        class FailingMonitor:
            def complete_update(self, step, comparable):
                raise OSError("metrics flush failed")

        with pytest.raises(OSError, match="metrics flush"):
            lifecycle.complete_update(FailingMonitor(), 1, batch, {})
        assert [r["kind"] for r in read_journal(journal.path)] == ["optimizer"]
        lifecycle.complete_update(object(), 1, batch, {})
        body, marker = read_journal(journal.path)
        assert marker["kind"] == "completion" and body["kind"] == "optimizer"
        assert all(marker[k] == body[k] for k in ("source", "shipment", "step", "optimizer_step", "batch_sha256"))
        journal.close()
    finally:
        dist.destroy_process_group()
