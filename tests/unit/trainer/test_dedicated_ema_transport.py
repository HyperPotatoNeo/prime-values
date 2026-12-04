"""Two independent torchrun worlds, each with uneven sharded weights and different rank records."""

import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from prime_rl.trainer.rl.ema import EMAReference
from prime_rl.trainer.rl.ema_checkpoint import DedicatedEMAReference
from prime_rl.trainer.rl.ema_transport import serve_ema
from prime_rl.utils.sequence import prepare_packed_sequence_metadata


class TinyReference(nn.Module):
    def __init__(self, mesh, offset):
        super().__init__()
        values = torch.arange(21).reshape(7, 3) * 0.012345 + offset
        self.weight = nn.Parameter(distribute_tensor(values, mesh, [Shard(0)]))
        self.precise = nn.Parameter(distribute_tensor(values + 0.000321, mesh, [Shard(0)]))
        self.register_buffer("bias", torch.tensor(offset + 0.00123))
        self.register_buffer("rotary", torch.arange(6).reshape(3, 2).T + int(offset), persistent=False)

    def keep_in_fp32_for_weight_transfer(self, name):
        return name == "precise"


def _score(model, ids, positions, *, labels, temperature, packing_metadata):
    assert not model.training and not model.weight.requires_grad
    assert packing_metadata.lengths == (2, 3)
    assert packing_metadata.cu_seqlens.tolist() == [0, 2, 5]
    scores = model.weight.full_tensor()[ids, 0] + model.precise.full_tensor()[labels, 2]
    scores = (scores + positions + model.bias + model.rotary[0, 0]) / temperature
    return scores.roll(1, dims=-1)


def _role(global_rank, endpoint, run_dir, fail):
    import prime_rl.trainer.rl.ema_transport as transport

    # Force many small transfers, including noncontiguous buffers.
    transport._CHUNK_BYTES = 12
    os.environ.update(PRIME_RL_EMA_ENDPOINT=endpoint, PRIME_RL_EMA_SESSION="transport-test", CUDA_VISIBLE_DEVICES="")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    role, rank = divmod(global_rank, 2)
    dist.init_process_group(
        "gloo",
        init_method=(Path(run_dir) / f"role-{role}").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        if role == 1:

            def factory():
                return TinyReference(mesh, 70.0)

            if fail:
                with pytest.raises(
                    (RuntimeError, TimeoutError),
                    match="(?i)closed|timed out|timeout|read error|broken pipe|reset by peer|zero bytes",
                ):
                    serve_ema(factory, decay=0.625, timeout_seconds=8, score_fn=_score)
            else:
                serve_ema(factory, decay=0.625, timeout_seconds=15, score_fn=_score)
            return

        policy = TinyReference(mesh, 0.3)
        colocated = EMAReference(TinyReference(mesh, 40.0), policy, 0.625)
        client = DedicatedEMAReference(policy, 0.625, timeout_seconds=8 if fail else 15)
        if fail:
            if rank == 1:
                # Let the worker consume the first tensors in the update, then lose
                # its peer before it can commit. Simulate a torchrun process loss.
                send = client._pair._transfer_bucket

                def interrupt(*args):
                    send(*args)
                    os._exit(0)

                client._pair._transfer_bucket = interrupt
                client.update(policy, 1)
            with pytest.raises(RuntimeError):
                client.update(policy, 1)
            with pytest.raises(RuntimeError, match="closed or failed"):
                client.download_state({})
            return

        record = torch.tensor([[0, 1, 2, 4, 5]]) + rank
        positions = torch.tensor([[0, 1, 0, 1, 2]])
        args = dict(
            labels=record.roll(-1, -1),
            temperature=torch.tensor([[0.2, 1.0, 2.0, 0.4, 1.5]]),
            packing_metadata=prepare_packed_sequence_metadata([2, 3], total_tokens=5, device="cpu"),
        )

        def compare():
            actual = client.score(record, positions, expected_version=client.reference_version, **args)
            expected = _score(colocated.model, record, positions, **args)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            state = get_model_state_dict(colocated.model)
            snapshot = client.state_dict()
            assert (
                snapshot["updates"] == colocated.updates and snapshot["last_publication"] == colocated.last_publication
            )
            for key, value in state.items():
                actual = snapshot["model"][key]
                if isinstance(value, DTensor):
                    assert actual.shape == value.shape and actual.placements == value.placements
                    actual, value = actual.to_local(), value.to_local()
                torch.testing.assert_close(actual, value, rtol=0, atol=0)

        compare()
        root = Path(run_dir)
        dcp.save({"ema_reference": colocated}, checkpoint_id=root / "colocated")
        with torch.no_grad():
            policy.weight.add_(0.2223)
            policy.precise.sub_(0.01678)
            policy.bias.mul_(-2)
            policy.rotary.add_(10)
        colocated.update(policy, 1)
        client.update(policy, 1)
        compare()
        seq = client.sequence
        dcp.save({"ema_reference": client}, checkpoint_id=root / "dedicated")
        assert client.sequence == seq + 1
        with pytest.raises(ValueError, match="stale"):
            client.score(record, positions, expected_version=0, **args)
        with pytest.raises(ValueError, match="consecutive"):
            client.update(policy, 1)
        restored = {"ema_reference": client.checkpoint_load_template()}
        dcp.load(restored, checkpoint_id=root / "colocated")
        client.load_state_dict(restored["ema_reference"])
        assert client.reference_version == 0
        # The older colocated checkpoint and the new dedicated checkpoint work
        # in both directions using the ordinary EMA owner schema.
        dcp.load({"ema_reference": colocated}, checkpoint_id=root / "dedicated")
        dcp.load(restored, checkpoint_id=root / "dedicated")
        client.load_state_dict(restored["ema_reference"])
        # Older trainers sometimes saved step 3 with the last published EMA
        # still at 1. Bind that real training cut without inventing two updates.
        for owner in (colocated, client):
            with pytest.raises(ValueError, match="newer"):
                owner.bind_checkpoint_step(0)
            owner.bind_checkpoint_step(3)
            assert (owner.updates, owner.last_publication, owner.reference_version) == (1, 1, 3)
        compare()
        colocated.update(policy, 4)
        client.update(policy, 4)
        assert (client.updates, client.last_publication) == (2, 4)
        compare()
        client.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fail", [False, True], ids=["parity-and-restore", "interrupted-update"])
def test_dedicated_ema_over_two_matched_worlds(tmp_path, fail):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = f"127.0.0.1:{sock.getsockname()[1]}"
    mp.spawn(_role, args=(endpoint, tmp_path, fail), nprocs=4)


def _control_rank(side, endpoint, root, scenario):
    from prime_rl.trainer.rl.ema_transport import DedicatedEMAClient, _Pair

    os.environ.update(PRIME_RL_EMA_ENDPOINT=endpoint, PRIME_RL_EMA_SESSION=scenario, CUDA_VISIBLE_DEVICES="")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=(root / f"role-{side}").as_uri(), rank=0, world_size=1)
    try:
        if scenario.startswith("startup-"):
            _exercise_startup(side, root, scenario)
        elif scenario == "deadlines":
            pair = _Pair(side, timeout_seconds=15)
            if side == 0:
                assert pair.read("idle")
                time.sleep(0.6)
                pair.write("1/command", "score")
                assert pair.read("deadline-checked")
            else:
                pair.store.set_timeout(timedelta(milliseconds=100))
                pair.write("idle", True)
                assert pair.next_command(1) == "score"
                with pytest.raises(dist.DistStoreError, match="(?i)timeout|timed out"):
                    pair.read("1/done")
                pair.write("deadline-checked", True)
                # The hosting trainer exits. Losing the store ends even an idle wait.
                with pytest.raises(dist.DistNetworkError):
                    pair.next_command(2)
        else:
            model = nn.Module()
            model.model = nn.Linear(2, 2)
            model.config = SimpleNamespace(_attn_implementation="sdpa")
            model.config.get_text_config = lambda: model.config
            # Compare the actual text backbone even when both outer configs say SDPA.
            model.model.config = SimpleNamespace(_attn_implementation="flash_attention_3" if side else "sdpa")
            with pytest.raises((RuntimeError, ValueError), match="scoring implementations differ"):
                if side:
                    serve_ema(lambda: model, decay=0.9, timeout_seconds=15)
                else:
                    DedicatedEMAClient(model, 0.9, timeout_seconds=15)
    finally:
        dist.destroy_process_group()


def _exercise_startup(side, root, scenario):
    from prime_rl.configs.trainer import DefaultLossConfig, EMAKLConfig
    from prime_rl.trainer.rl.ema import setup_ema_reference
    from prime_rl.trainer.rl.ema_transport import _Pair

    mesh = init_device_mesh("cpu", (1,))

    def model(offset):
        result = TinyReference(mesh, offset)
        shared = torch.tensor(offset)
        result.register_buffer("runtime_alias", shared, persistent=False)
        result.register_buffer("saved_alias", shared)
        result.register_buffer("weight_alias", result.weight, persistent=False)
        return result

    if side:
        serve_ema(lambda: model(70.0), decay=0.625, timeout_seconds=15, score_fn=_score)
        return

    restoring = scenario != "startup-fresh"
    policy = model(1.4)
    policy.rotary.add_(5)  # Nonpersistent; only the initializing policy can supply this buffer.
    if restoring:
        with torch.no_grad():
            policy.weight.fill_(float("nan"))
            policy.precise.fill_(float("nan"))
            policy.bias.fill_(float("nan"))
            policy.saved_alias.fill_(float("nan"))
    colocated = EMAReference(model(0.0), policy, 0.625)
    config = SimpleNamespace(
        dedicated_ema=True,
        dist_timeout_seconds=15,
        loss=DefaultLossConfig(ema_kl=EMAKLConfig(coefficient=0.1, decay=0.625)),
    )
    send = _Pair._transfer_bucket
    transmitted = []

    def record(pair, fields, wire, source):
        transmitted.extend(tensor.data_ptr() for tensor, *_ in fields)
        send(pair, fields, wire, source)

    with patch.object(_Pair, "_transfer_bucket", record):
        owner = setup_ema_reference(config, policy, None, restoring_from_checkpoint=restoring)
    expected = [policy.rotary] if restoring else [*policy.parameters(), *policy.buffers()]
    assert transmitted == [(t.to_local() if isinstance(t, DTensor) else t).data_ptr() for t in expected]
    if scenario == "startup-release":
        owner.close()
        return

    ids = torch.tensor([[0, 1, 2, 4, 5]])
    pos = torch.tensor([[0, 1, 0, 1, 2]])
    args = dict(
        labels=ids.roll(-1, -1),
        temperature=torch.ones_like(ids, dtype=torch.float32),
        packing_metadata=prepare_packed_sequence_metadata([2, 3], total_tokens=5, device="cpu"),
    )
    if restoring:
        for premature in (
            owner.state_dict,
            lambda: owner.score(ids, pos, expected_version=0, **args),
            lambda: owner.update(policy, 1),
            lambda: owner.bind_checkpoint_step(0),
        ):
            with pytest.raises(RuntimeError, match="checkpoint owner to be restored"):
                premature()
        assert owner.sequence == 1
        saved = EMAReference(model(0.0), model(8.0), 0.625)
        saved.update(model(13.0), 4)
        path = root / "historical-ema"
        if scenario == "startup-full-checkpoint":
            from prime_rl.configs.trainer import CheckpointConfig
            from prime_rl.trainer.ckpt import CheckpointManager
            from prime_rl.trainer.runs import Progress

            manager = CheckpointManager(root, CheckpointConfig())
            optimizer = torch.optim.AdamW(policy.parameters())
            scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
            progress = Progress(step=5)
            manager.additional_state["ema_reference"] = saved
            manager.save_to_path(path, policy, [optimizer], scheduler, progress)
            for target in (owner, colocated):
                progress.step = 0
                manager.additional_state["ema_reference"] = target
                manager.load_from_path(path, policy, [optimizer], scheduler, progress)
                assert progress.step == 5
        else:
            dcp.save({"ema_reference": saved}, checkpoint_id=path)
            dcp.load({"ema_reference": colocated}, checkpoint_id=path)
            state = {"ema_reference": owner.checkpoint_load_template()}
            dcp.load(state, checkpoint_id=path)
            owner.load_state_dict(state["ema_reference"])
        owner.bind_checkpoint_step(5)
        assert (owner.updates, owner.last_publication, owner.reference_version) == (1, 4, 5)
        restored = owner.state_dict()["model"]
        assert restored["bias"].item() == saved.model.bias.item() and restored["saved_alias"].item() == 13.0
    actual = owner.score(ids, pos, expected_version=owner.reference_version, **args)
    torch.testing.assert_close(actual, _score(colocated.model, ids, pos, **args), rtol=0, atol=0)
    owner.close()


@pytest.mark.parametrize(
    "scenario",
    [
        "deadlines",
        "mismatched-attention",
        "startup-fresh",
        "startup-restore",
        "startup-release",
        "startup-full-checkpoint",
    ],
)
def test_dedicated_ema_control(tmp_path, scenario):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = f"127.0.0.1:{sock.getsockname()[1]}"
    mp.spawn(_control_rank, args=(endpoint, tmp_path, scenario), nprocs=2)
