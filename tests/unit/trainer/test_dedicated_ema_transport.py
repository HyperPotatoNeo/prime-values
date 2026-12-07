"""Two independent torchrun worlds, each with uneven sharded weights and different rank records."""

import math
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
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from prime_rl.trainer.rl.ema import EMAReference
from prime_rl.trainer.rl.ema_checkpoint import DedicatedEMAReference
from prime_rl.trainer.rl.ema_transport import serve_ema
from prime_rl.trainer.state import StateRegistry, checkpoint_snapshots, replicated_state
from prime_rl.utils.sequence import prepare_packed_sequence_metadata


class TinyReference(nn.Module):
    def __init__(self, mesh, offset, placements=((Shard(0),), (Shard(0),))):
        super().__init__()
        values = torch.arange(21).reshape(7, 3) * 0.012345 + offset
        self.weight = nn.Parameter(distribute_tensor(values, mesh, placements[0]))
        self.precise = nn.Parameter(distribute_tensor(values + 0.000321, mesh, placements[1]))
        self.register_buffer("bias", torch.tensor(offset + 0.00123))
        self.register_buffer("rotary", torch.arange(6).reshape(3, 2).T + int(offset), persistent=False)

    def keep_in_fp32_for_weight_transfer(self, name):
        return name == "precise"


def _score(model, ids, positions, *, labels, temperature, packing_metadata, prediction_rows):
    assert not model.training and not model.weight.requires_grad
    assert packing_metadata is not None and packing_metadata.lengths
    assert all(length > 0 for length in packing_metadata.lengths)
    expected_cu = [0]
    for length in packing_metadata.lengths:
        expected_cu.append(expected_cu[-1] + length)
    assert expected_cu[-1] == ids.numel()
    assert packing_metadata.cu_seqlens.tolist() == expected_cu
    expected_positions = torch.cat(
        [torch.arange(length, device=positions.device, dtype=positions.dtype) for length in packing_metadata.lengths]
    ).view_as(positions)
    assert torch.equal(positions, expected_positions)
    segment_ids = torch.cat(
        [
            torch.full((length,), idx + 1, dtype=model.bias.dtype, device=ids.device)
            for idx, length in enumerate(packing_metadata.lengths)
        ]
    ).view_as(ids)
    scores = model.weight.full_tensor()[ids, 0] + 0.5 * model.precise.full_tensor()[labels, 2]
    scores = (scores + positions + segment_ids * 0.25 + model.bias + model.rotary[0, 0]) / temperature
    if prediction_rows is not None:
        selected = torch.zeros_like(scores)
        selected.view(-1)[prediction_rows] = scores.view(-1)[prediction_rows]
        scores = selected
    return scores.roll(1, dims=-1)


def _trainer_score_inputs(rank, heterogeneous):
    if not heterogeneous:
        record = (torch.tensor([[0, 1, 2, 4, 5]]) + rank) % 7
        positions = torch.tensor([[0, 1, 0, 1, 2]])
        return (
            record,
            positions,
            dict(
                labels=record.roll(-1, -1),
                temperature=torch.tensor([[0.2, 1.0, 2.0, 0.4, 1.5]]),
                packing_metadata=prepare_packed_sequence_metadata([2, 3], total_tokens=5, device="cpu"),
                prediction_rows=torch.tensor([0, 3]) if rank else torch.empty(0, dtype=torch.long),
            ),
        )

    cases = [
        (
            [0, 1, 2, 4, 5],
            [6, 3, 1, 0, 2],
            [0.25, 1.0, 2.0, 0.5, 1.25],
            [2, 3],
            [],
        ),
        (
            [6, 3, 0, 2],
            [1, 5, 4, 6],
            [0.5, 0.75, 1.5, 2.5],
            [4],
            [1, 3],
        ),
        (
            [5, 4, 3, 2, 1, 0, 6],
            [2, 0, 6, 4, 5, 3, 1],
            [0.4, 0.8, 1.2, 1.6, 2.0, 0.6, 1.4],
            [1, 2, 4],
            [0, 2, 6],
        ),
    ]
    tokens, labels, temps, lengths, pred_rows = cases[rank]
    record = torch.tensor([tokens], dtype=torch.long)
    positions = torch.cat([torch.arange(length, dtype=torch.long) for length in lengths]).unsqueeze(0)
    return (
        record,
        positions,
        dict(
            labels=torch.tensor([labels], dtype=torch.long),
            temperature=torch.tensor([temps], dtype=torch.float32),
            packing_metadata=prepare_packed_sequence_metadata(lengths, total_tokens=sum(lengths), device="cpu"),
            prediction_rows=torch.tensor(pred_rows, dtype=torch.long),
        ),
    )


def _role(
    global_rank,
    endpoint,
    run_dir,
    fail,
    trainer_mesh=(2,),
    scorer_mesh=(2,),
    scorer_placements=((Shard(0),), (Shard(0),)),
    heterogeneous=False,
):
    import prime_rl.trainer.rl.ema_transport as transport

    # Force many small transfers, including noncontiguous buffers.
    transport._CHUNK_BYTES = 12
    os.environ.update(PROXIMAX_EMA_ENDPOINT=endpoint, PROXIMAX_EMA_SESSION="transport-test", CUDA_VISIBLE_DEVICES="")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    trainer_world, scorer_world = math.prod(trainer_mesh), math.prod(scorer_mesh)
    role = int(global_rank >= trainer_world)
    rank = global_rank - (trainer_world if role else 0)
    world_size = scorer_world if role else trainer_world
    dist.init_process_group(
        "gloo",
        init_method=(Path(run_dir) / f"role-{role}").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=15),
    )
    try:
        mesh = init_device_mesh("cpu", scorer_mesh if role else trainer_mesh)
        overlap_gate = Path(run_dir) / "begin-score-returned"
        check_overlap = not fail and trainer_world <= scorer_world
        if role == 1:

            def factory(backend):
                assert backend == "auto"
                model = TinyReference(mesh, 70.0, scorer_placements)
                assert model.weight.placements == scorer_placements[0]
                assert model.precise.placements == scorer_placements[1]
                return model

            if fail:
                with pytest.raises(
                    (RuntimeError, TimeoutError),
                    match="(?i)closed|timed out|timeout|read error|broken pipe|reset by peer|zero bytes",
                ):
                    serve_ema(factory, decay=0.625, timeout_seconds=8, score_fn=_score)
            else:
                score_fn = _score
                if check_overlap:
                    gated = False

                    def score_fn(model, ids, positions, **kwargs):
                        nonlocal gated
                        if not gated:
                            gated = True
                            deadline = time.monotonic() + 5.0
                            while not overlap_gate.exists():
                                if time.monotonic() >= deadline:
                                    raise TimeoutError("begin_score blocked on scorer forward")
                                time.sleep(0.01)
                        return _score(model, ids, positions, **kwargs)

                serve_ema(factory, decay=0.625, timeout_seconds=15, score_fn=score_fn)
            return

        policy = TinyReference(mesh, 0.3)
        colocated = EMAReference(TinyReference(mesh, 40.0), policy, 0.625)
        client = DedicatedEMAReference(policy, 0.625, timeout_seconds=8 if fail else 15, head_backend="auto")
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

        record, positions, args = _trainer_score_inputs(rank, heterogeneous)

        def compare(overlap=False):
            if overlap:
                collect = client.begin_score(record, positions, expected_version=client.reference_version, **args)
                seq = client.sequence
                dist.barrier()
                for pending in (
                    lambda: client.update(policy, client.reference_version + 1),
                    lambda: client.begin_score(record, positions, expected_version=client.reference_version, **args),
                    client.state_dict,
                    client.close,
                ):
                    with pytest.raises(RuntimeError, match="pending EMA scores"):
                        pending()
                assert client.sequence == seq
                if rank == 0:
                    overlap_gate.touch()
                actual = collect()
                with pytest.raises(RuntimeError, match="already collected"):
                    collect()
                assert client.sequence == seq
            else:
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

        compare(overlap=check_overlap)
        # Only rank 0 writes the portable metadata sidecar. This must be a local
        # operation even when the scorer's forward uses all of its ranks.
        if rank == 0:
            registries = [StateRegistry(), StateRegistry()]
            for reg, owner in zip(registries, (client, colocated), strict=True):
                reg.register("ema_reference", owner)
            assert registries[0].inventory() == registries[1].inventory()
            assert registries[0].layouts() == registries[1].layouts()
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
        replica_view = client.checkpoint_replica_state()
        assert replica_view["model"]["weight"].to_local().is_meta
        assert not replica_view["model"]["bias"].is_meta
        assert replicated_state(replica_view) == replicated_state(colocated.state_dict())
        seq = client.sequence
        with checkpoint_snapshots({"ema_reference": client}):
            snapshot = client.state_dict()
            dcp.save({"ema_reference": client}, checkpoint_id=root / "dedicated")
            assert client.state_dict() is snapshot is client.checkpoint_replica_state()
            assert client.sequence == seq + 1
        assert client.state_dict() is not snapshot and client.sequence == seq + 2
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
        args["prediction_rows"] = None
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


@pytest.mark.parametrize(
    ("trainer_mesh", "scorer_mesh", "scorer_placements", "heterogeneous"),
    [
        ((3,), (2,), ((Shard(1),), (Shard(1),)), True),
        ((2,), (2, 2), ((Shard(0), Shard(1)), (Replicate(), Shard(1))), False),
    ],
    ids=["trainer3-scorer2-shard1", "trainer2-scorer2x2-mixed"],
)
def test_dedicated_ema_across_mismatched_geometries(
    tmp_path, trainer_mesh, scorer_mesh, scorer_placements, heterogeneous
):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = f"127.0.0.1:{sock.getsockname()[1]}"
    mp.spawn(
        _role,
        args=(endpoint, tmp_path, False, trainer_mesh, scorer_mesh, scorer_placements, heterogeneous),
        nprocs=math.prod(trainer_mesh) + math.prod(scorer_mesh),
    )


def _control_rank(side, endpoint, root, scenario):
    from prime_rl.trainer.rl.ema_transport import DedicatedEMAClient, _Pair

    os.environ.update(PROXIMAX_EMA_ENDPOINT=endpoint, PROXIMAX_EMA_SESSION=scenario, CUDA_VISIBLE_DEVICES="")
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
                    serve_ema(lambda backend: model, decay=0.9, timeout_seconds=15)
                else:
                    DedicatedEMAClient(model, 0.9, timeout_seconds=15)
    finally:
        dist.destroy_process_group()


def _exercise_startup(side, root, scenario):
    from prime_rl.configs.trainer import DefaultLossConfig, EMAKLConfig
    from prime_rl.trainer.checkpoint_owners import setup_training_owners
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
        serve_ema(lambda head: model(70.0), decay=0.625, timeout_seconds=15, score_fn=_score)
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
        model=SimpleNamespace(lm_head_stats_backend="torch"),
        loss=DefaultLossConfig(ema_kl=EMAKLConfig(coefficient=0.1, decay=0.625)),
    )
    send = _Pair._transfer_bucket
    transmitted = []

    def record(pair, fields, wire, source):
        transmitted.extend(tensor.data_ptr() for tensor, *_ in fields)
        send(pair, fields, wire, source)

    with patch.object(_Pair, "_transfer_bucket", record):
        owner = setup_training_owners(config, policy, None, restoring_from_checkpoint=restoring)["ema_reference"]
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
        prediction_rows=None,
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
    "scenario", ["deadlines", "mismatched-attention", "startup-fresh", "startup-restore", "startup-release"]
)
def test_dedicated_ema_control(tmp_path, scenario):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = f"127.0.0.1:{sock.getsockname()[1]}"
    mp.spawn(_control_rank, args=(endpoint, tmp_path, scenario), nprocs=2)


def _build_singleton_model(scale: float, *, requires_single_sequence: bool = False):
    from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear

    class _ElementaryFusedHead(FusedOutputLinear):
        def forward(self, hidden_states, labels=None, temperature=None):
            weight_scale = self.weight[0, 0].to(torch.float32)
            scores = (
                hidden_states.squeeze(-1)
                + weight_scale * labels.to(torch.float32)
                + 5.0 * temperature.to(torch.float32)
            )
            if self._selected_rows is not None:
                restricted = torch.full_like(scores, -999.0)
                if self._selected_rows.numel():
                    restricted.view(-1)[self._selected_rows] = scores.view(-1)[self._selected_rows]
                scores = restricted
            return {"logprobs": scores}

    class _SingletonCausalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_attn_implementation="flash_attention_2")
            self.supports_packed_sequence_metadata = True
            self.requires_single_sequence = requires_single_sequence
            self.lm_head = _ElementaryFusedHead(1, 7, chunk_size=4)
            with torch.no_grad():
                self.lm_head.weight.fill_(scale)
            self.calls: list[tuple[int, list[int]]] = []

        def forward(self, input_ids, position_ids, labels=None, temperature=None, packing_metadata=None, **kwargs):
            assert not self.training and not self.lm_head.weight.requires_grad
            seq_len = input_ids.shape[1]
            assert packing_metadata is not None
            assert list(packing_metadata.lengths) == [seq_len]
            assert packing_metadata.cu_seqlens.tolist() == [0, seq_len]
            expected_pos = torch.arange(seq_len, device=position_ids.device, dtype=position_ids.dtype).view_as(
                position_ids
            )
            assert torch.equal(position_ids, expected_pos)
            if dist.is_initialized() and dist.get_world_size() > 1:
                probe = torch.ones(1, dtype=torch.int64)
                dist.all_reduce(probe)
                assert int(probe.item()) == dist.get_world_size()
            rows = [] if self.lm_head._selected_rows is None else self.lm_head._selected_rows.tolist()
            self.calls.append((seq_len, rows))
            step = input_ids.to(torch.float32) + 3.0 * position_ids.to(torch.float32)
            hidden = torch.cumsum(step, dim=1).unsqueeze(-1)
            return self.lm_head(hidden, labels=labels, temperature=temperature)

    return _SingletonCausalModel()


def _expected_packed_scores(ids: torch.Tensor, args: dict, weight_scale: float) -> torch.Tensor:
    toks = ids.reshape(-1).to(torch.float32)
    labels = args["labels"].reshape(-1).to(torch.float32)
    temps = args["temperature"].expand_as(ids).reshape(-1).to(torch.float32)
    keep = {int(r) for r in args["prediction_rows"]}
    w = torch.tensor(weight_scale, dtype=torch.float32)
    three = torch.tensor(3.0, dtype=torch.float32)
    five = torch.tensor(5.0, dtype=torch.float32)
    masked = torch.tensor(-999.0, dtype=torch.float32)
    expected: list[torch.Tensor] = []
    offset = 0
    for seg_len in args["packing_metadata"].lengths:
        acc = torch.tensor(0.0, dtype=torch.float32)
        for local_pos in range(seg_len):
            idx = offset + local_pos
            pos = torch.tensor(local_pos, dtype=torch.float32)
            acc = acc + (toks[idx] + three * pos)
            val = (acc + w * labels[idx]) + five * temps[idx]
            expected.append(val if idx in keep else masked)
        offset += seg_len
    raw = torch.stack(expected).view_as(ids)
    shifted = torch.zeros_like(raw)
    shifted[:, 1:] = raw[:, :-1]
    return shifted


def _singleton_three_to_two_worker(world_rank: int, tmp_dir: str, store_port: int) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if os.uname().sysname == "Darwin" else "lo"
    os.environ["PROXIMAX_EMA_ENDPOINT"] = f"127.0.0.1:{store_port}"
    os.environ["PROXIMAX_EMA_SESSION"] = f"singleton-3to2-{store_port}"
    is_trainer = world_rank < 3
    role_rank, role_world = (world_rank, 3) if is_trainer else (world_rank - 3, 2)
    pg_uri = (Path(tmp_dir) / ("trainer_pg" if is_trainer else "scorer_pg")).as_uri()
    dist.init_process_group(
        "gloo", init_method=pg_uri, rank=role_rank, world_size=role_world, timeout=timedelta(seconds=30)
    )
    try:
        if is_trainer:
            policy = _build_singleton_model(2.0, requires_single_sequence=False)
            client = DedicatedEMAReference(policy, decay=0.625, timeout_seconds=30, head_backend="torch")
            try:
                ids, positions, args = _trainer_score_inputs(role_rank, True)
                expected = _expected_packed_scores(ids, args, 2.0)
                out = client.score(ids, positions, expected_version=0, **args)
                torch.testing.assert_close(out.to(torch.float32), expected, atol=0.0, rtol=0.0)
            finally:
                client.close()
        else:
            scorer = _build_singleton_model(0.0, requires_single_sequence=True)
            serve_ema(reference_factory=lambda _backend: scorer, decay=0.625, timeout_seconds=30)
            expected_calls = (
                [(2, []), (3, []), (1, [0]), (2, [1]), (4, [3])]
                if role_rank == 0
                else [(4, [1, 3]), (4, [1, 3]), (2, []), (3, []), (3, [])]
            )
            assert scorer.calls == expected_calls, (role_rank, scorer.calls)
    finally:
        dist.destroy_process_group()


def test_singleton_scorer_on_heterogeneous_three_to_two_lanes(tmp_path: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_singleton_three_to_two_worker, args=(str(tmp_path), port), nprocs=5, join=True)
