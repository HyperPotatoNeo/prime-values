# Bounded NCCL_READY wait: immediate ready, dead receiver on master and non-master ranks, one deadline
# across runs, no unmatched transfer for an empty notification list, unchanged wait-forever default.
# A fake monotonic clock replaces real sleeps; an unbounded wait aborts instead of hanging.
import logging
import time
import types

import pytest
import torch.nn as nn

from prime_rl.utils import pathing
from prime_rl.utils.pathing import get_broadcast_dir, get_step_path


class FakeClock:
    def __init__(self, on_sleep=None):
        self.now = 0.0
        self.sleeps = []
        self.on_sleep = on_sleep

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        assert seconds >= 0
        self.sleeps.append(seconds)
        if len(self.sleeps) > 20_000:
            raise AssertionError("unbounded wait")
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self)

    def install(self, monkeypatch, *modules):
        fake = types.SimpleNamespace(monotonic=self.monotonic, sleep=self.sleep, perf_counter=time.perf_counter)
        for module in modules:
            monkeypatch.setattr(module, "time", fake)


def test_present_path_returns_without_sleeping(tmp_path, monkeypatch):
    clock = FakeClock()
    clock.install(monkeypatch, pathing)
    marker = tmp_path / "m"
    marker.touch()
    pathing.sync_wait_for_path(marker, interval=0.1, timeout=0)  # checked once even with no budget
    pathing.sync_wait_for_path(marker)
    assert clock.sleeps == []


def test_missing_path_times_out_within_one_interval(tmp_path, monkeypatch):
    clock = FakeClock()
    clock.install(monkeypatch, pathing)
    with pytest.raises(TimeoutError, match="did not appear within 1.0s"):
        pathing.sync_wait_for_path(tmp_path / "step_3" / "m", interval=0.1, timeout=1.0)
    assert 1.0 <= clock.now <= 1.1 + 1e-9


def test_default_still_waits_until_path_appears(tmp_path, monkeypatch):
    marker = tmp_path / "late" / "m"

    def produce(clock):
        if len(clock.sleeps) == 250:  # 25 fake seconds of 0.1 s polls, past several log intervals
            marker.parent.mkdir()
            marker.touch()

    clock = FakeClock(produce)
    clock.install(monkeypatch, pathing)
    pathing.sync_wait_for_path(marker, interval=0.1, log_interval=10)
    assert len(clock.sleeps) == 250


def make_broadcast(tmp_path, runs, is_master=True, timeout=2, deleted=False, world_size=1):
    pytest.importorskip("vllm")
    from prime_rl.trainer.rl.broadcast import nccl as sender_mod

    def get_run_dir(idx):
        if deleted:
            raise FileNotFoundError(idx)
        return tmp_path / f"run_{idx}"

    calls = []
    broadcast = sender_mod.NCCLWeightBroadcast.__new__(sender_mod.NCCLWeightBroadcast)
    broadcast.logger = logging.getLogger(__name__)
    broadcast.world = types.SimpleNamespace(is_master=is_master, world_size=world_size)
    broadcast.multi_run_manager = types.SimpleNamespace(
        max_runs=len(runs),
        used_idxs=list(runs),
        ready_to_update=dict(runs),
        progress={idx: types.SimpleNamespace(step=5) for idx in runs},  # pack() already advanced to 5
        get_run_dir=get_run_dir,
    )
    broadcast.ready_timeout = timeout
    broadcast.nccl_broadcast_sender = types.SimpleNamespace(broadcast_weights=lambda model, step: calls.append(step))
    return sender_mod, broadcast, calls


def step_dir(tmp_path, idx):
    return get_step_path(get_broadcast_dir(tmp_path / f"run_{idx}"), 4)  # policy v4 -> step_4


def ready_marker():
    from prime_rl.utils.client import NCCL_READY_MARKER

    return NCCL_READY_MARKER


def test_ready_receiver_transfers_immediately(tmp_path, monkeypatch):
    sender_mod, broadcast, calls = make_broadcast(tmp_path, {0: True})
    clock = FakeClock()
    clock.install(monkeypatch, pathing, sender_mod)
    step_dir(tmp_path, 0).mkdir(parents=True)
    (step_dir(tmp_path, 0) / ready_marker()).touch()
    broadcast.broadcast_weights(nn.Linear(1, 1), step=5)
    assert calls == [5] and clock.sleeps == []
    assert (step_dir(tmp_path, 0) / "STABLE").exists()
    assert broadcast.multi_run_manager.ready_to_update[0] is False


@pytest.mark.parametrize("is_master", [True, False])
def test_dead_receiver_fails_every_rank_with_run_and_version(tmp_path, monkeypatch, is_master):
    sender_mod, broadcast, calls = make_broadcast(tmp_path, {0: True}, is_master=is_master, timeout=2, world_size=2)
    monkeypatch.setattr(sender_mod, "broadcast_from_master", lambda error: error)  # STABLE succeeded on rank zero
    clock = FakeClock()
    clock.install(monkeypatch, pathing, sender_mod)
    with pytest.raises(TimeoutError) as err:
        broadcast.broadcast_weights(nn.Linear(1, 1), step=5)
    message = str(err.value)
    assert "Run 0" in message and step_dir(tmp_path, 0).name in message
    assert "weight_broadcast.timeout=2s" in message
    assert calls == []  # never entered the NCCL transfer
    assert 2.0 <= clock.now <= 2.1 + 1e-9
    assert (step_dir(tmp_path, 0) / "STABLE").exists() is is_master


def test_single_run_announcement_failure_reaches_both_ranks(tmp_path, monkeypatch):
    directory = step_dir(tmp_path, 0)
    directory.parent.mkdir(parents=True)
    directory.touch()  # mkdir for step_4 will fail before the receiver can be notified.
    sender_mod, leader, leader_transfers = make_broadcast(tmp_path, {0: True}, world_size=2)
    _, peer, peer_transfers = make_broadcast(tmp_path, {0: True}, is_master=False, world_size=2)
    messages = []

    def broadcast_from_leader(message):
        messages.append(message)
        return messages[0]

    monkeypatch.setattr(sender_mod, "broadcast_from_master", broadcast_from_leader)
    monkeypatch.setattr(sender_mod.torch.distributed, "barrier", lambda: None)

    for rank in (leader, peer):
        with pytest.raises(RuntimeError, match="FileExistsError") as err:
            rank.broadcast_weights(nn.Linear(1, 1), step=5)
        assert str(directory / "STABLE") in str(err.value)
    assert messages == [str(err.value), None]
    assert leader.multi_run_manager.ready_to_update[0]
    assert leader_transfers == peer_transfers == []


def test_one_deadline_covers_all_runs(tmp_path, monkeypatch):
    sender_mod, broadcast, calls = make_broadcast(tmp_path, {0: True, 1: True}, timeout=2)

    def late_first(clock):
        if len(clock.sleeps) == 19:  # run 0 ready at ~1.9 s; master already created its dir
            (step_dir(tmp_path, 0) / ready_marker()).touch()

    clock = FakeClock(late_first)
    clock.install(monkeypatch, pathing, sender_mod)
    with pytest.raises(TimeoutError, match="Run 1"):
        broadcast.broadcast_weights(nn.Linear(1, 1), step=5)
    assert clock.now <= 2.1 + 1e-9  # a per-run budget would reach ~3.9 s
    assert calls == []


@pytest.mark.parametrize("deleted", [False, True])
def test_no_beneficiary_starts_no_unmatched_transfer(tmp_path, monkeypatch, deleted):
    sender_mod, broadcast, calls = make_broadcast(tmp_path, {0: deleted}, deleted=deleted)
    clock = FakeClock()
    clock.install(monkeypatch, pathing, sender_mod)
    broadcast.broadcast_weights(nn.Linear(1, 1), step=5)
    assert calls == [] and clock.sleeps == []
    assert not (tmp_path / "run_0").exists()
