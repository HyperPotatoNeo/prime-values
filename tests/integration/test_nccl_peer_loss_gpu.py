# NCCL peer loss on real GPUs: a receiver is SIGKILLed in the middle of an announced transfer. The sender and the
# surviving receiver must get out in bounded time through the pinned PyNcclCommunicator.destroy() (ncclCommAbort),
# keep training over an independent torch.distributed NCCL group, form a fresh group, and then re-form a larger group
# that adds a new receiver process to the same sender process, every tensor bit-exact. Nothing here is product code.
import ctypes
import multiprocessing as mp
import os
import queue
import signal
import socket
import sys
import threading
import time
import traceback
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="NCCL and PR_SET_PDEATHSIG are Linux-only"),
]

TIMEOUT = 120  # one rendezvous: TCPStore, NCCL init, or a peer acknowledgement
STALL = 20  # how long a survivor leaves a collective pending before it aborts the communicator
ABORT_BOUND = 30  # after destroy(): abort returned, the blocked wire call ended, the CUDA stream drained
DEADLINE = 420  # whole test; anything still alive is killed and reported as hung
GROUPS = {1: (7, 3), 2: (8, 2), 3: (9, 3)}  # generation -> (policy version, world size)
DEVICES = {"sender": 0, "victim": 1, "survivor": 2, "joiner": 1}  # the joiner takes over the victim's GPU
TORCH_RANK = {"sender": 0, "survivor": 1}  # the independent torch.distributed group that must outlive the loss
EVENTS = (
    "victim_inflight", "survivor_inflight", "peer_dead",
    "g2_survivor", "g2_done", "g3_survivor", "g3_joiner", "g3_done",
)  # fmt: skip


def _payload(generation, index):
    """State dict `index` of a generation, rebuilt identically on every rank; `meta` carries what ranks must agree on."""
    version, world = GROUPS[generation]
    rng = torch.Generator().manual_seed(1000 * generation + index)
    return {
        "meta": torch.tensor([generation, version, world, index]),
        "small.weight": torch.randn(33, 7, generator=rng).to(torch.bfloat16),
        "norm.weight": torch.randn(4099, generator=rng),
        "large.weight": torch.randn(1 << 22, generator=rng).to(torch.bfloat16),
    }


def _same(a, b):
    return (a.dtype, a.shape) == (b.dtype, b.shape) and torch.equal(
        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
    )


def _wait(predicate, seconds):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _join(generation, rank, ports, device, report):
    from prime_rl.utils.nccl import create_nccl_communicator

    version, world = GROUPS[generation]
    comm = create_nccl_communicator("127.0.0.1", ports[generation], rank, world, device, TIMEOUT)
    assert comm.available and not comm.disabled, "PyNccl disabled itself: no usable NCCL in a GPU run"
    assert (comm.rank, comm.world_size) == (rank, world)
    report["members"].append((generation, comm.rank, comm.world_size, version, comm.nccl_version))
    return comm


def _abort(comm, also=lambda: True):
    """Pinned teardown: destroy() runs ncclCommAbort on a daemon thread and joins it for 5 s."""
    comm.destroy()
    assert not comm.available and comm.disabled
    released = _wait(lambda: also() and not any("_abort" in t.name for t in threading.enumerate()), ABORT_BOUND)
    assert released, f"ncclCommAbort did not return and release this rank within {ABORT_BOUND}s"


def _receive(comm, generation, report, before=lambda index: None):
    from prime_rl.inference.vllm.worker.nccl import receive_integer, receive_state_dict

    for index in range(receive_integer(comm)):
        before(index)
        expected = _payload(generation, index)
        received = {key: tensor.cpu() for key, tensor in receive_state_dict(comm)}
        assert received.keys() == expected.keys(), (generation, index, sorted(received))
        for key, tensor in received.items():
            assert _same(tensor, expected[key]), (generation, index, key)
        report["received"].append((generation, index))


class _Op(threading.Thread):
    """Wire calls on their own thread and CUDA stream, so the main thread can watch and abort a stuck collective."""

    def __init__(self, device, call):
        super().__init__(daemon=True)
        self.device, self.call = device, call
        self.stream, self.aborted = torch.cuda.Stream(device=device), threading.Event()
        self.error = self.corrupt = None

    def run(self):
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                self.call()
        except BaseException as error:
            self.error = repr(error)
            # Wrong bytes before we aborted would be silent corruption; after the abort the buffers are undefined.
            self.corrupt = isinstance(error, AssertionError) and not self.aborted.is_set()


def _bounded_loss(comm, op):
    """With a rank dead, the pending wire calls error, complete or stall; destroy() must free this rank regardless."""
    start = time.monotonic()
    settled = _wait(lambda: not op.is_alive() and op.stream.query(), STALL)
    outcome = "stalled" if not settled else "error" if op.error else "completed"
    op.aborted.set()
    _abort(comm, lambda: not op.is_alive() and op.stream.query())
    assert not op.corrupt, f"wrong bytes accepted before the abort: {op.error}"
    return outcome, round(time.monotonic() - start, 2), op.error


def _train_step(device, rank):
    """One SGD step whose gradient is summed over the independent torch NCCL group: exactly -0.5 on both ranks."""
    weight = torch.ones(4, device=device, requires_grad=True)
    (weight * (rank + 1)).sum().backward()
    dist.all_reduce(weight.grad)
    with torch.no_grad():
        weight -= 0.5 * weight.grad
    assert weight.tolist() == [-0.5] * 4, weight.tolist()
    return weight.tolist()


def _member(generation, rank, name, ports, sync, device, report):
    comm = _join(generation, rank, ports, device, report)
    _receive(comm, generation, report)
    sync[f"g{generation}_{name}"].set()
    assert sync[f"g{generation}_done"].wait(TIMEOUT), f"sender never closed generation {generation}"
    _abort(comm)


def _sender(ports, sync, device):
    from prime_rl.trainer.rl.broadcast.nccl import broadcast_integer, broadcast_state_dict

    def send(comm, generation, indices):
        for index in indices:
            broadcast_state_dict({k: v.to(device) for k, v in _payload(generation, index).items()}, comm)

    report = {"members": [], "train": [_train_step(device, 0)]}
    comm = _join(1, 0, ports, device, report)
    broadcast_integer(3, comm)  # three state dicts announced, one delivered, then a receiver dies
    send(comm, 1, [0])
    assert sync["peer_dead"].wait(DEADLINE), "the victim was never killed"
    op = _Op(device, lambda: send(comm, 1, [1, 2]))
    op.start()
    report["loss"] = _bounded_loss(comm, op)
    report["train"].append(_train_step(device, 0))
    for generation, acks in ((2, ["g2_survivor"]), (3, ["g3_survivor", "g3_joiner"])):
        comm = _join(generation, 0, ports, device, report)
        broadcast_integer(2, comm)
        send(comm, generation, [0, 1])
        for ack in acks:
            assert sync[ack].wait(TIMEOUT), f"{ack} did not verify generation {generation}"
        torch.cuda.synchronize(device)
        _abort(comm)
        sync[f"g{generation}_done"].set()
    return report


def _survivor(ports, sync, device):
    report = {"members": [], "received": [], "train": [_train_step(device, 1)]}
    comm = _join(1, 2, ports, device, report)
    op = _Op(device, lambda: _receive(comm, 1, report, lambda i: i == 1 and sync["survivor_inflight"].set()))
    op.start()
    assert sync["peer_dead"].wait(DEADLINE), "the victim was never killed"
    report["loss"] = _bounded_loss(comm, op)
    report["train"].append(_train_step(device, 1))
    for generation in (2, 3):
        _member(generation, 1, "survivor", ports, sync, device, report)
    return report


def _victim(ports, sync, device):
    report = {"members": [], "received": []}
    comm = _join(1, 1, ports, device, report)
    _receive(comm, 1, report, lambda i: i == 1 and sync["victim_inflight"].set())  # blocks in dict 1 until SIGKILL
    raise AssertionError("the victim outlived the transfer it was to die in")


def _joiner(ports, sync, device):
    report = {"members": [], "received": []}
    _member(3, 2, "joiner", ports, sync, device, report)
    return report


ROLES = {"sender": _sender, "victim": _victim, "survivor": _survivor, "joiner": _joiner}


def _rank_process(role, parent, ports, sync, results):
    try:
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: never outlive the test process
        assert os.getppid() == parent, "test process already gone"
        if role == "joiner":
            assert sync["g2_done"].wait(DEADLINE), "the survivors never finished their fresh group"
        from prime_rl.utils.nccl import disable_nccl_p2p_if_unavailable

        device = torch.device(f"cuda:{DEVICES[role]}")
        torch.cuda.set_device(device)
        disable_nccl_p2p_if_unavailable()
        if role in TORCH_RANK:
            dist.init_process_group(
                "nccl",
                init_method=f"tcp://127.0.0.1:{ports['torch']}",
                rank=TORCH_RANK[role],
                world_size=len(TORCH_RANK),
                timeout=timedelta(seconds=TIMEOUT),
            )
        report = ROLES[role](ports, sync, device)
        if dist.is_initialized():
            dist.destroy_process_group()
        results.put((role, report))
    except BaseException:
        results.put((role, traceback.format_exc()))
        raise


def _free_ports(count):
    sockets = [socket.socket() for _ in range(count)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def _drain(results, reports, timeout):
    while True:
        try:
            role, report = results.get(timeout=timeout)
        except queue.Empty:
            return
        reports[role] = report


@pytest.mark.skipif(not torch.cuda.is_available(), reason="not a GPU run")
def test_receiver_loss_mid_transfer_is_bounded_and_the_group_reforms():
    assert torch.cuda.device_count() >= 3, "this gate needs 3 visible GPUs; a smaller GPU run must not pass"
    ctx = mp.get_context("spawn")
    sync = {name: ctx.Event() for name in EVENTS}
    results, reports = ctx.Queue(), {}
    ports = dict(zip(("torch", 1, 2, 3), _free_ports(4)))
    processes = {
        role: ctx.Process(target=_rank_process, args=(role, os.getpid(), ports, sync, results), daemon=True)
        for role in ROLES
    }
    deadline = time.monotonic() + DEADLINE
    try:
        for process in processes.values():
            process.start()
        # Rendezvous: both receivers verified dict 0 of 3 bit-exactly and have entered the receive of dict 1.
        for name in ("victim_inflight", "survivor_inflight"):
            while not sync[name].wait(0.5):
                _drain(results, reports, 0.1)
                exited = {role: p.exitcode for role, p in processes.items() if p.exitcode is not None}
                assert not exited and time.monotonic() < deadline, (name, exited, reports)
        os.kill(processes["victim"].pid, signal.SIGKILL)
        processes["victim"].join(30)
        assert processes["victim"].exitcode == -signal.SIGKILL, processes["victim"].exitcode
        sync["peer_dead"].set()
        for process in processes.values():
            process.join(max(0.0, deadline - time.monotonic()))
        hung = [role for role, process in processes.items() if process.is_alive()]
    finally:
        for process in processes.values():
            if process.pid is not None:
                if process.is_alive():
                    process.kill()
                process.join(60)
    _drain(results, reports, 1)
    assert not any(process.is_alive() for process in processes.values()), "a rank process survived SIGKILL"
    assert not hung, f"{hung} did not exit within {DEADLINE}s: {reports}"
    exits = {role: process.exitcode for role, process in processes.items()}
    assert exits == {"sender": 0, "victim": -signal.SIGKILL, "survivor": 0, "joiner": 0}, (exits, reports)
    assert set(reports) == {"sender", "survivor", "joiner"}, reports

    for role in ("sender", "survivor"):
        outcome, seconds, error = reports[role]["loss"]
        print(f"peer loss on {role}: {outcome} after {seconds}s ({error})")
        assert seconds <= STALL + ABORT_BOUND + 10, (role, reports[role]["loss"])
        assert reports[role]["train"] == [[-0.5] * 4] * 2, (role, reports[role]["train"])
    members = sorted(member for report in reports.values() for member in report["members"])
    assert len({member[4] for member in members}) == 1, f"ranks disagree on the NCCL version: {members}"
    assert [member[:4] for member in members] == [
        (1, 0, 3, 7), (1, 2, 3, 7),  # the victim (rank 1) never reports
        (2, 0, 2, 8), (2, 1, 2, 8),  # fresh group on the survivors
        (3, 0, 3, 9), (3, 1, 3, 9), (3, 2, 3, 9),  # re-formed with the new receiver
    ], members  # fmt: skip
    survivor = reports["survivor"]["received"]
    assert (1, 0) in survivor and [r for r in survivor if r[0] > 1] == [(2, 0), (2, 1), (3, 0), (3, 1)], survivor
    assert reports["joiner"]["received"] == [(3, 0), (3, 1)], reports["joiner"]["received"]
