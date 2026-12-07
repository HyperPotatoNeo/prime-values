"""A transfer must select one bootstrap across its complete cohort before minting the NCCL ID."""

import ctypes
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from prime_rl.utils import policy_nccl as policy  # noqa: E402


class Library:
    def ncclGetRawVersion(self):
        return policy.NCCL_VERSION


@pytest.mark.parametrize("tp1_channel", [None, 4, 8])
def test_mixed_tp_fanout_negotiates_once_before_uid(monkeypatch, tp1_channel):
    store = torch.distributed.HashStore()
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.device_communicators.pynccl_wrapper", SimpleNamespace(NCCLLibrary=Library)
    )
    with monkeypatch.context() as tp2:
        for name in ("NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"):
            tp2.setenv(name, "8")
        for rank in (1, 2):
            policy.advertise(store, rank, Library())
    with monkeypatch.context() as tp1:
        if tp1_channel is not None:
            for name in ("NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"):
                tp1.setenv(name, str(tp1_channel))
        policy.advertise(store, 3, Library())
    if tp1_channel == 4:
        with pytest.raises(ValueError, match="incompatible"):
            policy.select_sender(store, 4)
        with pytest.raises(RuntimeError, match="incompatible"):
            policy.select_receiver(store, 0.5)
    else:
        assert policy.select_sender(store, 4) == policy.select_receiver(store, 0.5) == 8
    assert not store.check([policy.UID])


@pytest.mark.parametrize("incompatible", ["missing", "old_protocol", "old_library"])
def test_incompatible_or_legacy_peer_blocks_mixed_bootstrap_without_minting_uid(incompatible):
    store = torch.distributed.HashStore()
    policy.advertise(store, 1, Library())
    if incompatible != "missing":
        cap = json.loads(store.get(policy.capability_key(1)))
        cap["bootstrap" if incompatible == "old_protocol" else "version"] = 0
        store.set(policy.capability_key(2), json.dumps(cap))
    with pytest.raises(ValueError, match="incompatible"):
        policy.select_sender(store, 3)
    assert not store.check([policy.UID])
    with pytest.raises(RuntimeError, match="incompatible"):
        policy.select_receiver(store, 0.5)


def test_legacy_vllm_and_fixed_old_trainer_keep_native_handshake():
    store = torch.distributed.HashStore()
    assert policy.select_sender(store, 3) is None
    assert policy.select_receiver(store, 0.1) is None
    old_sender = torch.distributed.HashStore()
    old_sender.set(policy.UID, bytes(128))
    assert policy.select_receiver(old_sender, 0.1) is None


def test_default_vllm_workers_and_trainer_join_the_same_native_communicator(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.distributed.device_communicators import pynccl, pynccl_wrapper

    from prime_rl.utils.elastic_execution import transfer
    from prime_rl.utils.nccl import UniqueIdProcessGroup

    uid = pynccl_wrapper.ncclUniqueId()
    uid.internal[0] = 37
    library = SimpleNamespace(
        ncclGetRawVersion=lambda: 23203, ncclGetVersion=lambda: "2.32.3", ncclGetUniqueId=lambda: uid
    )
    monkeypatch.setattr(pynccl_wrapper, "NCCLLibrary", lambda: library)
    monkeypatch.setattr(pynccl, "NCCLLibrary", lambda path: library)
    # Run the real vLLM constructor through its UID exchange, stopping at the CUDA boundary.
    monkeypatch.setattr(pynccl.PyNcclCommunicator, "_init_comm", lambda self, device: None)
    monkeypatch.setenv("VLLM_DISABLE_PYNCCL", "0")
    store = transfer.open_store("127.0.0.1", 0, 5, is_master=True)
    descriptor = dict(
        host="127.0.0.1",
        port=store.port,
        namespace="native",
        world_size=2,
        formation_timeout=5,
        members=[dict(unit_uid="inference", ranks=1, rank_offset=0)],
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(transfer.join_communicator, descriptor, "inference", 0, "cpu")
        trainer = transfer.form_communicator(store, "native", 0, 2, "cpu", timeout=5)
        for rank, comm in enumerate((trainer, worker.result(timeout=5))):
            assert type(comm) is pynccl.PyNcclCommunicator and comm.available
            assert type(comm.group) is UniqueIdProcessGroup
            assert (comm.rank, comm.world_size, bytes(comm.unique_id)) == (rank, 2, bytes(uid))


@pytest.mark.parametrize("problem", ["lost_after_arrival", "async_init_error", "host_error", "cuda_error"])
def test_partial_native_formation_aborts_once(monkeypatch, problem):
    aborts = []
    entered = []
    polls = []

    class UniqueId(ctypes.Structure):
        _fields_ = [("raw", ctypes.c_byte * 128)]

    def bind(*args):
        def lookup(entry):
            if entry[0] == "ncclCommAbort":
                return lambda handle: aborts.append(handle.value) or 0
            if entry[0] == "ncclCommGetAsyncError":

                def query(handle, async_status):
                    polls.append(handle.value)
                    ctypes.cast(async_status, ctypes.POINTER(ctypes.c_int))[0] = (
                        6 if problem == "async_init_error" else 7
                    )
                    return 0

                return query
            if entry[0] == "ncclBroadcast":
                return lambda *args: pytest.fail("payload issued after failed bootstrap")

            def init(handle, size, uid, rank, cfg):
                configured = ctypes.cast(cfg, ctypes.POINTER(policy._ChannelConfig)).contents
                entered.append((configured.version, configured.blocking, configured.minCTAs, configured.maxCTAs))
                ctypes.cast(handle, ctypes.POINTER(ctypes.c_void_p))[0] = 23
                return {"host_error": 6, "cuda_error": 0}.get(problem, 7)

            return init

        return lookup

    def check(status):
        if status != 0:
            raise RuntimeError(f"NCCL status {status}")

    lib = SimpleNamespace(ncclGetRawVersion=lambda: policy.NCCL_VERSION, lib=None, NCCL_CHECK=check)
    wrapper = SimpleNamespace(
        NCCLLibrary=lambda: lib,
        ncclComm_t=ctypes.c_void_p,
        ncclUniqueId=UniqueId,
        buffer_type=ctypes.c_void_p,
        cudaStream_t=ctypes.c_void_p,
    )
    group = SimpleNamespace(rank=1, world_size=3, broadcast_obj=lambda uid, src: uid)
    monkeypatch.setattr(ctypes, "CFUNCTYPE", bind)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())

    def broken_stream(*args, **kwargs):
        assert problem == "cuda_error"
        raise RuntimeError("peer lost during bootstrap")

    monkeypatch.setattr(torch.cuda, "Stream", broken_stream)
    resolved_on = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: resolved_on.append(threading.get_ident()) or 2)
    prepared = policy.PreparedPolicy(group, "cuda", 8, wrapper)
    assert resolved_on == []  # The host-only rendezvous must not touch a CUDA context.
    with pytest.raises((TimeoutError, RuntimeError)):
        prepared.activate(0.045)
    assert resolved_on == [threading.get_ident()]
    assert entered == [(23203, 0, 8, 8)] and aborts == [23]
    assert bool(polls) == (problem in {"lost_after_arrival", "async_init_error"})


def test_cta_environment_can_override_the_requested_pin_and_blocking_can_disable_deadlines(monkeypatch):
    store = torch.distributed.HashStore()
    with monkeypatch.context() as tp:
        tp.setenv("NCCL_MIN_NCHANNELS", "8")
        tp.setenv("NCCL_MAX_NCHANNELS", "8")
        policy.advertise(store, 1, Library())
    monkeypatch.setenv("NCCL_MAX_CTAS", "16")
    policy.advertise(store, 2, Library())
    with pytest.raises(ValueError, match="channel"):
        policy.select_sender(store, 3)
    assert not store.check([policy.UID])
    monkeypatch.setenv("NCCL_COMM_BLOCKING", "1")
    monkeypatch.setenv("NCCL_MAX_CTAS", "8")
    policy.advertise(store, 2, Library())
    with pytest.raises(ValueError, match="nonblocking"):
        policy.select_sender(store, 3)
    assert not store.check([policy.UID])


def test_native_config_file_applies_only_where_process_environment_has_no_override(monkeypatch, tmp_path):
    config = tmp_path / "nccl.conf"
    config.write_text("NCCL_COMM_BLOCKING=1\nNCCL_MIN_NCHANNELS=4\n")
    monkeypatch.setenv("NCCL_CONF_FILE", str(config))
    monkeypatch.setenv("NCCL_MIN_NCHANNELS", "8")
    store = torch.distributed.HashStore()
    policy.advertise(store, 1, Library())
    cap = json.loads(store.get(policy.capability_key(1)))
    assert cap["min"] == 8 and cap["blocking"] == "1"
    with pytest.raises(ValueError, match="nonblocking"):
        policy.select_sender(store, 2)


def test_close_waits_for_submission_and_stops_the_rank_if_native_abort_cannot_settle(monkeypatch):
    comm = object.__new__(policy.PolicyCommunicator)
    comm._closing, comm._posting = threading.Lock(), threading.Lock()
    comm.closed, comm._retired = threading.Event(), threading.Event()
    comm.device, comm._handle, comm._abort_error = "cuda:0", 23, None
    comm._lib = SimpleNamespace(NCCL_CHECK=lambda _: None)
    calls = []
    comm._abort = lambda h: calls.append(h)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    comm.abort_grace = 0.04

    def stopped(reason):
        raise SystemExit(reason)

    monkeypatch.setattr(policy, "_stop_unsafe_rank", stopped)
    with comm._posting:
        with pytest.raises(SystemExit, match="deadline"):
            comm.close()
        assert calls == [] and comm.closed.is_set()
    comm.close()
    comm.close()
    assert calls == [23] and comm._retired.is_set()


@pytest.mark.parametrize("formation_budget,publication_budget,accepted", [(0.2, 2.0, True), (2.0, 0.2, False)])
def test_payload_uses_its_own_budget_after_late_successful_formation(
    monkeypatch, formation_budget, publication_budget, accepted
):
    clock = [10.0]
    monkeypatch.setattr(policy, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    stream = SimpleNamespace(cuda_stream=0, query=lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)

    class UniqueId(ctypes.Structure):
        _fields_ = [("raw", ctypes.c_byte * 128)]

    # Native initialization succeeds. Control the host-clock cost of each submission.
    monkeypatch.setattr(ctypes, "CFUNCTYPE", lambda *args: lambda symbol: lambda *args: 0)
    group = SimpleNamespace(rank=0, world_size=3, broadcast_obj=lambda uid, src: uid)
    lib = SimpleNamespace(
        ncclGetRawVersion=lambda: policy.NCCL_VERSION, ncclGetUniqueId=UniqueId, lib=None, NCCL_CHECK=lambda rc: None
    )
    wrapper = SimpleNamespace(
        NCCLLibrary=lambda: lib,
        ncclComm_t=ctypes.c_void_p,
        ncclUniqueId=UniqueId,
        buffer_type=ctypes.c_void_p,
        cudaStream_t=ctypes.c_void_p,
    )
    delays = iter((formation_budget * 0.95, 0.5))

    def submit(comm, tensor, src, stream, deadline):
        clock[0] += next(delays)
        comm._check_deadline(deadline)

    monkeypatch.setattr(policy.PolicyCommunicator, "_enqueue", submit)
    prepared = policy.PreparedPolicy(group, "cpu", 8, wrapper, payload_timeout=publication_budget)
    comm = prepared.activate(timeout=formation_budget)
    clock[0] += 60.0  # A later publication on the same epoch.
    payload = torch.tensor([17])
    if accepted:
        comm.broadcast(payload, src=0)
    else:
        with pytest.raises(TimeoutError, match="deadline"):
            comm.broadcast(payload, src=0)
    comm.destroy()


@pytest.mark.parametrize("returns_after_abort", [False, True])
def test_receiver_watchdog_aborts_a_stalled_gpu_read_and_bounds_rank_recovery(monkeypatch, returns_after_abort):
    aborted, stopped = threading.Event(), threading.Event()
    comm = SimpleNamespace(close=aborted.set, closed=aborted, abort_grace=0.05)
    monkeypatch.setattr(policy, "_stop_unsafe_rank", lambda reason: stopped.set())
    with pytest.raises(TimeoutError, match="expired"):
        with policy.guard_receive(comm, 0.02):
            assert aborted.wait(1.0)
            if not returns_after_abort:
                assert stopped.wait(1.0)
    assert stopped.is_set() != returns_after_abort


@pytest.mark.parametrize("connect_seconds", [8, 11])
def test_rank_join_shares_deadline_with_store_connection(monkeypatch, connect_seconds):
    from prime_rl.utils.elastic_execution import transfer

    descriptor = dict(
        epoch=1,
        host="trainer",
        port=1234,
        namespace="epoch",
        world_size=2,
        formation_timeout=10,
        members=[dict(unit_uid="worker", rank_offset=0, ranks=1)],
    )
    clock = iter([0, connect_seconds])
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(transfer, "open_store", lambda *args, **kwargs: object())
    if connect_seconds > descriptor["formation_timeout"]:
        monkeypatch.setattr(transfer, "form_communicator", lambda *a, **kw: pytest.fail("expired rank was admitted"))
        with pytest.raises(TimeoutError, match="expired while connecting"):
            transfer.join_communicator(descriptor, "worker", 0, "cpu")
    else:

        def form(store, namespace, rank, world_size, device, timeout, *, factory):
            assert timeout == 2
            return "joined"

        monkeypatch.setattr(transfer, "form_communicator", form)
        assert transfer.join_communicator(descriptor, "worker", 0, "cpu") == "joined"
