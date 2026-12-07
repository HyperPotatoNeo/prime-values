"""Negotiate and own the mixed-runtime policy communicator, independently of the training group."""

import ctypes
import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch

from prime_rl.utils.elastic_execution.transfer import DEFAULTS

BOOTSTRAP = "prime-rl.policy-broadcast-u8/v1"
PLAN = "policy_bootstrap/plan"
UID = "nccl_unique_id/0"
NCCL_VERSION = 23203  # Both policy images pin NCCL 2.32.3.
logger = logging.getLogger(__name__)


def capability_key(rank):
    return f"policy_bootstrap/rank/{rank}"


def _nccl_environment():
    # NCCL 2.32.3's setEnvFile uses setenv(overwrite=0). Python's os.environ
    # does not reflect additions made by that native call after Python startup.
    env = os.environ.copy()
    user_path = env.get("NCCL_CONF_FILE") or str(Path.home() / ".nccl.conf")
    for path in (Path(user_path), Path("/etc/nccl.conf")):
        try:
            lines = path.read_bytes().splitlines()
        except OSError:
            continue
        for line in lines:
            key, sep, value = line.partition(b"=")
            if sep and key.startswith(b"NCCL_"):
                env.setdefault(os.fsdecode(key), os.fsdecode(value))
    return env


def advertise(store, rank, library):
    # Deterministic SGLang sets both limits on TP>1. A TP1 rank inherits site defaults.
    env = _nccl_environment()
    limits = {}
    for bound, short in (("MIN", "min"), ("MAX", "max")):
        # New NCHANNELS spelling takes precedence over NRINGS in NCCL 2.32.3.
        raw = env.get(f"NCCL_{bound}_NCHANNELS", env.get(f"NCCL_{bound}_NRINGS"))
        limits[short] = int(raw) if raw is not None else None
        ctas = env.get(f"NCCL_{bound}_CTAS")
        limits[short + "_ctas"] = int(ctas) if ctas is not None else None
    store.set(
        capability_key(rank),
        json.dumps(
            dict(
                bootstrap=BOOTSTRAP,
                version=library.ncclGetRawVersion(),
                blocking=env.get("NCCL_COMM_BLOCKING"),
                **limits,
            )
        ),
    )


def choose(caps):
    """An unadvertised rank uses the stock all-reduce handshake and cannot join a scoped cohort."""
    if not any(cap is not None for cap in caps):
        return None
    if any(
        not isinstance(cap, dict) or cap.get("bootstrap") != BOOTSTRAP or cap.get("version") != NCCL_VERSION
        for cap in caps
    ):
        raise ValueError("Policy ranks require incompatible NCCL bootstrap protocols or library versions")
    lower = max([1] + [cap["min"] for cap in caps if cap["min"] is not None])
    upper = min([64] + [cap["max"] for cap in caps if cap["max"] is not None])
    # NCCL's CTAS environment overrides replace its matching communicator config
    # field. Pin the negotiated count to an override, or refuse incompatible ranks.
    overrides = {cap[key] for cap in caps for key in ("min_ctas", "max_ctas") if (cap.get(key) or 0) > 0}
    if any(cap.get("blocking") not in (None, "0") for cap in caps):
        raise ValueError("Policy bootstrap requires nonblocking NCCL")
    if overrides:
        lower, upper = max(lower, max(overrides)), min(upper, min(overrides))
    if lower > upper:
        raise ValueError("Policy ranks require incompatible NCCL channel counts")
    return min(upper, max(lower, 8))


def select_sender(store, world_size, *, required=False, timeout=None):
    keys = [capability_key(rank) for rank in range(1, world_size)]
    try:
        if required:
            store.wait(keys, timedelta(seconds=timeout))
        caps = [json.loads(store.get(key)) if store.check([key]) else None for key in keys]
        channels = choose(caps)
        if required and channels is None:
            raise ValueError("Fixed SGLang ranks did not advertise the policy bootstrap")
        if channels is not None:
            from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

            # Include rank zero's actual library and site channel limits before minting an ID.
            advertise(store, 0, NCCLLibrary())
            channels = choose([*caps, json.loads(store.get(capability_key(0)))])
        store.set(PLAN, json.dumps({"bootstrap": BOOTSTRAP if channels else "native", "channels": channels}))
        return channels
    except Exception as error:
        store.set(PLAN, json.dumps({"error": str(error)}))
        raise


def select_receiver(store, timeout):
    deadline = time.monotonic() + timeout
    while not store.check([PLAN]):
        if store.check([UID]):
            # Recheck the plan after observing the UID: new senders publish it first.
            if not store.check([PLAN]):
                return None
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Trainer did not select a policy bootstrap")
        time.sleep(0.02)
    plan = json.loads(store.get(PLAN))
    if plan.get("error"):
        raise RuntimeError(plan["error"])
    if plan == {"bootstrap": "native", "channels": None}:
        return None
    n = plan.get("channels")
    if plan.get("bootstrap") != BOOTSTRAP or type(n) is not int or not 1 <= n <= 64:
        raise RuntimeError("Trainer selected an unsupported policy bootstrap")
    return n


class _ChannelConfig(ctypes.Structure):
    # Prefix of pinned ncclConfig_v23100 through maxCTAs. parseCommConfig initializes the
    # remaining fields from NCCL_CONFIG_INITIALIZER and copies only config.size bytes.
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("magic", ctypes.c_uint),
        ("version", ctypes.c_uint),
        ("blocking", ctypes.c_int),
        ("cgaClusterSize", ctypes.c_int),
        ("minCTAs", ctypes.c_int),
        ("maxCTAs", ctypes.c_int),
    ]


class PreparedPolicy:
    """Host-only rendezvous. Activation owns the GPU phase on the scheduler or trainer thread."""

    def __init__(self, group, device, channels, wrapper, *, timeout=None, payload_timeout=DEFAULTS["op_timeout"]):
        self.group, self.channels, self.wrapper = group, channels, wrapper
        self.payload_timeout = payload_timeout
        self.abort_grace = DEFAULTS["abort_grace"]
        self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        self.library = wrapper.NCCLLibrary()
        if self.library.ncclGetRawVersion() != NCCL_VERSION:
            raise RuntimeError("Unsupported NCCL library for the negotiated policy bootstrap")
        if group.rank != 0 and timeout is not None:
            if timeout <= 0:
                raise TimeoutError("Policy rendezvous expired before receiving the trainer's NCCL ID")
            group.store.wait([UID], timedelta(seconds=timeout))
        self.uid = group.broadcast_obj(
            self.library.ncclGetUniqueId() if group.rank == 0 else wrapper.ncclUniqueId(), src=0
        )

    def activate(self, timeout):
        return PolicyCommunicator(self, timeout)


# NCCL returns 7 while the nonblocking host operation is being scheduled. Other nonzero
# statuses are errors. Before reusing the communicator or its stream, poll the async status.
_IN_PROGRESS = 7


def _stop_unsafe_rank(reason):
    logger.critical("Stopping rank with an unresolved policy communicator: %s", reason)
    os._exit(1)


@contextmanager
def guard_receive(comm, timeout):
    """Bound both native submission and subsequent GPU-to-host reads or stream waits."""
    done, expired = threading.Event(), threading.Event()
    comm.progress = time.monotonic()
    comm.payload_timeout = timeout
    close = getattr(comm, "close", None)

    def watch():
        while not done.wait(min(1.0, timeout / 4)):
            if time.monotonic() - comm.progress >= timeout:
                expired.set()
                if close is None:
                    # The legacy blocking communicator cannot be aborted concurrently.
                    _stop_unsafe_rank("legacy weight receiver stalled")
                    return
                deadline = time.monotonic() + comm.abort_grace
                close()
                if not done.wait(max(0.0, deadline - time.monotonic())):
                    _stop_unsafe_rank("weight receiver did not return after native abort")
                return

    watchdog = threading.Thread(target=watch, name="sgl-policy-watchdog", daemon=True)
    watchdog.start()
    try:
        yield
    except BaseException:
        if close is not None:
            close()
        raise
    finally:
        done.set()
        watchdog.join()
    if expired.is_set() or (close is not None and comm.closed.is_set()):
        raise TimeoutError("Policy transfer expired before all weights were installed")


class PolicyCommunicator:
    """A nonblocking, transfer-only communicator. GPU payloads stay on the caller's stream."""

    def __init__(self, prepared, timeout):
        self.group = prepared.group
        self.rank, self.world_size = self.group.rank, self.group.world_size
        self.device, self._wrapper, self._lib = prepared.device, prepared.wrapper, prepared.library
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.abort_grace = prepared.abort_grace
        self.closed = threading.Event()
        self._closing = threading.Lock()
        self._retired = threading.Event()
        self._abort_error = None
        self._unsafe_buffer = None
        self._posting = threading.Lock()
        self.payload_timeout = prepared.payload_timeout
        self.available, self.disabled = False, True
        w = self._wrapper
        self._handle = w.ncclComm_t()

        def bind(name, *argtypes):
            return ctypes.CFUNCTYPE(ctypes.c_int, *argtypes)((name, self._lib.lib))

        init = bind(
            "ncclCommInitRankConfig",
            ctypes.POINTER(w.ncclComm_t),
            ctypes.c_int,
            w.ncclUniqueId,
            ctypes.c_int,
            ctypes.POINTER(_ChannelConfig),
        )
        self._post = bind(
            "ncclBroadcast",
            w.buffer_type,
            w.buffer_type,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            w.ncclComm_t,
            w.cudaStream_t,
        )
        self._query = bind("ncclCommGetAsyncError", w.ncclComm_t, ctypes.POINTER(ctypes.c_int))
        self._abort = bind("ncclCommAbort", w.ncclComm_t)
        config = _ChannelConfig(
            ctypes.sizeof(_ChannelConfig), 0xCAFEBEEF, NCCL_VERSION, 0, -(2**31), prepared.channels, prepared.channels
        )
        deadline = time.monotonic() + timeout
        with torch.cuda.device(self.device):
            try:
                with self._posting:
                    self._check_deadline(deadline)
                    status = init(
                        ctypes.byref(self._handle), self.world_size, prepared.uid, self.rank, ctypes.byref(config)
                    )
                    self._accept(status, deadline)
                    self.available, self.disabled = True, False
                    stream = torch.cuda.Stream(device=self.device)
                    with torch.cuda.stream(stream):
                        token = torch.tensor([77 if self.rank == 0 else 0], dtype=torch.uint8, device=self.device)
                        self._enqueue(token, 0, stream, deadline)
                    while not stream.query():
                        self._check_deadline(deadline)
                        self._poll_status()
                        self.closed.wait(0.002)
                    if token.item() != 77:
                        raise RuntimeError("Policy bootstrap broadcast did not deliver the trainer's token")
            except BaseException:
                self.destroy()
                raise

    def _check_deadline(self, deadline):
        if self.closed.is_set():
            raise RuntimeError("Policy communicator has been aborted")
        if time.monotonic() >= deadline:
            raise TimeoutError("NCCL policy operation exceeded its deadline")

    def _poll_status(self):
        asynchronous = ctypes.c_int()
        status = self._query(self._handle, ctypes.byref(asynchronous))
        if status != _IN_PROGRESS:
            self._lib.NCCL_CHECK(status)
        if asynchronous.value != _IN_PROGRESS:
            self._lib.NCCL_CHECK(asynchronous.value)
        return _IN_PROGRESS if status == _IN_PROGRESS else asynchronous.value

    def _accept(self, status, deadline):
        while status == _IN_PROGRESS:
            self._check_deadline(deadline)
            status = self._poll_status()
            if status == _IN_PROGRESS:
                self.closed.wait(0.002)
        self._lib.NCCL_CHECK(status)

    def _enqueue(self, tensor, src, stream, deadline):
        w = self._wrapper
        ptr = w.buffer_type(tensor.data_ptr())
        # Keep a submission that failed before NCCL accepted it alive through abort.
        # Successful submissions remain ordered with their original CUDA allocations.
        self._unsafe_buffer = tensor
        status = self._post(
            ptr,
            ptr,
            tensor.numel(),
            w.ncclDataTypeEnum.from_torch(tensor.dtype),
            src,
            self._handle,
            w.cudaStream_t(stream.cuda_stream),
        )
        self._accept(status, deadline)
        self._unsafe_buffer = None
        self.progress = time.monotonic()

    def broadcast(self, tensor, src):
        try:
            with self._posting:
                deadline = time.monotonic() + self.payload_timeout
                self._check_deadline(deadline)
                if self.disabled or tensor.device != self.device:
                    raise RuntimeError("Policy communicator is unavailable or tensor is on the wrong device")
                self._enqueue(tensor, src, torch.cuda.current_stream(self.device), deadline)
                if self.closed.is_set():
                    raise RuntimeError("Policy communicator was aborted during broadcast")
        except BaseException:
            self.destroy()
            raise

    def destroy(self):
        def abort():
            # Do not call abort concurrently with a native submission or async-status poll.
            try:
                with self._posting, torch.cuda.device(self.device):
                    if self._handle:
                        self._lib.NCCL_CHECK(self._abort(self._handle))
                    self._unsafe_buffer = None
            except Exception as error:
                self._abort_error = repr(error)
            finally:
                self._retired.set()

        with self._closing:
            if not self.closed.is_set():
                self.closed.set()  # Wake pending submissions before taking the posting lock.
                self.available, self.disabled = False, True
                threading.Thread(target=abort, name="policy-nccl-abort", daemon=True).start()
        if not self._retired.wait(self.abort_grace):
            # CUDA state is uncertain. A supervisor must restart the rank from certified files.
            _stop_unsafe_rank("native abort did not complete before its deadline")
        if self._abort_error is not None:
            _stop_unsafe_rank(self._abort_error)

    close = destroy
