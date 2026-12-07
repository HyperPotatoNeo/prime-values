import dataclasses
import time
from typing import Any

import pynvml
import torch
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary, ncclUniqueId
from vllm.distributed.utils import StatelessProcessGroup

from prime_rl.utils.logger import get_logger
from prime_rl.utils.nccl_compat import NCCL_VERSION_KEY, local_nccl_version
from prime_rl.utils.nccl_compat import disable_nccl_p2p_if_unavailable as _disable_nccl_p2p_if_unavailable
from prime_rl.utils.weight_wire import (
    decode_tensor_metadata as decode_tensor_metadata,
)
from prime_rl.utils.weight_wire import (
    encode_tensor_metadata as encode_tensor_metadata,
)
from prime_rl.utils.weight_wire import (
    iter_tensor_buckets as iter_tensor_buckets,
)


def disable_nccl_p2p_if_unavailable() -> None:
    """Disable NCCL P2P/SHM transports when GPUs lack NVLink interconnect.

    In environments without NVLink (e.g. PCIe-only or VMs with GPU passthrough),
    NCCL's P2P and SHM transports can fail because they rely on CUDA IPC which
    requires peer access. Disabling them forces NCCL to use socket-based transport.

    Uses pynvml to check physical GPU topology, which works regardless of
    CUDA_VISIBLE_DEVICES restrictions on the current process.
    """
    _disable_nccl_p2p_if_unavailable(nvml=pynvml, warn=get_logger().warning)


@dataclasses.dataclass
class UniqueIdProcessGroup(StatelessProcessGroup):
    """A process group limited to exchanging the NCCL unique id as raw bytes."""

    # Published by the source rank only; receivers that predate the key never read it.
    nccl_version: str | None = None

    def broadcast_obj(self, obj: Any, src: int) -> ncclUniqueId:
        key = f"nccl_unique_id/{src}"
        if self.rank == src:
            if not isinstance(obj, ncclUniqueId):
                raise TypeError(f"Can only broadcast an NCCL unique id, got {type(obj).__name__}")
            if self.nccl_version is not None:
                self.store.set(NCCL_VERSION_KEY, self.nccl_version.encode())
            self.store.set(key, bytes(obj))
            return obj
        return ncclUniqueId.from_buffer_copy(self.store.get(key))

    def send_obj(self, obj: Any, dst: int) -> None:
        raise NotImplementedError("UniqueIdProcessGroup only broadcasts the NCCL unique id")

    def recv_obj(self, src: int) -> Any:
        raise NotImplementedError("UniqueIdProcessGroup only broadcasts the NCCL unique id")

    def all_gather_obj(self, obj: Any) -> list[Any]:
        raise NotImplementedError("UniqueIdProcessGroup only broadcasts the NCCL unique id")


def create_nccl_communicator(
    host: str,
    port: int,
    rank: int,
    world_size: int,
    device: int | str | torch.device,
    timeout: int,
    *,
    sglang_receiver: bool = False,
) -> Any:
    """Rendezvous at `host:port` through a TCPStore hosted by rank 0 and build an NCCL communicator over it."""
    deadline = time.monotonic() + timeout
    store = StatelessProcessGroup.create(
        host=host, port=port, rank=rank, world_size=world_size, store_timeout=timeout
    ).store
    version = local_nccl_version(NCCLLibrary) if rank == 0 else None
    group = UniqueIdProcessGroup(rank=rank, world_size=world_size, store=store, nccl_version=version)
    if sglang_receiver and rank == 0:
        from vllm.distributed.device_communicators import pynccl_wrapper

        from prime_rl.utils.policy_nccl import PreparedPolicy, select_sender

        channels = select_sender(store, world_size, required=True, timeout=max(0.001, deadline - time.monotonic()))
        prepared = PreparedPolicy(group, device, channels, pynccl_wrapper, payload_timeout=timeout)
        return prepared.activate(deadline - time.monotonic())
    return PyNcclCommunicator(group, device=device)
