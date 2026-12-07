"""NCCL process setup shared by the trainer, the vLLM worker and the SGLang receiver.

Imports neither vLLM nor SGLang, so every image that joins the weight group can load it.
"""

import logging
import os
from collections.abc import Callable
from typing import Any

# Trainer rank 0 sets this before the NCCL unique id, so a receiver that has read the id
# knows whether a version was published at all.
NCCL_VERSION_KEY = "nccl_version/0"


def disable_nccl_p2p_if_unavailable(nvml: Any = None, warn: Callable[[str], None] | None = None) -> None:
    """Disable NCCL P2P/SHM transports when no GPU has an active NVLink.

    Uses NVML, which sees the physical topology regardless of CUDA_VISIBLE_DEVICES. Every process
    that joins one NCCL group must apply the same rule before its NCCL library initializes.
    """
    if nvml is None:
        import pynvml as nvml
    if warn is None:
        warn = logging.getLogger(__name__).warning
    nvml.nvmlInit()
    try:
        n = nvml.nvmlDeviceGetCount()
        if n < 2:
            return

        for i in range(n):
            handle = nvml.nvmlDeviceGetHandleByIndex(i)
            for link in range(18):
                try:
                    if nvml.nvmlDeviceGetNvLinkState(handle, link):
                        return  # NVLink found, P2P should work
                except nvml.NVMLError:
                    break

        # No NVLink found between any GPUs — disable P2P/SHM if not already set
        if "NCCL_P2P_DISABLE" not in os.environ or "NCCL_SHM_DISABLE" not in os.environ:
            os.environ["NCCL_P2P_DISABLE"] = "1"
            os.environ["NCCL_SHM_DISABLE"] = "1"
            warn(
                "No NVLink detected, disabling NCCL P2P and SHM transports. "
                "Override by setting NCCL_P2P_DISABLE=0 and NCCL_SHM_DISABLE=0 explicitly."
            )
    finally:
        nvml.nvmlShutdown()


def nccl_version_text(value: Any) -> str | None:
    """Normalize ncclGetVersion output (integer code or dotted string) to 'major.minor.patch'."""
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("ascii", "replace")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return "%d.%d.%d" % (value // 10000, value // 100 % 100, value % 100)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def local_nccl_version(load_library: Callable[[], Any]) -> str | None:
    """Version of the NCCL build `load_library` opens, or None when it cannot be determined."""
    try:
        return nccl_version_text(load_library().ncclGetVersion())
    except Exception:
        return None


def nccl_version_conflict(trainer: str | None, local: str | None) -> str | None:
    """A message when both versions are known and differ, else None."""
    if trainer is None or local is None or trainer == local:
        return None
    return (
        "trainer NCCL %s differs from this replica's NCCL %s; "
        "point both at the same build (SGLANG_NCCL_SO_PATH / VLLM_NCCL_SO_PATH)" % (trainer, local)
    )
