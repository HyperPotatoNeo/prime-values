"""Producer evidence for sharded serving exports. Consumers always verify the published bytes."""

import hashlib
import json
import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from prime_rl.trainer.weights import save_state_dict
from prime_rl.utils.elastic_execution.storage import WrittenShard

_RAW_DTYPES = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.float64: "F64",
}


def _digest_shard(path: Path, tensors: dict[str, torch.Tensor], installed: os.stat_result) -> WrittenShard:
    # Use the writer's actual padded header and safetensors' physical order. No surrogate encoding
    # or tensor-sized byte strings. The caller retains these unmodified CPU tensors until we join.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as stream:
        if not os.path.samestat(installed, os.fstat(fd)):
            raise ValueError(f"Written shard was replaced: {path}")
        prefix = stream.read(8)
        header_size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or header_size > min(100_000_000, installed.st_size - 8):
            raise ValueError(f"Invalid safetensors header length: {path}")
        header = stream.read(header_size)
        layout = json.loads(header)
        layout.pop("__metadata__", None)
        if len(header) != header_size or layout.keys() != tensors.keys():
            raise ValueError(f"Written shard layout differs from its source: {path}")
        digest = hashlib.sha256(prefix)
        digest.update(header)
        offset = 0
        for name in sorted(layout, key=lambda key: layout[key]["data_offsets"]):
            tensor = tensors[name].detach()
            # A contiguous singleton may still carry a non-unit stride.
            view = memoryview(tensor.as_strided((tensor.numel(),), (1,)).view(torch.uint8).numpy())
            entry = layout[name]
            if (
                entry["data_offsets"] != [offset, offset + view.nbytes]
                or entry["dtype"] != _RAW_DTYPES[tensor.dtype]
                or entry["shape"] != list(tensor.shape)
            ):
                raise ValueError(f"Written shard layout differs from its source: {path}")
            digest.update(view)
            offset += view.nbytes
    if 8 + header_size + offset != installed.st_size:
        raise ValueError(f"Written shard length differs from its source: {path}")
    receipt = WrittenShard(installed, digest.hexdigest())
    receipt.digest_at(path)
    return receipt


def source_digestible(tensors) -> bool:
    """Whether ``_digest_shard`` can hash these tensors' memory in safetensors' byte encoding."""
    return not (
        sys.byteorder != "little"
        or any(
            type(t) is not torch.Tensor
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or t.is_nested
            or t.dtype not in _RAW_DTYPES
            or not t.is_contiguous()
            or any(getattr(t, "names", ()))
            or t.is_neg()
            or t.is_conj()
            for t in tensors
        )
    )


def save_serving_weights(state_dict, save_dir):
    """Hash sharded safetensors for serving while the stock writer saves the next shard.

    A busy worker, the final shard, sidecars and unsupported layouts use asynchronous file readback.
    Every source reader finishes before training may advance, including on a write or hashing failure.
    """
    receipts = {}
    pending = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="serving-shard") as pool:

        def collect():
            nonlocal pending
            name, future = pending
            pending = None
            try:
                receipts[name] = future.result()
            finally:
                del future  # A failed future's traceback can retain the gathered CPU buffers.

        def observe(path, tensors):
            nonlocal pending
            if pending is not None:
                if not pending[1].done():
                    return  # Keep the writer moving when storage is faster than SHA-256.
                collect()
            if not source_digestible(tensors.values()):
                return
            installed = path.stat(follow_symlinks=False)
            if not stat.S_ISREG(installed.st_mode) or installed.st_nlink != 1:
                raise ValueError(f"Expected a new unaliased serving shard: {path}")
            pending = path.name, pool.submit(_digest_shard, path, tensors, installed)

        save_state_dict(state_dict, save_dir, observe_shard=observe)
        if pending is not None:
            collect()
    return receipts
