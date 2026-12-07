"""Tensor framing shared by the policy publisher and inference workers."""

import json
import math
from collections.abc import Iterator

import torch


def iter_tensor_buckets(
    tensor_info: list[tuple[str, torch.Size, int]],
    dtype: torch.dtype,
    max_bytes: int = 512 * 1024**2,
) -> Iterator[list[tuple[str, torch.Size, int]]]:
    """Group whole tensors without exceeding the budget, except for a single oversized tensor."""
    itemsize = dtype.itemsize
    bucket = []
    bucket_bytes = 0
    for info in tensor_info:
        size = info[2] * itemsize
        if bucket and bucket_bytes + size > max_bytes:
            yield bucket
            bucket = []
            bucket_bytes = 0
        bucket.append(info)
        bucket_bytes += size
    if bucket:
        yield bucket


def encode_tensor_metadata(metadata: dict[torch.dtype, list[tuple[str, torch.Size, int]]]) -> bytes:
    """Serialize a broadcast's tensor metadata as JSON: ``[[dtype name, [[key, shape], ...]], ...]``."""
    return json.dumps(
        [
            [str(dtype).removeprefix("torch."), [[key, list(shape)] for key, shape, _ in tensor_info]]
            for dtype, tensor_info in metadata.items()
        ]
    ).encode()


def decode_tensor_metadata(data: bytes) -> dict[torch.dtype, list[tuple[str, torch.Size, int]]]:
    """Parse ``encode_tensor_metadata`` output, deriving each tensor's element count from its shape."""
    metadata = {}
    for dtype_name, tensor_info in json.loads(data):
        dtype = getattr(torch, dtype_name)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"Invalid dtype in weight metadata: {dtype_name}")
        metadata[dtype] = [(key, torch.Size(shape), math.prod(shape)) for key, shape in tensor_info]
    return metadata
