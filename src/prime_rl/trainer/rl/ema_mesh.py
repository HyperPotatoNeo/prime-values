"""Map the physical shards of two independent torchrun worlds to wire transfers."""

from __future__ import annotations

import math
from functools import lru_cache

from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard


@lru_cache(maxsize=1024)
def _contiguous_strided_axes(shape, mesh_shape, coordinate, placements):
    """FSDP's strided shard followed by EP is a box; a bare strided shard need not be.

    DCP reports only the first global offset. Check the actual index sequence
    on affected axes before interpreting that offset as a rectangular slice.
    """
    # PyTorch 2.13 names the offset mode. The older supported bool API
    # used False for the same full-coordinate result.
    try:
        from torch.distributed.tensor.placement_types import _StridedShardOffsetMode
    except ImportError:
        all_offsets = False
    else:
        all_offsets = _StridedShardOffsetMode.ALL
    starts = {}
    for dim in {p.dim for p in placements if isinstance(p, _StridedShard)}:
        indices = range(shape[dim])
        for width, rank, placement in zip(mesh_shape, coordinate, placements, strict=True):
            if not isinstance(placement, (Shard, _StridedShard)) or placement.dim != dim:
                continue
            if isinstance(placement, _StridedShard):
                _, positions = placement._local_shard_size_and_offset(len(indices), width, rank, all_offsets)
                indices = [indices[i] for i in positions]
            else:
                size, start = placement._local_shard_size_and_offset(len(indices), width, rank)
                indices = indices[start : start + size]
        if indices:
            if indices[-1] - indices[0] + 1 != len(indices):
                raise ValueError("Dedicated EMA requires rectangular local shards after all expert/FSDP placements")
            starts[dim] = indices[0]
    return starts


def shard_box(tensor):
    """Use the same global coordinates DCP assigns to this local tensor."""
    if isinstance(tensor, DTensor):
        (chunk,) = tensor.__create_chunk_list__()
        if chunk.sizes != tensor.to_local().shape:
            raise ValueError("EMA requires a contiguous global box for each DTensor shard")
        if any(p.is_partial() for p in tensor.placements):
            raise ValueError("EMA cannot transfer an unreduced partial tensor")
        if any(isinstance(p, _StridedShard) for p in tensor.placements):
            mesh = tensor.device_mesh
            starts = _contiguous_strided_axes(
                tuple(tensor.shape), tuple(mesh.shape), tuple(mesh.get_coordinate()), tensor.placements
            )
            if any(chunk.offsets[d] != start for d, start in starts.items()):
                raise ValueError("Dedicated EMA shard offsets disagree with the checkpoint layout")
        return tuple(chunk.offsets), tuple(chunk.sizes)
    return (0,) * tensor.ndim, tuple(tensor.shape)


def pack_boxes(boxes):
    unique = {}
    indices = [unique.setdefault(box, len(unique)) for box in boxes]
    return list(unique), indices


def _intersect(left, right):
    origin = tuple(max(a, b) for a, b in zip(left[0], right[0], strict=True))
    extent = tuple(min(a + n, b + m) - start for a, n, b, m, start in zip(*left, *right, origin, strict=True))
    if min(extent, default=1) <= 0:
        return None
    return origin, extent


def _slices(box, overlap):
    return tuple(slice(start - local, start - local + n) for local, start, n in zip(box[0], *overlap, strict=True))


class ShardRoutes:
    """Partition local destination boxes over unique source shards, preferring rank-local replicas."""

    def __init__(self, descriptions, side, rank, source):
        widths = [len(role) for role in descriptions]
        self.direct = widths[0] == widths[1] and descriptions[0] == descriptions[1]
        if self.direct:
            return
        # Geometry repeats across layers. Process one instance of each geometry.
        roles = [
            [([tuple(map(tuple, box)) for box in unique], indices) for unique, indices in ranks]
            for ranks in descriptions
        ]
        count = len(roles[0][0][1])
        if any(len(indices) != count for ranks in roles for _, indices in ranks):
            raise ValueError("Dedicated EMA ranks have different field counts")
        self.by_peer = {}
        cache = {}
        for field in range(count):
            key = tuple(indices[field] for ranks in roles for _, indices in ranks)
            if key not in cache:
                boxes = [[table[indices[field]] for table, indices in ranks] for ranks in roles]
                replicas = {}
                for src, box in enumerate(boxes[source]):
                    replicas.setdefault(box, []).append(src)
                routes = []
                for dst, target in enumerate(boxes[1 - source]):
                    seen = []
                    volume = 0
                    for box, sources in replicas.items():
                        overlap = _intersect(box, target)
                        if overlap is None:
                            continue
                        if any(_intersect(prev, overlap) is not None for prev in seen):
                            raise ValueError("Overlapping nonidentical EMA source shards")
                        seen.append(overlap)
                        volume += math.prod(overlap[1])
                        src = sources[dst % len(sources)]
                        if side == source and rank == src:
                            routes.append((dst, _slices(box, overlap)))
                        if side != source and rank == dst:
                            routes.append((src, _slices(target, overlap)))
                    if volume != math.prod(target[1]):
                        raise ValueError("Dedicated EMA source shards do not cover destination")
                cache[key] = routes
            for peer, selection in cache[key]:
                self.by_peer.setdefault(peer, []).append((field, selection))
