"""Windowed CPU verification of native torch.save records in a PyTorch DCP.

The ordinary loader still owns state construction, registration, key mapping and
application. Its CPU destinations are real tensors in a private disk file. Each
range is reserved before use, then read, written back, and released in windows.
"""

import contextlib
import ctypes
import errno
import io
import math
import mmap
import os
import stat
import struct
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata
from torch.distributed.checkpoint.planner import LoadItemType
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

WINDOW = 2 << 20
PAGE = mmap.PAGESIZE


def _align(n, alignment=PAGE):
    return (n + alignment - 1) // alignment * alignment


def _release(fd, start, length):
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, start, length, os.POSIX_FADV_DONTNEED)


def _uncached(fd):
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    elif sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)


def _tiles(shape, strides, element_sizes):
    """Rectangles whose full strided address span fits the window in *every* storage."""
    offsets = [0] * len(shape)

    def visit(sizes):
        if not math.prod(sizes):
            return
        spans = [
            (1 + sum((n - 1) * s for n, s in zip(sizes, row, strict=True))) * unit
            for row, unit in zip(strides, element_sizes, strict=True)
        ]
        if max(spans) <= WINDOW:
            yield tuple(offsets), sizes
            return
        # Split the outermost large-stride dimension; row-major records then read sequentially.
        dim = next(d for d, n in enumerate(sizes) if n > 1)
        half = (sizes[dim] + 1) // 2
        yield from visit((*sizes[:dim], half, *sizes[dim + 1 :]))
        offsets[dim] += half
        yield from visit((*sizes[:dim], sizes[dim] - half, *sizes[dim + 1 :]))
        offsets[dim] -= half

    yield from visit(tuple(shape))


def _view(tensor, offset, size):
    for d, (start, n) in enumerate(zip(offset, size, strict=True)):
        if start or n != tensor.shape[d]:
            tensor = tensor.narrow(d, start, n)
    return tensor


def _span(tensor):
    return (
        (1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride(), strict=True))) * tensor.element_size()
        if tensor.numel()
        else 0
    )


@contextlib.contextmanager
def anonymous_memory_limit(state_bytes, runtime_bytes):
    """Linux RLIMIT_DATA also caps private anonymous mmap, but excludes our shared scratch mapping."""
    if sys.platform != "linux":
        yield
        return
    import resource

    original, hard = resource.getrlimit(resource.RLIMIT_DATA)
    status = Path("/proc/self/status").read_text().splitlines()
    current = int(next(line.split()[1] for line in status if line.startswith("VmData:"))) * 1024
    resident = int(next(line.split()[1] for line in status if line.startswith("VmRSS:"))) * 1024
    # PyTorch reserves virtual data address space well beyond resident RAM.
    # Charge the remaining runtime reserve against RSS, retaining a hard limit
    # on new private anonymous allocations as well as the separate arena cap.
    cap = current + state_bytes + max(0, runtime_bytes - resident)
    for bound in (original, hard):
        if bound != resource.RLIM_INFINITY:
            cap = min(cap, bound)
    resource.setrlimit(resource.RLIMIT_DATA, (cap, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_DATA, (original, hard))


def memory_observation():
    """Linux process high-water and container charge (the latter may include siblings)."""
    status = Path("/proc/self/status")
    if not status.exists():
        return {}
    rows = dict(line.split(":", 1) for line in status.read_text().splitlines())
    result = {key: int(rows[key].split()[0]) * 1024 for key in ("VmRSS", "VmHWM", "VmPTE", "RssAnon")}
    root = Path("/sys/fs/cgroup")
    for entry in Path("/proc/self/cgroup").read_text().splitlines():
        if entry.startswith("0::"):
            group = root / entry[3:].lstrip("/")
            if not (group / "memory.current").is_file():
                group = root
            # Parent limits also bind a worker inside an unbounded nested cgroup.
            group = group.resolve()
            root = root.resolve()
            if not group.is_relative_to(root):
                group = root
            limits = []
            for node in (group, *group.parents):
                if not node.is_relative_to(root):
                    break
                cap = node / "memory.max"
                if cap.is_file() and (value := cap.read_text().strip()) != "max":
                    limits.append(int(value))
            result["memory.max"] = min(limits, default=None)
            for field in ("memory.current", "memory.peak"):
                if (group / field).is_file():
                    result[field] = int((group / field).read_text().strip())
            stats = group / "memory.stat"
            if stats.is_file():
                for line in stats.read_text().splitlines():
                    name, value = line.split()
                    if name in ("anon", "file", "pagetables", "shmem"):
                        result["cgroup_" + name] = int(value)
    return result


def disk_demand(metadata, files):
    # The file contains the ordinary owners, including all Adam slots, plus a second
    # state-sized allowance for temporary owner destinations during reconstruction.
    logical = sum(
        e.size.numel() * e.properties.dtype.itemsize
        for e in metadata.state_dict_metadata.values()
        if isinstance(e, TensorStorageMetadata)
    )
    payload = max(logical, sum(files.values()))
    return payload, 2 * payload + (32 << 20)


def page_table_demand(scratch_bytes):
    # Linux x86-64 4KiB pages, 8-byte entries, including upper page-table levels.
    return _align((scratch_bytes + 509) // 510, 2 << 20) if scratch_bytes else 0


def check_scratch_capacity(directory, needed, *, disk_backed=True):
    if disk_backed and sys.platform == "linux":
        with contextlib.ExitStack() as stack:
            descriptor = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
            stack.callback(os.close, descriptor)
            buf = ctypes.create_string_buffer(256)
            if ctypes.CDLL(None).fstatfs(descriptor, buf) != 0:
                raise ValueError(f"Cannot verify checkpoint scratch filesystem in {directory}")
            if ctypes.c_long.from_buffer(buf).value in (0x01021994, 0x858458F6):
                raise ValueError(f"Checkpoint scratch requires disk-backed storage in {directory}")
    stats = os.statvfs(directory)
    available = stats.f_bavail * stats.f_frsize
    if available < needed:
        raise ValueError(f"Checkpoint scratch needs {needed} bytes in {directory}; available {available}")


def _read_exact(stream, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        count = stream.readinto(view)
        if not count:
            raise ValueError("Truncated native checkpoint tensor")
        view = view[count:]
    return data


class TensorArena(TorchDispatchMode):
    """Supply private file-backed CPU storage and bound operations on its real tensors."""

    def __init__(self, scratch, max_disk_bytes):
        scratch = scratch or tempfile.gettempdir()
        check_scratch_capacity(scratch, max_disk_bytes)
        self.file = tempfile.TemporaryFile(dir=scratch)
        _uncached(self.file.fileno())
        self.max_disk_bytes = max_disk_bytes
        self.allocated = self.file_size = 0
        self.kernel_fallocate = (
            getattr(ctypes.CDLL(None, use_errno=True), "fallocate", None) if sys.platform == "linux" else None
        )
        self.reservation_bytes = 0
        self.reservation_seconds = 0.0
        self.small_bytes = 0
        self.foreign = {}
        self.foreign_bytes = 0
        self.maps = {}
        self.storages = []
        self.dirty = []
        self.dirty_bytes = 0
        self.writebacks = self.writeback_bytes = 0
        self.file.truncate(_align(max_disk_bytes))
        self.mapping = mmap.mmap(self.file.fileno(), _align(max_disk_bytes))
        self.mapping.madvise(mmap.MADV_RANDOM)

    def close(self, *, require_released=False):
        if require_released:
            import gc

            gc.collect()
        live = any(not storage.expired() for storage in self.storages)
        self.storages.clear()
        self.maps.clear()
        if not live:
            self.mapping.close()
        self.mapping = None  # An external torch view retains a reference to the mapping until released.
        self.file.close()
        if require_released and live:
            raise ValueError("An ordinary owner retained checkpoint scratch after validation")

    def flush(self):
        start, end = 0, None
        for low, high in sorted(self.dirty):
            if end is not None and low <= end:
                end = max(end, high)
                continue
            if end is not None:
                self._evict(start, end, dirty=True)
            start, end = low, high
        if end is not None:
            self._evict(start, end, dirty=True)
        self.dirty.clear()
        self.dirty_bytes = 0

    def _evict(self, start, end, *, dirty):
        if dirty:
            self.mapping.flush(start, end - start)
            self.writebacks += 1
            self.writeback_bytes += end - start
        self.mapping.madvise(mmap.MADV_DONTNEED, start, end - start)
        _release(self.file.fileno(), start, end - start)

    def reserve(self, high):
        started = time.monotonic()
        if self.kernel_fallocate is not None:
            # glibc posix_fallocate emulates unsupported filesystems by reading and
            # writing a byte per block. A single large tensor can then fill the
            # cgroup page cache before that call returns. Ask the kernel directly.
            result = self.kernel_fallocate(
                self.file.fileno(), 0, ctypes.c_int64(self.file_size), ctypes.c_int64(high - self.file_size)
            )
            if result == 0:
                self.file_size = high
            else:
                error = ctypes.get_errno()
                if error not in (errno.EOPNOTSUPP, errno.ENOSYS):
                    raise OSError(error, os.strerror(error))
                self.kernel_fallocate = None
        if self.file_size < high:
            # NFS versions without ALLOCATE require materializing the backing file.
            # One incompressible window at a time prevents sparse zero-block elision.
            # Every reservation is flushed and released before the next batch.
            fd = self.file.fileno()
            while self.file_size < high:
                low = self.file_size
                stop = min(high, low + 4 * WINDOW)
                while self.file_size < stop:
                    data = memoryview(os.urandom(min(WINDOW, stop - self.file_size)))
                    while data:
                        count = os.pwrite(fd, data, self.file_size)
                        if not count:
                            raise OSError("Short write reserving checkpoint scratch")
                        data = data[count:]
                        self.file_size += count
                getattr(os, "fdatasync", os.fsync)(fd)
                _release(fd, low, stop - low)
                self.reservation_bytes += stop - low
        self.reservation_seconds += time.monotonic() - started

    def empty(self, shape, dtype, strides=None):
        shape = tuple(shape)
        if strides is None:
            strides = torch.empty(shape, device="meta").stride()
        count = 1 + sum((n - 1) * s for n, s in zip(shape, strides, strict=True)) if math.prod(shape) else 0
        length = count * dtype.itemsize
        if not length or (length <= 4096 and self.small_bytes + length <= (1 << 20)):
            self.small_bytes += length
            return torch.empty_strided(shape, strides, dtype=dtype, device="cpu")
        start = _align(self.allocated, 64)
        end = start + length
        if end > self.max_disk_bytes:
            raise ValueError("Checkpoint validation exceeds its private scratch file bound")
        if end > self.file_size:
            high = min(_align(end, 8 << 20), _align(self.max_disk_bytes))
            self.reserve(high)
        self.allocated = end
        tensor = torch.frombuffer(self.mapping, dtype=dtype, count=count, offset=start)
        from torch.multiprocessing.reductions import StorageWeakRef

        storage = tensor.untyped_storage()
        self.maps[storage.data_ptr()] = start
        self.storages.append(StorageWeakRef(storage))
        return tensor.as_strided(shape, strides)

    def file_offset(self, tensor):
        origin = self.maps.get(tensor.untyped_storage().data_ptr())
        if origin is not None and tensor.is_contiguous():
            return origin + tensor.storage_offset() * tensor.element_size()
        return None

    def read_window(self, tensor):
        start = self.file_offset(tensor)
        if start is None or tensor.nbytes < PAGE:
            return tensor
        # Read an exact owner view in one I/O instead of faulting cold MAP_RANDOM pages individually.
        data = bytearray(os.pread(self.file.fileno(), tensor.nbytes, start))
        if len(data) != tensor.nbytes:
            raise ValueError("Truncated checkpoint validation scratch")
        return torch.frombuffer(data, dtype=tensor.dtype).view(tensor.shape)

    def release(self, tensor, *, dirty):
        origin = self.maps.get(tensor.untyped_storage().data_ptr())
        if origin is None or not tensor.numel():
            return
        start = origin + tensor.storage_offset() * tensor.element_size()
        end = _align(start + _span(tensor))
        start = start // PAGE * PAGE
        if dirty:
            self.dirty.append((start, end))
            self.dirty_bytes += end - start
            if self.dirty_bytes >= 4 * WINDOW:
                self.flush()
        else:
            self._evict(start, end, dirty=False)

    def checked_result(self, result):
        from torch.multiprocessing.reductions import StorageWeakRef
        from torch.utils._pytree import tree_leaves

        for t in tree_leaves(result):
            if not isinstance(t, torch.Tensor) or t.device.type != "cpu":
                continue
            storage = t.untyped_storage()
            length = storage.nbytes()
            if not length or storage.data_ptr() in self.maps:
                continue
            key = storage._cdata
            if key in self.foreign and not self.foreign[key][0].expired():
                continue
            if self.foreign_bytes + length > WINDOW or key in self.foreign:
                self.foreign = {k: v for k, v in self.foreign.items() if not v[0].expired()}
                self.foreign_bytes = sum(n for _, n in self.foreign.values())
            if self.foreign_bytes + length > WINDOW:
                raise ValueError("Unsupported anonymous CPU allocation during streamed checkpoint restore")
            self.foreign[key] = (StorageWeakRef(storage), length)
            self.foreign_bytes += length
        return result

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        aten = torch.ops.aten
        if op in (aten.empty.memory_format, aten.empty_strided.default, aten.empty_like.default):
            other = args[0] if op == aten.empty_like.default else None
            device = kwargs.get("device") or (other.device if other is not None else "cpu")
            if torch.device(device).type == "cpu":
                dtype = kwargs.get("dtype") or (other.dtype if other is not None else torch.get_default_dtype())
                strides = args[1] if op == aten.empty_strided.default else None
                if other is not None:
                    strides = torch.empty_like(other, device="meta").stride()
                return self.empty(other.shape if other is not None else args[0], dtype, strides)
        from torch.utils._pytree import tree_leaves

        operands = [t for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor) and t.device.type == "cpu"]
        if op in (
            aten.zeros.default,
            aten.ones.default,
            aten.full.default,
            aten.randn.default,
            aten.zeros_like.default,
            aten.ones_like.default,
            aten.full_like.default,
            aten.randn_like.default,
        ):
            other = args[0] if isinstance(args[0], torch.Tensor) else None
            device = kwargs.get("device") or (other.device if other is not None else "cpu")
            if torch.device(device).type == "cpu":
                # Infer dtype/layout exactly as PyTorch does, without allocating storage.
                geometry = op(*args, **{**kwargs, "device": "meta"})
                dest = self.empty(geometry.shape, geometry.dtype, geometry.stride())
                if geometry.numel():
                    for offset, size in _tiles(dest.shape, [dest.stride()], [dest.element_size()]):
                        part = _view(dest, offset, size)
                        if op in (aten.randn.default, aten.randn_like.default):
                            part.normal_()
                        else:
                            value = (
                                args[1]
                                if op in (aten.full.default, aten.full_like.default)
                                else int(op in (aten.ones.default, aten.ones_like.default))
                            )
                            part.fill_(value)
                        self.release(part, dirty=True)
                return dest
        if not any(t.untyped_storage().data_ptr() in self.maps for t in operands):
            # Factories without an arena adapter must fit in the working window
            # even before the real CPU allocation. Metadata/device-only ops stay cheap.
            if not operands and kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "cpu":
                geometry = op(*args, **{**kwargs, "device": "meta"})
                if any(
                    isinstance(t, torch.Tensor) and t.numel() * t.element_size() > WINDOW for t in tree_leaves(geometry)
                ):
                    raise ValueError(f"Unsupported bulk CPU tensor factory during restore: {op}")
            return self.checked_result(op(*args, **kwargs))
        # These operators produce aliases without reading tensor payload.
        if op in (
            aten.detach.default,
            aten.alias.default,
            aten.view.default,
            aten.slice.Tensor,
            aten.select.int,
            aten.t.default,
            aten.transpose.int,
            aten.as_strided.default,
            aten.squeeze.default,
            aten.squeeze.dim,
            aten.unsqueeze.default,
            aten.permute.default,
            aten.expand.default,
        ):
            return self.checked_result(op(*args, **kwargs))
        first = operands[0]
        if op in (aten.clone.default, aten._to_copy.default):
            device = kwargs.get("device") or first.device
            if torch.device(device).type != "cpu":
                raise ValueError("Checkpoint verification tried to leave the CPU")
            dest = self.empty(first.shape, kwargs.get("dtype") or first.dtype)
            operands = [dest, first]
            args, kwargs, op = (dest, first), {}, aten.copy_.default
        if op in (
            aten.copy_.default,
            aten.fill_.Scalar,
            aten.zero_.default,
            aten.uniform_.default,
            aten.normal_.default,
            aten.equal.default,
        ):
            if any(t.shape != operands[0].shape for t in operands):
                raise ValueError("Unsupported broadcast in checkpoint verification")
            if (
                op == aten.copy_.default
                and operands[0].data_ptr() == operands[1].data_ptr()
                and operands[0].stride() == operands[1].stride()
                and operands[0].dtype == operands[1].dtype
            ):
                return operands[0]
            for offset, shape in _tiles(
                operands[0].shape, [t.stride() for t in operands], [t.element_size() for t in operands]
            ):
                parts = [_view(t, offset, shape) for t in operands]
                result = op(*parts, *args[len(parts) :], **kwargs)
                for idx, part in enumerate(parts):
                    self.release(part, dirty=idx == 0 and op != aten.equal.default)
                if op == aten.equal.default and not result:
                    return False
            return True if op == aten.equal.default else operands[0]
        if sum(_span(t) for t in operands) > WINDOW:
            raise ValueError(f"Unsupported bulk operation on a streaming checkpoint tensor: {op}")
        result = op(*args, **kwargs)
        for t in operands:
            self.release(t, dirty=op._schema.is_mutable)
        return self.checked_result(result)


@dataclass(frozen=True)
class Record:
    path: Path
    data_start: int
    dtype: torch.dtype
    shape: tuple
    strides: tuple


class RecordView(io.RawIOBase):
    """Seekable relative coordinates for a ZIP archive embedded in a rank shard."""

    def __init__(self, stream, start, length):
        self.stream, self.start, self.length = stream, start, length
        self.seek(0)

    def seekable(self):
        return True

    def tell(self):
        return self.stream.tell() - self.start

    def seek(self, offset, whence=os.SEEK_SET):
        position = (0, self.tell(), self.length)[whence] + offset
        if position < 0:
            raise OSError("Invalid checkpoint record position")
        return self.stream.seek(self.start + position) - self.start

    def read(self, size=-1):
        available = max(0, self.length - self.tell())
        return self.stream.read(available if size < 0 else min(available, size))

    def readinto(self, buf):
        return self.stream.readinto(memoryview(buf)[: max(0, self.length - self.tell())])


class MetadataReader(FileSystemReader):
    """Use the exact authenticated metadata bytes already decoded by the caller."""

    def __init__(self, path, metadata):
        super().__init__(path)
        self.metadata = metadata

    def read_metadata(self, *args, **kwargs):
        return self.metadata


class WindowReader(MetadataReader):
    """Use DCP's ordinary planner and copy native tensor records a window at a time."""

    def __init__(self, path, arena, metadata=None):
        super().__init__(path, metadata if metadata is not None else FileSystemReader(path).read_metadata())
        self.arena = arena
        self.records = {}
        self.transferred = set()
        self.identities = {}
        self.loaded_bytes = self.compared_bytes = 0
        self.load_seconds = self.compare_seconds = 0.0
        self.fake = None

    @contextlib.contextmanager
    def open_shard(self, path, item):
        from prime_rl.utils.elastic_execution.storage import check_hash_snapshot

        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            identity = (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns)
            if not stat.S_ISREG(info.st_mode) or self.identities.setdefault(path, identity) != identity:
                raise ValueError("DCP shard changed between load and comparison")
            _uncached(fd)
            yield stream
            check_hash_snapshot(info, os.fstat(fd), path.stat(follow_symlinks=False))
            low = item.offset // PAGE * PAGE
            _release(fd, low, _align(item.offset + item.length) - low)

    def _record(self, index):
        if index in self.records:
            return self.records[index]
        from torch._subclasses.fake_tensor import FakeTensorMode

        entry = self.metadata.state_dict_metadata[index.fqn]
        chunk = next(c for c in entry.chunks if c.offsets == index.offset)
        item = self.metadata.storage_data[index]
        path = Path(self.path) / item.relative_path
        if item.transform_descriptors:
            raise ValueError("Streaming verification requires native untransformed DCP records")
        with self.open_shard(path, item) as f:
            view = RecordView(f, item.offset, item.length)
            with zipfile.ZipFile(view) as archive:
                (data,) = [member for member in archive.infolist() if "/data/" in member.filename]
                if not data.filename.endswith("/data/0") or data.flag_bits & 1:
                    raise ValueError("Expected one plain CPU tensor storage per native DCP record")
                byteorder = [member for member in archive.infolist() if member.filename.endswith("/byteorder")]
                if data.compress_type != zipfile.ZIP_STORED or (
                    byteorder and archive.read(byteorder[0]).decode() != sys.byteorder
                ):
                    raise ValueError("Unsupported checkpoint storage compression/byte order")
            view.seek(data.header_offset)
            local = _read_exact(view, 30)
            if local[:4] != b"PK\x03\x04":
                raise ValueError("Invalid ZIP tensor storage header")
            name_len, extra_len = struct.unpack_from("<HH", local, 26)
            zip_offset = data.header_offset + 30 + name_len + extra_len
            view.seek(0)
            # FakeTensorMode exposes the native ZIP storage offset without decoding a full shard.
            if self.fake is None:
                self.fake = FakeTensorMode()
            with self.fake:
                t = torch.load(view, weights_only=True, map_location="cpu")
            if (
                t.shape != chunk.sizes
                or t.dtype != entry.properties.dtype
                or t.layout != torch.strided
                or t.is_conj()
                or t.is_neg()
            ):
                raise ValueError(f"Checkpoint tensor record disagrees with DCP metadata: {index.fqn}")
            base = t.untyped_storage()._checkpoint_offset
            offset = t.storage_offset() * t.element_size()
            if (
                not isinstance(base, int)
                or base != zip_offset
                or offset + _span(t) > data.file_size
                or base + data.file_size > item.length
            ):
                raise ValueError("Tensor storage lies outside its native checkpoint record")
            result = Record(path, item.offset + base + offset, t.dtype, tuple(t.shape), tuple(t.stride()))
        self.records[index] = result
        return result

    def transfer(self, index, src_offsets, dest, *, compare):
        # The private copy loop releases every touched range itself. Metadata-only fake tensors
        # must stay inside their own dispatch mode.
        with _disable_current_modes():
            self._transfer(index, src_offsets, dest, compare=compare)

    def _transfer(self, index, src_offsets, dest, *, compare):
        record = self._record(index)
        if (
            dest.dtype != record.dtype
            or len(src_offsets) != len(record.shape)
            or any(a < 0 or a + b > c for a, b, c in zip(src_offsets, dest.shape, record.shape, strict=True))
        ):
            raise ValueError(f"Incompatible checkpoint destination for {index.fqn}")
        unit = dest.element_size()
        with self.open_shard(record.path, self.metadata.storage_data[index]) as f:
            _uncached(f.fileno())
            for offset, shape in _tiles(dest.shape, (record.strides, dest.stride()), (unit, unit)):
                start = record.data_start + unit * sum(
                    (a + b) * s for a, b, s in zip(src_offsets, offset, record.strides, strict=True)
                )
                length = unit * (1 + sum((n - 1) * s for n, s in zip(shape, record.strides, strict=True)))
                f.seek(start)
                data = _read_exact(f, length)
                source = torch.frombuffer(data, dtype=record.dtype).as_strided(shape, record.strides)
                target = _view(dest, offset, shape)
                if compare:
                    if not torch.equal(source, self.arena.read_window(target)):
                        raise ValueError(f"Ordinary consumer state differs at {index.fqn}")
                else:
                    dest_offset = self.arena.file_offset(target)
                    if dest_offset is not None and source.is_contiguous() and len(data) == target.nbytes:
                        pending = memoryview(data)
                        while pending:
                            count = os.pwrite(self.arena.file.fileno(), pending, dest_offset)
                            if not count:
                                raise ValueError("Short write to checkpoint validation scratch")
                            dest_offset += count
                            pending = pending[count:]
                    else:
                        target.copy_(source)
                self.arena.release(target, dirty=not compare)
                _release(f.fileno(), start // PAGE * PAGE, _align(start + length) - start // PAGE * PAGE)

    def canary(self, index, offsets, target):
        """Make a skipped transfer visible even for zero Adam moments and integer counters."""
        if not target.numel():
            return
        with _disable_current_modes():
            record = self._record(index)
            origin = record.data_start + target.element_size() * sum(
                a * b for a, b in zip(offsets, record.strides, strict=True)
            )
            with self.open_shard(record.path, self.metadata.storage_data[index]) as stream:
                stream.seek(origin)
                saved_byte = _read_exact(stream, 1)[0]
                byte = int(not saved_byte) if target.dtype == torch.bool else saved_byte ^ 255
            first = target[(0,) * target.ndim].reshape(1)
            first.view(torch.uint8)[0] = byte
            self.arena.release(first, dirty=True)

    def read_data(self, plan, planner):
        started = time.monotonic()
        for req in plan.items:
            if req.type == LoadItemType.BYTE_IO:
                item = self.metadata.storage_data[req.storage_index]
                with self.open_shard(Path(self.path) / item.relative_path, item) as f:
                    stream = self._slice_file(f, item)
                    planner.load_bytes(req, io.BytesIO(stream.read()))
            else:
                target = planner.resolve_tensor(req).detach()
                if tuple(target.shape) != tuple(req.lengths):
                    raise ValueError("Ordinary DCP destination differs from its load plan")
                self.canary(req.storage_index, req.storage_offsets, target)
                self.transfer(req.storage_index, req.storage_offsets, target, compare=False)
                planner.commit_tensor(req, target)
                self.transferred.add(req.storage_index)
                self.loaded_bytes += target.numel() * target.element_size()
        self.load_seconds += time.monotonic() - started
        future = torch.futures.Future()
        future.set_result(None)
        return future

    def verify_transfers(self, *, skip_optimizer=False):
        self.arena.flush()
        expected = {
            idx
            for idx in self.metadata.storage_data
            if isinstance(self.metadata.state_dict_metadata[idx.fqn], TensorStorageMetadata)
            and self.metadata.planner_data[idx.fqn][0] == "app"
            and not (skip_optimizer and self.metadata.planner_data[idx.fqn][1] == "optimizers")
        }
        if self.transferred != expected:
            raise ValueError("Ordinary loader did not consume every required tensor shard")

    def compare_tensor(self, name, tensor):
        started = time.monotonic()
        entry = self.metadata.state_dict_metadata[name]
        if tensor.shape != entry.size or tensor.dtype != entry.properties.dtype:
            raise ValueError(f"Ordinary consumer tensor schema differs at {name}")
        for chunk in entry.chunks:
            target = _view(tensor, chunk.offsets, chunk.sizes)
            index = MetadataIndex(name, chunk.offsets)
            with _disable_current_modes():
                self._compare_record(index, target)
            self.compared_bytes += target.numel() * target.element_size()
        self.compare_seconds += time.monotonic() - started

    def _compare_record(self, index, target):
        """Independently decode the storage via ZIP; the fast path verifies its CRC at EOF."""
        item = self.metadata.storage_data[index]
        # Derive the source path from the certified planner, independently of the transfer descriptor.
        with self.open_shard(Path(self.path) / item.relative_path, item) as f:
            _uncached(f.fileno())
            view = RecordView(f, item.offset, item.length)
            if item.length <= WINDOW:
                with zipfile.ZipFile(view) as archive:
                    if archive.testzip() is not None:
                        raise ValueError(f"Invalid ZIP CRC for {index.fqn}")
                view.seek(0)
                real = torch.load(view, map_location="cpu", weights_only=True)
                if real.dtype != target.dtype or real.shape != target.shape:
                    raise ValueError(f"Ordinary consumer state differs at {index.fqn}")
                for offset, shape in _tiles(target.shape, [target.stride()], [target.element_size()]):
                    part = _view(target, offset, shape)
                    if not torch.equal(_view(real, offset, shape), self.arena.read_window(part)):
                        raise ValueError(f"Ordinary consumer state differs at {index.fqn}")
                    self.arena.release(part, dirty=False)
                return
            # Both decoders use PyTorch's tensor serialization format. Reopen its container and
            # decode a separate tensor schema, including the decision to read sequential bytes.
            # No branch in the comparison uses a path, shape, stride or offset from _record().
            from torch._subclasses.fake_tensor import FakeTensorMode

            view.seek(0)
            base = torch._C.PyTorchFileReader(view).get_record_offset("data/0")
            view.seek(0)
            with FakeTensorMode():
                saved = torch.load(view, weights_only=True, map_location="cpu")
            if saved.dtype != target.dtype or saved.shape != target.shape or saved.layout != torch.strided:
                raise ValueError(f"Ordinary consumer tensor schema differs at {index.fqn}")
            unit = saved.element_size()
            view.seek(0)
            with zipfile.ZipFile(view) as archive:
                (member,) = [m for m in archive.infolist() if m.filename.endswith("/data/0")]
                dense = saved.is_contiguous() and saved.storage_offset() == 0
                with archive.open(member) as storage:
                    if dense and member.file_size == saved.numel() * unit:
                        for offset, shape in _tiles(target.shape, (saved.stride(), target.stride()), (unit, unit)):
                            data = _read_exact(storage, math.prod(shape) * target.element_size())
                            part = _view(target, offset, shape)
                            expected = torch.frombuffer(data, dtype=target.dtype).view(shape)
                            if not torch.equal(expected, self.arena.read_window(part)):
                                raise ValueError(f"Ordinary consumer state differs at {index.fqn}")
                            self.arena.release(part, dirty=False)
                            end = f.tell()
                            _release(f.fileno(), max(0, end - len(data)) // PAGE * PAGE, _align(len(data)) + PAGE)
                        if storage.read(1):
                            raise ValueError("Extra tensor storage bytes")
                        return
                    # Verify the complete independent ZIP CRC, including unused backing bytes.
                    while data := storage.read(WINDOW):
                        _release(f.fileno(), max(0, f.tell() - len(data)) // PAGE * PAGE, _align(len(data)) + PAGE)
            if saved.storage_offset() * unit + _span(saved) > member.file_size:
                raise ValueError("Strided checkpoint view lies outside its verified storage")
            for offsets, shape in _tiles(target.shape, (saved.stride(), target.stride()), (unit, unit)):
                desc = _view(saved, offsets, shape)
                start = item.offset + base + desc.storage_offset() * unit
                f.seek(start)
                data = _read_exact(f, _span(desc))
                reference = torch.frombuffer(data, dtype=saved.dtype).as_strided(shape, desc.stride())
                part = _view(target, offsets, shape)
                if not torch.equal(reference, self.arena.read_window(part)):
                    raise ValueError(f"Ordinary consumer state differs at {index.fqn}")
                self.arena.release(part, dirty=False)
                _release(f.fileno(), start // PAGE * PAGE, _align(start + len(data)) - start // PAGE * PAGE)


def process_disk_io():
    """Linux process-attributed physical I/O. Page-cache hits and logical copies are separate."""
    try:
        counters = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    except OSError:
        return {}
    return {key: int(counters[key]) for key in ("read_bytes", "write_bytes")}


def sizing(metadata, sizes):
    """Bound data-independent metadata/codec materialization separately from data windows."""
    from prime_rl.trainer.checkpoint_owners import checkpoint_owner_names

    if not isinstance(metadata.planner_data, dict):
        raise ValueError("CPU verification requires the native DCP owner paths")
    checkpoint_owner_names(metadata.planner_data.values())
    controls = sum(
        item.length
        for index, item in metadata.storage_data.items()
        if not isinstance(metadata.state_dict_metadata[index.fqn], TensorStorageMetadata)
    )
    for index, item in metadata.storage_data.items():
        if (
            item.relative_path not in sizes
            or min(item.offset, item.length) < 0
            or item.offset + item.length > sizes[item.relative_path]
        ):
            raise ValueError(f"Checkpoint record lies outside its shard: {index.fqn}")
        if item.transform_descriptors:
            raise ValueError("Streaming verification requires native untransformed DCP records")
    # The metadata and ordinary optimizer codec are retained as multiple Python trees.
    # This reserve is independent of the number of tensor payload bytes.
    structural = 24 * (sizes[".metadata"] + controls)
    return 8 * WINDOW + structural + page_table_demand(disk_demand(metadata, sizes)[1])


def _check_chunks(entry):
    chunks = entry.chunks
    if any(
        len(c.sizes) != len(entry.size)
        or len(c.offsets) != len(entry.size)
        or any(
            start < 0 or n < 0 or start + n > full
            for start, n, full in zip(c.offsets, c.sizes, entry.size, strict=True)
        )
        for c in chunks
    ):
        raise ValueError("DCP tensor chunk extends beyond its global shape")
    if sum(math.prod(c.sizes) for c in chunks) != math.prod(entry.size):
        raise ValueError("DCP tensor chunks do not cover its global shape")
    if len(chunks) < 2:
        return
    chunks = [chunk for chunk in chunks if math.prod(chunk.sizes)]
    if len(chunks) < 2:
        return
    split_axes = {
        axis
        for chunk in chunks
        for axis, (size, full) in enumerate(zip(chunk.sizes, entry.size, strict=True))
        if size != full
    }
    if len(split_axes) == 1:
        # Every other dimension spans the entire tensor. Bounding boxes intersect
        # exactly when two intervals on this axis intersect.
        (axis,) = split_axes
        ordered = sorted(chunks, key=lambda chunk: chunk.offsets[axis])
        for left, right in zip(ordered, ordered[1:]):
            if left.offsets[axis] + left.sizes[axis] > right.offsets[axis]:
                raise ValueError("DCP tensor has overlapping checkpoint chunks")
        return
    # General rectangular intersections. Volume alone misses an overlapping gap.
    for i, left in enumerate(chunks):
        for right in chunks[:i]:
            if all(
                a < b + m and b < a + n
                for a, n, b, m in zip(left.offsets, left.sizes, right.offsets, right.sizes, strict=True)
            ):
                raise ValueError("DCP tensor has overlapping checkpoint chunks")


@dataclass
class ExpectedTensor:
    name: str


def expected_tree(reader):
    from torch.distributed.checkpoint import DefaultLoadPlanner, load
    from torch.distributed.checkpoint._nested_dict import unflatten_state_dict

    metadata = reader.metadata
    values, paths, tensors = {}, {}, {}
    if set(metadata.planner_data) != set(metadata.state_dict_metadata):
        raise ValueError("Checkpoint metadata lacks its complete ordinary state paths")
    for name, entry in metadata.state_dict_metadata.items():
        parts = metadata.planner_data[name]
        if parts[0] != "app":
            continue
        paths[name] = parts[1:]
        if isinstance(entry, TensorStorageMetadata):
            _check_chunks(entry)
            tensors[name] = ExpectedTensor(name)
        else:
            values[name] = b""
    if values:
        load(
            values,
            storage_reader=reader,
            planner=DefaultLoadPlanner(flatten_state_dict=False, flatten_sharded_tensors=False),
            no_dist=True,
        )
    return unflatten_state_dict(tensors | values, paths)
