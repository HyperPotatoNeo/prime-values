"""Bounded, durable owner artifacts; these helpers provide no filesystem consensus."""

import concurrent.futures
import contextlib
import contextvars
import errno
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

MAX_JSON_BYTES = 1 << 20
TRANSIENT_STORAGE_ERRNOS = frozenset({errno.ESTALE, errno.EIO, errno.ETIMEDOUT, errno.EAGAIN, errno.EINTR})
_INTEGER_IDENTITIES = (
    "schema_version",
    "controller_term",
    "term",
    "trainer_generation",
    "generation",
    "step",
    "next_step",
    "consumed_step",
    "membership_revision",
)


def transient_storage_error(error):
    return isinstance(error, OSError) and error.errno in TRANSIENT_STORAGE_ERRNOS


def _bound(max_bytes):
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON value")
    return number


def _encode(record, max_bytes):
    _bound(max_bytes)
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")

    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError("JSON object keys must be strings")
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif value is not None and type(value) not in (str, bool, int, float):
            raise ValueError("Expected JSON-compatible values")

    check(record)
    data = (
        json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    if len(data) > max_bytes:
        raise ValueError("JSON object exceeds max_bytes")
    return data


def _read_bytes(path, max_bytes):
    _bound(max_bytes)
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Artifact must be a regular file")
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Artifact exceeds max_bytes")
    return data


def _read_fresh_bytes(path, max_bytes):
    try:
        return _read_bytes(path, max_bytes)
    except FileNotFoundError:
        # Same missing-path refresh as the existing batch transport, without
        # importing logging/training dependencies into the stdlib client.
        def refresh_parent(child):
            parent = child.parent
            if parent == child:
                return
            try:
                os.listdir(parent)
            except FileNotFoundError:
                refresh_parent(parent)
                os.listdir(parent)

        refresh_parent(Path(path))
        return _read_bytes(path, max_bytes)


def read_json(path, max_bytes=MAX_JSON_BYTES):
    """Read one finite JSON object, rejecting truncation, duplicates and oversize.

    On NFSv3, a file opened before another client renames a replacement over its
    name can fail with ESTALE. One ESTALE is answered by one reopen by name on a
    new descriptor, which may see the replacement or still the previous complete
    record. A reopen that finds no file is inconclusive and raises the original
    ESTALE; any other failure of the reopen propagates as itself.
    """
    try:
        data = _read_fresh_bytes(path, max_bytes)
    except OSError as stale:
        if stale.errno != errno.ESTALE:
            raise
        try:
            data = _read_bytes(path, max_bytes)
        except FileNotFoundError:
            raise stale from None
    return decode_json(data, max_bytes=max_bytes)


def read_verified_json(path, expected_sha256, max_bytes=MAX_JSON_BYTES):
    """Decode exactly the bounded bytes authenticated by an immutable reference."""
    data = _read_fresh_bytes(path, max_bytes)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"JSON content digest mismatch: {path}")
    return decode_json(data, max_bytes=max_bytes)


def decode_json(data, max_bytes=MAX_JSON_BYTES):
    """Decode bounded bytes/text using the same strict object rules as read_json."""
    _bound(max_bytes)
    if isinstance(data, str):
        data = data.encode("utf-8")
    if not isinstance(data, bytes) or len(data) > max_bytes:
        raise ValueError("Expected JSON bytes/text within max_bytes")
    record = json.loads(data, object_pairs_hook=_object, parse_constant=_invalid_constant, parse_float=_finite_float)
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    return record


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _mkdirs(path):
    missing = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True)
        fsync_directory(directory.parent)


def check_existing_json(path, record, *, max_bytes=MAX_JSON_BYTES):
    """Check the immutable writer's exact bytes without claiming an absent name."""
    expected = _encode(record, max_bytes)
    try:
        data = _read_fresh_bytes(path, max_bytes)
    except FileNotFoundError:
        return
    if data != expected:
        raise FileExistsError(f"Conflicting immutable artifact: {path}")


def atomic_json(path, record, immutable=False, *, max_bytes=MAX_JSON_BYTES):
    """Publish bounded canonical JSON through the binary artifact primitive."""
    atomic_bytes(path, _encode(record, max_bytes), immutable, max_bytes=max_bytes)


def atomic_bytes(path, data, immutable=False, *, max_bytes):
    """Fsync a private file, publish atomically, then fsync its parent directory.

    Immutable publication uses a no-overwrite hard link. Equal retries succeed;
    conflicting content raises FileExistsError. Publication can have succeeded if
    a later fsync raises: callers reconcile/retry rather than assume no write.
    """
    if type(immutable) is not bool:
        raise ValueError("immutable must be a boolean")
    _bound(max_bytes)
    if not isinstance(data, bytes) or len(data) > max_bytes:
        raise ValueError("Expected bytes within max_bytes")
    path = Path(path)
    _mkdirs(path.parent)
    if path.is_symlink():
        raise ValueError("Refusing a symlink artifact destination")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.is_symlink() or _read_bytes(path, max_bytes) != data:
                    raise FileExistsError(f"Conflicting immutable artifact: {path}") from None
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
        else:
            os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    fsync_directory(path.parent)


def validate_record(record, *, required=(), integer_fields=(), max_bytes=MAX_JSON_BYTES):
    """Validate required owner identities without imposing an algorithm schema.

    Required values are nonempty strings or nonnegative integers. Numeric fields
    explicitly named by the caller (and common execution counters) reject bools.
    The complete record must fit the caller's JSON-artifact bound.
    """
    _encode(record, max_bytes)
    for field in required:
        if field not in record:
            raise ValueError(f"Missing required identity: {field}")
        value = record[field]
        if not ((isinstance(value, str) and value.strip()) or (type(value) is int and value >= 0)):
            raise ValueError(f"Invalid required identity: {field}")
    for field in set(integer_fields) | set(_INTEGER_IDENTITIES):
        if field in record and (type(record[field]) is not int or record[field] < 0):
            raise ValueError(f"Invalid integer identity: {field}")
    return record


class ArtifactCtimeChanged(BlockingIOError):
    """No stable digest was available, as when a reader links or unlinks its pin."""


def check_hash_snapshot(before, after, current):
    if (before.st_dev, before.st_ino) != (current.st_dev, current.st_ino):
        raise ValueError("Artifact path changed while hashing")
    for info in (after, current):
        if (info.st_mode, info.st_size, info.st_mtime_ns) != (before.st_mode, before.st_size, before.st_mtime_ns):
            raise ValueError("Artifact changed while hashing")
    if before.st_ctime_ns != after.st_ctime_ns or before.st_ctime_ns != current.st_ctime_ns:
        # A pin may appear and disappear in one read, leaving the link count unchanged.
        # A same-size rewrite can also restore mtime. No bytes from this pass may be trusted.
        raise ArtifactCtimeChanged(errno.EAGAIN, "Artifact ctime changed while hashing")


_COLD_ARTIFACT_IO = contextvars.ContextVar("cold_artifact_io", default=False)
_COPY_WINDOW = 8 << 20


@contextlib.contextmanager
def cold_artifact_io():
    """Keep offline, single-pass checkpoint copies and digests out of the data cache."""
    token = _COLD_ARTIFACT_IO.set(True)
    try:
        yield
    finally:
        _COLD_ARTIFACT_IO.reset(token)


def release_read_pages(stream, start, length):
    if _COLD_ARTIFACT_IO.get() and hasattr(os, "posix_fadvise"):
        os.posix_fadvise(stream.fileno(), start, length, os.POSIX_FADV_DONTNEED)


def copy_cold_file(source, target):
    """Copy a private staging file with bounded dirty cache, retaining copy2 metadata."""
    import shutil

    if not _COLD_ARTIFACT_IO.get():
        return shutil.copy2(source, target)
    with source.open("rb", buffering=0) as src, target.open("wb", buffering=0) as dst:
        start = 0
        end = os.fstat(src.fileno()).st_size
        copy_range = getattr(os, "copy_file_range", None)
        while start < end:
            high = min(end, start + 8 * _COPY_WINDOW)
            current = start
            while current < high:
                if copy_range is not None:
                    try:
                        count = copy_range(src.fileno(), dst.fileno(), high - current)
                    except OSError as exc:
                        if exc.errno not in (errno.EXDEV, errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
                            raise
                        count = 0
                    if count:
                        current += count
                        continue
                    # Some filesystems decline server-side copies with a short zero result.
                    copy_range = None
                chunk = src.read(min(_COPY_WINDOW, high - current))
                if not chunk:
                    raise ValueError("Staged artifact was truncated while copying")
                pending = memoryview(chunk)
                while pending:
                    count = dst.write(pending)
                    if not count:
                        raise OSError("Short write staging an artifact")
                    pending = pending[count:]
                current += len(chunk)
            getattr(os, "fdatasync", os.fsync)(dst.fileno())
            release_read_pages(src, start, high - start)
            release_read_pages(dst, start, high - start)
            start = high
    shutil.copystat(source, target)


def _digest_once(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Artifact must be a regular file")
        if _COLD_ARTIFACT_IO.get() and before.st_size > _COPY_WINDOW:
            hasher, start = hashlib.sha256(), 0
            for chunk in iter(lambda: stream.read(_COPY_WINDOW), b""):
                hasher.update(chunk)
                release_read_pages(stream, start, len(chunk))
                start += len(chunk)
            digest = hasher.hexdigest()
        else:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            release_read_pages(stream, 0, before.st_size)
        after = os.fstat(stream.fileno())
        current = os.stat(path, follow_symlinks=False)
    check_hash_snapshot(before, after, current)
    return before.st_size, digest


def _digest(path):
    try:
        return _digest_once(path)
    except ArtifactCtimeChanged:
        return _digest_once(path)  # One complete retry for a blocking reader.


def sha256_file(path):
    return _digest(path)[1]


def _artifact_path(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative:
        raise ValueError("Artifact path must be a safe relative POSIX path")
    pure = PurePosixPath(relative)
    if (
        pure.is_absolute()
        or PureWindowsPath(relative).drive
        or ".." in pure.parts
        or str(pure) != relative
        or relative == "."
    ):
        raise ValueError("Artifact path must be a safe relative POSIX path")
    path = root
    for part in pure.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Artifact paths cannot contain symlinks")
    if not path.resolve(strict=True).is_relative_to(root):
        raise ValueError("Artifact path escapes its root")
    return path


def artifact_digest(root, relative):
    """``(size_bytes, sha256)`` of one safe inventory file, as recorded by ``artifact_manifest``."""
    return _digest(_artifact_path(Path(root).resolve(strict=True), relative))


# Each process starts at most two readers, shared by all of its weight operations.
_WEIGHT_READERS = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="weight-readback")
_MIN_PARALLEL_SHARD = 64 << 20


def _weight_digests(root, sizes):
    if sum(size >= _MIN_PARALLEL_SHARD for size in sizes.values()) < 2 or (
        hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) < 2
    ):
        for name in sizes:
            yield name, artifact_digest(root, name)
        return

    names = sorted(sizes, key=sizes.__getitem__, reverse=True)
    for offset in range(0, len(names), 2):
        pair = names[offset : offset + 2]
        reads = []
        try:
            for name in pair:
                if _COLD_ARTIFACT_IO.get():
                    reads.append(_WEIGHT_READERS.submit(contextvars.copy_context().run, artifact_digest, root, name))
                else:
                    reads.append(_WEIGHT_READERS.submit(artifact_digest, root, name))
        finally:
            # Even a failed second submission must drain the first reader before returning.
            concurrent.futures.wait(reads)
        for name, read in zip(pair, reads, strict=True):
            yield name, read.result()


def _file_version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class WrittenShard:
    """Writer's digest of the bytes handed to safetensors, bound to its freshly installed file."""

    file: os.stat_result
    sha256: str

    def digest_at(self, path):
        current = os.stat(path, follow_symlinks=False)
        if not stat.S_ISREG(current.st_mode) or _file_version(current) != _file_version(self.file):
            raise ValueError(f"Written shard changed before publication: {path}")
        return current.st_size, self.sha256


def weight_manifest(root, files, *, identity, written_shards=None):
    # File sizes select the schedule. The digest uses the checked file descriptor's size.
    root = Path(root)
    sizes = {name: (root / name).stat(follow_symlinks=False).st_size for name in files}
    written_shards = written_shards or {}
    if not written_shards.keys() <= sizes.keys():
        raise ValueError("Written shards are missing from the publication inventory")
    digests = dict(_weight_digests(root, {name: size for name, size in sizes.items() if name not in written_shards}))
    digests.update((name, shard.digest_at(root / name)) for name, shard in written_shards.items())
    return artifact_manifest(root, files, identity=identity, digests=digests)


def verify_weight_manifest(root, manifest):
    """Verify the serving inventory against fresh digests before the engine changes state."""
    entries = {entry["path"]: entry for entry, _ in _manifest_entries(root, manifest, ("run_uid", "attempt_uid"), ())}
    sizes = {name: entry["size_bytes"] for name, entry in entries.items()}
    for name, actual in _weight_digests(root, sizes):
        _check_artifact_digest(entries[name], actual)
    return manifest


_DCP_SHARD = re.compile(r"__([0-9]+)_[0-9]+\.distcp\Z")


def distributed_artifact_inventory(root, *, rank, world_size, keep=lambda path: True, prepare_local_write=None):
    """Collective over the default group: (sorted files, ``artifact_digest`` per file).

    Rank zero lists the files. Each rank hashes the DCP shards it wrote (``__<rank>_*``, warm
    in its page cache) and rank zero hashes everything else, in parallel. The digests are the
    same as a rank-zero ``artifact_manifest`` pass; a failure on any rank fails every rank.
    Optional same-cut work gathers on the calling thread and returns a rank-local writer.
    The file reader is joined before ranks exchange either results or errors.
    """
    root = Path(root)

    def hash_owned(files):
        digests = {}
        for name in files:
            shard = _DCP_SHARD.fullmatch(PurePosixPath(name).name)
            if (int(shard.group(1)) % world_size if shard else 0) == rank:
                digests[name] = artifact_digest(root, name)
        return digests

    def local_io(operation):
        # Only rank-local errors can be exchanged safely on the same group.
        try:
            return operation(), None
        except Exception as error:
            return {}, error

    def readback(files):
        if prepare_local_write is None:
            return local_io(lambda: hash_owned(files))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-readback") as pool:
            try:
                read = pool.submit(hash_owned, files).result
            except RuntimeError:  # Local thread exhaustion still permits a synchronous proof.
                read = lambda: hash_owned(files)
            # A failure in a model collective must escape to the distributed launcher.
            # Joining the reader on exit is safe; issuing a different collective here is not.
            _, error = local_io(prepare_local_write())
            if error is not None:
                return {}, error
            # The writer and its gathered CPU weights are released before this wait.
            return local_io(read)

    if world_size == 1:
        files = sorted(file.relative_to(root).as_posix() for file in root.rglob("*") if file.is_file() and keep(file))
        digests, error = readback(files)
        if error is not None:
            raise error
        return files, digests
    import torch.distributed as dist

    payload = [None]
    if rank == 0:
        try:
            payload[0] = sorted(
                file.relative_to(root).as_posix() for file in root.rglob("*") if file.is_file() and keep(file)
            )
        except Exception as error:
            payload[0] = f"{type(error).__name__}: {str(error)[:1000]}"
    dist.broadcast_object_list(payload, src=0)
    files = payload[0]
    if not isinstance(files, list):
        raise RuntimeError(f"Checkpoint inventory failed: {files}")
    digests, error = readback(files)
    if error is not None:
        error = f"{type(error).__name__}: {str(error)[:1000]}"
    observations = [None] * world_size
    dist.all_gather_object(observations, {"error": error, "digests": digests})
    merged = {}
    for observation in observations:
        if observation["error"] is not None:
            raise RuntimeError(f"Checkpoint inventory failed: {observation['error']}")
        merged.update(observation["digests"])
    if set(merged) != set(files):
        raise RuntimeError("Checkpoint inventory is incomplete")
    return files, merged


def artifact_manifest(
    root, paths, *, identity, required_identity=("run_uid", "attempt_uid"), integer_identity=(), digests=None
):
    """Describe an explicit complete file inventory under an owner-managed root.

    ``digests`` may supply ``artifact_digest`` results that the producer's own ranks already
    computed from these files in parallel; the manifest is identical either way.
    """
    validate_record(identity, required=required_identity, integer_fields=integer_identity)
    identity = json.loads(_encode(identity, MAX_JSON_BYTES))
    if isinstance(paths, (str, bytes)):
        raise ValueError("paths must be a file-path iterable")
    root = Path(root).resolve(strict=True)
    files, seen = [], set()
    encoded_size = len(_encode({"schema_version": 1, "identity": identity, "files": []}, MAX_JSON_BYTES))
    for relative in paths:
        path = _artifact_path(root, relative)
        if relative in seen:
            raise ValueError("Duplicate artifact path")
        seen.add(relative)
        size, digest = _digest(path) if digests is None else digests[relative]
        entry = {"path": relative, "size_bytes": size, "sha256": digest}
        encoded_size += len(_encode(entry, MAX_JSON_BYTES)) - 1 + bool(files)
        if encoded_size > MAX_JSON_BYTES:
            raise ValueError("JSON object exceeds max_bytes")
        files.append(entry)
    if not files:
        raise ValueError("Artifact inventory must not be empty")
    return {"schema_version": 1, "identity": dict(identity), "files": files}


def _check_artifact_digest(entry, actual):
    size, digest = actual
    if entry["size_bytes"] != size or entry["sha256"] != digest:
        raise ValueError(f"Artifact size/hash mismatch: {entry['path']}")


def verify_artifact_manifest(
    root, manifest, *, required_identity=("run_uid", "attempt_uid"), integer_identity=(), digests=None
):
    """Verify every declared byte using local or freshly computed distributed digests."""
    for entry, path in _manifest_entries(root, manifest, required_identity, integer_identity):
        _check_artifact_digest(entry, _digest(path) if digests is None else digests[entry["path"]])
    return manifest


def verify_artifact_inventory(root, manifest, *, required_identity=("run_uid", "attempt_uid")):
    """Exact regular-file set and sizes only. Never an integrity proof by itself.

    Valid only beside separate evidence that these exact files were byte-verified
    against ``manifest`` (the policy reader-pin receipt in ``pool.verify_reader_pin``).
    """
    entries = list(_manifest_entries(root, manifest, required_identity, ()))
    root = Path(root).resolve(strict=True)
    if {file.relative_to(root).as_posix() for file in root.rglob("*") if not file.is_dir()} != {
        entry["path"] for entry, _ in entries
    }:
        raise ValueError("Artifact inventory has missing or extra files")
    for entry, path in entries:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size != entry["size_bytes"]:
            raise ValueError(f"Artifact inventory size/type mismatch: {entry['path']}")
    return manifest


def _manifest_entries(root, manifest, required_identity, integer_identity):
    _encode(manifest, MAX_JSON_BYTES)
    if (
        set(manifest) != {"schema_version", "identity", "files"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
    ):
        raise ValueError("Unsupported artifact manifest schema")
    validate_record(manifest["identity"], required=required_identity, integer_fields=integer_identity)
    files = manifest["files"]
    if not isinstance(files, list) or not files:
        raise ValueError("Artifact inventory must not be empty")
    root = Path(root).resolve(strict=True)
    seen = set()
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "size_bytes", "sha256"}:
            raise ValueError("Invalid artifact manifest entry")
        path = _artifact_path(root, entry["path"])
        if entry["path"] in seen:
            raise ValueError("Duplicate artifact path")
        seen.add(entry["path"])
        if type(entry["size_bytes"]) is not int or entry["size_bytes"] < 0:
            raise ValueError("Invalid artifact size")
        if not isinstance(entry["sha256"], str):
            raise ValueError("Invalid artifact hash")
        yield entry, path
