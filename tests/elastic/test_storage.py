"""CPU-only durability and ownership-artifact tests; run with Python 3.12 unittest."""

import copy
import errno
import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

COMPONENT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(COMPONENT / "src"))

from prime_rl.utils.elastic_execution import storage


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_read_rejects_partial_nonobject_duplicate_and_nonfinite_json(self):
        target = self.root / "receipt.json"
        for data in (b'{"run_uid":', b"[]", b'{"run_uid":"a","run_uid":"b"}', b'{"loss":NaN}', b'{"loss":1e999}'):
            with self.subTest(data=data):
                target.write_bytes(data)
                with self.assertRaises(ValueError):
                    storage.read_json(target)
        target.write_text('{"run_uid":"a"}')
        with self.assertRaises(ValueError):
            storage.read_json(target, max_bytes=8)
        for invalid in (True, 0, -1):
            with self.subTest(bound=invalid), self.assertRaises(ValueError):
                storage.read_json(target, max_bytes=invalid)

    def test_blocking_reader_retries_one_unstable_snapshot(self):
        target, pin = self.root / "weights", self.root / "pin"
        target.write_bytes(b"unaltered")
        manifest = storage.artifact_manifest(self.root, ["weights"], identity={"run_uid": "r", "attempt_uid": "a"})
        original = storage.hashlib.file_digest
        for action in ("link", "rewrite", "repeat"):
            with self.subTest(action=action):
                target.write_bytes(b"unaltered")
                reads = 0

                def after_read(stream, algorithm):
                    nonlocal reads
                    reads += 1
                    digest = original(stream, algorithm)
                    if action == "repeat" or reads == 1:
                        before = os.fstat(stream.fileno())
                        if action == "rewrite":
                            target.write_bytes(b"corrupted")
                            os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
                        # Linux may timestamp multiple operations within one filesystem tick
                        # identically. Exercise a visible ctime transition with net zero links.
                        deadline = time.monotonic() + 3
                        while True:
                            os.link(target, pin)
                            pin.unlink()
                            if target.stat().st_ctime_ns != before.st_ctime_ns:
                                break
                            self.assertLess(time.monotonic(), deadline, "filesystem ctime did not advance")
                            time.sleep(0.01)
                    return digest

                with patch.object(storage.hashlib, "file_digest", after_read):
                    if action == "link":
                        storage.verify_weight_manifest(self.root, manifest)
                    elif action == "rewrite":
                        with self.assertRaisesRegex(ValueError, "mismatch"):
                            storage.verify_weight_manifest(self.root, manifest)
                    else:
                        with self.assertRaises(storage.ArtifactCtimeChanged) as unstable:
                            storage.verify_weight_manifest(self.root, manifest)
                        assert storage.transient_storage_error(unstable.exception)
                assert reads == 2
                if action == "rewrite":
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        storage.verify_weight_manifest(self.root, manifest)

    def test_pinned_json_reads_and_decodes_one_snapshot(self):
        target = self.root / "receipt.json"
        storage.atomic_json(target, {"step": 1})
        digest = storage.sha256_file(target)
        with patch.object(storage, "_read_fresh_bytes", wraps=storage._read_fresh_bytes) as reads:
            assert storage.read_verified_json(target, digest) == {"step": 1}
            reads.assert_called_once()
        storage.atomic_json(target, {"step": 2})
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            storage.read_verified_json(target, digest)

    def test_mutable_replace_and_immutable_retries_preserve_complete_records(self):
        target = self.root / "new" / "receipt.json"
        storage.atomic_json(target, {"run_uid": "a", "step": 1})
        storage.atomic_json(target, {"step": 2, "run_uid": "a"})
        storage.atomic_json(target, {"run_uid": "a", "step": 2}, immutable=True)
        assert storage.read_json(target) == {"run_uid": "a", "step": 2}
        with self.assertRaises(FileExistsError):
            storage.atomic_json(target, {"run_uid": "a", "step": 3}, immutable=True)
        assert storage.read_json(target) == {"run_uid": "a", "step": 2}
        assert list(target.parent.iterdir()) == [target]

    def test_immutable_comparison_does_not_equate_bool_and_integer(self):
        target = self.root / "receipt.json"
        storage.atomic_json(target, {"generation": 1}, immutable=True)
        with self.assertRaises(FileExistsError):
            storage.atomic_json(target, {"generation": True}, immutable=True)
        assert storage.read_json(target) == {"generation": 1}

    def test_missing_metadata_refreshes_nested_negative_cache_without_slowing_existing_reads(self):
        target = self.root / "new-parent" / "status.json"
        storage.atomic_json(target, {"step": 1})
        original_read, original_list = storage._read_bytes, storage.os.listdir
        reads, listings = [], []

        def read(path, bound):
            reads.append(str(path))
            if len(reads) == 1:
                raise FileNotFoundError(path)
            return original_read(path, bound)

        def listing(path):
            listings.append(Path(path))
            if len(listings) == 1:
                raise FileNotFoundError(path)
            return original_list(path)

        with (
            patch.object(storage, "_read_bytes", side_effect=read),
            patch.object(storage.os, "listdir", side_effect=listing),
        ):
            assert storage.read_json(target) == {"step": 1}
        assert self.root in listings
        reads.clear()
        with patch.object(storage, "_read_bytes", side_effect=read), self.assertRaises(FileExistsError):
            storage.check_existing_json(target, {"step": 2})
        with patch.object(storage.os, "listdir", side_effect=AssertionError("existing file should use fast path")):
            assert storage.read_json(target) == {"step": 1}

    def test_stale_handle_after_another_hosts_replace_reopens_the_name_once(self):
        target = self.root / "status.json"
        replacement = self.root / "new-status.json"
        storage.atomic_json(target, {"step": 1})
        storage.atomic_json(replacement, {"step": 2})
        expected_inodes = [target.stat().st_ino, replacement.stat().st_ino]
        fstat, opened = os.fstat, []

        def stale_on_old_descriptor(fd):
            stat_result = fstat(fd)
            opened.append(stat_result.st_ino)
            if len(opened) == 1:
                os.replace(replacement, target)
                raise OSError(errno.ESTALE, "Stale file handle")
            return stat_result

        with patch.object(storage.os, "fstat", side_effect=stale_on_old_descriptor):
            assert storage.read_json(target) == {"step": 2}
        assert opened == expected_inodes

    def test_failed_stale_reopen_is_not_evidence_of_absence(self):
        target = self.root / "status.json"
        storage.atomic_json(target, {"step": 1})
        stale = OSError(errno.ESTALE, "Stale file handle")
        again = OSError(errno.ESTALE, "Stale file handle")
        missing = FileNotFoundError(errno.ENOENT, "No such file")
        denied = PermissionError(errno.EACCES, "Permission denied")
        # A missing name on the reopen is inconclusive: the caller sees the original ESTALE.
        for reopen, raised in ((again, again), (missing, stale), (denied, denied)):
            with self.subTest(reopen=reopen):
                with patch.object(storage, "_read_bytes", side_effect=[stale, reopen]) as reads:
                    with self.assertRaises(OSError) as failure:
                        storage.read_json(target)
                assert failure.exception is raised and reads.call_count == 2
        for first in (denied, OSError(errno.EIO, "I/O error")):
            with self.subTest(first=first), patch.object(storage, "_read_bytes", side_effect=first) as reads:
                with self.assertRaises(OSError) as failure:
                    storage.read_json(target)
                assert failure.exception is first and reads.call_count == 1

    def test_stale_reopen_keeps_validation_and_leaves_hash_bound_reads_alone(self):
        target = self.root / "status.json"
        storage.atomic_json(target, {"step": 1})
        digest = storage.sha256_file(target)
        stale = OSError(errno.ESTALE, "Stale file handle")
        for data, bound in ((b'{"step":', 64), (b'{"step":1,"step":2}', 64), (b'{"step":1}', 4)):
            with self.subTest(data=data), patch.object(storage, "_read_bytes", side_effect=[stale, data]):
                with self.assertRaises(ValueError):
                    storage.read_json(target, max_bytes=bound)
        pinned = (
            lambda: storage.read_verified_json(target, digest),
            lambda: storage.check_existing_json(target, {"step": 1}),
        )
        for read in pinned:
            with patch.object(storage, "_read_bytes", side_effect=[stale]) as reads:
                with self.assertRaises(OSError) as failure:
                    read()
            assert failure.exception is stale and reads.call_count == 1

    def test_binary_payload_uses_explicit_bound_and_survives_failed_publish(self):
        target = self.root / "batch.bin"
        payload = b"\x00\xff" + b"x" * (1 << 20)
        storage.atomic_bytes(target, payload, immutable=True, max_bytes=len(payload))
        storage.atomic_bytes(target, payload, immutable=True, max_bytes=len(payload))
        with self.assertRaises(FileExistsError):
            storage.atomic_bytes(target, b"different", immutable=True, max_bytes=len(payload))
        with patch.object(storage.os, "replace", side_effect=OSError("before binary publication")):
            with self.assertRaises(OSError):
                storage.atomic_bytes(target, b"partial replacement", max_bytes=64)
        with self.assertRaises(ValueError):
            storage.atomic_bytes(target, payload, max_bytes=1024)
        assert target.read_bytes() == payload
        assert list(self.root.iterdir()) == [target]

    def test_failed_save_or_replace_keeps_prior_record_and_cleans_private_file(self):
        target = self.root / "receipt.json"
        storage.atomic_json(target, {"step": 1})
        for operation in ("fsync", "replace"):
            with self.subTest(operation=operation):
                with patch.object(storage.os, operation, side_effect=OSError("injected failure")):
                    with self.assertRaises(OSError):
                        storage.atomic_json(target, {"step": 2})
                assert storage.read_json(target) == {"step": 1}
                assert list(self.root.iterdir()) == [target]

    def test_parent_fsync_failure_is_reconciled_as_a_published_record(self):
        target = self.root / "receipt.json"
        with patch.object(storage, "fsync_directory", side_effect=OSError("directory fsync failed")):
            with self.assertRaises(OSError):
                storage.atomic_json(target, {"step": 2}, immutable=True)
        assert storage.read_json(target) == {"step": 2}
        storage.atomic_json(target, {"step": 2}, immutable=True)
        assert list(self.root.iterdir()) == [target]

    def test_process_death_before_publication_leaves_old_record_readable(self):
        target = self.root / "receipt.json"
        storage.atomic_json(target, {"step": 1})
        script = "\n".join(
            (
                "import os, sys",
                f"sys.path.insert(0, {str(COMPONENT / 'src')!r})",
                "from prime_rl.utils.elastic_execution import storage",
                "storage.os.replace = lambda *args: os._exit(7)",
                f"storage.atomic_json({str(target)!r}, {{'step': 2}})",
            )
        )
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, timeout=10)
        assert result.returncode == 7
        assert storage.read_json(target) == {"step": 1}
        storage.atomic_json(target, {"step": 3})
        assert storage.read_json(target) == {"step": 3}

    def test_simultaneous_immutable_publications_cannot_overwrite_winner(self):
        target = self.root / "receipt.json"

        def publish(record):
            try:
                storage.atomic_json(target, record, immutable=True)
                return "published"
            except FileExistsError:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(publish, ({"owner": "a"}, {"owner": "b"})))
        assert sorted(results) == ["conflict", "published"]
        assert storage.read_json(target) in ({"owner": "a"}, {"owner": "b"})
        assert list(self.root.iterdir()) == [target]

    def test_oversize_invalid_or_symlink_write_does_not_change_prior_artifact(self):
        target = self.root / "receipt.json"
        storage.atomic_json(target, {"step": 1})
        for record in ({"data": "x" * 64}, {"data": float("inf")}, {1: "ambiguous key"}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                storage.atomic_json(target, record, max_bytes=32)
        assert storage.read_json(target) == {"step": 1}
        link = self.root / "link.json"
        link.symlink_to(target)
        with self.assertRaises(ValueError):
            storage.atomic_json(link, {"step": 2})
        assert storage.read_json(target) == {"step": 1}

    def test_required_and_numeric_identities_reject_missing_empty_negative_or_bool(self):
        valid = {"run_uid": "run-a", "attempt_uid": "attempt-a", "generation": 0, "custom_counter": 2}
        actual = storage.validate_record(valid, required=("run_uid", "attempt_uid"), integer_fields=("custom_counter",))
        assert actual == valid
        for record in ({}, {"owner": " "}, {"owner": True}, {"owner": -1}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                storage.validate_record(record, required=("owner",))
        for record in ({"generation": True}, {"custom_counter": True}, {"custom_counter": -1}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                storage.validate_record(record, integer_fields=("custom_counter",))

    def test_manifest_verifies_known_hash_and_rejects_mutated_or_missing_source(self):
        (self.root / "weights").mkdir()
        source = self.root / "weights" / "model.bin"
        source.write_bytes(b"abc")
        manifest = storage.artifact_manifest(
            self.root, ["weights/model.bin"], identity={"run_uid": "run-a", "attempt_uid": "attempt-a", "generation": 2}
        )
        assert manifest == {
            "schema_version": 1,
            "identity": {"run_uid": "run-a", "attempt_uid": "attempt-a", "generation": 2},
            "files": [
                {
                    "path": "weights/model.bin",
                    "size_bytes": 3,
                    "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                }
            ],
        }
        assert storage.verify_artifact_manifest(self.root, manifest) == manifest
        assert storage.sha256_file(source) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        source.write_bytes(b"abd")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            storage.verify_artifact_manifest(self.root, manifest)
        source.unlink()
        with self.assertRaises(FileNotFoundError):
            storage.verify_artifact_manifest(self.root, manifest)

    def test_manifest_rejects_traversal_aliases_and_symlinks(self):
        source = self.root / "model.bin"
        source.write_bytes(b"abc")
        identity = {"run_uid": "run-a", "attempt_uid": "attempt-a"}
        for name in ("../model.bin", str(source), ".", "a/../model.bin", "./model.bin", "a//b", "C:/model.bin", "a\\b"):
            with self.subTest(path=name), self.assertRaises(ValueError):
                storage.artifact_manifest(self.root, [name], identity=identity)
        (self.root / "alias.bin").symlink_to(source)
        with self.assertRaisesRegex(ValueError, "symlink"):
            storage.artifact_manifest(self.root, ["alias.bin"], identity=identity)
        (self.root / "subdirectory").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            storage.artifact_manifest(self.root, ["subdirectory/model.bin"], identity=identity)

    def test_each_verification_hashes_bytes_and_rechecks_manifest_identity(self):
        source = self.root / "model.bin"
        source.write_bytes(b"abc")
        manifest = storage.artifact_manifest(self.root, ["model.bin"], identity={"run_uid": "run", "attempt_uid": "a"})
        with patch.object(storage, "_digest", wraps=storage._digest) as digest:
            storage.verify_artifact_manifest(self.root, manifest)
            storage.verify_artifact_manifest(self.root, manifest)
            assert digest.call_count == 2
            with self.assertRaises(ValueError):
                storage.verify_artifact_manifest(self.root, manifest, required_identity=("missing",))
            invalid = copy.deepcopy(manifest)
            invalid["schema_version"] = True
            with self.assertRaises(ValueError):
                storage.verify_artifact_manifest(self.root, invalid)
            invalid = copy.deepcopy(manifest)
            invalid["files"][0]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                storage.verify_artifact_manifest(self.root, invalid)

    def test_corruption_cannot_hide_behind_restored_mtime(self):
        source = self.root / "model.bin"
        source.write_bytes(b"abc")
        manifest = storage.artifact_manifest(self.root, ["model.bin"], identity={"run_uid": "run", "attempt_uid": "a"})
        storage.verify_artifact_manifest(self.root, manifest)
        before = source.stat()
        source.write_bytes(b"abd")
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert source.stat().st_mtime_ns == before.st_mtime_ns
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            storage.verify_artifact_manifest(self.root, manifest)

    def test_path_replacement_symlink_and_missing_file_require_fresh_verification(self):
        source = self.root / "model.bin"
        source.write_bytes(b"abc")
        manifest = storage.artifact_manifest(self.root, ["model.bin"], identity={"run_uid": "run", "attempt_uid": "a"})
        storage.verify_artifact_manifest(self.root, manifest)
        replacement = self.root / "replacement"
        replacement.write_bytes(b"abc")
        replacement.replace(source)
        with patch.object(storage, "_digest", wraps=storage._digest) as digest:
            storage.verify_artifact_manifest(self.root, manifest)
            assert digest.call_count == 1
        source.unlink()
        with self.assertRaises(FileNotFoundError):
            storage.verify_artifact_manifest(self.root, manifest)
        outside = self.root / "target"
        outside.write_bytes(b"abc")
        source.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            storage.verify_artifact_manifest(self.root, manifest)

    def test_hashing_rejects_source_replacement_before_verification_finishes(self):
        source = self.root / "model.bin"
        source.write_bytes(b"abc")
        real_digest = storage.hashlib.file_digest

        def replace_during_hash(stream, algorithm):
            digest = real_digest(stream, algorithm)
            replacement = self.root / "replacement.bin"
            replacement.write_bytes(b"abd")
            replacement.replace(source)
            return digest

        with patch.object(storage.hashlib, "file_digest", side_effect=replace_during_hash):
            with self.assertRaisesRegex(ValueError, "changed while hashing"):
                storage.sha256_file(source)

    def test_manifest_rejects_duplicate_partial_inventory_and_boolean_counters(self):
        (self.root / "model.bin").write_bytes(b"abc")
        identity = {"run_uid": "run-a", "attempt_uid": "attempt-a"}
        manifest = storage.artifact_manifest(self.root, ["model.bin"], identity=identity)
        invalid = []
        for value in (True, 2):
            bad = copy.deepcopy(manifest)
            bad["schema_version"] = value
            invalid.append(bad)
        bad = copy.deepcopy(manifest)
        bad["files"][0]["size_bytes"] = True
        invalid.append(bad)
        bad = copy.deepcopy(manifest)
        bad["files"].append(dict(bad["files"][0]))
        invalid.append(bad)
        bad = copy.deepcopy(manifest)
        del bad["files"][0]["sha256"]
        invalid.append(bad)
        bad = copy.deepcopy(manifest)
        bad["identity"]["generation"] = True
        invalid.append(bad)
        for bad in invalid:
            with self.subTest(manifest=bad), self.assertRaises(ValueError):
                storage.verify_artifact_manifest(self.root, bad)
        with self.assertRaises(ValueError):
            storage.artifact_manifest(self.root, [], identity=identity)
        with self.assertRaises(ValueError):
            storage.artifact_manifest(self.root, ["model.bin", "model.bin"], identity=identity)


if __name__ == "__main__":
    unittest.main()
