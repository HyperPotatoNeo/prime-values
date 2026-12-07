"""Model materialization reads only installed roots and never links cache storage."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from internal.elastic_run import assets
from prime_rl.utils.elastic_execution.storage import read_json, sha256_file, verify_artifact_manifest


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "installed" / "snapshot"
        self.source.mkdir(parents=True)
        self.cache = self.root / "cache" / "blobs"
        self.cache.mkdir(parents=True)
        (self.source / "config.json").write_text('{"model_type":"qwen3"}')
        (self.source / "tokenizer.json").write_text('{"version":"1.0"}')
        (self.cache / "blob").write_bytes(b"pinned model bytes")
        (self.source / "model.safetensors").symlink_to(self.cache / "blob")
        self.site = {
            "model_paths": {"Qwen/Qwen3-4B": str(self.source)},
            "trusted_read_roots": [str(self.root / "installed"), str(self.root / "cache")],
            "limits": {"storage_reserve_bytes": 0},
        }
        self.identity = {"run_uid": "run", "attempt_uid": "A", "term": 1, "generation": 0}
        self.logical = self.root / "logical"

    def materialize(self, name="Qwen/Qwen3-4B", **kwargs):
        return assets.materialize_model(
            name, logical_root=self.logical, site=self.site, identity=kwargs.pop("identity", self.identity), **kwargs
        )

    def test_regular_snapshot_retains_capability_basename_and_exact_identity(self):
        before = sha256_file(self.cache / "blob")
        artifact = self.materialize()
        destination = Path(artifact["path"])
        self.assertTrue(destination.name.startswith("Qwen3-4B-"))
        self.assertFalse((destination / "model.safetensors").is_symlink())
        self.assertNotEqual((destination / "model.safetensors").stat().st_ino, (self.cache / "blob").stat().st_ino)
        manifest = read_json(artifact["manifest_path"])
        self.assertEqual(
            (artifact["base_model"], manifest["identity"]["base_model"]), (str(destination), str(destination))
        )
        self.assertEqual((manifest["identity"]["kind"], manifest["identity"]["step"]), ("base", 0))
        verify_artifact_manifest(destination, manifest)
        self.assertEqual(sha256_file(self.cache / "blob"), before)
        (self.cache / "blob").write_bytes(b"cache mutated after snapshot")
        self.assertEqual((destination / "model.safetensors").read_bytes(), b"pinned model bytes")
        verify_artifact_manifest(destination, manifest)

    def test_identical_payload_reuses_asset_but_attempt_manifests_remain_separate(self):
        first = self.materialize()
        second = self.materialize(identity={**self.identity, "attempt_uid": "B", "term": 2})
        self.assertEqual(first["path"], second["path"])
        self.assertNotEqual(first["manifest_path"], second["manifest_path"])
        self.assertNotEqual(first["sha256"], second["sha256"])
        self.assertEqual(sha256_file(first["manifest_path"]), first["sha256"])
        self.assertEqual(self.materialize()["sha256"], first["sha256"])

    def test_alias_basename_does_not_collide_with_same_content_manifest(self):
        self.site["model_paths"]["teacher/Qwen3-4B-Teacher"] = str(self.source)
        first, teacher = self.materialize(), self.materialize("teacher/Qwen3-4B-Teacher")
        self.assertEqual(first["content_sha256"], teacher["content_sha256"])
        self.assertNotEqual(first["path"], teacher["path"])
        self.assertNotEqual(first["manifest_path"], teacher["manifest_path"])

    def test_untrusted_symlink_and_missing_remote_mapping_reject(self):
        secret = self.root / "outside.txt"
        secret.write_bytes(b"outside trusted roots")
        (self.source / "model.safetensors").unlink()
        (self.source / "model.safetensors").symlink_to(secret)
        with self.assertRaisesRegex(ValueError, "escapes trusted read roots"):
            self.materialize()
        with self.assertRaisesRegex(ValueError, "remote download is not enabled"):
            self.materialize("unavailable/remote-model")
        self.assertEqual(secret.read_bytes(), b"outside trusted roots")
        self.assertFalse((self.logical / "assets").exists())

    def test_changed_source_never_publishes_partial_asset(self):
        original = assets._read_regular
        changed = False

        def copy_then_mutate(path, destination=None):
            nonlocal changed
            result = original(path, destination)
            if destination is not None and not changed:
                changed = True
                (self.cache / "blob").write_bytes(b"changed concurrently")
            return result

        with patch.object(assets, "_read_regular", side_effect=copy_then_mutate):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.materialize()
        self.assertEqual(list((self.logical / "assets").iterdir()), [])

    def test_existing_asset_corruption_is_not_reused(self):
        first = self.materialize()
        (Path(first["path"]) / "model.safetensors").write_bytes(b"damaged materialization")
        with self.assertRaisesRegex(ValueError, "payload differs"):
            self.materialize()
        self.assertEqual((self.cache / "blob").read_bytes(), b"pinned model bytes")

    def test_each_destination_payload_file_is_read_once_per_materialization(self):
        opened, original = [], os.open

        def record(path, *args, **kwargs):
            opened.append(Path(path))
            return original(path, *args, **kwargs)

        for reused in (False, True):  # fresh copy, then reuse of the existing asset
            opened.clear()
            with patch.object(os, "open", side_effect=record):
                artifact = self.materialize()
            destination = Path(artifact["path"])
            reads = sorted(
                path.relative_to(destination).as_posix()
                for path in opened
                if path.is_relative_to(destination) and path.is_file() and path.name != ".asset.json"
            )
            self.assertEqual(reads, ["config.json", "model.safetensors", "tokenizer.json"], f"reused={reused}")
            verify_artifact_manifest(destination, read_json(artifact["manifest_path"]))

    def test_existing_asset_inventory_or_byte_change_is_refused_without_a_manifest(self):
        def moved_aside(path):
            path.rename(path.with_name("moved"))
            path.symlink_to(path.with_name("moved"))

        def same_bytes_symlink(path):
            (self.root / "same").write_bytes(path.read_bytes())
            path.unlink()
            path.symlink_to(self.root / "same")

        changes = {
            "same-size data change": (lambda path: path.write_bytes(b"PINNED MODEL BYTES"), "payload differs"),
            "missing file": (lambda path: path.unlink(), "missing/extra/symlink"),
            "extra file": (lambda path: path.with_name("extra.bin").write_bytes(b"x"), "missing/extra/symlink"),
            "symlink to same bytes": (same_bytes_symlink, "missing/extra/symlink"),
            "symlink plus extra file": (moved_aside, "missing/extra/symlink"),
            "symlinked directory": (
                lambda path: path.with_name("linked").symlink_to(self.cache, target_is_directory=True),
                "missing/extra/symlink",
            ),
            "owner metadata change": (
                lambda path: path.with_name(".asset.json").write_text('{"schema_version":1}'),
                "conflicts with the installed content identity",
            ),
        }
        for index, (label, (change, message)) in enumerate(changes.items()):
            with self.subTest(label):
                self.logical = self.root / f"logical-{index}"
                first = self.materialize()
                self.identity = {**self.identity, "attempt_uid": "B"}
                change(Path(first["path"]) / "model.safetensors")
                with self.assertRaisesRegex(ValueError, message):
                    self.materialize()
                manifests = self.logical / "assets" / ".manifests" / Path(first["path"]).name
                self.assertEqual([path.name for path in manifests.iterdir()], ["A"])
                self.identity = {**self.identity, "attempt_uid": "A"}

    def test_missing_local_weight_bytes_are_precise_preflight_failure(self):
        (self.source / "model.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "lacks local config/weight bytes"):
            self.materialize()
        self.assertFalse((self.logical / "assets").exists())


if __name__ == "__main__":
    unittest.main()
