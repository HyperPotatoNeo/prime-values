"""Content pins distinguish reviewed control repairs from scientific changes."""

import tempfile
import unittest
from pathlib import Path

from internal.elastic_run.source import source_ids, write_manifest
from prime_rl.utils.elastic_execution.storage import read_json, verify_artifact_manifest


class SourceTests(unittest.TestCase):
    def test_control_only_changes_preserve_science_pin_and_unknown_files_do_not(self):
        files = [
            {"path": "src/prime_rl/trainer/loss.py", "size_bytes": 3, "sha256": "a" * 64},
            {"path": "internal/elastic_run/controller.py", "size_bytes": 2, "sha256": "b" * 64},
        ]
        initial = source_ids(files)
        files[1]["sha256"] = "c" * 64
        changed = source_ids(files)
        self.assertEqual(initial["science_source_id"], changed["science_source_id"])
        self.assertNotEqual(initial["control_source_id"], changed["control_source_id"])
        files.append({"path": "custom/new_loss.py", "size_bytes": 1, "sha256": "d" * 64})
        self.assertNotEqual(changed["science_source_id"], source_ids(files)["science_source_id"])
        files[-1]["path"] = "internal/elastic_run_backup/new_loss.py"
        self.assertNotEqual(changed["science_source_id"], source_ids(files)["science_source_id"])

    def test_manifest_verifies_actual_bytes_and_cannot_include_itself_or_rewrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            (root / "trainer.py").write_bytes(b"scientific source")
            output = Path(temporary) / "manifest.json"
            result = write_manifest(root, output, revision="reviewed-revision")
            manifest = read_json(output)
            self.assertEqual(result["identity"]["source_sha256"], source_ids(manifest["files"])["source_sha256"])
            verify_artifact_manifest(root, manifest, required_identity=("source_sha256", "revision"))
            (root / "trainer.py").write_bytes(b"changed source")
            with self.assertRaises(ValueError):
                verify_artifact_manifest(root, manifest, required_identity=("source_sha256", "revision"))
            with self.assertRaises((FileExistsError, ValueError)):
                write_manifest(root, output, revision="same-revision")
            with self.assertRaisesRegex(ValueError, "outside"):
                write_manifest(root, root / "manifest.json", revision="reviewed-revision")

    def test_source_aliases_and_duplicate_or_traversing_inventory_are_rejected(self):
        for name in ("../loss.py", "a/../loss.py", "/loss.py", "a//loss.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                source_ids([{"path": name, "size_bytes": 1, "sha256": "a" * 64}])
        entry = {"path": "loss.py", "size_bytes": 1, "sha256": "a" * 64}
        with self.assertRaises(ValueError):
            source_ids([entry, entry])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            (root / "alias").symlink_to("/tmp")
            with self.assertRaisesRegex(ValueError, "symlinks"):
                write_manifest(root, Path(temporary) / "manifest.json", revision="reviewed")
