"""Check a committed-tree export, including subtree selection and source integrity."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.stage_source import stage


class StageSourceTests(unittest.TestCase):
    def test_standalone_and_nested_snapshots_exclude_local_state(self):
        for relative in ("", "proximax"):
            with self.subTest(component=relative), tempfile.TemporaryDirectory() as directory:
                parent = Path(directory).resolve()
                repo = parent / "repository"
                subprocess.run(["git", "init", "--quiet", repo], check=True)
                component = repo / relative
                component.mkdir(exist_ok=True)
                (component / "pyproject.toml").write_text('[project]\nname = "proximax"\n')
                source = component / "src" / "task.py"
                source.parent.mkdir()
                source.write_text("reviewed = True\n")
                tests = component / "tests" / "elastic"
                tests.mkdir(parents=True)
                (tests / "test_controller.py").write_text("fixture = 1")
                (source.parent / "test_policy.py").write_text("production = True")
                if relative:
                    (repo / "other-project").write_text("unrelated")
                subprocess.run(["git", "-C", repo, "add", "."], check=True)
                revision = subprocess.check_output(["git", "-C", repo, "write-tree"], text=True).strip()
                source.write_text("work_in_progress = True\n")
                (component / "untracked").touch()
                destination = parent / "staged"
                reference = stage(component, revision, destination)
                manifest = json.loads(Path(reference["path"]).read_text())
                self.assertEqual(reference["identity"]["revision"], revision)
                self.assertEqual(
                    [r["path"] for r in manifest["files"]], ["pyproject.toml", "src/task.py", "src/test_policy.py"]
                )
                self.assertEqual((destination / "source/src/task.py").read_text(), "reviewed = True\n")
                full = stage(component, revision, parent / "full", full_source=True)
                full_manifest = json.loads(Path(full["path"]).read_text())
                self.assertEqual(
                    {r["path"] for r in full_manifest["files"]} - {r["path"] for r in manifest["files"]},
                    {"tests/elastic/test_controller.py"},
                )
                self.assertEqual(reference["identity"]["control_source_id"], full["identity"]["control_source_id"])
                self.assertNotEqual(reference["identity"]["science_source_id"], full["identity"]["science_source_id"])
                with self.assertRaises(FileExistsError):
                    stage(component, revision, destination)

                (component / ".gitattributes").write_text("src/task.py export-ignore\n")
                subprocess.run(["git", "-C", repo, "add", "."], check=True)
                missing = subprocess.check_output(["git", "-C", repo, "write-tree"], text=True).strip()
                for complete in (True, False):
                    with self.assertRaisesRegex(ValueError, "tracked project file list"):
                        stage(component, missing, parent / "missing", full_source=complete)
                    self.assertFalse((parent / "missing").exists())
                (component / ".gitattributes").unlink()

                source.unlink()
                source.symlink_to(parent / "unreviewed")
                subprocess.run(["git", "-C", repo, "add", "."], check=True)
                linked = subprocess.check_output(["git", "-C", repo, "write-tree"], text=True).strip()
                with self.assertRaisesRegex(ValueError, "Unsupported Git entry"):
                    stage(component, linked, parent / "rejected")
                self.assertFalse((parent / "rejected").exists())


if __name__ == "__main__":
    unittest.main()
