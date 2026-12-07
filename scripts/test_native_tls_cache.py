"""Opt-in uv cache protocol test, using a fake wheel with no native executable.

Run with PRIME_NATIVE_TLS_TEST_UV=/absolute/path/to/uv. This does not test real
compilation or substitute for the required cold Linux source installation.
"""

import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "internal/native_tls"
BACKEND = """import os, pathlib, zipfile

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    with open(os.environ["FIXTURE_BUILD_LOG"], "a") as log:
        log.write("build\\n")
    name = "fixture_native-1.0.0+proximax.test-py3-none-any.whl"
    info = "fixture_native-1.0.0+proximax.test.dist-info/"
    with zipfile.ZipFile(pathlib.Path(wheel_directory) / name, "w") as wheel:
        wheel.writestr(info + "METADATA", "Metadata-Version: 2.1\\nName: fixture-native\\nVersion: 1.0.0+proximax.test\\n")
        wheel.writestr(info + "WHEEL", "Wheel-Version: 1.0\\nGenerator: cache-test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n")
        wheel.writestr(info + "RECORD", "")
    return name
"""


@unittest.skipUnless(
    os.environ.get("PRIME_NATIVE_TLS_TEST_UV"), "Set PRIME_NATIVE_TLS_TEST_UV for the uv protocol check"
)
class NativeTLSCacheProtocolTests(unittest.TestCase):
    def test_changes_rebuild_but_deletion_requires_explicit_manifest_check(self):
        uv = str(Path(os.environ["PRIME_NATIVE_TLS_TEST_UV"]).resolve())
        with tempfile.TemporaryDirectory(prefix="native-tls-cache-test-") as temporary:
            root = Path(temporary)
            native = root / "native"
            (native / "src").mkdir(parents=True)
            (native / "src/lib.rs").write_text("original\n")
            (native / "backend.py").write_text(BACKEND)
            keys = tomllib.loads((ROOT / "openai-harmony/pyproject.toml").read_text())["tool"]["uv"]["cache-keys"]
            for item in keys:
                if "file" in item and item["file"].startswith("../"):
                    (root / item["file"][3:]).write_text("original\n")
            key_toml = ",\n".join(
                "{ " + ", ".join(f"{key} = {json.dumps(value)}" for key, value in item.items()) + " }" for item in keys
            )
            (native / "pyproject.toml").write_text(
                '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
                '[project]\nname = "fixture-native"\nversion = "1.0.0+proximax.test"\n'
                "[tool.uv]\ncache-keys = [\n" + key_toml + "\n]\n"
            )
            (root / "pyproject.toml").write_text(
                '[project]\nname = "fixture-consumer"\nversion = "0"\nrequires-python = ">=3.12,<3.13"\n'
                'dependencies = ["fixture-native==1.0.0+proximax.test"]\n'
                '[tool.uv.sources]\nfixture-native = { path = "native", editable = false }\n'
            )
            log = root / "builds.txt"
            env = dict(
                os.environ,
                UV_CACHE_DIR=str(root / "cache"),
                UV_PROJECT_ENVIRONMENT=str(root / "venv"),
                UV_PYTHON_DOWNLOADS="never",
                UV_PYTHON=sys.executable,
                PYTHONDONTWRITEBYTECODE="1",
                FIXTURE_BUILD_LOG=str(log),
                PRIME_NATIVE_TLS_PROFILE="fixture-profile",
            )

            def run(*args):
                result = subprocess.run([uv, *args, "--offline"], cwd=root, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

            run("lock")
            self.assertFalse(log.exists(), "Static locking unexpectedly built the backend")
            run("sync", "--locked")
            self.assertEqual(log.read_text().count("build"), 1)
            run("sync", "--locked")
            self.assertEqual(log.read_text().count("build"), 1)
            mutations = [
                native / "src/lib.rs",
                native / "src/new.txt",
                root / "sources.json",
                root / "toolchain.json",
                root / "prepare.py",
                root / "verify.py",
                root / "maturin_backend.py",
                native / "backend.py",
            ]
            for count, path in enumerate(mutations, 2):
                path.write_text(path.read_text() + "\n" if path.exists() else "new source\n")
                run("sync", "--locked")
                self.assertEqual(log.read_text().count("build"), count, str(path))
            # uv 0.13.7 does not notice deletion behind a newer timestamp.
            # The real prepare/install path rejects this via verify_sources.
            (native / "src/lib.rs").unlink()
            run("sync", "--locked")
            self.assertEqual(log.read_text().count("build"), len(mutations) + 1)
            env["PRIME_NATIVE_TLS_PROFILE"] = "changed-profile"
            run("sync", "--locked")
            self.assertEqual(log.read_text().count("build"), len(mutations) + 2)
            lock = tomllib.loads((root / "uv.lock").read_text())
            self.assertEqual(
                next(p for p in lock["package"] if p["name"] == "fixture-native")["source"], {"directory": "native"}
            )


if __name__ == "__main__":
    unittest.main()
