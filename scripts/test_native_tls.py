"""Portable offline checks for the provisional native-source packaging contract."""

from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from email.message import Message
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "internal/native_tls"


def load(name, root=ROOT):
    spec = importlib.util.spec_from_file_location("native_tls_" + name, root / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load("prepare")
verify = load("verify")


class NativeTLSProfileTests(unittest.TestCase):
    def test_all_source_files_and_build_requirements_are_hash_bound(self):
        prepare.verify_sources()

    def test_source_patch_is_hash_bound(self):
        data = json.loads((ROOT / "sources.json").read_text())
        self.assertEqual(prepare.digest(ROOT / "source.patch"), data["source_patch_sha256"])

    def test_seven_day_build_tool_cooldown(self):
        prepare.check_cooldown(dt.datetime(2026, 11, 10, tzinfo=dt.timezone.utc))
        with self.assertRaisesRegex(RuntimeError, "seven-day"):
            prepare.check_cooldown(dt.datetime(2026, 10, 30, tzinfo=dt.timezone.utc))

    def test_static_metadata_and_genuine_dependencies(self):
        expected = {
            "openai-harmony": ("0.0.8", ["pydantic>=2.11.7"]),
            "outlines-core": ("0.2.14", []),
            "tensorboard-data-server": ("0.7.2", []),
        }
        for name, (version, dependencies) in expected.items():
            project = tomllib.loads((ROOT / name / "pyproject.toml").read_text())["project"]
            self.assertEqual(project["version"], version + "+proximax.tls1")
            self.assertNotIn("version", project.get("dynamic", []))
            self.assertEqual(project.get("dependencies", []), dependencies)
            self.assertFalse((ROOT / name / "PKG-INFO").exists())
            cargo = tomllib.loads((ROOT / name / "Cargo.toml").read_text())
            self.assertEqual(cargo["package"]["version"], project["version"])
        harmony = tomllib.loads((ROOT / "openai-harmony/pyproject.toml").read_text())
        self.assertEqual(harmony["project"]["optional-dependencies"], {"demo": ["uvicorn", "fastapi"]})
        outlines = tomllib.loads((ROOT / "outlines-core/pyproject.toml").read_text())
        self.assertEqual(len(outlines["project"]["optional-dependencies"]["test"]), 15)

    def test_lock_uses_only_local_sources(self):
        project = tomllib.loads((ROOT.parents[1] / "pyproject.toml").read_text())
        lock = tomllib.loads((ROOT.parents[1] / "uv.lock").read_text())
        for name in prepare.PACKAGES:
            packages = [p for p in lock["package"] if p["name"] == name]
            self.assertEqual(len(packages), 1)
            self.assertEqual(packages[0]["source"], {"directory": "internal/native_tls/" + name})
            self.assertNotIn("wheels", packages[0])
            self.assertIn(name + "==" + packages[0]["version"], project["project"]["dependencies"])
            self.assertEqual(
                project["tool"]["uv"]["sources"][name], {"path": "internal/native_tls/" + name, "editable": False}
            )
        self.assertEqual(project["tool"]["uv"]["exclude-newer"], "7 days")
        self.assertEqual(lock["options"]["exclude-newer-span"], "P7D")
        self.assertEqual(
            project["tool"]["uv"]["environments"],
            [
                "sys_platform == 'linux' and platform_machine == 'x86_64'",
                "sys_platform == 'linux' and platform_machine == 'aarch64'",
            ],
        )
        self.assertFalse(
            any(p["name"] in prepare.PACKAGES + ("vllm",) for p in project["tool"]["uv"].get("dependency-metadata", []))
        )

    def test_cache_keys_cover_recursive_sources_and_shared_recipe(self):
        for name in prepare.PACKAGES:
            project = tomllib.loads((ROOT / name / "pyproject.toml").read_text())
            files = {x["file"] for x in project["tool"]["uv"]["cache-keys"] if "file" in x}
            self.assertTrue(
                {
                    "**/*",
                    "../sources.json",
                    "../toolchain.json",
                    "../prepare.py",
                    "../verify.py",
                    "../maturin_backend.py",
                }
                <= files
            )
            self.assertIn({"env": "PRIME_NATIVE_TLS_PROFILE"}, project["tool"]["uv"]["cache-keys"])

    def test_modified_added_deleted_sources_fail(self):
        for change in ("modified", "added", "deleted"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "profile"
                shutil.copytree(ROOT, root)
                target = root / "openai-harmony/src/lib.rs"
                if change == "modified":
                    target.write_text(target.read_text() + "\n// mutation\n")
                elif change == "added":
                    (root / "openai-harmony/src/unreviewed.rs").write_text("// mutation\n")
                else:
                    target.unlink()
                with patch.object(prepare, "ROOT", root), self.assertRaisesRegex(RuntimeError, "Source files changed"):
                    prepare.verify_sources()

    def test_profile_changes_invalidate_toolchain_identity(self):
        for name in ("toolchain.json", "sources.json", "prepare.py", "verify.py", "maturin_backend.py"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                for item in ("toolchain.json", "sources.json", "prepare.py", "verify.py", "maturin_backend.py"):
                    shutil.copyfile(ROOT / item, root / item)
                with patch.object(prepare, "ROOT", root):
                    before = prepare.profile_id()
                    (root / name).write_bytes((root / name).read_bytes() + b"\n")
                    self.assertNotEqual(before, prepare.profile_id())

    def test_fetch_covers_unfiltered_frozen_metadata_before_install(self):
        owned = Path("/owned/profile")
        with (
            patch.object(sys, "argv", ["prepare.py", "fetch"]),
            patch.object(prepare, "check_platform"),
            patch.object(prepare, "cache_root", return_value=owned),
            patch.object(prepare, "check_build", return_value=owned) as gate,
            patch.object(prepare, "verify_sources") as verify_sources,
            patch.object(prepare.subprocess, "run") as execute,
        ):
            prepare.main()
        gate.assert_called_once_with()
        verify_sources.assert_called_once_with()
        self.assertEqual(execute.call_count, 6)
        for index, package in enumerate(prepare.PACKAGES):
            manifest = str(ROOT / package / "Cargo.toml")
            fetch = execute.call_args_list[index]
            self.assertEqual(
                fetch.args[0], [str(owned / "rust/bin/cargo"), "fetch", "--locked", "--manifest-path", manifest]
            )
            self.assertEqual(fetch.kwargs["env"]["CARGO_NET_OFFLINE"], "false")
            self.assertTrue(fetch.kwargs["check"])
            metadata = execute.call_args_list[index + len(prepare.PACKAGES)]
            self.assertEqual(
                metadata.args[0],
                [
                    str(owned / "rust/bin/cargo"),
                    "metadata",
                    "--frozen",
                    "--format-version",
                    "1",
                    "--manifest-path",
                    manifest,
                ],
            )
            self.assertEqual(metadata.kwargs["env"]["CARGO_NET_OFFLINE"], "true")
            self.assertTrue(metadata.kwargs["check"])
            self.assertEqual(metadata.kwargs["stdout"], subprocess.DEVNULL)

    def test_frozen_metadata_failure_stops_preparation(self):
        owned = Path("/owned/profile")
        failure = subprocess.CalledProcessError(101, ["cargo", "metadata", "--frozen"])
        with (
            patch.object(sys, "argv", ["prepare.py", "fetch"]),
            patch.object(prepare, "check_platform"),
            patch.object(prepare, "cache_root", return_value=owned),
            patch.object(prepare, "check_build", return_value=owned),
            patch.object(prepare.subprocess, "run", side_effect=[None, None, None, failure]) as execute,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                prepare.main()
        self.assertEqual(execute.call_count, 4)
        self.assertEqual(execute.call_args.args[0][1:3], ["metadata", "--frozen"])

    def test_missing_toolchain_never_downloads(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(prepare.urllib.request, "urlopen") as fetch:
            with self.assertRaisesRegex(RuntimeError, "explicitly run"):
                prepare.verify_tools(Path(temporary))
            fetch.assert_not_called()

    def test_unsupported_platforms_fail_before_tools(self):
        for system, machine, libc, python in [
            ("Darwin", "arm64", ("", ""), "3.12.16"),
            ("Linux", "aarch64", ("glibc", "2.41"), "3.12.16"),
            ("Linux", "x86_64", ("glibc", "2.31"), "3.12.16"),
            ("Linux", "x86_64", ("musl", "1.2.5"), "3.12.16"),
            ("Linux", "x86_64", ("glibc", "2.41"), "3.13.0"),
        ]:
            with (
                self.subTest(system=system, machine=machine, libc=libc, python=python),
                patch.object(prepare.platform, "system", return_value=system),
                patch.object(prepare.platform, "machine", return_value=machine),
                patch.object(prepare.platform, "libc_ver", return_value=libc),
                patch.object(prepare.platform, "python_version", return_value=python),
                patch.object(prepare.subprocess, "check_output") as execute,
            ):
                with self.assertRaises(RuntimeError):
                    prepare.check_platform()
                execute.assert_not_called()

    def test_fail_closed_checks_survive_python_optimization(self):
        code = "import sys; sys.path.insert(0, sys.argv[1]); import prepare; prepare.require(False, 'sentinel')"
        result = subprocess.run([sys.executable, "-O", "-B", "-c", code, str(ROOT)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sentinel", result.stderr)

    def test_build_override_families_are_rejected(self):
        for name in (
            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS",
            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER",
            "CFLAGS",
            "CXXFLAGS",
            "LDFLAGS",
            "CC_x86_64_unknown_linux_gnu",
            "CMAKE",
            "LD_PRELOAD",
            "RUSTC_WRAPPER",
            "CARGO_PROFILE_RELEASE_LTO",
            "AWS_LC_SYS_CFLAGS",
            "PYO3_PYTHON",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "Unsupported build override"):
                prepare.check_build_overrides({name: "unreviewed"})
        prepare.check_build_overrides({"CARGO_BUILD_JOBS": "2", "CARGO_NET_OFFLINE": "true"})

    def test_toolchain_symlinks_are_bound_and_external_links_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "actual").write_text("tool")
            (root / "link").symlink_to("actual")
            self.assertEqual(prepare.installed_files(root)["link"], {"symlink": "actual"})
            (root / "external").symlink_to("/bin/sh")
            with self.assertRaisesRegex(RuntimeError, "External toolchain symlink"):
                prepare.installed_files(root)

    def test_maturin_gate_runs_before_backend_import(self):
        backend = load("maturin_backend")
        with (
            patch.object(backend, "load", return_value=prepare),
            patch.object(backend.Path, "cwd", return_value=ROOT / "openai-harmony"),
            patch.object(prepare, "check_build", side_effect=RuntimeError("profile gate")),
            patch.dict(sys.modules, {"maturin": None}),
        ):
            with self.assertRaisesRegex(RuntimeError, "profile gate"):
                backend.build_wheel("openai-harmony", "/not-used")

    def test_unsupported_exports_and_editable_builds_fail(self):
        for name in prepare.PACKAGES:
            backend = load("backend", ROOT / name)
            for action in (backend.build_sdist, backend.build_editable):
                with self.subTest(package=name, action=action), self.assertRaisesRegex(RuntimeError, "noneditable"):
                    action("/not-used")
            with tempfile.TemporaryDirectory() as temporary:
                target = Path(temporary)
                shutil.copyfile(ROOT / name / "backend.py", target / "backend.py")
                with self.assertRaisesRegex(RuntimeError, "complete native_tls source tree"):
                    load("backend", target)

    def test_exact_wheel_tags_native_member_and_elf_machine(self):
        name = "tensorboard-data-server"
        tag, member = verify.ARTIFACTS[name]
        version = "0.7.2+proximax.tls1"
        info = f"tensorboard_data_server-{version}.dist-info/"
        for mutation in (None, "tag", "machine", "elf_class", "byte_order", "member", "filename"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                elf = bytearray(64)
                elf[:7] = b"\x7fELF\x02\x01\x01"
                elf[18:20] = (183 if mutation == "machine" else 62).to_bytes(2, "little")
                if mutation == "elf_class":
                    elf[4] = 1
                if mutation == "byte_order":
                    elf[5] = 2
                tag_value = "py3-none-any" if mutation == "tag" else tag
                files = {
                    info
                    + "METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nRequires-Python: >=3.7\n".encode(),
                    info + "WHEEL": f"Wheel-Version: 1.0\nGenerator: linux_x86_64\nTag: {tag_value}\n".encode(),
                    ("unrelated.so" if mutation == "member" else member): bytes(elf),
                }
                rows = [
                    [
                        path,
                        "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(),
                        str(len(data)),
                    ]
                    for path, data in files.items()
                ]
                rows.append([info + "RECORD", "", ""])
                stream = io.StringIO()
                csv.writer(stream).writerows(rows)
                files[info + "RECORD"] = stream.getvalue().encode()
                filename = f"tensorboard_data_server-{version}-{tag}.whl" if mutation != "filename" else "wrong.whl"
                wheel = Path(temporary) / filename
                with zipfile.ZipFile(wheel, "w") as archive:
                    for path, data in files.items():
                        archive.writestr(path, data)
                if mutation is None:
                    self.assertEqual(verify.check_wheel(name, wheel), filename)
                else:
                    with self.assertRaises(RuntimeError):
                        verify.check_wheel(name, wheel)

    def test_formatter_exclusions_are_exact_original_python_paths(self):
        manifest = json.loads((ROOT / "sources.json").read_text())
        expected = sorted(
            name + "/" + path
            for name, package in manifest["packages"].items()
            for path in package["original_files"]
            if path.endswith(".py")
        )
        config = tomllib.loads((ROOT / ".ruff.toml").read_text())
        self.assertEqual(config["extend-exclude"], expected)
        self.assertTrue(config["force-exclude"])
        for name in prepare.PACKAGES:
            self.assertNotIn(name + "/backend.py", expected)
        self.assertNotIn("prepare.py", expected)
        self.assertNotIn("verify.py", expected)

    def test_whitespace_exceptions_preserve_only_named_source_bytes(self):
        rules = [
            line for line in (ROOT / ".gitattributes").read_text().splitlines() if line and not line.startswith("#")
        ]
        self.assertEqual(
            rules,
            [
                "openai-harmony/run_checks.sh whitespace=-blank-at-eof",
                "openai-harmony/test-data/test_tool_response_parsing.txt whitespace=-blank-at-eol",
                "source.patch whitespace=-blank-at-eol",
            ],
        )
        originals = json.loads((ROOT / "sources.json").read_text())["packages"]["openai-harmony"]["original_files"]
        for relative in ("run_checks.sh", "test-data/test_tool_response_parsing.txt"):
            self.assertEqual(prepare.digest(ROOT / "openai-harmony" / relative), originals[relative]["sha256"])

    def test_metadata_mismatch_is_rejected(self):
        metadata = Message()
        metadata["Name"] = "tensorboard_data_server"
        metadata["Version"] = "0.7.2+proximax.tls1"
        metadata["Requires-Python"] = ">=3.7"
        verify.check_metadata("tensorboard-data-server", metadata)
        metadata["Requires-Dist"] = "unexpected-package"
        with self.assertRaisesRegex(RuntimeError, "Dependency metadata mismatch"):
            verify.check_metadata("tensorboard-data-server", metadata)


if __name__ == "__main__":
    unittest.main()
