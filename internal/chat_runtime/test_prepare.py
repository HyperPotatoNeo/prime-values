"""Portable, stdlib-only contract tests. Never sync or execute the chat program."""

import base64
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("chat_prepare", Path(__file__).with_name("prepare.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_source_inventory(root):
    sources = {}
    for name in (*module.IMPORT_ROOTS, *module.EXTENSION_SOURCE_DIRS):
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        sources[name] = module.source_importables(path)
    (root / "source-files.json").write_text(json.dumps(sources))


@contextmanager
def tilelang_fixture():
    # A real on-disk wheel layout and metadata, with tiny nonexecuted payloads.
    # Only the selected prefix/profile are fixtures; path/content/shadow checks
    # and importlib.metadata parsing are the production implementations.
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        main = root / "main"
        site = main / "lib/python3.12/site-packages"
        tvm = site / "tilelang/3rdparty/tvm/python"
        (tvm / "tvm").mkdir(parents=True)
        (tvm / "tvm/__init__.py").write_text("raise RuntimeError('must not execute')\n")
        (site / "tilelang/__init__.py").write_text("# fixture wheel\n")
        (site / "tilelang/env.py").write_text("# fixture path setup\n")
        info = site / "tilelang-0.1.12.dist-info"
        info.mkdir()
        (info / "METADATA").write_text("Name: tilelang\nVersion: 0.1.12\n")
        source = root / "src"
        source.mkdir()
        write_source_inventory(root)
        binding = {
            "version": "0.1.12",
            "identity_files": {
                name: module.digest(site / name)
                for name in ("tilelang/__init__.py", "tilelang/env.py", "tilelang-0.1.12.dist-info/METADATA")
            },
            "importables_sha256": hashlib.sha256(
                json.dumps(
                    {"tvm/__init__.py": hashlib.sha256(b"raise RuntimeError('must not execute')\n").hexdigest()},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest(),
        }
        data = {"tilelang_pythonpath": binding, "linux_packages": []}
        with (
            patch.object(sys, "prefix", str(main)),
            patch.object(module, "COMPONENT", root),
            patch.object(module, "HERE", root),
            patch.dict(os.environ, {"PYTHONPATH": str(source)}, clear=True),
        ):
            yield root, site, tvm, data


class RuntimeTests(unittest.TestCase):
    def test_reviewed_profile(self):
        data = module.profile()
        self.assertEqual(data["script_sha256"], "dd386caeb804ee5c7d4b1d781de76a255c3bcf9e9040cf7fc45fc2e6b92eec18")
        self.assertEqual(data["uv"], "0.13.6")
        self.assertEqual(data["python"], "3.12.16")
        self.assertIn("certifi", data["linux_packages"])
        self.assertNotIn("exceptiongroup", data["linux_packages"])

    def test_source_metadata_unchanged(self):
        source = (module.HERE / "chat.py").read_text()
        self.assertTrue(source.startswith('# /// script\n# requires-python = ">=3.10"\n'))
        self.assertIn('"mcp==2.0.0"', source)
        self.assertNotIn("[tool.uv]", source)

    def test_environment_is_process_scoped_and_preserves_caches(self):
        original = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/original",
            "HF_HOME": "/models",
            "QUACK_CACHE_DIR": "/owned/quack",
            "WANDB_MODE": "online",
            "WANDB_API_KEY": "fixture-not-a-secret",
        }
        with patch.dict(os.environ, original, clear=True):
            env = module.environment(Path("/owned"), Path("/python"))
            self.assertEqual(dict(os.environ), original)
        self.assertEqual(env["HOME"], "/owned/home")
        self.assertEqual(env["UV_CACHE_DIR"], "/owned/uv-cache")
        self.assertEqual(env["UV_PYTHON"], "/python")
        self.assertEqual(env["UV_EXCLUDE_NEWER"], "7 days")
        self.assertEqual(env["HF_HOME"], "/models")
        self.assertEqual(env["QUACK_CACHE_DIR"], "/owned/quack")
        self.assertEqual(env["WANDB_API_KEY"], original["WANDB_API_KEY"])
        self.assertEqual(env["UV_LOCKED"], "true")
        self.assertEqual(env["UV_NO_BUILD"], "true")
        self.assertEqual(env["UV_PYTHON_DOWNLOADS"], "never")
        self.assertEqual(env["PATH"], "/owned/home/.local/bin:/usr/bin:/bin")

    def test_tools_only_image_variable_is_accepted_and_stripped_without_mutation(self):
        original = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": "/original",
            "HF_HOME": "/models",
            "NCCL_DEBUG": "WARN",
            "WANDB_API_KEY": "fixture-wandb",
            "OPENAI_API_KEY": "fixture-openai",
        }
        with patch.dict(os.environ, original, clear=True):
            expected = module.environment(Path("/owned"), Path("/python"))
        for value in ("/usr/local/bin", "/other/tool-bin", "", "not-a-script-setting"):
            fixture = {**original, "UV_TOOL_BIN_DIR": value}
            with self.subTest(value=value), patch.dict(os.environ, fixture, clear=True):
                self.assertEqual(module.environment(Path("/owned"), Path("/python")), expected)
                self.assertEqual(dict(os.environ), fixture)

    def test_unsafe_overrides_rejected(self):
        for name, value in {
            "UV_ACTIVE": "true",
            "UV_TOOL_DIR": "/unreviewed-tools",
            "UV_LOCKED": "false",
            "UV_NO_SYNC": "false",
            "UV_INSECURE_HOST": "example.org",
            "UV_INDEX_URL": "https://example.org",
            "UV_PYTHON": "/other",
            "UV_EXCLUDE_NEWER": "0 days",
            "UV_CONFIG_FILE": "/config",
            "UV_PROJECT_ENVIRONMENT": "/main",
            "PYTHONHOME": "/other",
            "PYTHONUSERBASE": "/other",
            "LD_PRELOAD": "/other",
            "SSLKEYLOGFILE": "/should-not-be-created",
            "XDG_CACHE_HOME": "/other",
            "VIRTUAL_ENV": "/other",
        }.items():
            with self.subTest(name=name), patch.dict(os.environ, {name: value}, clear=True):
                with self.assertRaises(ValueError):
                    module.environment(Path("/owned"), Path("/python"))

    def test_current_uv_run_environment_supported_without_active_mutation(self):
        with patch.dict(
            os.environ,
            {
                "VIRTUAL_ENV": sys.prefix,
                "UV_RUN_RECURSION_DEPTH": "1",
                "UV_NO_SYNC": "true",
                "UV_PROJECT_ENVIRONMENT": sys.prefix,
            },
            clear=True,
        ):
            env = module.environment(Path("/owned"), Path("/python"))
            self.assertNotIn("VIRTUAL_ENV", env)
            self.assertNotIn("UV_NO_SYNC", env)
            self.assertNotIn("UV_PROJECT_ENVIRONMENT", env)
            self.assertEqual(os.environ["VIRTUAL_ENV"], sys.prefix)

    def test_offline_is_not_claimed_or_overridden_by_preflight(self):
        with patch.dict(os.environ, {"UV_OFFLINE": "true"}, clear=True):
            self.assertEqual(module.environment(Path("/owned"), Path("/python"))["UV_OFFLINE"], "true")

    def test_unknown_or_empty_pythonpath_rejected(self):
        for value in ("", ".", "/unreviewed", str(module.COMPONENT / "src") + ":"):
            with patch.dict(os.environ, {"PYTHONPATH": value}, clear=True):
                with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
                    module.source_python_paths({})

    def test_allowed_pythonpath_cannot_shadow_verified_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "src"
            source.mkdir()
            write_source_inventory(root)
            dist = SimpleNamespace(files=["openai/__init__.py", "typing_extensions.py", "openai-1.dist-info/METADATA"])
            with (
                patch.object(module, "COMPONENT", root),
                patch.object(module, "HERE", root),
                patch.dict(os.environ, {"PYTHONPATH": str(source)}, clear=True),
                patch.object(module.metadata, "distribution", return_value=dist),
            ):
                with patch.object(module, "source_importables", return_value={}):
                    module.check_import_paths({"linux_packages": ["openai"]})
                # Model a filesystem that retains the cached directory timestamp.
                source_stat = source.stat()
                (source / "openai.py").write_text("raise RuntimeError('must not execute')")
                os.utime(source, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
                importlib.invalidate_caches()
                with (
                    patch.object(module, "source_importables", return_value={}),
                    self.assertRaisesRegex(ValueError, "shadows verified dependency openai"),
                ):
                    module.check_import_paths({"linux_packages": ["openai"]})

    def test_allowed_source_contents_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "src"
            source.mkdir()
            write_source_inventory(root)
            with (
                patch.object(module, "COMPONENT", root),
                patch.object(module, "HERE", root),
                patch.dict(os.environ, {"PYTHONPATH": str(source)}, clear=True),
            ):
                module.check_import_paths({"linux_packages": []})
                (source / "ordinary.py").write_text("changed")
                with self.assertRaisesRegex(ValueError, "Reviewed source path changed"):
                    module.check_import_paths({"linux_packages": []})

    def test_relocated_modules_are_bound_via_legacy_import_paths(self):
        for directory in module.EXTENSION_SOURCE_DIRS:
            for change in ("add", "modify", "remove", "symlink"):
                with self.subTest(directory=directory, change=change), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp).resolve()
                    (root / "src").mkdir()
                    original = root / directory / "task.py"
                    original.parent.mkdir(parents=True)
                    original.write_text("original = True")
                    write_source_inventory(root)
                    with (
                        patch.object(module, "COMPONENT", root),
                        patch.object(module, "HERE", root),
                        patch.dict(os.environ, {"PYTHONPATH": str(root / "src")}, clear=True),
                    ):
                        module.check_import_paths({"linux_packages": []})
                        if change == "add":
                            original.with_name("extra.py").touch()
                        elif change == "modify":
                            original.write_text("original = False")
                        elif change == "remove":
                            original.unlink()
                        else:
                            original.with_name("alias.py").symlink_to(original)
                        with self.assertRaisesRegex(
                            ValueError, "Reviewed source path changed|Unreviewed source symlink"
                        ):
                            module.check_import_paths({"linux_packages": []})

    def test_main_tilelang_path_mutation_preserved_and_verified(self):
        with tilelang_fixture() as (root, site, tvm, data), patch.object(sys, "path", sys.path.copy()):
            # TileLang's normal env.py prepends this path to both containers.
            os.environ["PYTHONPATH"] = str(tvm) + os.pathsep + os.environ["PYTHONPATH"]
            sys.path.insert(0, str(tvm))
            original = os.environ["PYTHONPATH"]
            self.assertEqual(module.source_python_paths(data), [tvm, root / "src"])
            module.check_import_paths(data)
            env = module.environment(root / "runtime", Path("/python"))
            self.assertEqual(env["PYTHONPATH"], original)
            self.assertEqual(os.environ["PYTHONPATH"], original)
            self.assertEqual(sys.path[0], str(tvm))

    def test_main_tilelang_path_rejects_other_and_noncanonical_entries(self):
        with tilelang_fixture() as (root, site, tvm, data):
            alias = root / "alias"
            alias.symlink_to(tvm, target_is_directory=True)
            for value in (
                "",
                str(tvm) + os.pathsep,
                str(site),
                str(tvm / ".." / "python"),
                str(tvm) + "/",
                str(alias),
                str(root / "foreign-main/lib/python3.12/site-packages/tilelang/3rdparty/tvm/python"),
            ):
                with self.subTest(value=value), patch.dict(os.environ, {"PYTHONPATH": value}):
                    with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
                        module.check_import_paths(data)

    def test_main_tilelang_path_rejects_changed_missing_extra_and_symlinked_payloads(self):
        for change in ("modified", "removed", "added", "identity", "metadata", "direct-url", "symlink"):
            with self.subTest(change=change), tilelang_fixture() as (root, site, tvm, data):
                os.environ["PYTHONPATH"] = str(tvm)
                payload = tvm / "tvm/__init__.py"
                if change == "modified":
                    payload.write_text("changed")
                elif change == "removed":
                    payload.unlink()
                elif change == "added":
                    (tvm / "injected.py").write_text("raise RuntimeError('must not execute')")
                elif change == "identity":
                    (site / "tilelang/env.py").write_text("changed")
                elif change == "metadata":
                    (site / "tilelang-0.1.12.dist-info/METADATA").write_text("Name: tilelang\nVersion: 9\n")
                elif change == "direct-url":
                    (site / "tilelang-0.1.12.dist-info/direct_url.json").write_text('{"url":"file:///other"}')
                else:
                    (tvm / "linked.py").symlink_to(payload)
                with self.assertRaises(ValueError):
                    module.check_import_paths(data)

    def test_main_tilelang_path_still_checks_source_inventory(self):
        with tilelang_fixture() as (root, site, tvm, data):
            os.environ["PYTHONPATH"] = str(tvm) + os.pathsep + str(root / "src")
            (root / "src/extra.py").write_text("raise RuntimeError('must not execute')")
            with self.assertRaisesRegex(ValueError, "Reviewed source path changed"):
                module.check_import_paths(data)

    def test_main_tilelang_path_cannot_shadow_even_a_bound_dependency(self):
        for name in ("json", "sitecustomize", "openai"):
            with self.subTest(name=name), tilelang_fixture() as (root, site, tvm, data):
                os.environ["PYTHONPATH"] = str(tvm)
                (tvm / (name + ".py")).write_text("raise RuntimeError('must not execute')")
                # Independently exercise the shadow gate even if a future
                # reviewed wheel's bound membership contains a conflicting name.
                data["tilelang_pythonpath"]["importables_sha256"] = hashlib.sha256(
                    json.dumps(module.source_importables(tvm), sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                dist = SimpleNamespace(files=["openai/__init__.py"])
                data["linux_packages"] = ["openai"]
                importlib.invalidate_caches()
                with patch.object(module.metadata, "distribution", return_value=dist):
                    with self.assertRaisesRegex(ValueError, "shadows verified dependency " + name):
                        module.check_import_paths(data)

    def test_extra_prepared_script_file_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            identity = hashlib.sha256(b"program").hexdigest()
            (root / (identity + ".py")).write_text("program")
            (root / (identity + ".py.lock")).write_text("lock")
            data = {"script_sha256": identity, "linux_packages": []}
            module.check_import_paths(data, root)
            temporary = root / (identity + ".py." + "a" * 32 + ".tmp")
            temporary.write_text("program")
            module.check_import_paths(data, root)
            temporary.write_text("partial")
            with self.assertRaisesRegex(ValueError, "Unexpected files"):
                module.check_import_paths(data, root)
            temporary.unlink()
            (root / "openai.py").write_text("shadow")
            with self.assertRaisesRegex(ValueError, "Unexpected files"):
                module.check_import_paths(data, root)

    def test_noncanonical_or_relative_root_rejected(self):
        for path in ["relative", "/tmp/../other"]:
            with self.assertRaises(ValueError):
                module.absolute(path)

    def test_owned_private_root(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve()
            path.chmod(0o700)
            self.assertEqual(module.owned(path), path)
            path.chmod(0o755)
            with self.assertRaises(ValueError):
                module.owned(path)

    def test_uv_hash_checked_before_execution(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(subprocess, "run") as run:
            tool = Path(directory) / "uv"
            tool.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "effective uv"):
                module.tool_check(tool, {"uv_linux_sha256": "0" * 64})
            run.assert_not_called()

    def test_uv_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            tool = Path(directory) / "uv"
            tool.symlink_to(sys.executable)
            with self.assertRaises(ValueError):
                module.tool_check(tool, {})

    def test_tree_snapshot_detects_added_removed_and_changed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "code.py").write_text("original")
            before = module.tree_hashes(root)
            (root / "code.py").write_text("changed")
            self.assertNotEqual(module.tree_hashes(root), before)
            (root / "code.py").write_text("original")
            (root / "extra.so").write_bytes(b"binary")
            self.assertNotEqual(module.tree_hashes(root), before)
            (root / "extra.so").unlink()
            self.assertEqual(module.tree_hashes(root), before)
            (root / "code.py").unlink()
            self.assertNotEqual(module.tree_hashes(root), before)

    def test_external_script_symlinks_fail_but_python_and_internal_links_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            outer = Path(directory).resolve()
            root = outer / "env"
            (root / "bin").mkdir(parents=True)
            (root / "lib").mkdir()
            base = Path(sys.executable).resolve()
            (root / "bin/python").symlink_to(base)
            (root / "lib64").symlink_to("lib", target_is_directory=True)
            module.validate_script_tree(root, base)
            (root / "external").symlink_to(outer, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "External script environment symlink"):
                module.validate_script_tree(root, base)
            (root / "external").unlink()
            (root / "other.py").symlink_to(base)
            with self.assertRaisesRegex(ValueError, "External script environment symlink"):
                module.validate_script_tree(root, base)

    def test_untracked_embedded_keys_fail_complete_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "innocent.txt").write_text("ordinary")
            self.assertEqual(module.scan_tree(root), 1)
            key = next(iter(module.trust.DISTRUSTED_ROOT_KEYS.values()))
            _, start, end = module.trust.der_element(key, 0)
            (root / "untracked-native.so").write_bytes(b"prefix" + key[start:end] + b"suffix")
            with self.assertRaisesRegex(ValueError, "Distrusted embedded"):
                module.scan_tree(root)

    def test_wheel_records_check_actual_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "module.py").write_bytes(b"genuine")
            value = base64.urlsafe_b64encode(hashlib.sha256(b"genuine").digest()).rstrip(b"=").decode()

            class Distribution:
                metadata = {"Name": "fixture"}

                def read_text(self, name):
                    return f"module.py,sha256={value},7\nfixture.dist-info/RECORD,,\n"

                def locate_file(self, name):
                    return root / name

            self.assertEqual(module.distribution_records(Distribution()), {"module.py": value})
            (root / "module.py").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Changed installed payload"):
                module.distribution_records(Distribution())

    def test_missing_lock_and_tampered_profile_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "profile.json").write_text(json.dumps({"schema": 1, "files": {"missing.lock": "0" * 64}}))
            with patch.object(module, "HERE", root), patch.object(module, "COMPONENT", root):
                with self.assertRaises(OSError):
                    module.profile()
                (root / "missing.lock").write_text("tamper")
                with self.assertRaisesRegex(ValueError, "Changed reviewed input"):
                    module.profile()

    def test_inspect_does_not_need_main_grpc_or_native_packages(self):
        source = (module.HERE / "prepare.py").read_text()
        self.assertNotIn("trust.check_runtime()", source)
        self.assertNotIn("_uv_interpreters", source)
        self.assertNotIn("--active", source)

    def test_launch_preserves_command_arguments(self):
        with (
            patch.object(module, "check", return_value=({"status": "passed"}, {"HOME": "/owned"})),
            patch.object(os, "execvpe", side_effect=RuntimeError("exec")) as execute,
        ):
            with self.assertRaisesRegex(RuntimeError, "exec"):
                module.main(["launch", "--root", "/owned", "--", sys.executable, "-m", "orchestrator", "a b"])
            execute.assert_called_once_with(
                sys.executable, [sys.executable, "-m", "orchestrator", "a b"], {"HOME": "/owned"}
            )

    def test_real_direct_exec_retains_selected_main_with_no_sync_controls(self):
        # Mock only the platform/full-file preflight. Actually exec this already
        # installed interpreter, never create/install a new Python environment.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            driver = root / "driver.py"
            child = "import json,os,sys; print(json.dumps(dict(prefix=sys.prefix,args=sys.argv[1:],home=os.environ['HOME'],project=os.environ.get('UV_PROJECT_ENVIRONMENT'),no_sync=os.environ.get('UV_NO_SYNC'))))"
            driver.write_text(
                "import importlib.util,pathlib,sys\n"
                + f"spec=importlib.util.spec_from_file_location('guard', {str(module.HERE / 'prepare.py')!r})\n"
                + "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                + "m.check=lambda root: ({'status':'fixture'},m.environment(root,pathlib.Path(sys._base_executable).resolve()))\n"
                + f"raise SystemExit(m.main(['launch','--root',{str(root)!r},'--',sys.executable,'-c',{child!r},'space argument']))\n"
            )
            env = {k: v for k, v in os.environ.items() if not k.startswith("UV_")}
            env.update(UV_PROJECT_ENVIRONMENT=sys.prefix, UV_NO_SYNC="true", VIRTUAL_ENV=sys.prefix)
            result = subprocess.run(
                [sys.executable, "-B", str(driver)], env=env, text=True, capture_output=True, check=True
            )
            report = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(report["prefix"], sys.prefix)
            self.assertEqual(report["args"], ["space argument"])
            self.assertEqual(report["home"], str(root / "home"))
            self.assertIsNone(report["project"])
            self.assertIsNone(report["no_sync"])

    def test_certificate_and_chat_wrappers_chain_under_inherited_image_environment(self):
        # Execute the documented command chain with a bounded process probe.
        # Only Linux platform/installed-state checks use fixtures.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            child = "import json,os,sys; print(json.dumps(dict(probe=True,prefix=sys.prefix,args=sys.argv[1:],home=os.environ['HOME'],tool_bin=os.environ.get('UV_TOOL_BIN_DIR'),hf=os.environ.get('HF_HOME'),nccl=os.environ.get('NCCL_DEBUG'),credentials_kept=os.environ.get('WANDB_API_KEY')=='fixture-wandb' and os.environ.get('OPENAI_API_KEY')=='fixture-openai')))"
            workload = [sys.executable, "-c", child, "space argument"]

            def command(mode):
                return [
                    sys.executable,
                    str(module.COMPONENT / "scripts/check_certificate_trust.py"),
                    "--",
                    sys.executable,
                    str(module.HERE / "prepare.py"),
                    mode,
                    "--root",
                    str(root / "runtime"),
                    "--",
                    *workload,
                ]

            check_command, launch_command = command("check"), command("launch")
            driver = root / "driver.py"
            driver.write_text(
                "import importlib.util,os,pathlib,sys\n"
                "def load(path,name):\n"
                "    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m\n"
                "trust=load(sys.argv[1],'trust_fixture')\n"
                "trust.check_runtime=lambda: {'status':'fixture'}\n"
                "original_exec=os.execvpe\n"
                "def dispatch(executable,argv,env):\n"
                + f"    if len(argv)>1 and argv[1]=={str(module.HERE / 'prepare.py')!r}:\n"
                "        assert env==dict(os.environ)\n"
                "        guard=load(argv[1],'chat_fixture')\n"
                "        guard.check=lambda root: ({'status':'fixture'},guard.environment(root,pathlib.Path(sys._base_executable).resolve()))\n"
                "        raise SystemExit(guard.main(argv[2:]))\n"
                "    original_exec(executable,argv,env)\n"
                "os.execvpe=dispatch\n"
                "raise SystemExit(trust.main(sys.argv[2:]))\n"
            )
            image_env = dict(
                PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                HOME=str(root / "original-home"),
                UV_TOOL_BIN_DIR="/usr/local/bin",
                HF_HOME="/models",
                NCCL_DEBUG="WARN",
                WANDB_API_KEY="fixture-wandb",
                OPENAI_API_KEY="fixture-openai",
                PYTHONDONTWRITEBYTECODE="1",
            )
            for launch, command in ((False, check_command), (True, launch_command)):
                with self.subTest(launch=launch):
                    result = subprocess.run(
                        [sys.executable, "-B", str(driver), *command[1:]],
                        env=image_env,
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    report = json.loads(result.stdout.splitlines()[-1])
                    self.assertTrue(report["probe"])
                    self.assertEqual(report["prefix"], sys.prefix)
                    self.assertEqual(report["args"], ["space argument"])
                    self.assertEqual(report["home"], str(root / "runtime/home") if launch else image_env["HOME"])
                    self.assertEqual(report["tool_bin"], None if launch else "/usr/local/bin")
                    self.assertEqual(
                        (report["hf"], report["nccl"], report["credentials_kept"]), ("/models", "WARN", True)
                    )
                    rejected = subprocess.run(
                        [sys.executable, "-B", str(driver), *command[1:]],
                        env={**image_env, "UV_ACTIVE": "true"},
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(rejected.returncode, 1)
                    self.assertIn("Unsafe or conflicting override: UV_ACTIVE", rejected.stderr)
                    self.assertNotIn('"probe": true', rejected.stdout)

    def test_nested_uv_launch_rejected_before_preflight(self):
        with patch.object(module, "check") as check:
            self.assertEqual(
                module.main(["launch", "--root", "/owned", "--", "uv", "run", "--locked", "--no-sync", "rl"]), 1
            )
            check.assert_not_called()

    def test_check_command_does_not_change_home(self):
        with (
            patch.dict(os.environ, {"HOME": "/original"}, clear=True),
            patch.object(module, "check", return_value=({"status": "passed"}, {"HOME": "/owned"})),
            patch.object(os, "execvpe", side_effect=RuntimeError("exec")) as execute,
        ):
            with self.assertRaisesRegex(RuntimeError, "exec"):
                module.main(["check", "--root", "/owned", "--", "/python"])
            execute.assert_called_once_with("/python", ["/python"], {"HOME": "/original"})

    def test_prepare_never_reuses_existing_root(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(module, "profile", return_value={}),
            patch.object(module, "platform_check", return_value=Path("/python")),
            patch.object(module, "source_binding"),
            patch.object(module, "check_import_paths"),
            patch.object(subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(ValueError, "new owned root"):
                module.prepare(Path(directory).resolve(), Path("/uv"))
            run.assert_not_called()


class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = module.COMPONENT / "src/prime_rl/utils/chat_runtime.py"
        spec = importlib.util.spec_from_file_location("chat_config", path)
        cls.guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.guard)

    def setUp(self):
        self.verification = patch.object(self.guard, "_verify_prepared_state").start()
        self.addCleanup(patch.stopall)

    def setup_config(self):
        config = SimpleNamespace(address=None)
        agents = {"agent": SimpleNamespace(runtime=SimpleNamespace(type="subprocess"))}
        harnesses = {"agent": SimpleNamespace(id="null", resolved_env={})}
        return config, agents, harnesses, "/owned/home/.cache/verifiers/runtimes/scripts"

    def test_inactive_profile_leaves_other_configs_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            self.guard.validate_prepared_chat_config(None, None, None)
            self.verification.assert_not_called()

    def test_default_local_profile(self):
        env = module.settings(Path("/owned"), Path(sys._base_executable).resolve())
        with patch.dict(os.environ, env, clear=True):
            self.guard.validate_prepared_chat_config(*self.setup_config())
            self.verification.assert_called_once_with("/owned")

    def test_resolved_env_override_rejected(self):
        env = module.settings(Path("/owned"), Path(sys._base_executable).resolve())
        for key in ["HOME", "UV_LOCKED", "UV_ACTIVE", "PATH", "PYTHONPATH", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"]:
            config, agents, harnesses, scripts_dir = self.setup_config()
            harnesses["agent"].resolved_env[key] = "override"
            with self.subTest(key=key), patch.dict(os.environ, env, clear=True):
                with self.assertRaisesRegex(ValueError, "resolved_env override"):
                    self.guard.validate_prepared_chat_config(config, agents, harnesses, scripts_dir)

    def test_nonlocal_and_nonchat_configs_rejected(self):
        env = module.settings(Path("/owned"), Path(sys._base_executable).resolve())
        with patch.dict(os.environ, env, clear=True):
            config, agents, harnesses, scripts_dir = self.setup_config()
            config.address = "tcp://remote:8000"
            with self.assertRaisesRegex(ValueError, "external env-server"):
                self.guard.validate_prepared_chat_config(config, agents, harnesses, scripts_dir)
            config.address = None
            agents["agent"].runtime.type = "prime"
            with self.assertRaisesRegex(ValueError, "local subprocess"):
                self.guard.validate_prepared_chat_config(config, agents, harnesses, scripts_dir)
            agents["agent"].runtime.type = "subprocess"
            harnesses["agent"].id = "bash"
            with self.assertRaisesRegex(ValueError, "only NullHarness"):
                self.guard.validate_prepared_chat_config(config, agents, harnesses, scripts_dir)

    def test_active_profile_checks_real_state_not_only_flags(self):
        env = module.settings(Path("/owned"), Path(sys._base_executable).resolve())
        self.verification.side_effect = ValueError("tampered adjacent lock")
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(ValueError, "tampered adjacent lock"):
                self.guard.validate_prepared_chat_config(*self.setup_config())

    def test_late_home_change_rejected_before_state_probe(self):
        env = module.settings(Path("/owned"), Path(sys._base_executable).resolve())
        config, agents, harnesses, _ = self.setup_config()
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(ValueError, "activated after verifiers imported"):
                self.guard.validate_prepared_chat_config(
                    config, agents, harnesses, "/old/home/.cache/verifiers/runtimes/scripts"
                )
        self.verification.assert_not_called()

    def test_missing_launch_settings_rejected(self):
        with patch.dict(os.environ, {"PRIME_CHAT_RUNTIME": "/owned"}, clear=True):
            with self.assertRaisesRegex(ValueError, "use its launch wrapper"):
                self.guard.validate_prepared_chat_config(*self.setup_config())


class CommittedSourceInventoryTests(unittest.TestCase):
    def test_reviewed_inventory_matches_actual_component(self):
        inventory = json.loads((module.HERE / "source-files.json").read_text())
        for relative, expected in inventory.items():
            with self.subTest(source=relative):
                self.assertEqual(module.source_importables(module.COMPONENT / relative), expected)


if __name__ == "__main__":
    unittest.main()
