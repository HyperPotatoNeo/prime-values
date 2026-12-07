import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from internal.elastic_run.envelope import resolve_envelope


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "base.toml").write_text("elastic_execution = true\ndry_run = false\n")
        (self.root / "overlay.toml").write_text("elastic_execution = false\ndry_run = true\n")
        (self.root / "trainer.toml").write_text("elastic_execution = false\n")

    def test_cli_options_override_all_files_independent_of_position(self):
        for argv in (
            ["@", "base.toml", "@", "overlay.toml", "--elastic-execution"],
            ["--elastic-execution", "--ckpt.resume-step", "-1", "@", "base.toml", "@", "overlay.toml"],
        ):
            with self.subTest(argv=argv):
                result = resolve_envelope(argv, cwd=self.root)
                self.assertTrue(result["elastic_execution"])
                self.assertTrue(result["dry_run"])
                self.assertEqual(
                    [arg for arg in result["argv"] if arg.startswith("inputs/")],
                    ["inputs/0000.toml", "inputs/0001.toml"],
                )
        self.assertEqual(result["files"][0]["content"], (self.root / "base.toml").read_text())

    def test_nested_section_cannot_set_parent_enable(self):
        result = resolve_envelope(["@", "base.toml", "--trainer", "@", "trainer.toml"], cwd=self.root)
        self.assertTrue(result["elastic_execution"])
        self.assertEqual(result["files"][1]["section"], "--trainer")

    def test_resource_budget_precedence_and_none(self):
        (self.root / "budget.json").write_text(
            json.dumps({"elastic_execution": True, "execution_time_limit_seconds": 900})
        )
        result = resolve_envelope(["@", "budget.json", "--execution-time-limit-seconds", "600"], cwd=self.root)
        self.assertEqual(result["execution_time_limit_seconds"], 600)
        result = resolve_envelope(["@", "budget.json", "--execution-time-limit-seconds", "None"], cwd=self.root)
        self.assertIsNone(result["execution_time_limit_seconds"])

    def test_malformed_envelope_never_guesses(self):
        for args in (
            ["@base.toml"],
            ["@"],
            ["--elastic-execution=true"],
            ["--elastic-execution", "false"],
            ["--no-elastic-execution", "True"],
            ["--dry_run"],
            ["--no_dry_run"],
            ["--elastic_execution"],
            ["--execution_time_limit_seconds", "600"],
            ["--unknown-section", "@", "base.toml"],
            ["--execution-time-limit-seconds", "1.5"],
            ["--execution-time-limit-seconds", "6_00"],
            ["--execution-time-limit-seconds", "+600"],
            ["--elastic-execution", "0"],
            ["--dry-run", "1"],
            ["--elastic-execution", "yes"],
            ["--elastic-execution", "@", "base.toml"],
            ["--dry-run", "@", "base.toml"],
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                resolve_envelope(args, cwd=self.root)
        for value in ("yes", 1, None):
            (self.root / "bad.json").write_text(json.dumps({"elastic_execution": value}))
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_envelope(["@", "bad.json"], cwd=self.root)

    def test_accepted_envelopes_agree_with_the_pinned_native_parser(self):
        # The envelope may refuse; it may never accept a spelling the native
        # parser resolves differently (a "dry run" that submits, or the reverse).
        try:
            from pydantic import field_validator
            from pydantic_config import BaseConfig, cli
        except ImportError:
            self.skipTest("the pinned native parser is not installed in this environment")
        import itertools

        class Native(BaseConfig):
            elastic_execution: bool = False
            dry_run: bool = False
            execution_time_limit_seconds: int | None = None

            @field_validator("execution_time_limit_seconds", mode="before")
            @classmethod
            def budget(cls, value):
                if value is None or value == "None":
                    return None
                if type(value) is int:
                    return value
                if isinstance(value, str) and value.isascii() and value.isdecimal():
                    return int(value)
                raise ValueError("execution_time_limit_seconds must be a positive integer or None")

        tokens = [
            "--elastic-execution",
            "--no-elastic-execution",
            "--elastic_execution",
            "--dry-run",
            "--no-dry-run",
            "--dry_run",
            "--execution-time-limit-seconds",
            "--execution_time_limit_seconds",
            "true",
            "false",
            "0",
            "1",
            "600",
            "6_00",
            "None",
            "--elastic-execution=true",
            "--dry-run=false",
        ]
        previous = Path.cwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.root)
        compared = 0
        for prefix in ([], ["@", "base.toml"], ["@", "overlay.toml"]):
            for length in (1, 2, 3):
                for tail in itertools.product(tokens, repeat=length):
                    argv = [*prefix, *tail]
                    try:
                        envelope = resolve_envelope(argv, cwd=self.root)
                    except ValueError:
                        continue
                    try:
                        native = cli(Native, args=argv)
                    except (SystemExit, Exception):  # noqa: BLE001
                        # Full-schema refusal (for example a stray positional)
                        # belongs to the Linux owner; it is never a wrong mode.
                        continue
                    compared += 1
                    with self.subTest(argv=argv):
                        self.assertEqual(
                            (
                                envelope["elastic_execution"],
                                envelope["dry_run"],
                                envelope["execution_time_limit_seconds"],
                            ),
                            (native.elastic_execution, native.dry_run, native.execution_time_limit_seconds),
                        )
        self.assertGreater(compared, 100)

    def test_nested_file_section_names_use_native_field_spelling(self):
        try:
            from pydantic_config import BaseConfig, cli
        except ImportError:
            self.skipTest("the pinned native parser is not installed in this environment")

        class Native(BaseConfig):
            value_function: dict = {}
            weight_broadcast: dict = {}
            env_vars: dict = {}
            elastic_allocation: dict = {}
            elastic_execution: bool = False

        section = self.root / "section.json"
        section.write_text('{"example": "applied"}')
        for field in ("value_function", "weight_broadcast", "env_vars", "elastic_allocation"):
            with self.subTest(field=field):
                args = ["--elastic-execution", "--" + field, "@", str(section)]
                native = cli(Native, args=args)
                self.assertEqual(getattr(native, field), {"example": "applied"})
                self.assertTrue(native.elastic_execution)
                envelope = resolve_envelope(args, cwd=self.root)
                self.assertTrue(envelope["elastic_execution"])
                self.assertEqual(len(envelope["files"]), 1)
                args[1] = args[1].replace("_", "-")
                with self.assertRaises(ValueError):
                    resolve_envelope(args, cwd=self.root)

    def test_help_and_disabled_resolution_have_no_output_side_effect(self):
        before = set(self.root.iterdir())
        result = resolve_envelope(["--help", "--no-elastic-execution"], cwd=self.root)
        self.assertTrue(result["help"])
        self.assertFalse(result["elastic_execution"])
        self.assertEqual(set(self.root.iterdir()), before)

    def test_disabled_native_forwarding_preserves_relative_paths_and_caller_directory(self):
        component = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location("elastic_cli_envelope_test", component / "rl.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        previous = Path.cwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.root)
        observed = []

        def execute(binary, argv):
            observed.append((binary, argv, Path.cwd()))
            raise SystemExit(0)

        requests = [["@", "trainer.toml"], ["@", "trainer.toml", "--dry-run"]]
        for argv in requests:
            with self.subTest(argv=argv):
                with patch.object(sys, "platform", "linux"), patch.object(os, "execvp", execute):
                    with self.assertRaises(SystemExit):
                        module.main(argv)
        self.assertEqual(
            observed,
            [
                (
                    "uv",
                    ["uv", "run", "--locked", "--project", str(component), "rl", *argv],
                    self.root.resolve(),
                )
                for argv in requests
            ],
        )


if __name__ == "__main__":
    unittest.main()
