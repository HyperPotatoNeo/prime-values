"""Portable offline tests for the certificate preflight; no cluster or network access."""

import ast
import hashlib
import io
import os
import ssl
import subprocess
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import check_certificate_trust as trust

ROOT = Path(__file__).resolve().parents[1]


class CertificateTrustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temporary.name)
        cls.bundle = cls.directory / "test-ca.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(cls.directory / "test.key"),
                "-out",
                str(cls.bundle),
                "-subj",
                "/CN=Prime Values offline test CA",
                "-days",
                "1",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        cls.der = ssl.PEM_cert_to_DER_cert(cls.bundle.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_valid_ca_still_accepted(self):
        self.assertEqual(trust.check_bundle(self.bundle), 1)

    def test_spki_extraction_matches_openssl(self):
        public = subprocess.check_output(["openssl", "x509", "-in", str(self.bundle), "-pubkey", "-noout"])
        der = subprocess.check_output(["openssl", "pkey", "-pubin", "-outform", "DER"], input=public)
        self.assertEqual(trust.spki_sha256(self.der), hashlib.sha256(der).hexdigest().upper())

    def test_compromised_key_is_rejected_without_root_fingerprint(self):
        with patch.dict(trust.DISTRUSTED_KEYS, {trust.spki_sha256(self.der): "test intermediate"}):
            with self.assertRaisesRegex(ValueError, "Compromised.*public key"):
                trust.check_bundle(self.bundle)

    def test_invalid_der_fails_closed(self):
        for data in (b"", b"0", b"0\x80", b"0\x84\xff\xff\xff\xff", b"0\x00"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                trust.spki_sha256(data)

    def test_utf8_comments_do_not_reject_valid_ca(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "commented.pem"
            path.write_bytes("# Autorité de certification\n".encode() + self.bundle.read_bytes())
            self.assertEqual(trust.check_bundle(path), 1)

    def test_distrusted_certificate_rejected_by_bytes(self):
        fingerprint = hashlib.sha256(self.der).hexdigest().upper()
        with patch.dict(trust.DISTRUSTED, {fingerprint: "test compromised root"}):
            with self.assertRaisesRegex(ValueError, "Distrusted"):
                trust.check_bundle(self.bundle)

    def test_empty_and_malformed_bundles_fail(self):
        for content in (
            "",
            "-----BEGIN CERTIFICATE-----\nYWJj\n",
            "-----BEGIN CERTIFICATE-----\nYWJj\n-----END CERTIFICATE-----",
        ):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "bad.pem"
                path.write_text(content)
                with self.assertRaises((ValueError, ssl.SSLError)):
                    trust.check_bundle(path)

    def test_hashed_directory_and_symlink_checked(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "0123abcd.0"
            path.symlink_to(self.bundle)
            self.assertEqual(trust.check_directory(d), {str(path): 1})

    def test_go_directory_certificate_without_standard_extension_is_checked(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "custom-ca"
            path.write_bytes(self.bundle.read_bytes())
            fingerprint = hashlib.sha256(self.der).hexdigest().upper()
            with patch.dict(trust.DISTRUSTED, {fingerprint: "test compromised root"}):
                with self.assertRaisesRegex(ValueError, "Distrusted"):
                    trust.check_directory(d)

    def test_non_python_go_bundle_is_checked_despite_clean_override(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            dirty = Path(d) / "native-ca-bundle"
            dirty.write_bytes(self.bundle.read_bytes())
            with (
                patch.dict(os.environ, {"SSL_CERT_FILE": str(self.bundle)}, clear=True),
                patch.object(trust, "check_versions", return_value={}),
                patch.object(trust, "NATIVE_BUNDLES", {}),
                patch.object(trust.metadata, "distribution") as distribution,
                patch.object(
                    trust.ssl,
                    "get_default_verify_paths",
                    return_value=SimpleNamespace(
                        cafile=str(self.bundle), capath=None, openssl_cafile=None, openssl_capath=None
                    ),
                ),
                patch.object(trust.ssl, "create_default_context") as context,
                patch.object(trust, "SYSTEM_BUNDLES", (str(dirty),)),
                patch.object(trust, "SYSTEM_DIRECTORIES", ()),
                patch.object(trust, "check_bundle") as bundle,
            ):
                context.return_value.get_ca_certs.return_value = [self.der]
                distribution.return_value.locate_file.return_value = self.bundle

                def validate(path):
                    if Path(path) == dirty:
                        raise ValueError("dirty Go bundle")
                    return 1

                bundle.side_effect = validate
                with self.assertRaisesRegex(ValueError, "dirty Go bundle"):
                    trust.check_runtime()

    def test_lazy_hashed_default_directory_is_supported(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            subject_hash = subprocess.check_output(
                ["openssl", "x509", "-in", str(self.bundle), "-hash", "-noout"], text=True
            ).strip()
            (Path(d) / f"{subject_hash}.0").symlink_to(self.bundle)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.load_verify_locations(capath=d)
            self.assertEqual(context.get_ca_certs(binary_form=True), [])
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(trust.ssl, "create_default_context", return_value=context),
            ):
                self.assertEqual(trust.check_default_context(SimpleNamespace(capath=d)), (0, 1))

    def test_unhashed_directory_does_not_mask_empty_default_context(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "only-unhashed.pem").write_bytes(self.bundle.read_bytes())
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(trust.ssl, "create_default_context") as context,
            ):
                context.return_value.get_ca_certs.return_value = []
                with self.assertRaisesRegex(ValueError, "effective hashed CA"):
                    trust.check_default_context(SimpleNamespace(capath=d))

    def test_empty_override_does_not_fall_back_to_compiled_directory(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "0123abcd.0").symlink_to(self.bundle)
            for override in ("", str(Path(d) / "absent")):
                with (
                    self.subTest(override=override),
                    patch.dict(os.environ, {"SSL_CERT_DIR": override}, clear=True),
                    patch.object(trust.ssl, "create_default_context") as context,
                ):
                    context.return_value.get_ca_certs.return_value = []
                    with self.assertRaises(ValueError):
                        trust.check_default_context(SimpleNamespace(capath=d, openssl_capath_env="SSL_CERT_DIR"))

    def test_compromised_certificate_in_lazy_default_directory_fails(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "0123abcd.0").symlink_to(self.bundle)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.dict(trust.DISTRUSTED_KEYS, {trust.spki_sha256(self.der): "test intermediate"}),
                patch.object(trust.ssl, "create_default_context") as context,
            ):
                context.return_value.get_ca_certs.return_value = []
                with self.assertRaisesRegex(ValueError, "Compromised.*public key"):
                    trust.check_default_context(SimpleNamespace(capath=d))

    def test_known_native_root_bytes_fail_even_with_empty_record(self):
        from types import SimpleNamespace

        for package, (directory, prefix) in trust.NATIVE_BUNDLES.items():
            for label, key in trust.DISTRUSTED_ROOT_KEYS.items():
                with self.subTest(package=package, label=label), tempfile.TemporaryDirectory() as d:
                    filename = "server" if package == "tensorboard-data-server" else (prefix or "test") + ".so"
                    path = Path(d) / directory / filename
                    path.parent.mkdir(parents=True)
                    _, start, end = trust.der_element(key, 0)
                    path.write_bytes(b"native-prefix" + key[start:end] + b"native-suffix")
                    distribution = SimpleNamespace(files=[], locate_file=lambda name: Path(d) / name)
                    with (
                        patch.object(trust, "NATIVE_BUNDLES", {package: (directory, prefix)}),
                        patch.object(trust.metadata, "distribution", return_value=distribution),
                    ):
                        with self.assertRaisesRegex(ValueError, "Distrusted.*embedded"):
                            trust.check_native_bundles()

    def test_clean_native_bytes_accepted_without_record_and_read_errors_fail(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            relative = Path("openai_harmony/test.abi3.so")
            path = Path(d) / relative
            path.parent.mkdir(parents=True)
            path.write_bytes(b"ordinary native contents")
            distribution = SimpleNamespace(files=None, locate_file=lambda name: Path(d) / name)
            with (
                patch.object(trust, "NATIVE_BUNDLES", {"openai-harmony": ("openai_harmony", None)}),
                patch.object(trust.metadata, "distribution", return_value=distribution),
            ):
                self.assertEqual(trust.check_native_bundles(), {str(path): 24})
                with patch.object(Path, "read_bytes", side_effect=PermissionError("unreadable native file")):
                    with self.assertRaisesRegex(PermissionError, "unreadable native"):
                        trust.check_native_bundles()

    def test_native_root_keys_match_tree_scanner(self):
        scanner = ROOT / "scripts/find_distrusted_roots.py"
        tree = ast.parse(scanner.read_text())
        node = next(
            n.value
            for n in tree.body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PUBLIC_KEYS" for t in n.targets)
        )
        keys = {ast.literal_eval(k): bytes.fromhex(ast.literal_eval(v.args[0])) for k, v in zip(node.keys, node.values)}
        self.assertEqual(trust.DISTRUSTED_ROOT_KEYS, keys)

    def test_missing_override_directory_fails(self):
        with self.assertRaisesRegex(ValueError, "Missing CA directory"):
            trust.check_directory(self.directory / "absent")

    def test_package_floors_accept_and_reject_stale_or_prerelease(self):
        versions = {name: ".".join(map(str, value)) for name, value in trust.MINIMUMS.items()}
        with patch.object(trust.metadata, "version", side_effect=versions.__getitem__):
            self.assertEqual(trust.check_versions((3, 12, 16)), versions)
            for python in ((3, 12, 15), (3, 11, 18), (3, 13, 18)):
                with self.assertRaisesRegex(ValueError, "Python"):
                    trust.check_versions(python)
            for name in versions:
                for stale in ("0.0.1", versions[name] + "rc1"):
                    with self.subTest(name=name, version=stale), patch.dict(versions, {name: stale}):
                        with self.assertRaisesRegex(ValueError, "Upgrade"):
                            trust.check_versions((3, 12, 16))

    def test_command_never_executes_after_failed_preflight(self):
        with (
            patch.object(trust, "check_runtime", side_effect=ValueError("dirty OS")),
            patch.object(trust.os, "execvpe") as execute,
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(trust.main(["--", "/work/python", "-m", "worker"]), 1)
            execute.assert_not_called()

    def test_command_args_and_environment_preserved_on_success(self):
        command = ["/work/python with spaces", "-c", "print('quoted argument')"]
        with (
            patch.object(trust, "check_runtime", return_value={"status": "passed"}),
            patch.object(trust.os, "execvpe") as execute,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(trust.main(["--", *command]), 0)
            execute.assert_called_once_with(command[0], command, dict(os.environ))

    def test_incident_fingerprints_match_tree_scanner(self):
        scanner = ROOT / "scripts/find_distrusted_roots.py"
        tree = ast.parse(scanner.read_text())
        roots = next(
            ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FINGERPRINTS" for t in n.targets)
        )
        self.assertEqual(trust.DISTRUSTED, roots)

    def test_all_configured_override_bundles_are_checked(self):
        # The paths are adversarial controls: a clean Python default must not
        # mask an explicitly configured older Requests/gRPC/etc bundle.
        from types import SimpleNamespace

        for variable in trust.BUNDLE_ENV:
            with (
                self.subTest(variable=variable),
                patch.dict(os.environ, {variable: "/dirty.pem"}, clear=True),
                patch.object(trust, "check_versions", return_value={}),
                patch.object(trust, "NATIVE_BUNDLES", {}),
                patch.object(trust.metadata, "distribution") as distribution,
                patch.object(
                    trust.ssl,
                    "get_default_verify_paths",
                    return_value=SimpleNamespace(cafile=None, capath=None, openssl_cafile=None, openssl_capath=None),
                ),
                patch.object(trust.ssl, "create_default_context") as context,
                patch.object(trust, "check_bundle") as bundle,
                patch.object(trust, "check_directory", return_value={}),
            ):
                context.return_value.get_ca_certs.return_value = [self.der]
                distribution.return_value.locate_file.return_value = self.bundle
                bundle.side_effect = lambda path: (
                    (_ for _ in ()).throw(ValueError("dirty override")) if str(path) == "/dirty.pem" else 1
                )
                with self.assertRaisesRegex(ValueError, "dirty override"):
                    trust.check_runtime()

    def test_key_logging_override_rejected_before_context_creation(self):
        with (
            patch.dict(os.environ, {"SSLKEYLOGFILE": "/must-not-write"}),
            patch.object(trust.ssl, "create_default_context") as context,
        ):
            with self.assertRaisesRegex(ValueError, "SSLKEYLOGFILE"):
                trust.check_runtime()
            context.assert_not_called()

    def test_lock_and_supply_chain_policy(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())
        locked = tomllib.loads((ROOT / "uv.lock").read_text())
        versions = {p["name"]: p["version"] for p in locked["package"] if "version" in p}
        self.assertEqual(project["tool"]["uv"]["exclude-newer"], "7 days")
        for name, minimum in trust.MINIMUMS.items():
            self.assertGreaterEqual(tuple(map(int, versions[name].split("."))), minimum)
            self.assertNotIn(name, project["tool"]["uv"]["exclude-newer-package"])
        for name, version in {"torch": "2.13.0+cu130", "vllm": "0.32.0", "transformers": "5.19.0"}.items():
            self.assertEqual(versions[name], version)


if __name__ == "__main__":
    unittest.main()
