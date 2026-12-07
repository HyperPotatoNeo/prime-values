"""Read-only eMudhra preflight for the actual Python environment and OS stores.

This checks configuration, not an exhaustive proof for arbitrary native clients.
It never edits trust stores, installs packages, or disables TLS verification.
Use before workload imports, optionally followed by -- COMMAND [ARG ...].
"""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import re
import ssl
import sys
from pathlib import Path

# Keep these incident pins in sync with scripts/find_distrusted_roots.py.
DISTRUSTED = {
    "86A1ECBA089C4A8D3BBE2734C612BA341D813E043CF9E8A862CD5C57A36BBE6B": "emSign ECC Root CA - G3",
    "D7A7A0FB5D7E2731D771E9484EBCDEF71D5F0C3E0A2948782BC83EE0EA699EF4": "AAA Certificate Services",
    "7DD78D5F4F13459A83DFF9ABBBA62EDBAF6F2D102BF257FD712F4D9F2746ED8D": "emSign Root TLS CA - G3",
    "F2EDAAFF3D9B701FB4D14C9F285F8C0BAD90FC3BCC1FA07D47F4718EDABA34A5": "emSign Root CS CA - G3",
}
# Compromised intermediate SPKIs, shared by direct/cross-signed/renewed certs.
# https://emudhra.we-have-a-problem.com/impacted-intermediates.json
# Source SHA256: f67b3abe9b4879f4e91874ed041beccd71257f1db41c588c724ccf12aa90c59e
DISTRUSTED_KEYS = {
    "43BFFA19D6EF651451F6841E019931E96F6F2EAEFF28AB4B6F1CE4576DE2717B": "EM OV TLS CA - G3B",
    "49DD353DC2B919A3770645117D0E60C16115E7D1BC259EEFE734B00EA434FE5F": "EM DV TLS CA - G3C",
    "5C0660A2B164910D8FF589C18E14552E9E0EC237DCEFE2CB736D41A4811F81A0": "EM EV TLS CA - G3C",
    "63ECEFEE431D49523BC1136C4E72D0206A477086CAF606CD5CF025686C109CF8": "EM OV TLS CA - G3C",
    "92C063D67E8F14DB71D288E11266FFDAF69CBF115F7BAB14F3BC2F68D25E0E30": "EM OV CS CA - G3C",
    "E0254C7FCDC265E2F0F8A428DABB75AB4AE039B4872D62F5EE57F0877D5A8A41": "EM EV TLS CA - G3B",
    "EBED6475C2C2D80FCB199F3FE8DD6E6B3CE60B77EB15D4E42C3DEC0C6F5B5105": "EM DV TLS CA - G3B",
    "EC4FFA1AD0AC88081314B7AAFFEF6A91F97CD57291BB5BA686C5415F5EB4F6B6": "EM OV CS CA - G3B",
}
# Raw root SPKIs also occur inside Rust/native TLS bundles (not just PEM).
# Mozilla-store pins shared with the certificate scanner.
DISTRUSTED_ROOT_KEYS = {
    "emSign ECC Root CA - G3": bytes.fromhex(
        "3076301006072a8648ce3d020106052b810400220362000423a50cb82d12f528f3b1b2dde20212809e395f494d9fc9253459"
        "74ecbb061ce7c072afe8ae2fe141548714a84ab2e87c82e65b6ab5dcb375ce8b06d08623bf46d58e0f3f04f4d71c927ef6a5"
        "63c2f55f8e2e4fa11819022b320a82647d1693d1"
    ),
    "AAA Certificate Services": bytes.fromhex(
        "30820122300d06092a864886f70d01010105000382010f003082010a0282010100be409df46ee1ea76871c4d45448ebe46c8"
        "83069dc12afe181f8ee402faf3ab5d508a16310b9a06d0c57022cd492d5463ccb66e68460b53eacb4c24c0bc724eeaf115ae"
        "f4549a120ac37ab23360e2da8955f32258f3dedccfef8386a28c944f9f68f29890468427c776bfe3cc352c8b5e07646582c0"
        "48b0a891f9619f762050a891c766b5eb78620356f08a1a13ea31a31ea099fd38f6f62732586f07f56bb8fb142bafb7aaccd6"
        "635f738cda0599a838a8cb17783651ace99ef4783a8dcf0fd942e2980cab2f9f0e01deef9f9949f12ddfac744d1b98b547c5"
        "e529d1f99018c7629cbe83c7267b3e8a25c7c0dd9de6356810209d8fd8ded2c3849c0d5ee82fc90203010001"
    ),
}
# Known affected runtime binaries found by a full installed-environment scan.
NATIVE_BUNDLES = {
    "openai-harmony": ("openai_harmony", None),
    "outlines-core": ("outlines_core", None),
    "tensorboard-data-server": ("tensorboard_data_server/bin", "server"),
    "wandb": ("wandb/bin", "librust_parquet_ffi"),
}

MINIMUMS = {"certifi": (2026, 10, 19), "grpcio": (1, 85, 1), "hf-xet": (1, 7, 1), "wandb": (0, 28, 2)}
BUNDLE_ENV = (
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "PIP_CERT",
    "AWS_CA_BUNDLE",
    "GIT_SSL_CAINFO",
    "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH",
)
DIRECTORY_ENV = ("SSL_CERT_DIR", "GIT_SSL_CAPATH")
# Go crypto/x509/root_linux.go and W&B openssl-probe0.2.1 defaults.
# Scan all existing defaults, not only Python's selected bundle.
SYSTEM_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
    "/etc/pki/tls/cacert.pem",
    "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
    "/etc/ssl/cert.pem",
    "/opt/etc/ssl/certs/ca-certificates.crt",
    "/etc/ssl/certs/cacert.pem",
)
SYSTEM_DIRECTORIES = ("/etc/ssl/certs", "/etc/pki/tls/certs", "/etc/security/certificates")
PEM = re.compile(rb"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", re.DOTALL)


def der_element(data, offset):
    """Return tag, content start and end of one definite-length DER element."""
    if offset + 2 > len(data):
        raise ValueError("Truncated certificate DER")
    tag, length = data[offset], data[offset + 1]
    start = offset + 2
    if length & 128:
        count = length & 127
        if not 1 <= count <= 4 or start + count > len(data):
            raise ValueError("Invalid certificate DER length")
        length = int.from_bytes(data[start : start + count], "big")
        start += count
    end = start + length
    if end > len(data):
        raise ValueError("Truncated certificate DER value")
    return tag, start, end


def spki_sha256(certificate):
    """Extract the complete SubjectPublicKeyInfo from an X.509 certificate.

    Certificates are parsed by OpenSSL before this bounded structural walk.
    RFC 5280: optional version, serial, signature, issuer, validity, subject, SPKI.
    """
    tag, start, end = der_element(certificate, 0)
    if tag != 48 or end != len(certificate):
        raise ValueError("Expected DER certificate SEQUENCE")
    tag, offset, tbs_end = der_element(certificate, start)
    if tag != 48:
        raise ValueError("Expected TBSCertificate SEQUENCE")
    if offset < tbs_end and certificate[offset] == 160:
        offset = der_element(certificate, offset)[2]
    for _ in range(5):
        if offset >= tbs_end:
            raise ValueError("Incomplete TBSCertificate")
        offset = der_element(certificate, offset)[2]
    if offset >= tbs_end:
        raise ValueError("Missing certificate public key")
    tag, _, key_end = der_element(certificate, offset)
    if tag != 48 or key_end > tbs_end:
        raise ValueError("Invalid certificate public key")
    return hashlib.sha256(certificate[offset:key_end]).hexdigest().upper()


def check_der(certificates, label):
    if not certificates:
        raise ValueError(f"No trusted certificates in {label}")
    for der in certificates:
        name = DISTRUSTED.get(hashlib.sha256(der).hexdigest().upper())
        if name:
            raise ValueError(f"Distrusted {name} remains in {label}")
        name = DISTRUSTED_KEYS.get(spki_sha256(der))
        if name:
            raise ValueError(f"Compromised {name} public key remains in {label}")
    return len(certificates)


def check_bundle(path):
    data = Path(path).read_bytes()
    blocks = PEM.findall(data)
    if data.count(b"-----BEGIN CERTIFICATE-----") != len(blocks):
        raise ValueError(f"Incomplete certificate in {path}")
    # Also require OpenSSL to parse the actual bundle, not only its base64.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_verify_locations(cafile=str(path))
    return check_der([ssl.PEM_cert_to_DER_cert(block.decode("ascii")) for block in blocks], str(path))


def check_directory(path):
    directory = Path(path)
    if not directory.is_dir():
        raise ValueError(f"Missing CA directory: {path}")
    counts = {}
    for item in sorted(directory.iterdir()):
        # Go tries every regular file, regardless of its extension. OpenSSL
        # also follows hashed links. Fail on malformed named bundle files.
        named_bundle = item.suffix in (".pem", ".crt") or re.fullmatch(r"[0-9a-fA-F]{8}\.\d+", item.name)
        if named_bundle or (item.is_file() and b"-----BEGIN CERTIFICATE-----" in item.read_bytes()):
            counts[str(item)] = check_bundle(item)
    return counts


def check_native_bundles():
    """Reject the known embedded root keys in installed native TLS libraries.

    This deliberately fails closed on the currently affected official wheels;
    clean system/certifi stores do not replace roots compiled into a library.
    Full image/environment scanning remains a separate acceptance requirement.
    """
    checked = {}
    for package, (relative_directory, prefix) in NATIVE_BUNDLES.items():
        try:
            distribution = metadata.distribution(package)
        except metadata.PackageNotFoundError:
            continue
        directory = Path(distribution.locate_file(relative_directory))
        if not directory.exists():
            continue
        # Inspect actual bounded package directories, not RECORD: an upgrade
        # can leave a loadable older binary missing from the new file manifest.
        for path in sorted(directory.iterdir()):
            if prefix is not None and not path.name.startswith(prefix):
                continue
            if package != "tensorboard-data-server" and path.suffix not in (".so", ".pyd", ".dll", ".dylib"):
                continue
            data = Path(path).read_bytes()
            for label, key in DISTRUSTED_ROOT_KEYS.items():
                # webpki-roots stores SPKI contents without its outer SEQUENCE.
                _, start, end = der_element(key, 0)
                if key[start:end] in data:
                    raise ValueError(f"Distrusted {label} embedded in {package}: {path}")
            checked[str(path)] = len(data)
    return checked


def check_default_context(paths):
    """Check eager roots or OpenSSL's lazily loaded effective hashed CA path.

    get_ca_certs() is empty before the first handshake on capath-only builds.
    Inspect that exact effective directory, without changing the SSL context.
    A usable network connection is a separate runtime acceptance check.
    """
    certificates = ssl.create_default_context().get_ca_certs(binary_form=True)
    if certificates:
        return check_der(certificates, "Python default context"), 0
    variable = getattr(paths, "openssl_capath_env", "SSL_CERT_DIR")
    effective = os.environ.get(variable, paths.capath or "")
    hashed_count = 0
    for directory in effective.split(os.pathsep):
        if not directory:
            continue
        counts = check_directory(directory)
        hashed_count += sum(
            count for name, count in counts.items() if re.fullmatch(r"[0-9a-f]{8}\.\d+", Path(name).name)
        )
    if not hashed_count:
        raise ValueError("No trusted certificates in Python default context or effective hashed CA directories")
    return 0, hashed_count


def check_versions(python_version=None):
    python_version = python_version or sys.version_info[:3]
    if python_version[:2] != (3, 12) or python_version < (3, 12, 16):
        raise ValueError("Use an isolated Python 3.12.16+ environment (within Python 3.12)")
    versions = {}
    for name, minimum in MINIMUMS.items():
        version = metadata.version(name)
        match = re.fullmatch(r"(\d+(?:\.\d+)*)(?:\.post\d+)?", version)
        if match is None or tuple(map(int, match[1].split("."))) < minimum:
            raise ValueError(f"Upgrade {name}: installed {version}, need {'.'.join(map(str, minimum))} or later")
        versions[name] = version
    return versions


def check_runtime():
    if os.environ.get("SSLKEYLOGFILE"):
        raise ValueError("Unset SSLKEYLOGFILE before the read-only certificate preflight")
    versions = check_versions()
    bundles = {}
    for name, relative in (
        ("certifi", "certifi/cacert.pem"),
        ("grpcio", "grpc/_cython/_credentials/roots.pem"),
    ):
        path = metadata.distribution(name).locate_file(relative)
        bundles[str(path)] = check_bundle(path)

    native_bundles = check_native_bundles()
    paths = ssl.get_default_verify_paths()
    context_count, hashed_count = check_default_context(paths)
    # Read both effective and compiled defaults. Go/W&B and other native clients
    # may use the OS store even when SSL_CERT_FILE points Python elsewhere.
    for value in (paths.cafile, paths.openssl_cafile, *SYSTEM_BUNDLES):
        if value and Path(value).is_file():
            bundles[value] = check_bundle(value)
    directories = set()
    for value in (paths.capath, paths.openssl_capath, *SYSTEM_DIRECTORIES):
        if value:
            directories.update(part for part in value.split(os.pathsep) if Path(part).is_dir())
    for name in BUNDLE_ENV:
        if value := os.environ.get(name):
            bundles[value] = check_bundle(value)
    for name in DIRECTORY_ENV:
        if value := os.environ.get(name):
            directories.update(value.split(os.pathsep))
    for directory in sorted(directories):
        bundles.update(check_directory(directory))
    return {
        "status": "passed",
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "packages": versions,
        "default_context_certificates": context_count,
        "default_hashed_directory_certificates": hashed_count,
        "bundles_checked": len(bundles),
        "native_bundles_checked": len(native_bundles),
        "scope": "Patched Python/packages, configured Linux CA stores and Harmony/Outlines/TensorBoard/W&B native bundles; no network checks",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Optional command after --; executes only on success")
    args = parser.parse_args(argv)
    try:
        report = check_runtime()
    except (ValueError, OSError, ssl.SSLError, metadata.PackageNotFoundError) as error:
        print(f"Certificate trust preflight failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True), flush=True)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if command:
        os.execvpe(command[0], command, os.environ.copy())
    return 0


if __name__ == "__main__":
    sys.exit(main())
