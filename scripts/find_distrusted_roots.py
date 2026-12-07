#!/usr/bin/env python3
"""Find the root CAs distrusted after the eMudhra compromise in a file tree.

The affected certificates are listed in FINGERPRINTS below.

It looks in every regular file, not only the system trust store,
because tools bundle their own: Python's certifi, Node's compiled-in roots,
and Rust's webpki-roots, which keeps only each root's subject and public key.

A file counts when it holds one of the roots as a PEM certificate (matched by
its SHA-256 fingerprint) or holds
the public key of one of the two that Mozilla's store carried.

Usage:
    python find_distrusted_roots.py <root-dir>
    docker export <container> | python find_distrusted_roots.py -

With `-`, it reads a tar stream from stdin, so an image's filesystem can be
checked without unpacking it to disk.

Prints one line per finding and exits 1 if there are any.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import sys
import tarfile

FINGERPRINTS = {
    "86A1ECBA089C4A8D3BBE2734C612BA341D813E043CF9E8A862CD5C57A36BBE6B": "emSign ECC Root CA - G3",
    "D7A7A0FB5D7E2731D771E9484EBCDEF71D5F0C3E0A2948782BC83EE0EA699EF4": "AAA Certificate Services",
    "7DD78D5F4F13459A83DFF9ABBBA62EDBAF6F2D102BF257FD712F4D9F2746ED8D": "emSign Root TLS CA - G3",
    "F2EDAAFF3D9B701FB4D14C9F285F8C0BAD90FC3BCC1FA07D47F4718EDABA34A5": "emSign Root CS CA - G3",
}

# DER SubjectPublicKeyInfo of the two roots Mozilla's store carried; the other
# two never were, so stores derived from it can't hold them.
PUBLIC_KEYS = {
    "emSign ECC Root CA - G3": bytes.fromhex(
        "3076301006072a8648ce3d020106052b810400220362000423a50cb82d12f528f3b1"
        "b2dde20212809e395f494d9fc925345974ecbb061ce7c072afe8ae2fe141548714a8"
        "4ab2e87c82e65b6ab5dcb375ce8b06d08623bf46d58e0f3f04f4d71c927ef6a563c2"
        "f55f8e2e4fa11819022b320a82647d1693d1"
    ),
    "AAA Certificate Services": bytes.fromhex(
        "30820122300d06092a864886f70d01010105000382010f003082010a0282010100be"
        "409df46ee1ea76871c4d45448ebe46c883069dc12afe181f8ee402faf3ab5d508a16"
        "310b9a06d0c57022cd492d5463ccb66e68460b53eacb4c24c0bc724eeaf115aef454"
        "9a120ac37ab23360e2da8955f32258f3dedccfef8386a28c944f9f68f29890468427"
        "c776bfe3cc352c8b5e07646582c048b0a891f9619f762050a891c766b5eb78620356"
        "f08a1a13ea31a31ea099fd38f6f62732586f07f56bb8fb142bafb7aaccd6635f738c"
        "da0599a838a8cb17783651ace99ef4783a8dcf0fd942e2980cab2f9f0e01deef9f99"
        "49f12ddfac744d1b98b547c5e529d1f99018c7629cbe83c7267b3e8a25c7c0dd9de6"
        "356810209d8fd8ded2c3849c0d5ee82fc90203010001"
    ),
}


def der_value(tlv: bytes) -> bytes:
    """The contents of a DER element, without its tag and length."""
    first = tlv[1]
    return tlv[2 + (first & 0x7F if first & 0x80 else 0) :]


# webpki-roots (Rust) stores each public key without its outer SEQUENCE, so
# match on the contents, which a full certificate or SPKI contains too.
KEY_CONTENTS = {name: der_value(key) for name, key in PUBLIC_KEYS.items()}

PEM_RE = re.compile(rb"-----BEGIN CERTIFICATE-----\s*([A-Za-z0-9+/=\s\\n\"]+?)\s*-----END CERTIFICATE-----")


def pem_roots(data: bytes) -> set[str]:
    found = set()
    for block in PEM_RE.findall(data):
        # Compiled-in PEM strings (Node's node_root_certs.h) keep `\n"` quoting.
        body = re.sub(rb'\\n|"|\s', b"", block)
        try:
            der = base64.b64decode(body, validate=True)
        except ValueError:
            continue
        name = FINGERPRINTS.get(hashlib.sha256(der).hexdigest().upper())
        if name:
            found.add(name)
    return found


def findings(data: bytes) -> set[str]:
    found = pem_roots(data) if b"-----BEGIN CERTIFICATE-----" in data else set()
    found |= {name for name, key in KEY_CONTENTS.items() if key in data}
    return found


def tree_files(root: str):
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            path = os.path.join(dirpath, filename)
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            with open(path, "rb") as fh:
                yield os.path.relpath(path, root), fh.read()


def tar_files(stream):
    with tarfile.open(fileobj=stream, mode="r|*") as tar:
        for member in tar:
            if member.isreg():
                yield member.name, tar.extractfile(member).read()


def main(root: str) -> int:
    files = tar_files(sys.stdin.buffer) if root == "-" else tree_files(root)
    hits = 0
    for path, data in files:
        for name in sorted(findings(data)):
            print(f"{path}: {name}")
            hits += 1
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
