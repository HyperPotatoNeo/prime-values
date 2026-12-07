"""Identity of the installed flash-attn-4 interface, checked without importing CUDA code."""

import base64
import hashlib
import importlib.metadata as metadata
from pathlib import Path

FA4_INTERFACE = "flash_attn/cute/interface.py"


def verified_fa4_interface(dist: metadata.Distribution | None = None) -> Path:
    """The installed ``flash_attn/cute/interface.py``, checked against flash-attn-4's RECORD hash.

    Raises ``PackageNotFoundError`` if flash-attn-4 is absent and ``ValueError`` if the
    file is unlisted, missing, or was overwritten by another distribution.
    """
    dist = dist or metadata.distribution("flash-attn-4")
    entry = next((f for f in dist.files or () if f.as_posix() == FA4_INTERFACE), None)
    if entry is None or entry.hash is None or entry.hash.mode != "sha256":
        raise ValueError(f"flash-attn-4 RECORD has no sha256 entry for {FA4_INTERFACE}")
    path = Path(dist.locate_file(entry))
    try:
        digest = hashlib.sha256(path.read_bytes()).digest()
    except FileNotFoundError:
        raise ValueError(f"{path} is listed by flash-attn-4 but missing") from None
    if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != entry.hash.value:
        raise ValueError(f"{path} does not match the flash-attn-4 RECORD; another package overwrote it")
    return path
