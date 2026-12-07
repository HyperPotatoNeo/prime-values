"""Check real wheels and installed origins; never synthesize or rewrite metadata."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import io
import json
import re
import sys
import tomllib
import urllib.parse
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGES = ("openai-harmony", "outlines-core", "tensorboard-data-server")
ARTIFACTS = {
    "openai-harmony": ("cp38-abi3-linux_x86_64", "openai_harmony/openai_harmony.abi3.so"),
    "outlines-core": ("cp312-cp312-linux_x86_64", "outlines_core/outlines_core.cpython-312-x86_64-linux-gnu.so"),
    "tensorboard-data-server": ("py3-none-linux_x86_64", "tensorboard_data_server/bin/server"),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def canonical_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def canonical_requirement(value):
    # These projects have simple upstream requirements and only extra markers.
    # Normalize whitespace, quoting and distribution spelling, not constraints.
    value = value.replace('"', "'")
    name = re.match(r"[A-Za-z0-9_.-]+", value).group()
    return canonical_name(name) + re.sub(r"\s+", "", value[len(name) :])


def check_metadata(name, metadata):
    project = tomllib.loads((ROOT / name / "pyproject.toml").read_text())["project"]
    require(canonical_name(metadata["Name"]) == canonical_name(project["name"]), f"Name mismatch: {name}")
    require(metadata["Version"] == project["version"], f"Version mismatch: {name}")
    require(metadata["Requires-Python"] == project["requires-python"], f"Python requirement mismatch: {name}")
    expected = list(project.get("dependencies", []))
    extras = project.get("optional-dependencies", {})
    for extra, requirements in extras.items():
        expected.extend(f"{item}; extra == '{extra}'" for item in requirements)
    require(
        sorted(map(canonical_requirement, metadata.get_all("Requires-Dist", [])))
        == sorted(map(canonical_requirement, expected)),
        f"Dependency metadata mismatch: {name}",
    )
    require(sorted(metadata.get_all("Provides-Extra", [])) == sorted(extras), f"Extra metadata mismatch: {name}")


def check_elf(data, member):
    require(
        len(data) >= 64 and data[:7] == b"\x7fELF\x02\x01\x01" and int.from_bytes(data[18:20], "little") == 62,
        f"Expected ELF64 little-endian EM_X86_64: {member}",
    )


def check_tags(name, wheel_metadata, filename=None):
    tag = ARTIFACTS[name][0]
    require(wheel_metadata.get_all("Tag", []) == [tag], f"Unexpected wheel tag: {name}")
    if filename is not None:
        version = tomllib.loads((ROOT / name / "pyproject.toml").read_text())["project"]["version"]
        expected = f"{name.replace('-', '_')}-{version}-{tag}.whl"
        require(Path(filename).name == expected, f"Wheel filename/tag mismatch: {name}")


def check_wheel(name, filename):
    with zipfile.ZipFile(filename) as wheel:
        members = wheel.namelist()
        require(len(set(members)) == len(members), "Duplicate wheel members")
        metadata_paths = [p for p in members if p.endswith(".dist-info/METADATA")]
        require(len(metadata_paths) == 1, "Expected exactly one METADATA")
        check_metadata(name, BytesParser().parsebytes(wheel.read(metadata_paths[0])))
        record = metadata_paths[0].removesuffix("METADATA") + "RECORD"
        rows = list(csv.reader(io.StringIO(wheel.read(record).decode())))
        require({row[0] for row in rows} == {p for p in members if not p.endswith("/")}, "Incomplete wheel RECORD")
        for path, hashed, size in rows:
            if path == record:
                require(not hashed and not size, "RECORD must not hash itself")
                continue
            data = wheel.read(path)
            expected = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            require(hashed == expected and size == str(len(data)), f"Bad RECORD: {path}")
        native = {p for p in members if p.endswith(".so") or p == "tensorboard_data_server/bin/server"}
        expected_native = ARTIFACTS[name][1]
        require(native == {expected_native}, f"Unexpected/missing native members: {name}: {sorted(native)}")
        check_elf(wheel.read(expected_native), expected_native)
        wheel_metadata = BytesParser().parsebytes(wheel.read(metadata_paths[0].removesuffix("METADATA") + "WHEEL"))
        check_tags(name, wheel_metadata, filename)
    return Path(filename).name


def check_installed():
    for name in PACKAGES:
        installed = importlib.metadata.distribution(name)
        check_metadata(name, installed.metadata)
        direct = json.loads(installed.read_text("direct_url.json") or "{}")
        expected = (ROOT / name).resolve().as_uri()
        require(
            urllib.parse.unquote(direct.get("url", "")).rstrip("/") == urllib.parse.unquote(expected),
            f"Expected local source origin for {name}, got {direct}",
        )
        require(not direct.get("dir_info", {}).get("editable", False), f"Unexpected editable native package: {name}")
        files = list(installed.files or [])
        native = {str(p) for p in files if str(p).endswith(".so") or str(p) == "tensorboard_data_server/bin/server"}
        expected_native = ARTIFACTS[name][1]
        require(native == {expected_native}, f"Unexpected/missing installed native members: {name}")
        check_elf(Path(installed.locate_file(expected_native)).read_bytes(), expected_native)
        check_tags(name, BytesParser().parsebytes((installed.read_text("WHEEL") or "").encode()))
    vllm = importlib.metadata.distribution("vllm")
    require(
        any(canonical_requirement(r) == "outlines-core==0.2.14" for r in vllm.requires or []),
        "vLLM's genuine Outlines dependency has changed",
    )
    print("Exact local versions, genuine dependencies, native files and noneditable source origins verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--package", choices=PACKAGES)
    args = parser.parse_args()
    try:
        if args.wheel:
            require(args.package is not None, "--wheel needs --package")
            print(check_wheel(args.package, args.wheel))
        else:
            check_installed()
    except (RuntimeError, OSError, importlib.metadata.PackageNotFoundError) as exc:
        sys.exit(f"Native TLS verification: {exc}")
