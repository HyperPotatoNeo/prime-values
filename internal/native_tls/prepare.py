"""Explicit, isolated preparation for the provisional native TLS build profile.

No downloads happen on import, in a build hook, or in the runtime check. Run
``prepare.py bootstrap`` deliberately, then evaluate ``prepare.py env`` before
ordinary ``uv sync --locked``. No rustup or global package installation is used.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGES = ("openai-harmony", "outlines-core", "tensorboard-data-server")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def manifest():
    return json.loads((ROOT / "toolchain.json").read_text())


def profile_id():
    h = hashlib.sha256()
    for name in ("toolchain.json", "sources.json", "prepare.py", "verify.py", "maturin_backend.py"):
        h.update(name.encode() + b"\0" + (ROOT / name).read_bytes())
    return h.hexdigest()


def verify_sources():
    data = json.loads((ROOT / "sources.json").read_text())
    require(data.get("schema") == 2, "Unsupported source manifest schema")
    require(digest(ROOT / "source.patch") == data["source_patch_sha256"], "Source patch hash mismatch")
    for name in PACKAGES:
        tree = ROOT / name
        actual = {}
        for path in tree.rglob("*"):
            require(not path.is_symlink(), f"Symlink in source: {path}")
            if path.is_file():
                require("__pycache__" not in path.parts, f"Generated file in immutable source: {path}")
                actual[str(path.relative_to(tree))] = digest(path)
        expected = {path: record["sha256"] for path, record in data["packages"][name]["files"].items()}
        require(actual == expected, f"Source files changed in {name}; review and renew manifest/version")
        project = tomllib.loads((tree / "pyproject.toml").read_text())
        tools = manifest()["python_build_tools"]
        names = (
            ["maturin", "cmake"] if name != "tensorboard-data-server" else ["setuptools", "wheel", "packaging", "cmake"]
        )
        requirements = [f"{n} @ {tools[n]['url']}#sha256={tools[n]['sha256']}" for n in names]
        require(project["build-system"]["requires"] == requirements, f"Unpinned build requirements: {name}")
        cargo = tomllib.loads((tree / "Cargo.lock").read_text())
        for package in cargo["package"]:
            if "source" in package:
                require(
                    package["source"] == "registry+https://github.com/rust-lang/crates.io-index"
                    and len(package.get("checksum", "")) == 64,
                    f"Unpinned Cargo input in {name}: {package['name']}",
                )
    return data


def check_cooldown(now=None):
    data = manifest()
    cutoff = (now or dt.datetime.now(dt.timezone.utc)) - dt.timedelta(days=data["cooldown_days"])
    for name, item in data["python_build_tools"].items():
        require(
            dt.datetime.fromisoformat(item["uploaded"].replace("Z", "+00:00")) <= cutoff,
            f"Build tool {name} has not passed the seven-day cooldown",
        )
    for name, item in data.get("additional_security_crates", {}).items():
        require(
            dt.datetime.fromisoformat(item["published"].replace("Z", "+00:00")) <= cutoff,
            f"Security crate {name} has not passed the seven-day cooldown",
        )
    require(
        dt.datetime.fromisoformat(data["rust"]["released"].replace("Z", "+00:00")) <= cutoff,
        "Rust release has not passed the seven-day cooldown",
    )


def check_platform():
    check_build_overrides(os.environ)
    data = manifest()
    supported = data["platform"]
    require(
        platform.system() == supported["system"] and platform.machine() == supported["machine"],
        "Native TLS profile requires Linux x86_64; no public-wheel fallback is permitted",
    )
    require(
        platform.python_implementation() == "CPython" and platform.python_version() == data["python"],
        f"Build profile requires CPython {data['python']}",
    )
    require(list(platform.libc_ver()) == supported["libc"], "Unvalidated libc: use the pinned Debian trixie builder")
    release = platform.freedesktop_os_release()
    require(
        release.get("ID") == supported["os_id"] and release.get("VERSION_ID") == supported["os_version"],
        "Unvalidated OS: use the pinned Debian trixie builder",
    )
    for compiler in ("/usr/bin/gcc", "/usr/bin/g++"):
        version = subprocess.check_output([compiler, "-dumpfullversion"], text=True).strip()
        require(version == supported["gcc"], f"Unexpected compiler {compiler}: {version}")


def cache_root(value=None):
    path = Path(value or os.environ.get("PRIME_NATIVE_TLS_CACHE", ROOT.parents[1] / ".native-tls")).absolute()
    require(not path.is_symlink(), "Tool cache must not be a symlink")
    if path.exists():
        require(path.is_dir() and path.stat().st_uid == os.getuid(), "Tool cache must be owned by this user")
        require(path.stat().st_mode & 0o077 == 0, "Tool cache must have mode 0700")
    return path


def tool_root(cache):
    return cache / profile_id()


def fetch(item, directory):
    require(item["url"].startswith("https://static.rust-lang.org/"), "Unexpected Rust download host")
    path = directory / item["filename"]
    with urllib.request.urlopen(item["url"], timeout=90) as response, path.open("wb") as output:
        shutil.copyfileobj(response, output)
    require(digest(path) == item["sha256"], f"Hash mismatch: {item['filename']}")
    return path


def installed_files(path):
    result = {}
    for item in sorted(path.rglob("*")):
        relative = str(item.relative_to(path))
        if item.is_symlink():
            require(item.resolve().is_relative_to(path.resolve()), f"External toolchain symlink: {item}")
            result[relative] = {"symlink": os.readlink(item)}
        elif item.is_file():
            result[relative] = {"sha256": digest(item), "mode": item.stat().st_mode & 0o777}
    return result


def verify_tools(cache):
    target = tool_root(cache)
    marker = target / "complete.json"
    require(marker.is_file(), "Owned toolchain is absent; explicitly run prepare.py bootstrap first")
    saved = json.loads(marker.read_text())
    require(saved["profile"] == profile_id(), "Prepared toolchain profile mismatch")
    require(installed_files(target / "rust") == saved["rust_files"], "Prepared Rust toolchain files changed")
    for tool in ("rustc", "cargo", "rustfmt"):
        result = subprocess.check_output([str(target / "rust/bin" / tool), "--version"], text=True).strip()
        require(result == saved["versions"][tool], f"Prepared {tool} identity changed")
    return target


def environment(cache):
    target = verify_tools(cache)
    return {
        "PRIME_NATIVE_TLS_CACHE": str(cache),
        "PRIME_NATIVE_TLS_PROFILE": profile_id(),
        "PRIME_NATIVE_TLS_PYTHON": str(Path(sys.executable).resolve()),
        "HOME": str(target / "home"),
        "CARGO_HOME": str(target / "cargo"),
        "CARGO_NET_OFFLINE": "true",
        "RUSTUP_HOME": str(target / "unused-rustup"),
        "CARGO_TARGET_DIR": str(target / "target"),
        "RUSTC": str(target / "rust/bin/rustc"),
        "RUSTDOC": str(target / "rust/bin/rustdoc"),
        "RUSTFMT": str(target / "rust/bin/rustfmt"),
        "CC": "/usr/bin/gcc",
        "CXX": "/usr/bin/g++",
        "MATURIN_NO_INSTALL_RUST": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_PYTHON": str(Path(sys.executable).resolve()),
        "UV_CACHE_DIR": str(target / "uv-cache"),
        "UV_LINK_MODE": "copy",
        "TMPDIR": str(target / "tmp"),
        "PATH": str(target / "rust/bin") + ":/usr/local/bin:/usr/bin:/bin",
    }


def check_build_overrides(environ):
    allowed = {
        "CARGO_HOME",
        "CARGO_TARGET_DIR",
        "CARGO_BUILD_JOBS",
        "CARGO_NET_OFFLINE",
        "RUSTC",
        "RUSTDOC",
        "RUSTFMT",
        "RUSTUP_HOME",
        "CC",
        "CXX",
        "MATURIN_NO_INSTALL_RUST",
    }
    prefixes = (
        "CARGO_",
        "RUST",
        "CC_",
        "CXX_",
        "CFLAGS",
        "CXXFLAGS",
        "CPPFLAGS",
        "LDFLAGS",
        "LD_",
        "DYLD_",
        "CMAKE",
        "PKG_CONFIG",
        "PYO3_",
        "MATURIN_",
        "OPENSSL_",
        "AWS_LC_",
        "BINDGEN_",
        "LIBCLANG_",
        "CROSS_",
        "AR_",
        "RANLIB_",
    )
    for name, value in environ.items():
        if (
            value
            and name not in allowed
            and (
                name.startswith(prefixes) or name in {"AR", "AS", "LD", "NM", "RANLIB", "STRIP", "MAKEFLAGS", "MFLAGS"}
            )
        ):
            raise RuntimeError(f"Unsupported build override {name}")
    if environ.get("CARGO_BUILD_JOBS"):
        require(
            environ["CARGO_BUILD_JOBS"].isdigit() and int(environ["CARGO_BUILD_JOBS"]) > 0,
            "CARGO_BUILD_JOBS must be a positive integer",
        )
    require(environ.get("CARGO_NET_OFFLINE", "false") in {"false", "true"}, "Invalid CARGO_NET_OFFLINE")


def check_build():
    check_platform()
    check_cooldown()
    verify_sources()
    cache = cache_root()
    expected = environment(cache)
    for name, value in expected.items():
        if name not in ("PATH", "UV_PYTHON", "PRIME_NATIVE_TLS_PYTHON"):
            require(os.environ.get(name) == value, f"Missing/changed {name}; evaluate prepare.py env first")
    require(
        Path(shutil.which("cargo") or "/missing").resolve() == tool_root(cache) / "rust/bin/cargo",
        "cargo must come from the owned, verified toolchain",
    )
    check_build_overrides(os.environ)
    for base in [ROOT, *ROOT.parents, Path(os.environ["CARGO_HOME"])]:
        for relative in (".cargo/config", ".cargo/config.toml", "config", "config.toml"):
            if relative.startswith(".cargo/") or base == Path(os.environ["CARGO_HOME"]):
                require(not (base / relative).exists(), f"Unexpected Cargo configuration: {base / relative}")
    return tool_root(cache)


def bootstrap(cache):
    check_platform()
    check_cooldown()
    verify_sources()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = tool_root(cache)
        if (target / "complete.json").exists():
            verify_tools(cache)
            return
        require(not target.exists(), f"Incomplete toolchain at {target}; inspect it rather than overwriting")
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=cache) as temporary:
            staging = Path(temporary)
            for item in manifest()["rust"]["components"]:
                archive = fetch(item, staging)
                with tarfile.open(archive) as source:
                    source.extractall(staging, filter="data")
                subprocess.run(
                    [
                        "/bin/sh",
                        str(staging / item["filename"].removesuffix(".tar.xz") / "install.sh"),
                        "--prefix=" + str(staging / "rust"),
                        "--disable-ldconfig",
                    ],
                    check=True,
                    stdout=sys.stderr,
                    env={"PATH": "/usr/bin:/bin", "HOME": str(staging)},
                )
            versions = {
                name: subprocess.check_output([str(staging / "rust/bin" / name), "--version"], text=True).strip()
                for name in ("rustc", "cargo", "rustfmt")
            }
            require(
                versions["rustc"].startswith("rustc 1.99.1 ") and versions["cargo"].startswith("cargo 1.99.1 "),
                "Official Rust input version mismatch",
            )
            (staging / "complete.json").write_text(
                json.dumps(
                    {"profile": profile_id(), "versions": versions, "rust_files": installed_files(staging / "rust")},
                    indent=2,
                )
                + "\n"
            )
            for directory in ("home", "cargo", "target", "tmp", "uv-cache", "unused-rustup"):
                (staging / directory).mkdir(mode=0o700)
            staging.rename(target)
    verify_tools(cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "bootstrap", "env", "fetch", "check"))
    parser.add_argument("--cache")
    args = parser.parse_args()
    if args.command == "verify":
        verify_sources()
        check_cooldown()
        print("Source, Cargo and Python build-tool identities verified")
        return
    check_platform()
    cache = cache_root(args.cache)
    if args.command == "bootstrap":
        bootstrap(cache)
    elif args.command == "env":
        verify_sources()
        check_cooldown()
        for name, value in environment(cache).items():
            print(f"export {name}={shlex.quote(value)}")
    elif args.command == "fetch":
        target = check_build()
        env = dict(os.environ, CARGO_NET_OFFLINE="false")
        for package in PACKAGES:
            subprocess.run(
                [
                    str(target / "rust/bin/cargo"),
                    "fetch",
                    "--locked",
                    "--manifest-path",
                    str(ROOT / package / "Cargo.toml"),
                ],
                env=env,
                check=True,
            )
        # Maturin asks for unfiltered metadata, including non-host dependencies.
        # Fetch the whole lock above, then prove its metadata closure is offline.
        env = dict(os.environ, CARGO_NET_OFFLINE="true")
        for package in PACKAGES:
            subprocess.run(
                [
                    str(target / "rust/bin/cargo"),
                    "metadata",
                    "--frozen",
                    "--format-version",
                    "1",
                    "--manifest-path",
                    str(ROOT / package / "Cargo.toml"),
                ],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        verify_sources()
    else:
        check_build()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Native TLS profile: {exc}")
