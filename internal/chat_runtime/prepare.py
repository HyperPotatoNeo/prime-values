"""Explicit preparation and read-only launch gate for the pinned verifiers chat script.

This is not an offline sandbox: upstream explicitly enables networking for its
locked sync. No resolver hooks, patched metadata or private runtime maps are used.
"""

from __future__ import annotations

# ruff: noqa: E402
# Even a direct invocation without -B must not write pyc files during preflight.
import sys

sys.dont_write_bytecode = True

import argparse
import ast
import base64
import csv
import hashlib
import importlib.metadata as metadata
import io
import json
import os
import platform
import re
import ssl
import stat
import subprocess
import tomllib
from importlib.machinery import PathFinder
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPONENT = HERE.parent.parent
IMPORT_ROOTS = ("src", "packages/proximax-configs/src", "internal")
EXTENSION_SOURCE_DIRS = ("packages/duel_rl/src", "tasks/nemotron", "tasks/rg_mix")
sys.path.insert(0, str(COMPONENT / "scripts"))
import check_certificate_trust as trust  # noqa: E402


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def profile():
    data = json.loads((HERE / "profile.json").read_text())
    require(data["schema"] == 1, "Unknown chat runtime profile")
    for name, expected in data["files"].items():
        require(digest(COMPONENT / name) == expected, f"Changed reviewed input: {name}")
    main = tomllib.loads((COMPONENT / "uv.lock").read_text())
    script = tomllib.loads((HERE / "chat.py.lock").read_text())
    require(script["requires-python"] == ">=3.10", "Changed genuine upstream Python metadata")
    require(script.get("options", {}).get("exclude-newer-span") == "P7D", "Script lock lost cooldown")
    packages = {p["name"]: p for p in script["package"]}
    require(len(packages) == len(script["package"]), "Unreviewed split script package resolution")
    require({n: p["version"] for n, p in packages.items()} == data["locked_versions"], "Changed script closure")
    main_by_name = {p["name"]: p for p in main["package"]}
    for name in data["linux_packages"]:
        candidate, parent = packages[name], main_by_name[name]
        require(candidate["version"] == parent["version"], f"Main version mismatch: {name}")
        require(
            candidate["source"] == parent["source"] == {"registry": "https://pypi.org/simple"}, f"Wrong origin: {name}"
        )
        # Universal script metadata can include wheels for inactive Python 3.10.
        # Every wheel that the reviewed Linux 3.12 target can install is bound
        # separately; no hand-edited/trimmed version of the main lock is used.
        hashes = {w["hash"] for w in parent.get("wheels", [])}
        for wheel in data["linux_wheels"][name]:
            require(wheel["hash"] in hashes and wheel in candidate.get("wheels", []), f"Main wheel mismatch: {name}")
    tilelang = data["tilelang_pythonpath"]
    parent = main_by_name["tilelang"]
    require(
        parent["version"] == tilelang["version"]
        and parent["source"] == {"registry": "https://pypi.org/simple"}
        and tilelang["wheel"] in parent["wheels"],
        "Changed main TileLang wheel",
    )
    return data


def source_binding(data):
    dist = metadata.distribution("verifiers")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    require(origin.get("vcs_info", {}).get("commit_id") == data["verifiers_commit"], "Wrong installed verifiers commit")
    sources = {}
    for name, expected in data["verifiers_files"].items():
        path = Path(dist.locate_file(name))
        require(digest(path) == expected, f"Changed installed verifiers source: {name}")
        sources[name] = path.read_text()
    launch = ast.parse(sources["verifiers/v1/harnesses/utils/launch.py"])
    header = next(
        ast.literal_eval(n.value)
        for n in launch.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CHAT_PROGRAM" for t in n.targets)
    )
    bundled = (
        header
        + "\n".join(sources[f"verifiers/v1/harnesses/utils/{n}.py"] for n in ("mcp", "compaction", "core"))
        + "\n"
    )
    require(bundled.encode() == (HERE / "chat.py").read_bytes(), "Installed genuine CHAT_PROGRAM_SOURCE changed")


def absolute(path):
    path = Path(path)
    require(
        path.is_absolute() and path == path.resolve(), f"Use a stable canonical absolute path, without symlinks: {path}"
    )
    return path


def owned(path):
    path = absolute(path)
    require(path.is_dir() and path.stat().st_uid == os.getuid(), f"Not an owned directory: {path}")
    require(stat.S_IMODE(path.stat().st_mode) & 0o077 == 0, f"Runtime root must be private (0700): {path}")
    return path


def settings(root, python):
    home = root / "home"
    return {
        "HOME": str(home),
        "UV_CACHE_DIR": str(root / "uv-cache"),
        "UV_PYTHON": str(python),
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_LOCKED": "true",
        "UV_NO_BUILD": "true",
        "UV_EXCLUDE_NEWER": "7 days",
        "UV_LINK_MODE": "copy",
        "UV_NO_CONFIG": "true",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PRIME_CHAT_RUNTIME": str(root),
    }


def environment(root, python):
    wanted = settings(root, python)
    for name, value in os.environ.items():
        if name.startswith("UV_"):
            # UV_OFFLINE is deliberately not enforced: upstream forces false.
            require(
                name in ("UV_OFFLINE", "UV_TOOL_BIN_DIR")
                or (name == "UV_RUN_RECURSION_DEPTH" and value == "1")
                or (name == "UV_NO_SYNC" and value in ("true", "1"))
                or (name == "UV_PROJECT_ENVIRONMENT" and Path(value).resolve() == Path(sys.prefix).resolve())
                or (name in wanted and value == wanted[name]),
                f"Unsafe or conflicting override: {name}; use a clean launch environment",
            )
    for name in (
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "CONDA_PREFIX",
        "XDG_CACHE_HOME",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "SSLKEYLOGFILE",
        "PYTHONINSPECT",
    ):
        require(not os.environ.get(name), f"Unsupported runtime override: {name}")
    require(
        not os.environ.get("VIRTUAL_ENV") or Path(os.environ["VIRTUAL_ENV"]).resolve() == Path(sys.prefix).resolve(),
        "Foreign active virtual environment",
    )
    env = {**os.environ, **wanted}
    env.pop("VIRTUAL_ENV", None)
    # These govern the already selected main environment. They must not steer
    # upstream's separate script sync, which has its own immutable lock/cache.
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.pop("UV_NO_SYNC", None)
    # Official uv images set this tools-only installation destination. In uv
    # 0.13.6 only uv-tool-commands consumes it, never script sync/python find.
    # Accept inherited image ENV, but keep it out of the prepared child tree.
    env.pop("UV_TOOL_BIN_DIR", None)
    # Do not replace the user's home or install a tool globally. This HOME is
    # scoped to this one explicitly prepared run and all its local workers.
    env["PATH"] = f"{root / 'home/.local/bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}"
    return env


def tilelang_python_path():
    # This is the installed Linux 3.12 wheel's own PYTHONPATH addition, not an
    # arbitrary site-packages directory or another script dependency.
    return Path(sys.prefix) / "lib/python3.12/site-packages/tilelang/3rdparty/tvm/python"


def check_tilelang_python_path(data, path):
    binding = data["tilelang_pythonpath"]
    site = absolute(Path(sys.prefix) / "lib/python3.12/site-packages")
    dist_info = absolute(site / f"tilelang-{binding['version']}.dist-info")
    dist = metadata.Distribution.at(dist_info)
    require(dist.version == binding["version"], "Wrong installed TileLang version")
    require(not dist.read_text("direct_url.json"), "TileLang must use the locked registry wheel")
    for name, expected in binding["identity_files"].items():
        installed = absolute(site / name)
        require(digest(installed) == expected, f"Changed installed TileLang identity: {name}")
    files = source_importables(path)
    content = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    require(
        hashlib.sha256(content).hexdigest() == binding["importables_sha256"],
        "Changed installed TileLang TVM importable content or membership",
    )


def source_python_paths(data):
    if "PYTHONPATH" not in os.environ:
        return []
    allowed = {COMPONENT / root for root in IMPORT_ROOTS}
    tilelang = tilelang_python_path()
    paths = []
    for value in os.environ["PYTHONPATH"].split(os.pathsep):
        path = Path(value)
        require(
            value
            and value == str(path)
            and path.is_absolute()
            and path == path.resolve()
            and path.is_dir()
            and (path in allowed or path == tilelang),
            "PYTHONPATH must contain only reviewed absolute component sources or the verified main TileLang TVM path, "
            "without empty entries",
        )
        if path == tilelang and path not in paths:
            check_tilelang_python_path(data, path)
        paths.append(path)
    return paths


def source_importables(root):
    files = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), f"Unreviewed source symlink: {path}")
        if "__pycache__" in path.parts:
            continue
        if path.is_file() and path.suffix in (".py", ".pyi", ".pyc", ".pth", ".so", ".pyd", ".dll", ".dylib"):
            files[str(path.relative_to(root))] = digest(path)
    return files


def check_import_paths(data, script_directory=None):
    paths = source_python_paths(data)
    if paths:
        inventory = json.loads((HERE / "source-files.json").read_text())
        # The source checkout's compatibility packages resolve modules from their
        # physical packages. Check both sides of each alias as well as the editable
        # RG task package, even when only one checkout root is on PYTHONPATH.
        if any(path != tilelang_python_path() for path in paths):
            for relative in (*IMPORT_ROOTS, *EXTENSION_SOURCE_DIRS):
                physical = COMPONENT / relative
                require(
                    physical.is_dir() and physical == physical.resolve(), f"Invalid extension source path: {physical}"
                )
                if physical not in paths:
                    paths.append(physical)
        for path in paths:
            if path == tilelang_python_path():
                continue  # Bound to the main wheel above, not the component inventory.
            require(
                source_importables(path) == inventory[str(path.relative_to(COMPONENT))],
                f"Reviewed source path changed: {path}",
            )
    if script_directory is not None:
        expected = {data["script_sha256"] + ".py", data["script_sha256"] + ".py.lock"}
        for entry in script_directory.iterdir():
            if entry.name in expected:
                continue
            temporary = re.fullmatch(re.escape(data["script_sha256"]) + r"\.py\.[0-9a-f]{32}\.tmp", entry.name)
            require(
                temporary and not entry.is_symlink() and entry.is_file() and digest(entry) == data["script_sha256"],
                "Unexpected files in prepared script directory",
            )
        paths.append(script_directory)
    modules = set(sys.stdlib_module_names) | {"sitecustomize", "usercustomize"}
    for name in data["linux_packages"]:
        for entry in metadata.distribution(name).files or []:
            first = str(entry).split("/", 1)[0]
            if not first.endswith((".dist-info", ".data")):
                module = first.split(".", 1)[0]
                if module.isidentifier() and module != "__pycache__":
                    modules.add(module)
    for directory in paths:
        for name in modules:
            require(
                PathFinder.find_spec(name, [str(directory)]) is None,
                f"Source/script path shadows verified dependency {name}: {directory}",
            )


def platform_check(data):
    require(
        sys.version_info[:3] == tuple(map(int, data["python"].split("."))),
        "Use the reviewed Python 3.12.16 main environment",
    )
    require(
        platform.system() == "Linux" and platform.machine() == "x86_64",
        "Chat runtime profile supports Linux x86_64 only",
    )
    base = Path(sys._base_executable).resolve()
    require(base.is_file(), "Missing base Python executable")
    return base


def tool_check(path, data):
    require(path.is_file() and not path.is_symlink(), "Missing regular pinned uv executable")
    require(digest(path) == data["uv_linux_sha256"], "Unreviewed effective uv executable")
    result = subprocess.run([str(path), "--version"], check=True, text=True, capture_output=True)
    require(result.stdout.startswith(f"uv {data['uv']} "), "Unexpected effective uv version")
    for args in (("sync", "--help"), ("python", "find", "--help")):
        help_text = subprocess.run([str(path), *args], check=True, text=True, capture_output=True).stdout
        require("--script" in help_text, "Pinned uv failed upstream script support probe; refuse installer fallback")


def scan_tree(root):
    """Scan all physical files, including untracked native libraries, read-only."""
    count = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        content = path.read_bytes()
        for label, key in trust.DISTRUSTED_ROOT_KEYS.items():
            _, start, end = trust.der_element(key, 0)
            require(key[start:end] not in content, f"Distrusted embedded {label}: {path}")
        if b"-----BEGIN CERTIFICATE-----" in content:
            for pem in trust.PEM.findall(content):
                try:
                    der = ssl.PEM_cert_to_DER_cert(pem.decode("ascii"))
                except (ValueError, UnicodeError):
                    continue  # A source-code placeholder is not a certificate.
                try:
                    trust.check_der([der], str(path))
                except ValueError as exc:
                    if "Distrusted" in str(exc) or "Compromised" in str(exc):
                        raise
        count += 1
    return count


def validate_script_tree(prefix, base):
    prefix = absolute(prefix)
    for path in prefix.rglob("*"):
        if not path.is_symlink():
            continue
        target = path.resolve(strict=True)
        # uv may use lib64 -> lib. Its real internal target is included in the
        # physical walk, unlike an external site-packages directory.
        if target.is_relative_to(prefix):
            continue
        python_link = path.parent == prefix / "bin" and path.name in ("python", "python3", "python3.12")
        require(python_link and target == base and target.is_file(), f"External script environment symlink: {path}")


def tree_hashes(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            result[str(path.relative_to(root))] = {
                "symlink": os.readlink(path),
                "target_sha256": digest(path) if path.is_file() else None,
            }
        elif path.is_file():
            result[str(path.relative_to(root))] = digest(path)
    return result


def distribution_records(dist):
    """Verify wheel payload hashes, without comparing generated launcher shebangs."""
    result = {}
    for name, encoded, size in csv.reader(io.StringIO(dist.read_text("RECORD") or "")):
        path = Path(dist.locate_file(name))
        if not encoded:
            require(name.endswith(("/RECORD", ".pyc")), f"Unhashed wheel payload: {name}")
            continue
        algorithm, value = encoded.split("=", 1)
        require(algorithm == "sha256", f"Unexpected wheel RECORD hash: {name}")
        actual = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
        require(actual == value, f"Changed installed payload: {name}")
        if name.startswith("../") or name.endswith(("/INSTALLER", "/REQUESTED", "/direct_url.json", "/uv_cache.json")):
            continue
        result[name] = value
    require(result, f"Missing wheel RECORD: {dist.metadata['Name']}")
    return result


def inspect_environment(data):
    require(sys.version_info[:3] == (3, 12, 16), "Wrong script Python version")
    require(sys.prefix != sys.base_prefix, "Not an isolated script environment")
    expected = {n: data["locked_versions"][n] for n in data["linux_packages"]}
    installed = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d for d in metadata.distributions()}
    require(
        {n: d.version for n, d in installed.items()} == expected,
        "Installed script closure differs from reviewed Linux graph",
    )
    records = {n: distribution_records(d) for n, d in installed.items()}
    trust.check_bundle(installed["certifi"].locate_file("certifi/cacert.pem"))
    paths = ssl.get_default_verify_paths()
    trust.check_default_context(paths)
    for value in (paths.cafile, paths.openssl_cafile, *trust.SYSTEM_BUNDLES):
        if value and Path(value).is_file():
            trust.check_bundle(value)
    directories = set()
    for value in (paths.capath, paths.openssl_capath, *trust.SYSTEM_DIRECTORIES):
        if value:
            directories.update(p for p in value.split(os.pathsep) if Path(p).is_dir())
    for name in trust.BUNDLE_ENV:
        if value := os.environ.get(name):
            trust.check_bundle(value)
    for name in trust.DIRECTORY_ENV:
        if value := os.environ.get(name):
            directories.update(value.split(os.pathsep))
    for directory in sorted(directories):
        trust.check_directory(directory)
    prefixes = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
    scans = {str(p): scan_tree(p) for p in prefixes}
    return {
        "interpreter": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "base_executable": str(Path(sys._base_executable).resolve()),
        "records": records,
        "scanned_files": scans,
    }


def inspect_child(interpreter, env, data):
    result = subprocess.run(
        [str(interpreter), "-I", "-B", str(HERE / "prepare.py"), "inspect"],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(result.stdout)
    require(Path(report["base_executable"]) == Path(env["UV_PYTHON"]), "Script uses a different base interpreter")
    for name, records in report["records"].items():
        parent = metadata.distribution(name)
        require(parent.version == data["locked_versions"][name], f"Main installed version mismatch: {name}")
        require(distribution_records(parent) == records, f"Main installed wheel payload mismatch: {name}")
    return report


def script_path(root, data):
    return root / "home/.cache/verifiers/runtimes/scripts" / (data["script_sha256"] + ".py")


def publish_bytes(path, data, mode=0o600):
    temporary = path.with_name(path.name + ".pending")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
    os.replace(temporary, path)


def prepare(root, uv):
    data = profile()
    base = platform_check(data)
    source_binding(data)
    check_import_paths(data)
    root = absolute(root)
    require(not root.exists(), "Preparation requires a new owned root; never repair a live runtime in place")
    uv = absolute(uv)
    tool_check(uv, data)
    env = environment(root, base)
    root.mkdir(mode=0o700, parents=False)
    path = script_path(root, data)
    path.parent.mkdir(parents=True)
    bin_dir = root / "home/.local/bin"
    bin_dir.mkdir(parents=True)
    publish_bytes(bin_dir / "uv", uv.read_bytes(), mode=0o700)
    publish_bytes(path, (HERE / "chat.py").read_bytes())
    publish_bytes(Path(str(path) + ".lock"), (HERE / "chat.py.lock").read_bytes())
    check_import_paths(data, path.parent)
    tool = str(bin_dir / "uv")
    subprocess.run(
        [tool, "sync", "--script", str(path), "--locked", "--no-config", "--no-build", "--python", str(base)],
        env=env,
        check=True,
    )
    found = subprocess.run(
        [tool, "python", "find", "--script", str(path), "--no-config"],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    interpreter = Path(found.stdout.strip())
    require(
        interpreter.is_absolute() and interpreter.is_relative_to(root / "uv-cache"),
        "uv did not select its owned cached script interpreter",
    )
    prefix = absolute(interpreter.parent.parent)
    require(
        prefix.is_relative_to(root / "uv-cache") and prefix != Path(sys.prefix).resolve(),
        "Script environment escaped its owned cache",
    )
    validate_script_tree(prefix, base)
    report = inspect_child(interpreter, env, data)
    require(Path(report["prefix"]) == prefix, "Script reported a different environment prefix")
    require(
        prefix.is_relative_to(root / "uv-cache") and prefix != Path(sys.prefix),
        "Script environment must be separate from main",
    )
    receipt = {
        "schema": 1,
        "root": str(root),
        "profile_sha256": digest(HERE / "profile.json"),
        "main_prefix": sys.prefix,
        "python": str(base),
        "python_sha256": digest(base),
        "interpreter": str(interpreter),
        "prefix": str(prefix),
        "files": tree_hashes(prefix),
        "base_files": tree_hashes(Path(report["base_prefix"])),
        "inspection": report,
    }
    publish_bytes(root / "receipt.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
    return check(root)


def check(root):
    data = profile()
    base = platform_check(data)
    source_binding(data)
    root = owned(root)
    absolute(root / "home")
    absolute(root / "uv-cache")
    absolute(root / "receipt.json")
    receipt = json.loads((root / "receipt.json").read_text())
    require(receipt["schema"] == 1 and receipt["root"] == str(root), "Runtime moved or receipt changed")
    require(receipt["profile_sha256"] == digest(HERE / "profile.json"), "Changed reviewed runtime profile")
    require(receipt["main_prefix"] == sys.prefix, "Different main environment; prepare a new runtime")
    require(receipt["python"] == str(base) and receipt["python_sha256"] == digest(base), "Base Python changed")
    env = environment(root, base)
    tool_check(root / "home/.local/bin/uv", data)
    path = script_path(root, data)
    absolute(path)
    absolute(str(path) + ".lock")
    require(digest(path) == data["script_sha256"], "Missing/changed prepared script")
    require(digest(str(path) + ".lock") == digest(HERE / "chat.py.lock"), "Missing/changed adjacent script lock")
    check_import_paths(data, path.parent)
    interpreter = Path(receipt["interpreter"])
    prefix = absolute(receipt["prefix"])
    require(
        prefix.is_relative_to(root / "uv-cache")
        and interpreter.parent == prefix / "bin"
        and interpreter.name in ("python", "python3", "python3.12"),
        "Unexpected prepared interpreter path",
    )
    validate_script_tree(prefix, base)
    require(tree_hashes(prefix) == receipt["files"], "Script environment changed; prepare a new runtime")
    require(
        tree_hashes(Path(receipt["inspection"]["base_prefix"])) == receipt["base_files"],
        "Base Python installation changed",
    )
    report = inspect_child(interpreter, env, data)
    require(report == receipt["inspection"], "Script environment inspection changed")
    return {
        "status": "passed",
        "runtime": str(root),
        "interpreter": str(interpreter),
        "network": "Upstream locked sync enables networking; this is not an offline guarantee",
    }, env


def validate_launch_command(command):
    require(command[:1] == ["--"] and len(command) > 1, "launch requires -- MAIN_PYTHON [ARG ...]")
    executable = Path(command[1])
    current = Path(sys.executable)
    require(
        executable.parent.resolve() == current.parent.resolve() and executable.resolve() == current.resolve(),
        "launch requires the already-selected main Python executable; invoke uv run outside the wrapper, not inside it",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "launch", "inspect", "verify-profile"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--uv", type=Path)
    args, command = parser.parse_known_args(argv)
    try:
        if args.action == "inspect":
            print(json.dumps(inspect_environment(profile()), sort_keys=True))
            return 0
        if args.action == "verify-profile":
            profile()
            print("Reviewed chat source/lock profile is consistent")
            return 0
        require(args.root is not None, "--root is required")
        if args.action == "launch":
            validate_launch_command(command)
        if args.action == "prepare":
            require(args.uv is not None and not command, "prepare requires --uv and no command")
            report, env = prepare(args.root, args.uv)
        else:
            report, env = check(args.root)
        print(json.dumps(report, sort_keys=True), flush=True)
        if command and args.action in ("check", "launch"):
            require(command[:1] == ["--"] and len(command) > 1, "launch requires -- COMMAND [ARG ...]")
            os.execvpe(command[1], command[1:], env if args.action == "launch" else os.environ.copy())
        require(args.action != "launch", "launch requires -- COMMAND [ARG ...]")
        require(not command, "Unexpected command arguments")
    except (
        ValueError,
        OSError,
        ssl.SSLError,
        metadata.PackageNotFoundError,
        subprocess.CalledProcessError,
        KeyError,
    ) as exc:
        print(f"Chat runtime preflight failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
