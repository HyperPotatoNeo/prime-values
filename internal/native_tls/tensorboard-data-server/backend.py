"""Thin PEP 517 adapter for TensorBoard's unchanged official wheel builder."""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE.parent / "sources.json").is_file():
    raise RuntimeError("Build from the complete native_tls source tree; standalone exports are unsupported")


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    if config_settings:
        raise RuntimeError("This provisional profile does not accept build overrides")
    prepare = load("prepare")
    target = prepare.check_build()
    subprocess.run(
        [str(target / "rust/bin/cargo"), "build", "--release", "--frozen", "--bin", "rustboard"], cwd=HERE, check=True
    )
    # Use a fresh output directory: never select a stale wheel from a prior build.
    with tempfile.TemporaryDirectory(dir=target / "tmp") as temporary:
        subprocess.run(
            [
                sys.executable,
                str(HERE / "pip_package/build.py"),
                "--server-binary",
                str(target / "target/release/rustboard"),
                "--out-dir",
                temporary,
                "--platform",
                "linux",
                "--cpu",
                "x86_64",
            ],
            cwd=HERE,
            check=True,
        )
        wheels = list(Path(temporary).glob("*.whl"))
        prepare.require(len(wheels) == 1, "TensorBoard's official builder did not emit exactly one wheel")
        name = load("verify").check_wheel("tensorboard-data-server", wheels[0])
        prepare.verify_sources()
        destination = Path(wheel_directory) / name
        destination.write_bytes(wheels[0].read_bytes())
        return name


def unsupported(*args, **kwargs):
    raise RuntimeError(
        "Only noneditable wheel builds from the complete native_tls tree are supported; no sdists or standalone exports"
    )


build_sdist = unsupported
build_editable = unsupported
