"""Validate the local profile, then delegate unchanged to official Maturin.

Only builds from the complete checked-out native_tls tree are supported. This is
not a source downloader, a metadata override, or an independently publishable
backend. Static PEP 621 metadata lets uv lock without importing this module.
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location("proximax_tls_" + name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_wheel(package, wheel_directory, config_settings=None, metadata_directory=None):
    if config_settings:
        raise RuntimeError("This provisional profile does not accept build overrides")
    prepare = load("prepare")
    prepare.require(Path.cwd().resolve() == ROOT / package, "Build from the complete repository source tree")
    prepare.check_build()
    import maturin

    wheel = maturin.build_wheel(wheel_directory, config_settings, metadata_directory)
    load("verify").check_wheel(package, Path(wheel_directory) / wheel)
    prepare.verify_sources()
    return wheel


def unsupported(*args, **kwargs):
    raise RuntimeError(
        "Only noneditable wheel builds from the complete native_tls source tree are supported; "
        "sdist, editable and standalone package exports are deliberately unsupported"
    )
