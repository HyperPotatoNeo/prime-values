"""Local-only profile gate; actual wheel building remains official Maturin."""

import importlib.util
from pathlib import Path

shared = Path(__file__).resolve().parent.parent / "maturin_backend.py"
if not shared.is_file():
    raise RuntimeError("Build from the complete native_tls source tree; standalone exports are unsupported")
spec = importlib.util.spec_from_file_location("proximax_tls_maturin", shared)
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    return backend.build_wheel("openai-harmony", wheel_directory, config_settings, metadata_directory)


build_sdist = backend.unsupported
build_editable = backend.unsupported
