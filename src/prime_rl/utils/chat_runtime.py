"""Configuration gate for the explicitly activated, prepared NullHarness profile."""

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _verify_prepared_state(root):
    # Flags alone are not an attestation. In an activated ordinary process,
    # verify source/profile/receipt and physical files before loading any task.
    verifier = Path(__file__).resolve().parents[3] / "internal/chat_runtime/prepare.py"
    result = subprocess.run(
        [sys.executable, "-B", str(verifier), "check", "--root", str(root)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        if not verifier.is_file():
            raise ValueError(
                "The restricted chat profile requires the full Proximax source environment. "
                "Run its internal/chat_runtime/prepare.py launch wrapper from that source environment."
            )
        raise ValueError(f"Prepared chat runtime verification failed: {result.stderr.strip()[-2000:]}")


def validate_prepared_chat_config(config, agents, harnesses, scripts_dir=None):
    """Run before loading tasks or starting workers; other profiles are unchanged."""
    if not (value := os.environ.get("PRIME_CHAT_RUNTIME")):
        return
    root = Path(value)
    if not root.is_absolute() or root != root.resolve():
        raise ValueError("PRIME_CHAT_RUNTIME requires a stable canonical absolute runtime root")
    expected = {
        "HOME": str(root / "home"),
        "UV_CACHE_DIR": str(root / "uv-cache"),
        "UV_PYTHON": str(Path(sys._base_executable).resolve()),
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_LOCKED": "true",
        "UV_NO_BUILD": "true",
        "UV_NO_CONFIG": "true",
        "UV_EXCLUDE_NEWER": "7 days",
        "UV_LINK_MODE": "copy",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for name, wanted in expected.items():
        if os.environ.get(name) != wanted:
            raise ValueError(f"Prepared chat runtime requires {name}={wanted!r}; use its launch wrapper")
    expected_scripts = root / "home/.cache/verifiers/runtimes/scripts"
    if scripts_dir is None or Path(scripts_dir) != expected_scripts:
        raise ValueError(
            "Prepared chat runtime was activated after verifiers imported its cache path; use the launch wrapper"
        )
    if config.address is not None:
        raise ValueError("Prepared chat runtime supports spawned local workers, not an external env-server address")
    protected = {
        "HOME",
        "PATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "XDG_CACHE_HOME",
        "PRIME_CHAT_RUNTIME",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "PIP_CERT",
        "AWS_CA_BUNDLE",
        "GIT_SSL_CAINFO",
        "GIT_SSL_CAPATH",
        "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH",
    }
    for name, agent in agents.items():
        if agent.runtime.type != "subprocess":
            raise ValueError(f"Prepared chat runtime requires the local subprocess runtime for agent {name}")
        harness = harnesses[name]
        if harness.id != "null":
            raise ValueError(f"Prepared chat runtime currently supports only NullHarness, not {harness.id!r}")
        for key in harness.resolved_env:
            if key in protected or key.startswith(("UV_", "PYTHON", "SSL_", "LD_")):
                raise ValueError(f"Prepared chat runtime forbids protected harness resolved_env override: {key}")

    _verify_prepared_state(str(root))
