#!/usr/bin/env bash
set -euo pipefail

component_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$component_root"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'The provisional native TLS profile requires the pinned Debian trixie x86_64 builder and CUDA 13. See internal/native_tls/README.md.' >&2
  exit 1
fi
# Preparation is explicit and does not download anything here.
python_bin="${PRIME_NATIVE_TLS_PYTHON:-python3.12}"
environment="$("$python_bin" internal/native_tls/prepare.py env)"
eval "$environment"
"$python_bin" internal/native_tls/prepare.py check
# Keep this environment independent of other Python and CUDA environments.
export UV_PROJECT_ENVIRONMENT="$component_root/.venv"
# FA3 and FA4 back automatic attention selection on SM90 (see docs/attention.md).
uv sync --locked --extra flash-attn --extra flash-attn-3 --extra flash-attn-4 --extra envs
uv run --locked --no-sync python internal/native_tls/verify.py
uv run --locked --no-sync python scripts/check_certificate_trust.py
uv run --locked --no-sync python scripts/check_install.py
