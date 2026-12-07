---
name: install
description: Install and verify the isolated Proximax component environment and its pinned native dependencies.
---

# Install Proximax

Proximax has its own environment under `.venv`. Run these commands from the repository root.

| What you need | Where to start |
| --- | --- |
| Inspect recipe inputs on a laptop | [Python 3.12 preview](../../README.md#preview-a-run-on-a-laptop) |
| Resolve configs and run training on the supported Linux host | [Native training environment](#native-training-environment) |
| Validate the config wheel on the prepared Linux builder | [Isolated CPU config check](#isolated-cpu-config-check) |

## Native training environment

On the supported Debian trixie x86_64 builder, prepare the [pinned native toolchain](../../internal/native_tls/README.md#explicit-preparation-and-normal-installation). With its environment exports active, Python 3.12.16 and uv 0.13.6 or later, install into a fresh checkout:

```bash
bash scripts/install.sh
```

The script runs
`uv sync --locked --extra flash-attn --extra flash-attn-3 --extra flash-attn-4 --extra envs`
into the component's `.venv`,
then checks certificate trust and verifies actual dependency identities, source
locations and native configs. See the [native runtime validation procedure](../../internal/native_tls/VALIDATION.md) for image and environment requirements.

`src/` and local `packages/` remain editable. Verifiers, renderers,
prime-pydantic-config and reverse-text are installed from the immutable Git
revisions in `pyproject.toml` and `uv.lock`. These builds retain genuine Git-derived
versions; do not flatten those dependencies into source archives or fabricate
SCM versions. Changing a pin requires reviewing the new source and lock delta.

After installation:

```bash
uv run --locked --no-sync python scripts/check_install.py
uv run --locked --no-sync pytest tests/unit -m 'not gpu'
```

Start training from [native profiles](../../configs/native/README.md). Supported
native examples are reverse-text and RG mix; the latter requires a separately
prepared dataset. GPU execution and model capacity require their own checks.
No credentials or model downloads are part of the config-only install check.

## Isolated CPU config check

On the same prepared Linux builder, the config-only check needs no GPU. Keep the native environment exports active so the pinned Harmony source can build:

```bash
uv run --no-project --python 3.12 scripts/check_slim_install.py
```

It builds the config wheel, installs it and the exact native Git dependencies
into a new temporary environment, constrains selected package versions to the
component lock, runs `uv pip check`, and parses a real reverse-text config.
It checks that training libraries stay unimported and the slim SLURM template
remains absent. The temporary directory and JSON result are retained for review;
`--output NEW_DIRECTORY` chooses their location. This checks the pinned native
profile, not arbitrary minimum dependency versions or GPU execution.

## Dependency changes

The component preserves the Torch 2.13/CUDA 13, vLLM 0.32 and Transformers 5.19
family. FlashAttention 4 is pinned to the official `flash-attn-4==4.0.0b40`, which
accepts the locked TVM-FFI; do not move it without repeating the checks in
[attention selection](../../docs/attention.md). Optional historical extras and model
backends are not validated merely by installing them; do not add them to the
default setup or bypass native dependency constraints to make an import pass.

Review `pyproject.toml` and `uv.lock` together. Keep the existing supply-chain
cooldown policy, avoid unrelated package updates, and use `uv lock --check` after
changes. Preserve actual installation errors and declared metadata exceptions;
never repair installed package metadata or manually modify `.venv`.
