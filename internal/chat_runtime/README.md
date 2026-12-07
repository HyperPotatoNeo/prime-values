# Locked local chat runtime

A local NullHarness worker runs its chat script in a second Python environment. Prepare that environment once at its final absolute path, then launch the ordinary RL orchestrator through the prepared runtime. The supported profile uses Linux x86_64, Python 3.12.16, official uv 0.13.6 and the local subprocess backend.

| If you are… | Start here |
| --- | --- |
| Setting up a new host or source revision | Install the [main environment](../native_tls/README.md#explicit-preparation-and-normal-installation), then [prepare the chat root](#explicit-preparation-once-at-the-final-absolute-path). |
| Running from an existing prepared root | Use [the check and launch commands](#ordinary-launch-is-read-only). A complete [native RL example](../../configs/native/README.md#fixed-local-launch) shows how to launch the trainer and rollout workers together. |
| Reviewing a lock or deployment change | Consult the [original lock provenance](PROVENANCE.md) and [Linux validation procedure](#linux-validation-contract). |

## Why a second lock is necessary

Pinned verifiers `3f142cc61adb4b0168d925fb44e76370d6299a37` builds
`CHAT_PROGRAM_SOURCE`, writes it under
`$HOME/.cache/verifiers/runtimes/scripts/<sha256>.py`, and calls:

```
uv sync --script PATH -q --no-config
uv python find --script PATH --no-config
```

Upstream runs the script from its own cache. It needs an adjacent `PATH.lock` when `UV_LOCKED=true`, and it explicitly invokes sync even if the parent uses `UV_NO_SYNC`. This directory supplies the genuine upstream script, its generated lock and a profile that identifies the supported tools and imports. The bundled script declares Python `>=3.10`. On the supported Linux target the active packages must match the versions and wheel payloads in the main installation. Other harnesses, remote runtimes and external environment servers need their own reviewed profiles. [Lock and target details](PROVENANCE.md)

## Explicit preparation, once at the final absolute path

Use the installed component interpreter and the official GNU/Linux uv binary identified by its archive and executable hashes in [profile.json](profile.json). The builder image's bundled uv has a different executable hash. Verify the downloaded archive checksum and extracted binary, scan the extracted files, and pass that binary to `prepare`. Choose a new chat root under an existing owned directory. The path must remain available to the workers for the lifetime of the run.

Run with the main component interpreter and a clean launch environment. Inherited
`UV_CACHE_DIR` from native builds must be unset; this profile has its own cache.
`UV_ACTIVE`, resolver/index/upgrade/frozen overrides, foreign active environments,
Python-home overrides, TLS key logging and library injection paths are rejected.
Inherited PYTHONPATH may contain the three reviewed absolute component source
directories, `src`, `packages/proximax-configs/src` and `internal`, plus the selected main environment's exact
`tilelang/3rdparty/tvm/python` directory. TileLang 0.1.12 prepends this directory
during ordinary model imports. Its canonical installed location, registry-wheel
identity files and complete importable membership/content are bound to the
unchanged main lock in `profile.json`; it is not added to the chat script's
dependency closure. Component importable content remains bound in
`source-files.json`. All admitted paths still reject dependency/stdlib/site-hook
shadows; arbitrary, empty, noncanonical, symlinked and modified paths fail.
Extra prepared-script files also fail. Unchanged upstream digest-named,
UUID-suffixed temporary files are
accepted only with exact script bytes; a partial concurrent write fails closed. A current-main
`VIRTUAL_ENV`, current-main `UV_PROJECT_ENVIRONMENT` and true `UV_NO_SYNC` are
accepted for normal `uv run --locked --no-sync`; they are removed from the explicitly wrapped process tree. The launch command
must use the already-selected main Python directly, so removing these uv-run
controls cannot select a different main environment. Nested `launch -- uv run`
commands are rejected before checking/starting anything. The official image's
`UV_TOOL_BIN_DIR` is accepted because uv 0.13.6 uses it only to choose where
`uv tool` installs executables, not for script sync or Python discovery. Its value
is stripped from the prepared child environment, without changing the caller or
check-only workload environment. No other tools/resolver variables are generally
allowed: other `UV_*` values must match this profile.
Preserve explicit `HF_HOME`, model/data locations, W&B configuration and credentials
already authorized for this run. No secrets belong in the preparation receipt.

```sh
# From this component. Main environment is already installed and verified.
.venv/bin/python -B internal/chat_runtime/prepare.py prepare \
  --root /absolute/owned/run-chat-runtime \
  --uv /absolute/verified/uv-0.13.6
```

This is the **explicit network/install step**. It creates a mode-0700 root, copies
the exact official uv executable into its private `home/.local/bin`, places the
reviewed source and adjacent lock at the real upstream path, and runs ordinary
locked script sync with builds and Python downloads disabled. Preparation compares
all selected distribution versions and actual hashed wheel payloads against the
main installation. It checks certifi/default/configured stores and scans every
physical file in the script environment and base interpreter for known incident
roots/keys. It records complete file hashes only after those checks pass.
A failed or interrupted preparation never has a valid completion receipt; choose
a new owned root rather than repairing it in place.

uv keys script environments by absolute script path, not only source content.
The same absolute root, Python and main environment paths must exist at launch.
The receipt binds those paths, source profile, main-lock digest, exact uv/Python,
installed payloads and file contents. A changed dependency needs a reviewed lock;
a changed source profile needs a new preparation root even when the dependency
lock is unchanged. No environment relocation is supported.

### Preparing a new source revision

Changes to importable files under `src`, `packages/proximax-configs/src`, `internal`,
`packages/duel_rl/src`, `tasks/nemotron` or `tasks/rg_mix` require reviewing and updating `source-files.json`, then its digest
in `profile.json`. The committed inventory regression checks additions, removals
and changed file contents. Do this after formatting and final source edits;
do not regenerate the inventory merely to silence an unexplained mismatch.

Use the same absolute main Python path for preparation, the launch manifest,
and the preflight. A new component's `.venv` symlink can select a different
`sys.prefix` even if it reaches the same executable; it is not interchangeable
with the interpreter path recorded by preparation. Reuse an immutable main
environment through its original interpreter path and prepare a fresh chat root
for the new source profile. Never modify an old receipt or an active run's source.

Before reserving GPUs, run the exact rendered certificate-check and chat-check
command prefix in an isolated CPU pod with the final image, mounts, environment,
source and interpreter paths, ending in a trivial exit instead of the campaign.
Passing unit tests or preparation alone does not prove that this rendered
deployment uses the same bindings. Keep that preflight result with the launch
receipt; do not run the training test suite inside a live training pod.

## Ordinary launch is read-only

Use the fixed launch environment for this profile. A managed elastic role receives
the broader worker import path and starts an ordinary orchestrator. The prepared
wrapper preserves its caller's `PYTHONPATH` and rejects additional entries,
including the component root and the separate RG task directory. Set the three
reviewed paths explicitly when launching from a source checkout.

```sh
component=$(pwd -P)
export PYTHONPATH="$component/src:$component/packages/proximax-configs/src:$component/internal"
.venv/bin/python -B internal/chat_runtime/prepare.py check \
  --root /absolute/owned/run-chat-runtime

# Launch an ordinary orchestrator, with only this process's HOME/cache changed.
.venv/bin/python -B scripts/check_certificate_trust.py -- \
  .venv/bin/python -B internal/chat_runtime/prepare.py launch \
  --root /absolute/owned/run-chat-runtime -- \
  .venv/bin/python -m prime_rl.entrypoints.orchestrator @ /absolute/config/orchestrator.json
```

For an ordinary combined RL run, wrap the selected main Python's `-m prime_rl.entrypoints.rl @ CONFIG` command in the same way. An outer `uv run --locked --no-sync` can select the main interpreter first. Pass that interpreter directly after `launch … --`. The wrapper removes main-environment uv controls before the chat worker starts its own script sync.

| Command | What it does |
| --- | --- |
| `check --root ROOT` | Validates the prepared files, installed interpreter and receipt, then prints the result. |
| `check --root ROOT -- COMMAND` | Runs the same validation, then executes the command with its original environment. |
| `launch --root ROOT -- MAIN_PYTHON …` | Validates the root and executes the selected main Python with the private runtime home, cache and uv settings inherited by its workers. |

Configuration checks
run before task loading/worker startup when `PRIME_CHAT_RUNTIME` is active and
verify the actual prepared state once per process, check the imported backend
cache path (late HOME changes fail), and reject protected harness `resolved_env`
overrides, nonlocal runtimes, non-null harnesses and external servers. Numerical/replay/scoring settings are unchanged.

At first setup each fresh worker runs the upstream locked sync. Upstream sets `UV_OFFLINE=false`, so the worker can make network requests even after a successful read-only preflight. A deployment that requires network isolation needs to enforce it separately. [Linux validation contract](#linux-validation-contract)

## Linux validation contract

Use the final source tree, image, main environment and final absolute runtime
paths, and retain all logs/hashes. No existing run's resources may be changed.

1. Run portable tests and verify the profile without importing the chat program:
   `python -B -m unittest discover -s internal/chat_runtime -p test_prepare.py`.
2. Snapshot all main-environment files. Prepare from a cold owned root with the
   official uv binary. Verify expected Linux selected package/wheel parity and
   absence of inactive branches. Recheck the complete main snapshot unchanged.
3. Run the real pinned `NullHarness.setup` with a real `SubprocessBackend` in a
   fresh process, then repeat in another process and with concurrent fresh
   workers. Use ordinary setup, no interpreter-map injection or shell shim.
   Assert the returned interpreter belongs to this prepared root, locks/source
   stay byte-identical, and main environment stays unchanged.
4. Against separate disposable roots/copies, prove missing/changed adjacent lock,
   changed upstream source/profile, wrong Python/uv, moved paths, tampered or
   added script native/code files, unsafe process overrides and protected harness
   overrides fail. Never modify the reference main environment to simulate this.
5. Exercise the genuine bundled `DefaultAsyncHttpxClient(verify=certifi.where())`
   and the actual MCP/httpx2 client: a valid HTTPS positive plus direct emSign and
   AAA-cross-signed incident negatives. Rejection must be certificate validation,
   not timeout or HTTP failure. Record inconclusive cases honestly. Complete
   script/base scanning is required independently of these network probes.
6. Complete a real NullHarness round trip against an owned local OpenAI-compatible
   test endpoint, checking request/response shape and cleanup. Separately test
   direct locked `uv sync --script ... --offline` for cache completeness. This is
   not genuine upstream setup with unavailable outbound networking: upstream
   overrides offline mode, and that unavailable-network behavior remains untested.
   The supported ordinary launch contract does not promise network isolation.
7. Only after these CPU/client checks pass, perform the separately authorized
   minimal GPU fresh/resume lifecycle. Record source/lock/image/receipt hashes,
   role outcomes and cleanup of owned resources. Retest affected checks after
   final source changes. No GPU validation is performed by these scripts.

Retire this adapter when upstream exposes a reviewed existing-interpreter API or
ships an equivalent supported locked preparation contract. Do not replace it with
post-install patches or an unreviewed unpinned bootstrap.
