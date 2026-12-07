# Provisional native TLS source profile

Proximax builds Harmony, Outlines Core and TensorBoard data-server from pinned local sources because their published wheels contain affected TLS trust data. A fresh installation uses Debian 13 on x86_64, the pinned Python interpreter and an owner-only build cache.

For an installation, follow [preparation and installation](#explicit-preparation-and-normal-installation). To check a new image or build, use the [validation procedure](VALIDATION.md). After the main environment passes its checks, prepare the [local chat runtime](../chat_runtime/README.md) if your rollout workers use NullHarness.

## Why these sources are here

The component lock selects exact local versions of all three packages as noneditable sources.

- openai-harmony 0.0.8+proximax.tls1
- outlines-core 0.2.14+proximax.tls1
- tensorboard-data-server 0.7.2+proximax.tls1

vLLM 0.32.0 requires `outlines-core==0.2.14`. The PEP 440 local version satisfies that requirement. The
existing Linux ARM resolution alternatives remain in the lock, but these source
builds currently reject ARM. None of the local source entries has a platform
marker or a public-wheel fallback. The model/CUDA stack is unchanged. Separately,
W&B Workspaces 0.4.8 is the minimum checked companion to W&B 0.28.2; the monitor
adapter and its offline tests handle its changed API.

The 185 original source files total about 1.87 MiB. `sources.json` records original
archive URLs/hashes, every original/current file hash, exact changed paths and
Cargo locks. `source.patch` is the full current upstream delta, not the obsolete
first-experiment patch. The original source trees are from OpenAI Harmony's
0.0.8 sdist, dottxt Outlines Core's 0.2.14 sdist and TensorBoard commit
81150b898a306b89cde90e949358c2eefe018eaa, restricted to `tensorboard/data/server`.
The file manifest covers documentation inside the three package trees as well as build inputs. Edit the Proximax setup and validation guides in this directory when the local workflow changes. An intentional change inside a package tree goes through the source manifest and patch review. [Source manifest](sources.json)

All retain Apache-2.0 licenses and upstream headers. TensorBoard's added LICENSE
is byte-identical to that commit's root LICENSE. Stale sdist PKG-INFO is removed.
The local Ruff config excludes only explicitly listed original upstream Python
files from automatic formatting. Maintained backends/verifiers/tests stay checked.
Three exact-path whitespace attributes preserve the upstream golden trailing
space, upstream shell-script EOF and unified-diff context lines; no security hook
is disabled. File digests use explicit SHA256 records, not secret-scan exemptions.

Harmony/Outlines use a small validation delegator and the official Maturin backend.
TensorBoard's adapter runs Cargo and its official `pip_package/build.py`, with a
real server binary and the honest `linux_x86_64` tag. It cannot emit the upstream
universal/no-server fallback. Actual wheels are checked against static metadata,
including dependencies/extras, native members, tags and RECORD hashes. None of
these backends creates replacement metadata or downloads a compiler.

Only the complete repository checkout is a supported build context. Sdists,
editable native installs and standalone exports of an individual vendored package
are explicitly rejected because they would omit shared validation code. Python
bytecode, target directories and generated outputs must stay outside these frozen
trees; the preparation environment sets PYTHONDONTWRITEBYTECODE and an external
CARGO_TARGET_DIR.

## Exact supported build contract

Use `toolchain.json`'s pinned OCI builder, Debian 13/trixie Linux x86_64, GCC/G++
14.2.0, glibc 2.41, CPython 3.12.16, official Rust 1.99.1 including rustfmt, and
hash-pinned Python build wheels. The caller must record the actual container image
identity. An environment variable is not image attestation. The Python archive URL
and SHA256 come from official uv 0.13.6 download metadata; a retained earlier
`uv python install` receipt is not independent proof of that archive's bytes.

Maturin 1.16.0 (Oct 29), setuptools 84.2.1 (Oct 20), CMake 4.4.4 (Oct 4), wheel
0.48.0 (Aug 11) and packaging 26.3 (Aug 4) all passed the existing seven-day
cooldown on November 10, 2026. Exact upload timestamps and version-specific PyPI
metadata URLs are retained. Preparation/build guards enforce their age as well as
the Oct 15 Rust release. There are no new cooldown exceptions.

The Harmony and Outlines locks select rustls-webpki 0.103.16. The Outlines lock also selects aws-lc-rs 1.18.0 and aws-lc-sys 0.44.0. TensorBoard uses the native-root TLS feature.

Measure the ELF requirements of each resulting wheel against the intended image. A Linux wheel tag alone does not encode its glibc requirements.

## Explicit preparation and normal installation

From the component directory in a fresh checkout, run the following in a dedicated shell. Set the first path to the exact baseline Python after verifying the archive against [toolchain.json](toolchain.json). The subshell keeps the build-specific home, cache and tool settings out of your later chat-runtime launch.

```sh
(
  set -eu
  export PRIME_NATIVE_TLS_PYTHON=/absolute/owned/python/bin/python3.12
  export PRIME_NATIVE_TLS_CACHE="$PWD/.native-tls"
  export PYTHONDONTWRITEBYTECODE=1
  "$PRIME_NATIVE_TLS_PYTHON" internal/native_tls/prepare.py verify
  "$PRIME_NATIVE_TLS_PYTHON" internal/native_tls/prepare.py bootstrap
  environment="$("$PRIME_NATIVE_TLS_PYTHON" internal/native_tls/prepare.py env)"
  eval "$environment"
  "$PRIME_NATIVE_TLS_PYTHON" internal/native_tls/prepare.py fetch
  bash scripts/install.sh
)
```

`verify` checks the source manifest, Cargo locks and build-tool declarations. `bootstrap` installs the pinned Rust toolchain into the private cache. `env` checks the toolchain and prints the exports that `fetch` and the build expect. `fetch` downloads the locked Cargo inputs. The installer selects the component's `.venv`, syncs its locked dependencies and checks the resulting installation.

The tool cache uses mode 0700, a lock and an atomic completion marker. Each downloaded Rust archive must match the expected hash. Cargo fetch resolves the full checksum-bound lock with `--locked`. Maturin's metadata query includes non-host dependencies,
so a Linux-only fetch is insufficient even for a Linux build. Preparation then runs
unfiltered `cargo metadata --frozen --format-version 1` for all three manifests
with Cargo offline, failing before Python installation if that closure is incomplete.
Compilation uses frozen Cargo locks with Cargo offline. The build system's Python
requirements are exact hash-bearing official wheel URLs, including transitive
wheel/packaging tools where needed; uv resolves them into its build isolation.
A stronger no-network-build claim still requires a container/network boundary:
Cargo offline mode does not sandbox arbitrary upstream build scripts.

The installer performs ordinary
`uv sync --locked --extra flash-attn --extra flash-attn-3 --extra flash-attn-4 --extra envs`,
then checks source origins, local versions, native files, certificates and existing
component installation checks. It does not bootstrap tools or fetch Cargo inputs.
A missing toolchain, a changed source tree or an unsupported profile fails closed.
For a later build, use the same pinned Python and cache and reapply the exports from `prepare.py env`. Use the installer again when you need the complete training extras. The three local package entries also apply to a bare locked sync.

### Honest cache boundary

uv cache keys include recursive source content timestamps, all shared recipe files
and the immutable profile ID. The cache protocol regression confirms source edits,
additions and shared recipe/profile edits trigger rebuilds. In uv 0.13.7, deleting
an older source file behind a newer retained timestamp does **not** invalidate an
already cached wheel, even with individual file keys. A bare warm sync can thus
retain that existing verified wheel; it is not a full source-integrity check.
Always use `prepare.py check` or `scripts/install.sh` after source changes. Their
exact file manifest detects deletion/addition/modification before use. This profile
does not claim perfect cache invalidation or byte-for-byte wheel reproducibility.
A reviewed behavioral/source recipe change needs a new private version before
release, not a silently replaced published identity.

## Retirement

Retire each package separately when an official compatible wheel is past cooldown,
scans clean and passes actual consumer/TLS/lifecycle tests. Remove its exact direct
pin and path source, regenerate the lock without unrelated upgrades, verify genuine
upstream requirements and perform cold/repeated normal installs. Then remove only
that package's vendored source/patch records. Remove shared preparation/adapters
when no rebuilt package remains. Preserve historical provenance in the research
record. No custom root filter or dependency metadata override should survive.
