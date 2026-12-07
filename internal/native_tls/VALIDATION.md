# Validate a native TLS runtime

Validate the build on the Linux image and paths that will host it. Start with a fresh owned checkout, environment and cache. The CPU stages check source identity, the cold build, installed wheels, native consumers and TLS behavior. The final stage checks a separately authorized GPU training run and resume.

Record the source revision and patch, the SHA256 values of `uv.lock` and `sources.json`, the actual resolved image digest, commands and exit codes. The intended builder is

```
ghcr.io/astral-sh/uv@sha256:fd8c2adad7c04e42196aff87c230058efdad5e4fcc02d5ee194d1215285c0f53
```

Run as a non-root user with bounded resources and no service-account token. Source and virtualenv paths can persist in an owned PVC directory for the GPU stage. Run Rust tests from writable, pod-local storage with a matching `TMPDIR`. [Supported build contract](README.md#exact-supported-build-contract)

1. Mount/copy the **complete** component and its native_tls tree, plus the
   included `scripts/find_distrusted_roots.py` certificate scanner, into a fresh owned working directory. Keep
   HOME/cache/target/tmp and virtualenv separate from any existing run. Verify
   source hashes before any compilation.
2. Provision the exact baseline Python archive. In that new directory only:

   ```sh
   curl --fail --location --proto '=https' --proto-redir '=https' \
     'https://github.com/astral-sh/python-build-standalone/releases/download/20261026/cpython-3.12.16%2B20261026-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz' \
     --output python.tar.gz
   printf '%s  %s\n' \
     ce4f6d0a6cfdb3bed6e44c2f9affd85943c76a42e25ad3a259002f31d6fb8a20 \
     python.tar.gz | sha256sum --check
   tar -xzf python.tar.gz
   export PRIME_NATIVE_TLS_PYTHON="$PWD/python/bin/python3.12"
   "$PRIME_NATIVE_TLS_PYTHON" --version
   ```

   This hash/URL is bound to official uv 0.13.6 metadata in `toolchain.json`.
   Retain the successful hash output and inspect/scan the extracted Python before
   use. The earlier managed-install receipt did not independently retain it.
3. Follow the [build preparation sequence](README.md#explicit-preparation-and-normal-installation) from the component directory. Use the environment from `prepare.py env` for `fetch` and the build. Keep the cache free of prior wheel builds. Record the Rust, Cargo, rustfmt, GCC/G++, CMake, glibc and Python identities. Bootstrap verifies the Rust archives and checks the installed toolchain against its file manifest.
4. Run `bash scripts/install.sh`. It checks the build environment, selects the component's `.venv` and syncs all four training extras under the lock, including `flash-attn-3` and `flash-attn-4`. Retain the PEP 517 logs, wheel hashes, ELF version and dynamic library requirements, and `ldd` output. Run `.venv/bin/python internal/native_tls/verify.py --package NAME --wheel PATH` on each of the three local native wheels. Scan all wheel members and the installed environment with the incident scanner. Record the hashes of the Python build tools as well. If testing a network-isolated build, populate the wheel and Cargo caches first and enforce the network boundary during compilation.
5. Retain the installer's results for native package verification, certificate preflight and `scripts/check_install.py`. Check that the installed versions and local origins match, and compare `uv.lock` hashes before and after. Run the installer again with the same extras and retain its results. This checks an initial cold install followed by a warm sync in that environment. Testing a second cold build requires a fresh environment and wheel cache.
6. In separate disposable copies, mutate each source tree, Cargo lock, backend and
   toolchain/profile. The supported prepare/install path must fail before use;
   test missing tools, unsupported machine/libc/Python, and forbidden overrides.
   Preserve the documented bare warm-cache deletion limitation in the report.
   None of these failures may select public replacement wheels.
7. Compile upstream Rust tests with the owned exact toolchain and frozen locks,
   then run each emitted test executable with cwd and TMPDIR on writable pod-local
   `/tmp`. **Cargo normally starts tests in the source directory.** If that source
   is on NFS, two `tempdir_in(".")` tests and an unlink-open-reader/remove-dir test
   exercise NFS semantics instead. Use `cargo test --release --frozen --lib
   --no-run --message-format=json --manifest-path PATH`, collect the executable
   paths from its compiler-artifact records with `profile.test=true`, then launch
   those exact binaries from a new owned `/tmp` directory with TMPDIR there.
   Record each test executable's SHA256 and exit code. Do not clean another run's
   files or alter the tests to hide a failure.

   Recheck source and Cargo hashes and run the relevant upstream Python tests in an isolated environment with pinned dependencies.
8. Run the actual Harmony token/decoder path, Outlines structured-output and
   TensorBoard ingestion lifecycle tests, valid TLS and incident direct/cross-sign
   rejection tests, full component non-GPU tests, and monitor offline tests.
   Then perform the separately authorized bounded GPU fresh/resume lifecycle on
   the exact intended runtime/image. A CPU test or source scan cannot replace it.
9. Record build inputs, resulting wheel hashes, runtime identity and each verification outcome.
