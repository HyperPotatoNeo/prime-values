---
name: configs
description: Create and debug Proximax configs using TOML files, command-line overrides and composition.
---

# Configs

Proximax reads TOML files with `@` and accepts command-line overrides through [pydantic-config](https://github.com/PrimeIntellect-ai/pydantic-config). Run the following commands from the component directory.

## Loading and composition

Preview a native config, then change one value for a second preview.

```bash
uv run --locked proximax @ configs/native/reverse_text_policy.toml --dry-run
uv run --locked proximax @ configs/native/reverse_text_policy.toml --max-steps 1 --dry-run
```

To combine files, add `@ overlay.toml` after the base file. Files merge from left to right, preserving fields the overlay omits. CLI flags override values from files, and both override class defaults. To load a single section, use its flag before `@`, for example `--trainer @ trainer.toml`. Use kebab-case on the command line (`--max-steps`) and snake_case in TOML (`max_steps`).

## Inspect the resolved config

Run `uv run --locked proximax --help` to inspect the available fields. A dry run prints the directory containing the resolved JSON. To choose a fresh preview directory, add `--output-dir outputs/preview`.

The resolved files include defaults. After a component loads one, Pydantic’s `model_fields_set` also includes fields the user omitted. Use it while resolving the top-level config. Validate the resulting field values in the runtime.

## Validators

Incompatible combinations (e.g. CP requires flash attention) must raise in a `model_validator` at resolve time, not at runtime. When renaming a field, emit a deprecation warning with a migration hint — never silently drop.

## Special syntax

Use the combined RL field names in the [config syntax guide](../../docs/configuration.md#syntax). For example, `--inference.model.max-model-len None` clears an optional inference field and `--no-inference.enable-prefix-caching` disables prefix caching. In a standalone inference command, omit the `inference.` prefix.

Environment arrays are replaced as a whole. Keep each taskset, harness and runtime together in the corresponding list entry. To change a taskset field, edit that entry or supply a complete replacement list in an overlay. The [native profiles](../../configs/native/README.md) show runnable examples.

Set an algorithm’s `type` under `[orchestrator.algo]` for the run default, or set `algo` on a training environment. Use its typed settings for overrides. The [algorithm guide](../../docs/algorithms.md) gives the reward contract and the route to the trainer loss for each rule.

## RL trainer token exports

For rollout debugging, enable trainer-side token export with `trainer.enable_token_export = true` (or `--enable-token-export` when running the trainer entrypoint directly). It writes one JSONL record per exported sequence. Single-run/fallback exports go under `output_dir/token_exports/step_<step>/rank_<rank>.jsonl`; multi-run trainer exports with packer metadata go under the owning run directory, `output_dir/<run_id>/token_exports/step_<run_step>/rank_<rank>.jsonl`. Each record stores aligned per-token arrays for token ids, loss mask, component weight streams (rl/ce/ref_kl), advantages, entropy, mismatch KL, inference/trainer logprobs, importance ratios, probability deltas, and masking diagnostics. It does not decode token text in the trainer.

```toml
[trainer]
enable_token_export = true
```

Leave it unset for normal training. When enabled, it exports every sequence from each exporting rank.

## Key files

- `packages/proximax-configs/src/prime_rl/` — config classes under `configs/`; `utils/config.py` re-exports `BaseConfig` and `cli`
- `configs/native/` — current native training examples
- `configs/debug/` — historical/debug catalog; check compatibility inventory
- `examples/` — full example configs
