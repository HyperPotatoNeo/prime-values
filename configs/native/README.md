# Native training profile

These are current, authored launch examples for the native reverse-text and cached RG producers. Each runs at most three policy updates, uses groups of eight, and writes W&B logs offline. The local policy-only examples request two GPUs. Local value examples request four (actor, inference, critic trainer, dedicated critic evaluator). Defaults for precision, activation checkpointing, compilation and value loss are retained.

| Environment | Policy only | Independent value function |
| --- | --- | --- |
| Reverse text | [reverse_text_policy.toml](reverse_text_policy.toml) | [reverse_text_value.toml](reverse_text_value.toml) |
| Cached RG mix | [rg_mix_policy.toml](rg_mix_policy.toml) (configuration template) | [rg_mix_value.toml](rg_mix_value.toml) |

For a first run, choose reverse-text. Its task ships in the native environment. The RG recipes need a prepared dataset. From the repository root on the provisioned host, preview the two-GPU recipe.

```bash
uv run --locked proximax @ configs/native/reverse_text_policy.toml --dry-run
```

Open the three role files in the directory named by **Wrote subconfigs to**. The trainer and inference each get one GPU. The orchestrator samples eight answers per prompt. To inspect the critic settings as well, use `reverse_text_value.toml` and open `value.json`.

For a fixed two-node run with Qwen3-30B-A3B, use [the Slurm recipe](reverse_text_moe_slurm.toml) and its [preparation and launch instructions](../../docs/scaling.md#fixed-two-node-qwen3-30b-a3b-rl).

## AllenAI Olmicro

Apply the model overlay after either a policy-only or a learned-value recipe. It selects the 275M checkpoint and a text renderer for these base models. Preview the four-role reverse-text recipe from the component directory.

```bash
uv run --locked proximax @ configs/native/reverse_text_value.toml @ configs/native/models/olmicro.toml --dry-run
```

Use the same arguments with `run_native_rl` below to train. To select another size, append `--model.name allenai/olmicro-810m-base`, for example. The shared model setting reaches the actor, inference worker, and inherited critic. Point it at a local Hugging Face snapshot to use an intermediate revision. Use a fresh output directory for each run. [Model sizes and implementation](../../docs/training.md#allenai-olmicro)

## Fixed local launch

All four examples select the local subprocess NullHarness. From the repository root on the provisioned Linux host, prepare its [locked chat runtime](../../internal/chat_runtime/README.md) and set `CHAT_ROOT` to the absolute directory used during preparation. In a clean shell, define this function to run the certificate check and start the combined launcher with that runtime:

```bash
run_native_rl() (
  component=$(pwd -P)
  export PATH="$component/.venv/bin:$PATH"
  export PYTHONPATH="$component/src:$component/packages/proximax-configs/src:$component/internal"
  export WANDB_MODE=offline
  .venv/bin/python -B scripts/check_certificate_trust.py -- \
    .venv/bin/python -B internal/chat_runtime/prepare.py launch \
    --root "${CHAT_ROOT:?Set CHAT_ROOT to the prepared chat runtime directory}" -- \
    .venv/bin/python -m prime_rl.entrypoints.rl "$@"
)
```

In that shell, start the two-GPU example with a fresh output directory.

```bash
run_native_rl @ configs/native/reverse_text_policy.toml --output-dir outputs/my-first-run
```

Open `outputs/my-first-run/logs/trainer.log`. A full `Step 1` with a finite loss and gradient norm confirms the first optimizer update. To give the critic its own trainer and evaluator, use `configs/native/reverse_text_value.toml` and a fresh output directory on a four-GPU host. The wrapper puts W&B in offline mode for the shared run and individual roles.

In containers running an arbitrary UID without a passwd entry, set
`QUACK_CACHE_DIR=/absolute/owned/run/quack` before launching Python. Use a fresh,
writable cache beneath that run's owned output; Quack creates the directory.
Without this setting its default cache calls `getpass.getuser()`, which can fail
for such UIDs. `HOME` and Triton cache settings do not select Quack's cache. The
normal RL launcher passes this environment setting to its children. Keep Quack's
cache and kernel defaults enabled; no account or numerical/backend change is
needed.

## Model and dataset

The examples name the public Qwen3-4B model and explicitly select its renderer. The earlier backend acceptance used model revision `cdbee75f17c01a7cc42f958dc650907174af0554`. To reuse those exact weights, resolve that revision to a local snapshot and pass `--model.name /path/to/snapshot`; the public model name alone is not an immutable weight pin.

RG requires an existing `/data/rg-dataset` artifact with `metadata.json` and `dataset/`, mounted where the orchestrator runs. The taskset does not generate data; the public [dataset generator](../../tasks/rg_mix/README.md) creates the required artifact explicitly. No private cache access is required. Edit `dataset_path` in the RG TOML for your mount. Indexed CLI overrides into the environment list are not supported by the current config loader. Training selects the first 10,000 cached rows; evaluation selection, when configured separately, starts after those rows and is capped at 256. These examples do not launch evaluation. Task identities are split-local, while scoring answers retain the original global cache indices. See the [RG package](../../tasks/rg_mix/README.md) for artifact provenance and scorer requirements.

RG has a 2,048-token actor budget and 128 output tokens; reverse-text uses 512/64. The RG policy-only template has configuration acceptance only. The value-enabled smoke observed uniform rewards within its short-budget groups; under a mean baseline those groups provide no policy signal and are correctly filtered. Select a suitable generation budget and validate progress before using the policy-only template.

Inspect the prompt length distribution before choosing the answer budget. The native configs retain physical traces.

## What these short runs establish

Value examples use a two-update critic warmup, critic batches of eight and one replay update per rollout. The actor uses the pure value baseline; the policy-only configs explicitly select the mean baseline. Both retain ancestral sampling (`temperature=top_p=1`, no top-k/min-p filtering or penalties).

The native lifecycle integration test checks finite policy and value updates and restarts from a saved checkpoint. [Fresh and resumed training](../../tests/integration/test_native_profile.py)

The small Qwen3-0.6B fixture explicitly uses `--no-orchestrator.renderer.enable-thinking` with its 64-token answer budget. Simply switching a short-budget example to a thinking model can exhaust generation before an answer appears. The recorded 4B RG actor used approximately 78 GiB at peak; provision memory for the selected model and precision, not only the number of roles.

The [config inventory](../compatibility.json) classifies earlier templates by entry point and expected result with the native runtime. Templates marked `rejected_legacy` use the earlier Verifiers interface. Use one of the four files above for a new run.

All four recipes resolve to NCCL for live policy updates. The dedicated critic uses its own weight link. To select filesystem policy publication, set `weight_broadcast = {type = "filesystem"}` before the first TOML table. Earlier Qwen3-4B comparisons measured 2.385× as many arriving rollouts per second for NCCL with a value function, and 2.091× in a tensor-parallel inference configuration. These figures compare the two measured layouts. [How weights and batches move](../../docs/overview.md#how-batches-and-weights-move)
