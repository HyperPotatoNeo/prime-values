# Developing Proximax

Use the component's own environment. A change to a loss or critic belongs with a numerical test. A change to a launcher belongs with a real config or lifecycle check. For a protocol or prompt, start with the [Duel algorithms](../packages/duel_rl/) or the [task source](../tasks/).

## Build the handbook

From the repository root, build the site under `site/` or serve a live preview at `http://127.0.0.1:8000/`. Both commands install the documentation dependencies in an isolated Python 3.12 environment. A strict build checks links throughout the handbook.

```bash
uv run --isolated --no-project --python 3.12 --with-requirements docs-requirements.txt mkdocs build --strict
uv run --isolated --no-project --python 3.12 --with-requirements docs-requirements.txt mkdocs serve
```

Search and typeset equations work on the local server without network access once the dependencies are installed. Write relative links in the Markdown source. During the build, links outside `docs/` resolve to the file or directory at the current Git commit on GitHub.

## Test entry points

Run these commands from the repository root after the [Linux installation](../skills/install/SKILL.md). For tests on a worker, use its own checkout or export the revision with `--full-source` to include the test files. [Source export instructions](../internal/elastic_run/README.md)

| What to check | Command |
| --- | --- |
| Config, policy loss and gradients, value targets, replay, orchestration and checkpoint logic | `uv run --locked pytest tests/unit -m 'not gpu'` |
| Elastic worker protocols, checkpoint utilities, resource planning and sizing | `uv run --locked pytest tests/elastic internal/pipeline_sizing` |
| Nemotron task, Duel roles, judge inputs and saved episodes | `uv run --locked pytest tests/tasks/nemotron` |
| Runtime integrity | `uv run --locked pytest internal/chat_runtime` |
| CUDA numerical kernels and weight transfer | `uv run --locked pytest tests/unit -m gpu` |
| Policy-only and independent-critic training, fresh and resumed | `uv run --locked pytest tests/integration/test_native_profile.py -v` |
| Packed Qwen3.5 recurrent states and BF16 convolution output and gradients | `uv run --locked pytest tests/integration/test_packed_context_parallel.py -k packed_gdn` |
| Two-GPU SFT start and resume, with full weights and LoRA | `uv run --locked pytest tests/integration/test_reverse_text_sft.py -v` |

For the checkout-based layout planner on a Python 3.12 host, run `PYTHONPATH=src python -m unittest discover -s tests/elastic -p test_planner.py`. The GPU integration checks use the native Linux training environment.

On a four-GPU host, the native RL lifecycle test runs Qwen3-0.6B with thinking disabled and a 64-token answer budget. It checks trainer progress, policy weights, checkpoints and restored counters. The critic case also verifies finite critic losses and evaluator versions. For a CPU check of loss values and gradients, use `tests/unit/train/rl/test_loss.py`. It exercises the same objective cases as the CUDA tests.

Set `DUEL_RL_TOKENIZER` to a local Qwen3.5 tokenizer snapshot to exercise token-exact task checks. The [config inventory](../configs/compatibility.json) records which historical examples the native runtime rejects and which require a separate task plugin. [Duel contracts](duel-rl.md)

To check a saved single-branch text episode after changing admission or packing, run `uv run --locked python tests/integration/replay_saved_admission.py --episodes /path/to/episodes --output /path/to/report.json`. The replay checks tokens, sampling masks and log probabilities against the saved physical trace.

## Adding a New Model

Bringing up a new model family is three steps: implement the modeling code, register a mini preset, and run the smoke test. The preset and smoke test let you iterate on the modeling code at ~0.5B scale on 1–2 GPUs instead of paying the cost of the full-size model — useful for catching bugs in modeling code, state-dict conversions, and pipeline integration before scaling.

### Implement the Modeling Code

Drop the modeling code under `src/prime_rl/trainer/models/<arch>/` (HF-compatible config, modeling, and weight conversion). Mirror the layout of an existing family — `glm4_moe/` or `qwen3_moe/` are good starting points.

### Qualify live weight publication

When adding a custom trainer or converting an existing Hugging Face model to a custom implementation, exercise both `model.impl = "custom"` and automatic selection in a managed run with the policy transport omitted. Confirm that the resolved live transport is NCCL. Compare two successive trained versions with the same versions loaded from durable checkpoints. Check every inference replica and tensor-parallel rank. Compare with a fresh inference model loaded directly from the checkpoint, and overwrite the resident weights before the live reload so stale tensors are detectable. Include tied weights, persistent buffers, expert packing, and any vision encoder or loop-specific parameters that the architecture uses. A frozen serving benchmark exercises only the initial checkpoint.

For recurrent policies with a variable number of passes, the checkpoint contains the shared physical weights once. Keep the loop depth, per-pass caches and auxiliary drafter configuration consistent between the two loads. If serving uses a quantized checkpoint or a separate speculative model, qualify its conversion and reload path with the deployed engine before enabling live training.

### Register a mini preset

Add the model to `ARCH_PRESETS` in [the mini-model builder](../scripts/mini_moe.py). The `glm4_moe` entry specifies the model dimensions, Hugging Face and trainer classes, and the tokenizer to copy. Use that entry to exercise the workflow before adding another family.

### Run the mini-model smoke test

Build the random-weight GLM-4 MoE checkpoint and verify its conversion between Hugging Face and the trainer. The preset uses 24 layers, hidden size 1,024 and eight routed experts. The builder needs access to the preset's tokenizer.

```bash
uv run --locked python scripts/mini_moe.py --arch glm4_moe --output-dir ./mini-glm-moe
```

To check an existing mini checkpoint again, repeat that command with `--verify-only`.

Warm up the checkpoint on the reverse-text SFT dataset using one GPU. The command selects the SFT data loader and saves Hugging Face weights at step 200. Use fresh output directories for this run and the RL run below.

```bash
uv run --locked sft @ configs/debug/moe/sft/train.toml \
  --model.name ./mini-glm-moe \
  --data.type sft \
  --data.name PrimeIntellect/Reverse-Text-SFT \
  --max-steps 200 \
  --optim.lr 1e-4 \
  --ckpt.interval 200 \
  --output-dir outputs/mini-glm-sft
```

Prepare the chat runtime and define `run_native_rl` as shown in the [fixed local launch instructions](../configs/native/README.md#fixed-local-launch). From the same shell, start native reverse-text RL from the saved weights on two GPUs. The default renderer uses the GLM tokenizer's own chat template. This smoke uses the native example's three policy updates, groups of eight and 64-token answer budget.

```bash
run_native_rl @ configs/native/reverse_text_policy.toml \
  --model.name ./outputs/mini-glm-sft/weights/step_200 \
  --trainer.model.impl custom \
  --orchestrator.renderer.name default \
  --inference.gpu-memory-utilization 0.7 \
  --output-dir outputs/mini-glm-rl
```

Check that all three trainer updates complete with finite losses and that the final policy weights are written. The smoke exercises loading, generation and training. Reward convergence needs a longer run.

### Requirements for merging a new model

Register the config and model in the trainer’s auto-loader. An implementation with a custom checkpoint format must recognize both state dict formats and convert between them. The base class defines `is_hf_state_dict`, `is_prime_state_dict`, `convert_to_hf` and `convert_to_prime`, along with per-layer conversions for paths that load or publish one layer at a time. Implement the methods used by the model’s supported paths. [Model registry](../src/prime_rl/trainer/models/__init__.py) · [Conversion contract](../src/prime_rl/trainer/models/base.py)

Verify the conversion round trip on the mini checkpoint and complete the training smoke above. If the model supports live publication, also compare a published update with a fresh load of the same checkpoint. [Live weight checks](#qualify-live-weight-publication)
