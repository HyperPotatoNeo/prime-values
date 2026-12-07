# Run your first policy update

The reverse-text task asks a language model to return a string backwards. The recipe samples eight answers to each prompt, grades them and trains Qwen3-4B-Instruct-2507 for up to three updates. Use a laptop to inspect the recipe files. On a provisioned two-GPU Linux host, you can resolve the settings for each worker and then launch training. Run all commands from the repository root. [Reverse-text recipe](../../configs/native/reverse_text_policy.toml)

## Preview the inputs on a laptop

A checkout and Python 3.12 are enough for this step. The `--elastic-execution` flag selects the source launcher's file preview, which works on a laptop.

```bash
python3.12 rl.py @ configs/native/reverse_text_policy.toml --elastic-execution --dry-run
```

Look for `"status": "UNVERIFIED_PREVIEW"` and `"submitted": false`. Under `files`, check the recipe's source path, its destination `inputs/0000.toml` and its SHA-256 hash. To see the training settings this file selects, use the installed launcher on the training host.

Open the TOML and find the three counts under `[orchestrator]`. All happen to equal eight in this recipe.

| Setting | What eight means |
| --- | --- |
| `group_size` | Sample eight answers to the same prompt so the learning rule can compare them. |
| `batch_size` | Count eight rollouts toward a training batch before post-batch filtering. Here one complete group fills a batch. |
| `max_inflight_rollouts` | Allow up to eight rollouts to be in progress at once. |

For the prompt `abc`, the grader gives `<reversed_text>cba</reversed_text>` a reward of 1. It extracts the tagged text and scores its similarity to the target, so a near match can earn partial credit. Suppose the other seven answers omit the tags and score zero. The exact reversal is above the group mean and receives positive credit. The seven untagged answers receive negative credit. If all eight earn the same reward, their group-relative credit is zero. [Reverse-text grader](https://github.com/PrimeIntellect-ai/verifiers/blob/3f142cc61adb4b0168d925fb44e76370d6299a37/environments/reverse_text/reverse_text/taskset.py#L27-L32) · [From rewards to updates](../learning/from-rewards-to-updates.md)

## Resolve the recipe on the training host

Use the supported Debian trixie x86_64 environment with CUDA 13, two GPUs with enough memory for the model, and access to the recipe's weights. On a fresh host, prepare the native toolchain and install Proximax's locked environment first. [Native installation](../../skills/install/SKILL.md#native-training-environment)

```bash
uv run --locked proximax @ configs/native/reverse_text_policy.toml --dry-run
```

The directory printed after `Wrote subconfigs to` contains three role configurations. Open `orchestrator.json` to find the taskset `reverse-text` and the three counts from the recipe. The orchestrator asks the inference server (`inference.json`) to sample answers and sends training batches to the trainer (`trainer.json`). Inference and training each use one GPU.

## Train and find the first update

The single-response harness runs its chat script in a second, locked environment. Prepare that runtime once at its final absolute path. In your launch shell, set `CHAT_ROOT` to that path and copy the `run_native_rl` function from the fixed local instructions. [Prepare the chat runtime](../../internal/chat_runtime/README.md#explicit-preparation-once-at-the-final-absolute-path) · [Fixed local launch function](../../configs/native/README.md#fixed-local-launch)

Choose a fresh output directory and launch.

```bash
run_native_rl @ configs/native/reverse_text_policy.toml --output-dir outputs/my-first-run
```

The launcher displays orchestrator logs. In another terminal at the repository root, follow the trainer as well.

```bash
tail -F outputs/my-first-run/logs/trainer.log
```

Look for a full `Step 1` line with finite `Loss` and `Grad. Norm` values. The trainer emits that line after the optimizer step. A `Micro Step` line reports work within an update. You can now trace the rollouts that supplied the update or adapt the recipe to a different task. [Read a run](../experiments/read-a-run.md) · [Adapt a task](adapt-a-task.md)
