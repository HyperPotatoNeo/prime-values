# RG mix environment

The native `rg-mix-v1` taskset draws one question from a cached dataset for a single model response. Its five reasoning-gym variants are ARC 1D, hard Sokoban, seven-number Countdown, seven-person zebra puzzles and cryptarithms. The generator and scorer use `reasoning-gym==0.1.25`. The earlier `rg-mix-env` environment requires its historical Verifiers runtime and lock. [Variant definitions and sampling weights](rg_mix_shared.py)

Give the orchestrator a generated dataset directory containing `metadata.json` and `dataset/`. It sends each worker the selected question and a private scoring entry. The worker builds a scorer for that variant and uses the entry to grade the answer. [Native taskset](rg_mix_v1/taskset.py)

```toml
[[orchestrator.train.env]]
env.taskset = { id = "rg-mix-v1", dataset_path = "./data/rg-dataset", num_train_examples = 10000, num_eval_examples = 256, seed = 42, split = "train" }
env.agent.harness = { id = "null" }
env.agent.runtime = { type = "subprocess" }
```

For evaluation, use `split = "eval"` with the same `num_train_examples`. The evaluation slice starts immediately after the training slice. Task indices restart at zero in each split. The private scoring index still names the original dataset row. Changing the taskset’s `seed` leaves those cached rows in the same order. The seed passed to the generator below determines which problems enter a new artifact.

The policy sees the reasoning-gym system prompt and the question. For a native message response, the scorer takes the first complete `<answer>…</answer>` field in the latest assistant message containing one. Only the reasoning-gym correctness score enters the reward. The separately logged format score has weight zero. [Answer extraction](rg_mix_v1/scoring.py)

From `prime-values/`, generate a dataset with the installed scorer.

```bash
uv run --locked --no-sync python tasks/rg_mix/generate_rg_mix_dataset.py \
  --output ./data/rg-dataset --num-train 10000 --num-test 256 --seed 42 --workers 4
```

Set `dataset_path` in your [native RG configuration](../../configs/native/README.md) to the generated directory. Loading the taskset reads this artifact without generating new questions. Keep the generator arguments, dependency lock and artifact hashes with the experiment so two runs can verify that they used the same data.

For a native training configuration that must retain the legacy actor-length
cap, add `training_projection = { type = "single_turn" }` beside the `env`
settings on the training entry. It resolves to the actor sequence length and
clips only the owned training trace after full-response scoring. The generated
text and reward stay complete; policy filters and value inputs use the same
retained tokens. Omit this option to retain full native training geometry.
This projection is not a generation or evaluation limit.

To replace the default system prompt, put inline text in `env.taskset.prompt_text` or give `env.taskset.system_prompt` the path to a UTF-8 file. The file takes precedence. Move historical inline `system_prompt` values to `prompt_text`. A custom critic-only prefix belongs in `RGMixData.value_function_prompt`. The private scoring entry stays with the task.
