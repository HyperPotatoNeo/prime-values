# GSM8K historical recipe

The [training config](rl.toml) uses the earlier Verifiers `math-env` interface to train `Qwen/Qwen3-0.6B` on the `main` subset of `openai/gsm8k`. Proximax’s native runtime rejects this environment declaration. For a runnable Proximax example, use a native training profile. [Compatibility inventory](../compatibility.json) · [Native training profiles](../native/README.md)

The recipe specified 100 updates, batches of 512 rollouts, groups of 16 answers and a 2,048-token completion cap. Its original two-GPU layout put training on one GPU and inference on the other. The baseline evaluation used `PrimeIntellect/Qwen3-0.6B` and `vf-eval math-env` on 20 examples. The TOML names the Qwen model and sets `thinking_retention = "all"` to reproduce the Prime Intellect template’s handling of earlier thinking blocks.

The original workflow used `--ckpt`, uploaded the weights from `outputs/weights/step_100` and evaluated the trained model with the same dataset, sample count and output cap.
