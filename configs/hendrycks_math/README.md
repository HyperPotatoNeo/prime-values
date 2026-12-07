# Hendrycks MATH historical recipe

The [training config](rl.toml) pairs `Qwen/Qwen3-4B-Instruct-2507` with the earlier Verifiers `math-env` interface on `PrimeIntellect/Hendrycks-Math`. It specifies 500 updates, batches of 512 rollouts, groups of 16 answers and a 2,048-token completion cap. The original two-GPU layout used one GPU each for training and inference.

The original standalone baseline graded 20 examples from the `default` subset of Hendrycks MATH. The config’s in-loop evaluation requests a different taskset, `math500-v1`, every 10 updates with 30 examples and four answers per example.

The compatibility inventory marks the training environment `rejected_legacy` and the evaluation taskset `unavailable_native`. A current run needs a supported native taskset and harness. [Compatibility inventory](../compatibility.json) · [Native training profiles](../native/README.md)
