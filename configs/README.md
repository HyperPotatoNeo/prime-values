# Configs

Start with the [native recipes](native/README.md) for reverse-text or a cached Reasoning Gym mix. The remaining directories include model, deployment, CI and historical configurations. Check the [compatibility inventory](compatibility.json) for each template's validation status and the [package guide](../docs/package-guide.md) for how a recipe reaches the trainer.

For dense Qwen3.5 rollout workers, the same RL config can select SGLang on a fixed or Elastic allocation. [Backend settings, supported models and seed behavior](../docs/inference.md#using-sglang-for-rl)

When changing Duel role credit, filtering, critic baselines or truncation, set `rollout_credit_audit = true` at the top of the run TOML to check which actions reached the optimizer. [Rollout credit configuration and offline checker](../docs/duel-rl.md#auditing-rollout-credit)
