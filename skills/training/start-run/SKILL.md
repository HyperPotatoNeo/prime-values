---
name: start-run
description: Resolve a Proximax training configuration, size its roles and launch in a fixed or elastic allocation.
---

# Start a run

Work in the component's own environment. Start from a [native profile](../../../configs/native/README.md) for ordinary RL, or the [shared proof task](../../../tasks/nemotron/) for standard, Oracle and Duel RL. Give the run a fresh output directory.

## Resolve before allocating

```bash
uv run --locked proximax @ configs/native/reverse_text_policy.toml --dry-run --output-dir outputs/preview
```

For a local run, open the directory named by **Wrote subconfigs to**. Local fixed and multi-node Slurm previews write role files for the trainer, orchestrator and enabled inference or value workers. Single-node Slurm writes the parent `configs/rl.json`. Both Slurm layouts also write `rl.sbatch`. The resolved JSON preserves explicit nulls that disable optional components. The Pydantic config classes live in `packages/proximax-configs/src/prime_rl/configs/`. [Config syntax](../../configs/SKILL.md)

Check the requested dataset, policy and serving revisions, role settings, batch size, rollout group size, in-flight limit, sampling, token budget, precision, loss and learning rate. For a critic, also check targets and masks, placement, replay, adopted version and warmup. For a Duel, verify each role's prompt, allowed history, generated-token ownership, reward and judge. [Value functions](../../../docs/value-functions.md) · [Duel RL](../../../packages/duel_rl/)

For EMA KL, keep `trainer.loss.type = "default"` for Duel MaxRL or `"reinforce"` for REINFORCE. Set `trainer.loss.ema_kl.coefficient` to a positive value. Colocated EMA needs one extra sharded policy copy and scoring forward on the trainer GPUs. For dedicated EMA, set `deployment.num_ema_gpus` or `deployment.num_ema_nodes` to match the policy trainer width. Use a compatible text model with full-parameter training, CP=1, EP=1 and unquantized serving weights. To resume, use a full trainer checkpoint with matching EMA state and decay. [EMA placement and configuration](../../../docs/ema-placement.md)

## Choose the execution path

| Deployment | Entry point |
| --- | --- |
| Fixed ordinary RL | For the bundled native NullHarness configs, follow the [fixed local launch instructions](../../../configs/native/README.md#fixed-local-launch). Other harnesses use their configured runtime and `uv run --locked proximax @ CONFIG`. |
| Fixed Slurm allocation | `uv run --locked proximax @ CONFIG` with a Slurm configuration. Inspect the generated submission script from `--dry-run`. |
| Elastic provider | Install the deployment’s adapter and set `PRIME_RL_ELASTIC_PROVIDER`. Preview with `uv run --locked proximax @ CONFIG --elastic-execution --dry-run`, then submit without `--dry-run`. |
| Standalone SFT or inference | `uv run --locked sft @ CONFIG` or `uv run --locked inference @ CONFIG`. |

For a first elastic request, use [provider setup and launch](../../../internal/elastic_run/README.md). To size a run, measure the stage limiting the current workload and compare candidate layouts over matched warm steps. Include actual rollout arrivals, trainer wait and compute time, checkpoint cost and judge capacity. [Throughput](../../../internal/THROUGHPUT.md) · [Sizing](../../../internal/pipeline_sizing/README.md)

## Verify startup and resume

Watch inference readiness, rollout arrivals, the first finite policy update and publication of its weights. For a learned value function, verify the first critic update and the adopted evaluator version. On resume, check the restored step, consumed samples and tokens, checkpointed optimizer state, and the next real update. Keep runtime state, checkpoint directories and resource ownership separate for each run. [Monitoring](../monitor-run/SKILL.md)

For a proof task with a separately batched observer, follow the observer guide to prepare its journal and worker, then reconcile the final usable and unusable verdicts. [Observer and judge configuration](../../../docs/nemotron-proof-task.md)
