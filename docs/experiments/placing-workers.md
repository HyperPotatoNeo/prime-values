# Placing workers

On a two-GPU host, the fixed reverse-text recipe gives one GPU to inference and one to training. The orchestrator collects graded answers from task workers and sends the trainer a batch. On four GPUs the value-enabled example adds a critic trainer and evaluator. [First run](../start/first-run.md) · [Value placement](../value-functions.md#runtime-topology)

## Fixed allocations

Use the multi-node Slurm recipe to give each role a configured number of nodes. A serving replica can use several GPUs on one request. Adding a complete replica increases the number of requests that can run concurrently. Budget separately for a critic, a dedicated EMA reference and a reward judge when the recipe uses them. [Scaling guide](../scaling.md) · [EMA placement](../ema-placement.md)

## Elastic allocations

The planner computes which groups can fit as more capacity becomes available. For example, a four-node target with two complete trainer groups and two inference replicas may start with one of each. The example diagram illustrates that layout. Your scheduler adapter controls when the groups are admitted and how a worker is replaced. [Planner and provider](../elastic-execution.md)

![Example layouts for one to four available nodes](../assets/elastic-placement.svg)

Rollout batches and policy weights move independently. Keep the trainer and orchestrator checkpoints together with the version of the published policy when resuming an update. [Batch and weight transport](../overview.md#how-batches-and-weights-move)
