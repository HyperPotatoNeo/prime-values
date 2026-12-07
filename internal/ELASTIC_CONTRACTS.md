# Elastic planning and checkpoint contracts

The layout planner accepts explicit GPU counts for a node, the requested maximum, each invariant trainer island and each serving unit. Named retained roles keep their requested counts on every rung. Multi-node layouts claim whole nodes. A caller that allows roles to share a node can supply the validated compositions to the planner. Each rung preserves the preceding node list as a prefix. The maximum reproduces the authored role counts. [Planner](../src/prime_rl/entrypoints/elastic_planner.py)

A provider may use the checkout's allocation helpers to enumerate feasible splits and rank them with the configured target-split, lookup-schedule or bottleneck policy. Only offered splits are eligible. The policy receives aggregate observations and capacity candidates. The provider owns any change to a live allocation. [Candidate enumeration](elastic_run/allocation_placement.py) · [Allocation policies](elastic_run/allocation_policy.py)

A checkpoint fingerprint binds all resolved scientific fields outside an enumerated set of scalar execution paths. Changes to loss settings, data, batch size or a previously unknown field therefore change the digest. Native resume also checks source and runtime identity. The checkpoint exports record each state's owner, its completed step and the artifacts used to validate it. [Scientific fingerprint](elastic_run/planner.py) · [Execution paths](elastic_run/profile.py) · [Checkpoint validation](elastic_run/recovery.py)

The launch and checkpoint APIs leave resource acquisition, credentials and process control to the operator. See the [operator interface](elastic_run/README.md) for provider registration and offline operations.

## Contributor guide

- Give each mutable trainer-state owner a stable name and implement `state_dict` and `load_state_dict`. The loader checks the saved schema and layout. A stateful custom loss registers under `loss` in managed training and when resuming an exported checkpoint with a `state-owners.json` sidecar. Extra optimizers need stable parameter names. [State registry](../src/prime_rl/trainer/state.py) · [Optimizer codec](../src/prime_rl/trainer/optimizer_checkpoint.py)
- Declare resident models in the loss configuration and construct them through the shared owner builder so that the trainer and the checkpoint exporter agree. Advance update-level state at the trainer update or publication boundary. [Resource declarations](../src/prime_rl/trainer/resources.py) · [Checkpoint owners](../src/prime_rl/trainer/checkpoint_owners.py)
- Save orchestrator algorithm state per environment through its ordinary save and load methods. An environment with no saved state starts with its ordinary defaults. The value service owns its separate checkpoint. [Algorithm interface](../src/prime_rl/orchestrator/algo/base.py) · [Value lifecycle](../src/prime_rl/utils/elastic_execution/value.py)
- Emit metrics with `monitor.log(metrics, step)`. Read logical runs with `iter_records` to account for recovery cuts and generation changes. [Metric reader](../src/prime_rl/utils/elastic_execution/metrics.py)
