# Read a run

Has the policy taken an optimizer step? On the fixed reverse-text run, follow the orchestrator and trainer logs from the repository root. Substitute the output directory you chose. [First run](../start/first-run.md)

```bash
tail -F outputs/my-first-run/logs/{orchestrator,trainer}.log
```

On a **fixed run**, the orchestrator reports reward and trainable counts when it ships a batch. The trainer confirms an optimizer update with a full `Step 1` line showing finite loss and gradient norm. [Log layout](../training.md#log-files)

With an elastic provider, use its receipt ID to check worker startup and the first completed update. [Elastic submission](../elastic-execution.md#submit-through-a-provider)

## Which answers does the reward describe?

Suppose a grader gives one point for a correct answer and zero otherwise. If six of eight clean answers score one, the clean-answer mean is 0.75. Two additional errored arrivals make ten total arrivals and an error rate of 20%. To report mean reward over all ten, use the scores recorded for that whole population. For a held-out success rate, identify the evaluation split, judge, group size and number of eligible answers.

| Question | Where to look |
| --- | --- |
| How did arrivals score? | `train/agg/all/reward/mean` covers every arrival in the shipment window. Replace `all` with `effective` for non-errored, non-filtered arrivals. |
| Did the population change? | `train/agg/all/has_error/mean` and `train/agg/all/is_filtered/mean` show rates over all arrivals. Eligibility and post-batch filters can further reduce what reaches the trainer. |
| How did the policy perform on evaluation? | `eval/<env>/effective/avg@<n>` averages non-errored evaluation rollouts. Here `n` is the largest group returned in the full evaluation cohort. A run configured for eight can report `avg@6` if six was the largest group returned. |

When rewards are binary, `pass@k` estimates the chance of at least one success in *k* attempts. It averages over examples with at least *k* eligible answers. A reverse-text cohort that contains fractional rewards has no generic `pass@k`. [Evaluation metrics](../../src/prime_rl/orchestrator/metrics.py)

For an episode-level check, open the orchestrator’s `rollouts/step_N/train_rollouts.jsonl`, normally under `run_default/`. The canonical file contains the observation window for that shipment. Count each window once. [Arrival windows and populations](../training.md#arrival-windows-and-excluded-trajectories) · [From rewards to updates](../learning/from-rewards-to-updates.md)

## Is the trainer waiting for answers?

Compare wall time between completed optimizer updates after the workers have warmed up on a stable placement. The trainer's `time/wait_for_batch` includes packing. If it takes a large share of the interval, check where the delay occurred.

- **The orchestrator is still collecting answers.** Long generations or a slow judge can hold up the last member of a group. If requests queue across healthy inference replicas and policy generation limits the supply, test another serving replica.
- **The batch manifest arrived early, but rank files appeared late.** Investigate packing and shared storage before changing inference capacity. [Trainer data path](../../src/prime_rl/trainer/rl/data.py) · [Throughput diagnosis](../../internal/THROUGHPUT.md#measure-the-pipeline-before-moving-gpus)

Keep the batch size, group size, sampling settings and token budget matched. Compare ordinary steps separately from checkpoint steps. After an Elastic recovery, use `iter_records(logical_root)` to follow the surviving updates across branches. [Elastic metric reader](../elastic-execution.md#identity-and-metrics)

## How old are the sampled actions?

More in-flight requests can raise throughput and also increase the age of the actions used for training. Read `sampled_weight_age/mean` alongside `observed_policy_version/known_fraction`. A mean age of two means that, on average, the eligible tokens with comparable versions were sampled two policy updates before the trainer's forward pass. Low version coverage leaves the age of many tokens unknown. [Sampled policy diagnostics](../training.md#sampled-policy-diagnostics)

With SGLang’s default `keep` setting, an action can carry the latest weight version while its attention state still reflects an earlier policy. Use the recorded behavior log probability when interpreting an importance ratio. Replaying the prefix from scratch at that checkpoint can give a different denominator. [In-flight rollouts across weight updates](../inference.md#what-happens-to-an-in-flight-rollout)
