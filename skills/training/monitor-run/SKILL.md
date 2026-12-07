---
name: monitor-run
description: Monitor an ongoing Proximax training run — find the output directory, tail logs, check key metrics, inspect SLURM jobs, and restart safely. Use when asked to check on a run, debug training, or investigate performance.
---

# Monitor a run

For a run submitted with `--elastic-execution`, use the provider receipt to inspect the workers and verify progress. The provider owns status, cancellation, release and resumption. [Elastic operator guide](../../../internal/elastic_run/README.md)

## Native producer profile

Identify the source commit, dependency lock and config recorded for the run. Use the same versions when interpreting its logs or resuming it.

The environment server streams updates during a rollout. Proximax consumes the assembled episode when the stream completes. An active partial stream is not a completed group
member or a publishable critic sample. Error/cancellation markers still complete
group accounting; they never count as successful peers.

Reward components are `score × weight` exactly once; unscored `None` entries are
absent from distributions, not zeros. Raw named environment metrics remain
separate. The displayed generation timing maps to the new agent span. Token
batching and optional length penalties retain historical branch-based counters;
those counts can differ from deduplicated upstream physical-call totals.

Training projection receipts distinguish the retained training prefix from full
generated text and raw usage. Public trace JSON rounds token floats by default;
use exact msgpack/Python evidence for numerical comparisons. The original physical
trace is retained in memory only when projection applies and is excluded from the
public record. Private task value prefixes remain redacted.

## Runbook

### On launch

1. Find the run’s output directory and read the resolved JSON files in `{output_dir}/configs/`. Start with `orchestrator.json` for rollout settings and `trainer.json` for updates. A single-node Slurm submission also records the parent `rl.json`.
2. Look for the orchestrator’s first shipment in `logs/orchestrator.log` and the trainer’s corresponding completed step and finite loss in `logs/trainer.log`. If the run is still collecting or warming up the critic, report that stage and the last observed progress.
3. Write the initial summary into `{output_dir}/STATUS.md`.

### Recurring check-ins

Default cadence: **1 hour** (researcher can override). At each check-in:

1. Confirm processes are alive.
2. Grep logs for errors/warnings; note current step and key metrics.
3. **Append** an entry to `{output_dir}/STATUS.md` (never overwrite):

```markdown
## YYYY-MM-DD HH:MM UTC

**Step**: {current_step} / {max_steps}
**Health**: {Healthy | Degraded | Down}

**Progress**: reward/mean, seq_len, truncation, eval scores, env-specific metrics.
**Stability**: entropy, mismatch_kl, grad_norm — flag spikes.
**Performance**: trainer vs orchestrator step time, env lag, inference pressure.

**Notes**: anything unusual (errors, restarts, hangs). Omit if nothing notable.
```

For an online W&B run, open the project’s **overview** saved view for training, evaluation, stability and performance. The native sample configs log offline, so follow their progress in the local logs.

### Restarting a run

**Never restart unless the researcher explicitly asked.** Confirm the exact restart command and the conditions that warrant one.

**Never** run kill or launch commands from your own shell. Dispatch them to the tmux **Launcher** window so the researcher sees what was executed:

```bash
SESSION=$(tmux display-message -p '#S')
tmux send-keys -t "$SESSION:Launcher" 'your command here' Enter
```

After a restart, verify all processes are back up and progress resumed before the next check-in.

---

## Reference

### Where to find things

- `bash scripts/tmux.sh --session-name proximax --output-dir outputs/reverse_text_policy` opens a `Launcher` shell and tails logs for the native reverse-text policy example. Launch training in that shell. If you set `--output-dir` on the launcher, pass the same directory to the tmux script when creating the session.
- `{output_dir}/configs/` holds the resolved role files for local fixed or multi-node Slurm RL. A single-node Slurm preview stores the parent `rl.json` there.
- `{output_dir}/logs/` — see below.
- The resolved `orchestrator.output_dir` contains `rollouts/step_N/` with saved episodes. In an ordinary combined launch this is `{output_dir}/run_default/rollouts/step_N/`.

### Logs

```
{output_dir}/logs/
├── trainer.log                # rank 0 stdout
├── orchestrator.log           # orchestrator stdout
├── inference.log              # vLLM stdout
├── trainer/
│   ├── node_*.log             # per-node (multi-node only)
│   └── torchrun/              # per-rank stdout/stderr
├── inference/
│   ├── node_*.log             # per-node (multi-node only)
│   └── router_0.log           # vllm-router per replica (multi-node only)
└── envs/{train,eval}/{env_name}.log    # one log file per env
```

Usually tailing `trainer.log`, `orchestrator.log`, and `inference.log` is enough. Drop into per-node or per-rank logs only when debugging. All logs are loguru with `HH:mm:ss  LEVEL  message`; levels: `DEBUG`, `INFO`, `SUCCESS`, `WARNING`, `ERROR`.

Scan for problems:

```bash
grep -E "WARNING|ERROR" {output_dir}/logs/{trainer,orchestrator,inference}.log
grep -E "WARNING|ERROR" {output_dir}/logs/envs/{train,eval}/*.log
```

### Metrics

The console prints step summaries. A configured monitor records the detailed series below. Online W&B runs expose these in the project, and offline runs keep them locally.

**Progress** on the orchestrator

| Metric | What it counts |
| --- | --- |
| `train/agg/all/reward/mean` | Mean reward over all arrivals in the training window, including errors and filtered episodes. |
| `train/agg/effective/reward/mean` | Reward on non-errored, non-filtered arrivals. This is the population summarized by the console's `Reward` field. |
| `train/agg/effective/num_output_tokens/mean`, `train/agg/effective/num_turns/mean` | Output length and turns per clean arrival. |
| `train/agg/all/is_truncated/mean`, `train/agg/all/has_error/mean` | Fractions of arrivals truncated or errored. |
| `train/<env>/all/metrics/<name>/mean` | An environment-defined metric over arrivals that reported it. |
| `eval/<env>/effective/avg@<group_size>`, `eval/<env>/effective/pass@<k>` | Evaluation on non-errored episodes. Pass rates require binary rewards. |

Use the environment name in place of `agg` to inspect a single training task. For questions about exactly what shipped, inspect the saved training batch. [Arrival windows and excluded trajectories](../../../docs/training.md#arrival-windows-and-excluded-trajectories)

**Stability** — trainer log:

| Metric | Description |
|--------|-------------|
| `mismatch_kl/{all,env}/{mean,std,max}` | KL between trainer and inference over policy-sampled RL/reference-KL tokens; omitted when that population is empty |
| `entropy/{all,env}/{mean,std,max}` | policy entropy over trainable tokens |
| `masked_advantage_{positive,negative}/mean` | fraction of DPPO-masked tokens with +/- advantage |
| `optim/grad_norm` | spikes may precede divergence |

Entropy and mismatch statistics pool token observations across ranks; `std` uses Bessel correction. Their medians are not collected. Scalar/per-sample/custom metric medians remain available. Included NaNs remain visible, while excluded padding or frozen CE logprobs do not enter mismatch statistics. Do not interpret missing mismatch keys on a pure-CE step as zero mismatch.

**Performance.** The trainer and orchestrator step independently. Align their event times and serving activity before assigning the delay to one stage. [Throughput diagnosis](../../../internal/THROUGHPUT.md#measure-the-pipeline-before-moving-gpus)

| Source | Metric | Description |
|--------|--------|-------------|
| trainer | `time/step` | total trainer step |
| trainer | `time/wait_for_batch`, `time/load_data` | The first timer includes rollout input arrival, CPU packing and rank-file availability. The second times batch loading. |
| trainer | `time/forward_backward`, `time/broadcast_weights`, `time/save_ckpt` | phase timings |
| trainer | `perf/throughput`, `perf/mfu` | tokens/s and MFU % |
| orchestrator | `time/step`, `watcher/last_update_weights_time` | Batch cadence and duration of the latest policy adoption |
| orchestrator | `time/wait_for_policy` | Time accumulated when dispatch reopens after waiting for a newer policy. Check whether existing requests kept the engines busy. |
| orchestrator | `dispatcher/off_policy_level_max`, `dispatcher/inflight_train` | Maximum dispatch-version age and number of training rollouts in flight |
| env server | event loop lag (min/mean/p90/p99/max), active task distribution | periodic |

For live vLLM stats, query Prometheus directly:

```bash
curl -s http://localhost:8000/metrics | grep -E "num_requests|kv_cache_usage|gpu_cache_usage|num_preemptions"
```

### Rollouts

Read the resolved `orchestrator.output_dir` from the run's `configs/orchestrator.json`. With the ordinary fixed launcher, the saved episode records normally live under the following paths.

```text
{output_dir}/run_default/rollouts/step_N/
├── train_rollouts.jsonl          # canonical arrival window for a shipped batch
├── eval_rollouts_<env>.jsonl     # an evaluation cohort, when configured
└── train_rollouts.bin            # trainer-bound batch on filesystem transport
```

Count only the canonical training file when inspecting arrivals. The `.shipped.jsonl` file can be another link to the same data, and an `.open.jsonl` can belong to an incomplete window. The rollout count in the journal can exceed the number of episodes in the filtered training batch.

```bash
step_dir=outputs/reverse_text_policy/run_default/rollouts/step_1
wc -l "$step_dir/train_rollouts.jsonl"
head -1 "$step_dir/train_rollouts.jsonl" | python -m json.tool
jq '.reward' "$step_dir/train_rollouts.jsonl"
```

### Common failure modes

A few warnings are normal. Escalate when errors are persistent, growing, or hit a large fraction of rollouts.

- **Env workers**: exceptions in env code, timeouts, sandbox errors, OOM kills (most common source — runs user code).
- **Orchestrator**: empty/errored rollout spikes, weight-broadcast failures, checkpoint errors.
- **Trainer**: NCCL/CUDA errors, OOM, NaN loss or gradients.
- **Inference**: NCCL/CUDA errors, OOM, request timeouts.

### Find the running processes

On a Linux host, list the launcher and its active roles by their [process title](../../../src/prime_rl/utils/process.py).

```bash
ps -eo pid,ppid,args | grep '[P]roximax::'
```

A local policy-only run has `Proximax::Launcher`, `Proximax::Inference`, `Proximax::Orchestrator` and `Proximax::Trainer`. On a multi-node run, inspect the nodes assigned to each role.
