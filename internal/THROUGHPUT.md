# Balancing RL trainer, rollout and judge throughput

When updates slow down, first measure how long the trainer waits for a usable batch, how long it computes, and how long the new weights take to reach the serving workers. Compare those times against arriving groups and judge completions over the same updates. This tells you whether another trainer GPU, more inference capacity or faster scoring is likely to help.

The sizing advisor compares candidate splits using the bundled measurements and compatible observations from your workload. Use a cohort matched on model, backend, generation lengths and training settings. Record checkpoint cadence and retention separately, and budget space for policy and critic checkpoints. [Sizing advisor](pipeline_sizing/README.md)

The trainer automatically selects an eligible [attention kernel](../docs/attention.md) and [chunked policy head backend](../docs/training.md#chunked-policy-head-precision). Ordinary packing is the fresh-run default. [Shared training prefixes](../docs/training.md#shared-training-prefixes) require explicit enrollment. Elastic providers provision resources for the configured publication transport. [Elastic provider contract](elastic_run/README.md)

## Establish what is fixed

Pin model/revision, dataset and mixture, sampling, batch versus group size,
output budget, learning algorithm, precision, reward and observer behavior.
A shorter output budget or easier question mixture changes the experiment:
report it separately from an execution speedup. Preserve training masks,
advantages, native probability semantics and FP32 optimizer/reduction settings.
Distinguish model context capacity, policy output allowance, and training pack
length. A 65,536-token answer still needs room for its prompt; it does not imply
a 65,536-token training pack.

For late-checkpoint workload screens, verify the serving metadata as well as
the weights. Trainer serialization can change dtype declarations and tokenizer
padding; serving that directory with `dtype=auto` can change numerical precision.
Use the original snapshot's configuration/tokenizer/processor files with the
late policy's verified weight shards and index. Keep the reward judge at its
original frozen snapshot, and start final production from the agreed initial
policy rather than the temporary screening updates.

Check available devices, memory, network connectivity and host CPU before choosing role counts. Count requested, allocated and active GPUs separately. Independent serving replicas can share a node on distinct GPUs and ports.

## Measure the pipeline before moving GPUs

Collect timestamped metrics on a common timeline:

| Stage | Measurements | What they establish |
| --- | --- | --- |
| Startup | Scheduling, loading, compilation, first batch fill | One-time costs; exclude from warm throughput |
| Policy generation | Completed answers/groups, output lengths/tokens, running/waiting requests, KV usage, preemptions, prefill/decode timing | Sustainable rollout supply and memory pressure |
| Local/API judges | Queue and service time, concurrency, latency tails, retries, valid verdicts, failures | Whether scoring delays delivery of usable groups |
| Trainer | Completed updates, forward/backward, data wait/load, tokens and effective samples, microbatches per rank | Consumption rate and useful compute demand |
| Coordination | Weight save/load/adoption, checkpoint time, dispatch gates, buffer occupancy and its trend | Transfer stalls, overlap and stale-data risk |
| Devices | Sampled busy fraction, low-activity samples, memory peaks and power by role/device | Activity and coverage; not useful FLOP efficiency |

Use matching windows. Generator and judge work may overlap, so do not simply add
stage times. GRPO groups complete only after their members finish; long-tail
latencies matter. Count raw rollouts separately from trainable samples, since
zero-advantage filtering changes training work. Reward plots must identify the
arrival window or optimizer cohort actually measured.

**Do not equate a closed dispatch gate with idle inference.** Existing requests
continue. Conversely, 100% GPU busy can include collective waiting; it is not
proof of efficient kernels. Generic MFU formulas can be invalid for hybrid
architectures. Report actual wall time, workload counts and sampled activity.

To locate a stall, align batch-manifest arrival, trainer packing, rank-file availability and policy-weight adoption with the engines' running and waiting request counts. The trainer's `time/wait_for_batch` includes the packer's work. An input can arrive early and still produce a long wait. On shared filesystems, check when the consumer sees a newly published path across nodes. The [wait helper](../src/prime_rl/utils/pathing.py) refreshes missing directory entries. Check endpoint coverage and the membership revision before interpreting an empty serving queue. If few requests reach each engine, test global in-flight concurrency at the existing split and measure useful actions, policy age and optimizer cadence. [Trainer data path](../src/prime_rl/trainer/rl/data.py) · [Serving metrics](../src/prime_rl/orchestrator/inference_metrics.py)

## Decide what to change

Compare the time to supply one usable batch with the time to consume it. With
adequate overlap, the slower stage limits sustained steps; the maximum of these
times is a planning approximation, not an exact performance model.

- **Trainer waits materially while serving is saturated:** favor policy capacity
  or serving efficiency. Inspect judge/API delay and group stragglers first.
- **Rollout buffers grow and generation is gated while training computes:** favor
  trainer efficiency or trainer capacity, provided moving GPUs does not make
  rollout supply the slower stage.
- **Judge backlog grows:** tune judge batching/concurrency/placement or allocate
  capacity. Choose judge GPUs from arrival rate and full-length service behavior,
  not model fit alone. No waiting queue does not prove spare throughput, and a
  busy judge alone does not prove it is the critical path.
- **Both roles show long gaps:** investigate coordination, CPU serialization,
  environment workers, filesystem discovery, transfer and global barriers.
- **Stage rates already match within measurement noise:** keep the layout and
  launch. Do not run another expensive trial merely to complete a planned grid.

For a different GPU count, consider a small set of feasible neighboring layouts.
Estimate how each move changes both supply and consumption, then measure the
most plausible improvement. Scaling is not linear: batching, sharding,
communication and memory limits change with the layout. Include frozen judges,
value trainers/evaluators if present, and orchestration resources explicitly.

### Estimate a fixed placement before launch

For a fresh full-capacity target with a new length distribution, turn structure or concurrency, run the [workload advisor](pipeline_sizing/README.md#choose-a-starting-split). It pools matched warm split comparisons from compatible runs and reports confidence and coverage. Record stable-window measurements there as they become available.

Use the [pipeline sizing command](pipeline_sizing/README.md) to rank measured candidates by useful learner actions per second, GPU-hours per useful action, or a minimum update cadence. Match the inference backend, workload and source cohort. For missing coverage, record the predicted stage bottleneck, reserve the relevant auxiliary roles, and test the closest feasible alternative with production sequence lengths and concurrency.

### Choose an elastic allocation policy

For a provider-managed RL run using `--elastic-execution`, select an allocation policy that the provider supports. On a cold resume, first check the checkpoint’s saved policy. Rollout concurrency is a separate setting.

| Before launch | Use | Why |
| --- | --- | --- |
| New workload, little time spent below target, or uncertain measurements | `target_split` (fresh-run default) | Follows the configured trainer/inference ratio as feasible nodes arrive. Start here when the alternatives have no demonstrated advantage. |
| A recurring workload has a repeatable winning split at a particular partial node count | `lookup_schedule` | Record **total usable nodes → policy trainer GPUs** for that count. Match the model, sequence lengths, concurrency, filtering and auxiliary roles. Missing or unreachable entries use the fallback. Full capacity uses the fallback too. |
| The limiting stage varies and warm measurements distinguish trainer compute from saturated inference when nodes arrive | `bottleneck` | Uses recent trainer timings and serving queues to choose among feasible splits at a capacity change. Cold, stale or ambiguous observations use the fallback. It does no rebalancing while capacity stays fixed. |

Compare rollout concurrency at the existing split first. Watch queue depth, running requests, weight adoption and new-node readiness. A growing node pool can consume allocation time before those nodes start receiving requests.

### Sizing a proposer-first Duel run

A proposer-first episode can contain a proof, an adversary response and an ally response, with earlier turns repeated as context. Record per-role generation lengths, physical trainer token slots, signed loss denominators, and the fraction of groups retained. Reserve capacity for the reward judge and critic. Compare one neighboring feasible split at the same checkpoint, budget, sampling settings and warm window. For an elastic schedule, include node arrival and resize costs at each relevant width.

When changing context parallelism, hold the per-example and physical packing limits fixed and compare wall time, peak device memory and gradients on the same full update. Test a different packing limit separately. [Context parallelism](../docs/scaling.md#context-parallelism)

## Tune execution without changing the experiment

1. **Parallelism:** use the smallest tensor-parallel group that meets serving
   memory/context requirements and performs well; compare independent replicas
   when the model fits. For training, test valid sharding/replication geometries
   and check actual collective transport. Cross-node communication can erase
   the benefit of extra ranks.
2. **Packing:** inspect real packed batches. Check padding, sequence/mask
   preservation, token totals and attention-cost balance across ranks and
   microbatch slots. The distributed RL policy packer orders each rank’s assigned
   microbatches by estimated cost within each modality, heaviest first, so
   expensive batches reach the same FSDP collectives together. Unused pack
   capacity adds no padding work in a variable-length kernel. A larger pack
   can increase peak memory and slow down an update even with fewer rounds.
   To test a larger physical microbatch, set `trainer.data.pack_max_tokens`
   and keep `trainer.model.seq_len` at the
   per-example limit. The explicit cap includes context-parallel padding.
   Compare warmed updates, peak allocated memory and gradients on the same
   examples. Leaving the option unset keeps the existing packing limit.
3. **Memory:** measure peak memory on full-length batches. Compare activation
   checkpointing, selective recomputation and CPU offload only when supported
   and warranted. Offload may save memory while adding transfer stalls. Keep
   the validated precision; do not disable checkpointing based on short samples.
4. **Serving:** tune max concurrent sequences, batched-token limits and per-replica
   load distribution with real long contexts. Track KV pressure, preemptions and
   throughput, not just latency of a tiny request. Prefix caching helps only
   where reusable prefixes actually occur; it is distinct from activation
   checkpointing and API prompt-cache billing.
5. **Overlap/buffers:** increase in-flight work modestly only when it can remove
   measured starvation or bursts. A larger buffer cannot fix saturated decoding
   and can increase policy lag. Retain explicit lag limits, inspect mismatch KL
   and token-version coverage, and verify every server adopts published weights.
6. **Transfers/filesystem:** profile data loading and weight publication separately.
   Fix unnecessary polling/negative directory-cache delays and serialization
   before replacing a transport. Do not trade safe adoption for speed: an
   idempotent filesystem retry does not make NCCL receives safely replayable.

## Keep tests short, but do not mistake buffers for throughput

Use a representative full batch, full output allowance and real scoring. Separate
warmup from a few warm completed updates. Change one execution dimension at a
time, retain the same workload/seed where useful, and normalize for different
trainable token counts. Require a gain larger than timing noise with acceptable
lag/KL, finite gradients and no new resource failures. A 5% screening threshold
is a heuristic, not a statistical guarantee.

**Three-step tests have two specific traps:** initial training compilation can
leave several batches buffered, making later trainer intervals look faster than
sustainable generation; and stopping generation after the final test batch
creates deliberate inference idle time while the trainer drains. Inspect buffer
trends and an ungated rollout interval. Label the drain and exclude it from an
"overlap activity" claim. If supply is already slower, adding trainers is not
justified by faster buffered updates. If evidence remains ambiguous, use a few
additional warm intervals only where the decision warrants the cost.

For a proof workload, record batch size, sibling group size and global in-flight quota separately. Reuse the production sampler, full turn budgets, prompt sharing and judge placement. Compare backend settings on common draws, then time fresh draws with natural stopping from first request to last completion. For a changing policy, measure the normal cadence of completed batches and the cost of each acknowledged publication while requests are active. Compare trainer log probabilities at the same checkpoint and identify sampled tokens that crossed a publication. Choose the warm-up and measurement windows before timing, and report the actual update counts and any drift in the measured window.

Confirm that the selected layout sustains the expected update rate at the intended checkpoint cadence. Record observed stalls, policy lag and scorer health through steady state.

## Save evidence and keep runs separate

For every attempt save resolved child configs, model/source/dataset pins, role
layout, seeds, timestamped per-step measurements, activity-window definition,
selection/rejected alternatives, W&B IDs, checkpoint paths, and job/pod UIDs.
Save admission/stop observations and rough GPU-hours, including failed attempts,
startup and idle; label reservation estimates separately from utilization.
Never store credentials in receipts.

Use a unique campaign/seed/phase/attempt directory and distinct W&B run IDs.
Refuse unexpected existing output directories; do not silently append a fresh
run to an old metric history or reuse its checkpoint directory. Intentional
checkpoint resumes require explicit identity and sampler-state review. Keep
benchmark and production histories separate, and plot by exact run ID, not
seed number or a broad W&B name search. Keep dated receipts immutable; update a
small current-state index rather than overwriting historical observations.

Record whether a throughput difference came from changed execution, workload or scientific settings.
