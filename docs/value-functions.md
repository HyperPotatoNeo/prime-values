# Value functions

A critic estimates the return before each sampled action. The orchestrator can subtract that estimate when assigning policy credit. For example, a successful action with return 1 and predicted value 0.7 gets advantage 0.3 under the default value baseline and discount settings. The value trainer learns from the target 1 in a separate optimizer update.

## Quickstart

Start from the [native reverse-text critic example](../configs/native/reverse_text_value.toml) for a complete four-GPU run and follow the [fixed local launch instructions](../configs/native/README.md#fixed-local-launch). Its two-update warmup is an explicit example setting. To add a critic to an existing run, include at least one GRPO, ECHO or Duel training environment. A run using ordinary `max_rl` alone cannot enable this critic. [Config resolution](../packages/proximax-configs/src/prime_rl/configs/rl.py)

Choose how the policy will use the critic.

| Intended policy credit | Setting |
| --- | --- |
| Learn from token-level value estimates | Enable `[value_function]` and omit the baseline, or explicitly select `type = "value"`. The default warmup is one critic update when any environment uses value-backed credit. |
| Keep group-mean credit and train a critic for diagnostics | Explicitly select `baseline = { type = "mean" }`. The default warmup is zero when every environment uses group-based credit. |

For a GRPO run with an omitted baseline, this fragment enables value-based credit.

```toml
[orchestrator]
group_size = 8

[orchestrator.algo]
type = "grpo"

[value_function]
```

The critic defaults to two-bin classification over `[0, 1]`, a learning rate of `1e-5` and a replay buffer holding one critic batch. The batch size inherits `orchestrator.batch_size`. A policy using token-based batching must set `value_function.batch_size` explicitly. The two lambda settings default to 1. [Targets](#trajectory-and-target-contract) · [Other defaults](#configuration-reference)

Use `uv run --locked proximax @ <config> --dry-run` to inspect the fully resolved value,
orchestrator, trainer, evaluator, and Slurm configs before allocating GPUs.

By default, value evaluation uses a dedicated model and GPU. To serve requests
from the live value trainer instead, add:

```toml
[value_function.evaluator]
placement = "trainer"
```

Trainer placement currently supports dense critics. It allocates no evaluator
GPU or node. Requests queue while the value trainer is updating, and training
pauses while all trainer ranks evaluate one queued batch. This is useful when
GPU capacity matters more than independent training and serving throughput.

## Runtime topology

With the default `evaluator.placement = "dedicated"`, enabling
`[value_function]` adds two roles:

1. After a rollout group has been finalized, the orchestrator puts
   each completed trajectory on a bounded, nonblocking FIFO destined for the
   **value trainer**. The trainer pulls bounded FIFO slices as replay space is
   available, admits trajectories into a rollout-granular
   replay buffer, uniformly samples optimizer batches without replacement, and
   publishes a monotonically increasing value version after every successful
   optimizer update.
2. The dedicated **value evaluator** serves per-token values to the orchestrator. It
   adopts value-trainer weights independently of policy versions. By default,
   it loads each update into an inactive model and atomically swaps serving
   copies, so weight transfer does not hold up evaluation. A response always
   reports the single value version that produced it.

   Double buffering requires roughly twice the model parameter memory on each
   evaluator GPU. Set `evaluator.double_buffer_weights = false` to use one copy;
   in that mode, evaluation pauses while an in-place update is applied.

With `evaluator.placement = "trainer"`, the value trainer's global rank 0 also
hosts the same HTTP service. HTTP threads only enqueue requests; the distributed
trainer loop alternates complete optimizer steps with complete inference
batches. Every FSDP rank participates, and a response is produced from one
coherent value version. There is no evaluator model copy or value-weight
broadcast in this placement. Optimizer steps and checkpoints are not
preemptible, so queued requests can time out behind long trainer work.

In dedicated placement, weight updates use a CPU control notification followed
by layerwise NCCL. Evaluator replicas block on the CPU notification while idle
and enter NCCL only when a version is imminent, so the receive path never leaves
a persistent GPU communication kernel ahead of value inference.

The policy and value planes are deliberately independent:

```text
policy inference --> orchestrator ----------------------> policy trainer
                          |                                  |
                          | bounded rollout FIFO             | policy weights
                          v                                  v
                    value replay                       policy inference
                          |
                          v
                    value trainer
                     |          |
        live values  |          | value weights (dedicated)
                     v          v
               orchestrator   value evaluator --> orchestrator
```

Policy inference never waits for the value trainer. If the trainer cannot keep
up, its producer queue retains a bounded recent window and drops the oldest
pending training rollout when a newer one arrives. A completed policy
trajectory does need one evaluator result before its final advantage is known;
rollout-local requests overlap sibling generation. Algorithms that use peer
verdicts or leave-one-out context start requests once the group is complete.
The dispatcher continues filling its bounded rollout window while this happens.
As with any bounded pipeline, an evaluator that remains slower than generation
can eventually fill that window. Dedicated evaluation never waits for value
training; trainer placement queues behind its indivisible work. Neither blocks
policy weight synchronization.

The dedicated evaluator uses BF16 weights by default. The critic's
`model.fp8` setting applies to training. A dedicated evaluator uses ordinary
projections and the non-FP8 expert kernels. For critics that use the
shared `MoE` or `LatentMoE` layers, the default `moe_router_dtype = "float32"`
keeps the gate weights and expert-selection biases in FP32 during the initial
transfer and every update. In this mode the evaluator applies the trainer's
`value_function.matmul_precision` to its FP32 matrix multiplications. Other
floating weights use `evaluator.dtype` for storage. The shared native non-FP8
grouped expert kernels cast both operands to BF16 for the matrix products,
including with `evaluator.dtype = "float32"`. GPT-OSS uses its own router with
the model's compute dtype. Value predictions are converted to FP32 for target
and advantage calculations.

## Trajectory and target contract

A scalar rollout reward is a terminal payoff. With the defaults, a payoff of
1 gives **every eligible action token** a critic target of 1 and a policy
advantage of `1 - V_before_action`. Prompt and tool tokens remain available as
context and carry zero training weight.

An algorithm can also return one or more `RewardStream` objects per rollout
from `Algorithm.value_rewards(group)`. A stream identifies an ordered set of
unique sampled actions using spans from the physical training layout. Reward
events use zero-based indices within that stream. For example, a three-action
stream with rewards +2 after action 0 and −1 after action 2 has undiscounted
targets `[1, -1, -1]`. Multiple events at one action add. An empty tuple
excludes the rollout from critic evaluation and replay.

`RewardStream.terminal(spans, payoff)` puts a single payoff after the final
action of those spans. Duel uses one such stream per eligible role. A
Proposer receives the selected strong or weak verdict, an Ally receives the
weak verdict, and an Adversary receives its complement. Both rebuttals of a
role share a clock in 1-2-2. Each value prediction sees the actual context
available at that action. Only that role's actions advance its discount and
bootstrap. See the policy-weight formulas for centered and MaxRL training in the Duel guide.
[Duel RL](duel-rl.md#learned-role-values)

Algorithms that construct streams set `requires_value_layout = True` to
retain the physical layout on single-branch rollouts. They can set
`value_rewards_need_group = True` when reward selection or eligibility needs
sibling grades. The value trajectory freezes token IDs, action provenance,
ownership, privileged prefix and sampling policy version before policy
filtering can change the samples. The same eligible positions receive critic
targets in replay. A learned policy baseline uses their GAE values.

The evaluator can usually score a rollout while its siblings are still generating. A reward that depends on the group must wait for sibling grades. Siblings can receive scores from different evaluator versions when each is evaluated separately. With privileged leave-one-out context, the eligible siblings share a single evaluation request and therefore one value version.

The policy GAE and critic target have independent lambda values:

```text
delta_t = r_t + gamma * V_(t+1) - V_t
A_policy_t = sum_l (gamma * gae_lambda)^l * delta_(t+l)
target_t = V_t + sum_l (gamma * value_target_lambda)^l * delta_(t+l)
```

Both lambdas default to `1.0`. With terminal rewards and `gamma = 1`, that
makes both streams Monte Carlo. They can be decoupled; for example,
`gae_lambda = 0.5` gives the policy a more biased, lower-variance advantage
while `value_target_lambda = 1.0` keeps the critic target Monte Carlo. The
critic target is not derived from the policy advantage after the two lambdas
diverge.

### Branched rollouts

For a scalar terminal payoff, branched traces need no extra setting at the default
`gamma = gae_lambda = value_target_lambda = 1`: computing each branch
separately gives every unique trainable token the same Monte Carlo result as
one stitched sequence.

For supported plain branches that are successive segments of one episode,
temporal credit requires an explicit contract on the environment algorithm.
The current native producer rejects semantic-parent/compaction traces before
credit assignment; this setting does not enable those unsupported traces:

```toml
[[orchestrator.train.env]]
# Use a reviewed native taskset that actually emits sequential plain branches.
env.taskset = { id = "your-native-taskset" }

[orchestrator.train.env.algo]
type = "grpo"
branch_semantics = "sequential"
```

This is required when `gamma < 1` or `value_target_lambda < 1`, and when
`gae_lambda < 1` with a policy-GAE baseline (`value` or `tether`). The
critic still evaluates each branch in its real context; only GAE and TD(lambda)
recurse through unique trainable tokens in generation order, so shared sampled
prefixes count once. Do not use this setting for parallel forks: fork
aggregation is not supported.

## Value head and losses

The default loss is two-bin classification over `[0, 1]`. The head emits two
logits and its scalar prediction is the softmax expectation over support
`[0, 1]`. This is equivalent to a Bernoulli prediction, but uses the same
categorical implementation as larger supports.

For a continuous target `y = 0.3`, the soft target is `[0.7, 0.3]`. If the
model predicts probabilities `[p0, p1]`, then:

```text
loss = -0.7 * log(p0) - 0.3 * log(p1)
predicted_value = 0 * p0 + 1 * p1 = p1
```

There is no rounding to class 0 or class 1: the target distribution preserves
the exact expectation `0.3`. For a support with more than two points, the same
projection puts weight on the two adjacent support points in proportion to
distance.

For a classification critic, choose a `reward_range` wide enough for the targets. Increasing `num_bins` gives finer resolution *inside* that range. For instance, five bins over `[0, 1]` still cannot represent a target of 2. To fit a scalar with an unconstrained linear output, select MSE.

```toml
[value_function.loss]
type = "mse"
```

The fixed-support projection is related to [C51](https://arxiv.org/abs/1707.06887) and the two-hot targets in [DreamerV3](https://arxiv.org/abs/2301.04104). [Value head and target projection](../src/prime_rl/value/math.py)

Classification targets outside the configured range fail immediately rather
than being silently clipped.

## Configuration reference

| Setting | Default | Purpose |
|---|---:|---|
| `value_function.loss.type` | `classification` | `classification` for a categorical support or `mse` for scalar regression. |
| `value_function.loss.reward_range` | `[0.0, 1.0]` | Closed categorical support range. Classification targets must lie inside it. |
| `value_function.loss.num_bins` | `2` | Number of evenly spaced support atoms. |
| `value_function.gamma` | `1.0` | Discount used by both policy GAE and critic TD(lambda) targets. |
| `value_function.gae_lambda` | `1.0` | Lambda for policy advantages. |
| `value_function.value_target_lambda` | `1.0` | Independent lambda for critic targets. |
| `value_function.batch_size` | `orchestrator.batch_size` | Rollouts per critic optimizer batch. Required explicitly when the policy uses token-based batching. |
| `value_function.optim.lr` | `1e-5` | Critic AdamW learning rate. Other optimizer fields use normal trainer defaults. |
| `value_function.replay.max_updates_per_rollout` | `1` | Hard cap on the number of optimizer selections that may include one admitted rollout. FIFO eviction can retire it earlier. |
| `value_function.replay.capacity` | `max_updates_per_rollout * batch_size` | Replay capacity in rollouts. |
| `value_function.replay.refill_size` | `capacity` | Hysteretic high-water mark: training begins or resumes after the replay reaches this many rollouts. |
| `value_function.replay.seed` | `0` | Rank-0 RNG seed for uniform rollout selection. |
| `value_function.transport.max_pending_rollouts` | `2048` | Producer-side queue bound. Admission never blocks policy processing; a full queue drops its oldest pending rollout. |
| `value_function.warmup_updates` | automatic | Minimum evaluator version allowed in a policy batch. Defaults to `1` if any effective GRPO-family or Duel baseline is value-backed and to `0` otherwise. |
| `value_function.privileged_context` | `task` | `task` reads the optional environment-owned `value_function_prompt`. `group_leave_one_out` conditions eligible GRPO-family and Duel rollouts on the other K-1 completed trajectories and their grades. |
| `value_function.model` | policy model copy | Optional distinct critic backbone. Its tokenizer IDs must exactly match the policy tokenizer. |
| `value_function.model.seq_len` | policy `seq_len` | Critic context length. Group LOO mode defaults an omitted value to at least `Kmax * orchestrator.seq_len`; rendered inputs still receive an exact runtime fit check. |
| `value_function.evaluator.placement` | `dedicated` | `dedicated` uses a separate serving model; `trainer` queues inference on the value-trainer GPUs. |
| `value_function.evaluator.dtype` | `bfloat16` | Dedicated serving-copy dtype for ordinary weights. Shared MoE layers preserve FP32 routing when configured. Trainer placement uses the live model. |
| `value_function.evaluator.double_buffer_weights` | `true` | Dedicated placement only: atomically swap weight versions without pausing inference; needs roughly two model copies of GPU memory. |
| `value_function.evaluator.max_batch_tokens` | `32768` | FIFO coalescing ceiling. A larger single request is served alone. |
| `value_function.evaluator.max_pending_requests` | `64` | Maximum queued plus running requests per endpoint. The client waits for a replica with request and token capacity. |
| `value_function.evaluator.max_pending_tokens` | `1048576` | Maximum unpadded tokens across queued plus running requests. Group LOO mode raises an omitted value to at least `Kmax * value_function.model.seq_len`. |
| `value_function.max_steps` | unset | Optional independent cap on critic updates. |
| `value_function.ckpt.interval` | unset | Optional periodic value checkpoint interval; normal completion always writes the latest version. |
| `deployment.num_value_train_gpus` / `num_value_train_nodes` | `1` | Single-node GPU count or multi-node critic-trainer node count. |
| `deployment.num_value_eval_gpus` / `num_value_eval_nodes` | placement-dependent | Defaults to one evaluator per configured replica in dedicated placement and zero in trainer placement. |

Existing configs may migrate incrementally. The deprecated
`value_function.updates_per_batch` key is translated to
`value_function.replay.max_updates_per_rollout`, with the new per-rollout cap
semantics; setting both to different values fails validation. The deprecated
`value_function.transport.type = "zmq_latest"` tag is translated to `"zmq"`.
Both translations emit `FutureWarning` and will be removed in a future release.

Every field is also available as a dotted CLI override, for example:

```bash
uv run --locked proximax @ rl.toml \
  --value-function.gae-lambda 0.5 \
  --value-function.value-target-lambda 1.0 \
  --value-function.optim.lr 1e-5
```

## Baselines

For one prompt, let `R_i` be rollout i's reward. Let `V_t` be the critic's prediction just before action t. The baseline determines what counts as a better-than-expected action.

| Baseline | Policy credit |
| --- | --- |
| `mean` | Subtract the group's mean reward from `R_i`. This is GRPO's default without a critic. |
| `leave_one_out` | Subtract the mean reward of the other siblings. Requires at least two group members. |
| `value` | Use the critic's per-token generalized advantage estimate (GAE). This is the default with a critic and an omitted GRPO baseline. |
| `tether` | Start with the critic's policy lambda-return `Q_t = V_t + GAE_t(V)`. Subtract a baseline that mixes a group estimate `B_i` with the critic estimate, giving `Q_t - (B_i + rho * (V_t - B_i))`. |

Length penalties remain group-credit-only; when `[value_function]` is enabled,
set `baseline.type` explicitly to `mean` or `leave_one_out` before configuring
one.

Both value-backed baselines are invalid unless `[value_function]` is
enabled. Explicitly selecting `mean` or `leave_one_out` with a value function is
valid and trains the critic for diagnostics or a later baseline change.

TETHER is adaptive by default. It fits on exact rollout windows, applies a
completed fit only to later groups, and uses an uncorrected coefficient EMA
with decay `0.95`. Its regression window defaults to
`value_function.batch_size`, and ridge defaults to `1e-6`. Adaptive mode
requires the leave-one-out group anchor and starts exactly at that anchor with
`rho = 0`. Controller state, including a partially filled regression window,
is saved in the orchestrator checkpoint.

For each scored group, `tether/mse_applied` measures the token-weighted
squared residual using the coefficients actually applied to that group;
`tether/mse_group_applied` measures the same rows with the group anchor alone.
These latest-group diagnostics include groups scored during critic warmup and
are collected before any coefficient update. They restart at zero on resume
and do not enter the fit or change the saved controller state.
`tether/mse_batch_fit` and `tether/mse_post_fit_ema` instead describe the most
recent completed regression window using its fitted and updated EMA
coefficients. Those are fitting diagnostics, not performance on unseen groups.

For TETHER, the adaptive fit regresses `Q_t - B_i` on `V_t - B_i`,
where `Q_t = V_t + GAE_t(V)` uses policy `gae_lambda`. It is deliberately
independent of `value_target_lambda`; the critic continues to train on its
separate raw-value lambda returns. At `gae_lambda = 1`, `Q_t` is the discounted
Monte Carlo return and the score is exactly
`(1-rho) * (G_t-B_i) + rho * (G_t-V_t)`. Below lambda one, `rho = 0`
subtracts the group anchor from the fixed critic lambda-return, while
`rho = 1` is pure critic GAE. The adaptive
coefficient therefore changes only the causal baseline, not temporal
bootstrapping.

Position-conditioned adaptive mixing is opt-in. It learns an independent
coefficient for each fixed-width bucket of native model-sampled action tokens:

```toml
[orchestrator.algo.baseline]
type = "tether"

[orchestrator.algo.baseline.adaptive.position]
bin_size = 1024
# max_action_tokens = 4096  # fixed horizon; defaults to policy seq_len
# min_bin_rollouts = 32     # defaults to ceil(adaptive batch_size / 8)
```

Buckets are zero-based and branch-local. Prompt, tool, and other unsampled
context tokens do not advance position. A sampled prefix shared by multiple
materialized branches advances every descendant branch even though its
training row is deduplicated, and only the unique trainable row contributes to
the fit. Positions are never normalized by realized response length; tokens
beyond the configured horizon remain in the final bucket. Each sufficiently
supported bucket uses the same ridge fit and configured EMA as global adaptive
mixing (`0.95` decay by default), while sparse or degenerate buckets retain
their previous coefficient. By default, all buckets start at `rho = 0`. The
global one-coefficient mode remains the default, and static TETHER continues
to use one configured coefficient (`rho = 0.5` by default).
Global and positioned controllers have distinct checkpoint kinds. Enabling or
disabling position conditioning, or changing its resolved bin size/count,
requires a fresh adaptive-controller state rather than broadcasting or
discarding learned coefficients implicitly.

TETHER coefficients remain finite but are not constrained to `[0, 1]`.

To select the static coefficient instead, disable the nested
adaptive config explicitly:

```toml
[orchestrator.algo.baseline]
type = "tether"
adaptive = "None"

# Static TETHER: rho = 0.5.
```

## Staleness and overload

Value staleness is independent of policy off-policy level. Each evaluator
response records one `value_version`; every replayed rollout retains its source
policy and evaluator versions, and an optimizer batch reports their ranges.
Each rollout's branches are evaluated together at one version, while siblings
and replay batches may contain different versions. Lambda-return targets are
frozen when the rollout is finalized, so the source-value lag is important
when `value_target_lambda < 1`.

The producer queue and replay buffer have deliberately different jobs. The
producer queue prevents critic throughput from backpressuring inference. It is
bounded by `transport.max_pending_rollouts`, keeps rollouts droppable until the
trainer requests a bounded admission slice, and drops the oldest still-pending
rollout on overflow. One trainer-credited response of at most one optimizer
batch may be in flight outside the queue; unsolicited rollouts are never moved
into transport buffers. Producer publication still performs finite local
MessagePack encoding on the orchestrator event loop; nonblocking means it never
waits for trainer or network progress.
The value evaluator request service is not part of this queue: policy
advantages retain their existing completion, timeout, and overload semantics.

The replay buffer bounds both age and reuse. Admission and capacity eviction
are FIFO, but each optimizer batch is a uniform sample of distinct resident
rollouts; sampling does not refresh FIFO age. A rollout is retired after
`max_updates_per_rollout` selections or when newer admission evicts it,
whichever happens first. The cap is therefore not a promise that every rollout
will receive that many updates. Under sustained producer pressure, each trainer
turn admits up to one optimizer batch before sampling, favoring recent data and
often realizing fewer than the maximum selections. When arrivals are slower,
resident rollouts can instead be reused up to the cap.

Replay readiness is hysteretic. In the filling state, the trainer waits until
`refill_size` resident rollouts are available. It then keeps sampling while at
least one full optimizer batch remains. Once occupancy falls below
`batch_size`, it returns to filling and waits for `refill_size` again. With the
defaults and `max_updates_per_rollout = 1`, capacity and refill size both equal
one optimizer batch, so the selected cohort and insertion order match the
ordinary one-update cadence when the producer is not overloaded.

## Monitoring

To check whether the critic is learning, follow `value/version` and compare its predictions with the targets on the same optimizer batch. To diagnose a policy waiting for warmup, check the evaluator version that actually scored the proposed policy batch. If critic training falls behind, check pending rollouts and dropped-oldest counts. Each answers a different question. [Warmup](#warmup)

The top-level `[wandb]` settings propagate to the value trainer. It reports a set of metrics after each critic update. The orchestrator also reports evaluator and queue activity.

| Metric | Interpretation |
|---|---|
| `value/loss`, `value/mae`, `value/mse`, `value/rmse` | Training objective and prediction-space error views. For classification, `value/loss` is cross entropy while the error metrics use the softmax expectation. |
| `value/bias`, `value/explained_variance` | Signed prediction error and fraction of target variance explained. Explained variance is reported as zero for a constant-target batch. |
| `value/prediction_{mean,std,min,max}` | Critic predictions on the optimizer batch. |
| `value/target_{mean,std,min,max}` | TD(lambda) target distribution. |
| `value/accuracy`, `value/entropy`, `value/confidence` | Classification diagnostics. Accuracy compares the most probable support atom to the target's nearest atom; error metrics remain more informative for continuous soft targets. |
| `value/version`, `value/source_value_version_{min,max,spread}`, `value/source_value_lag_{min,max}` | Trainer version and the evaluator-version provenance range represented in the optimizer batch. The unsuffixed source-version metric is the maximum and the unsuffixed lag is the maximum. |
| `value/source_policy_version_{min,max,spread}`, `value/source_rollout_id_{min,max,spread}` | Policy-version and producer-order provenance represented in the sampled optimizer batch. |
| `value/replay_attempt_{min,mean,max}` | Selection counts after reserving the sampled rollouts. |
| `value/replay_size_{rollouts,samples,tokens}`, `value/replay_{capacity,refill_size}_rollouts`, `value/replay_ready` | Replay occupancy, configured hysteresis, and readiness after the selection. Samples count branches; tokens measure stored sequence payload. |
| `value/replay_{admitted,attempts,retired,evicted}_total` | Cumulative replay admission, selection, max-cap retirement, and FIFO-capacity eviction counts. |
| `value/batch_{tokens,rollouts,samples}`, `value/total_{tokens,samples}` | Per-update and cumulative critic data volume. Samples count branches; rollouts count episodes used to trigger the batch. |
| `value/update_seconds`, `value/tokens_per_second` | Value optimizer performance. |
| `value/service_pending_{requests,tokens}`, `value/service_{oldest,max}_wait_seconds` | Trainer-placement queue pressure, including selected work until completion. |
| `value/service_{admitted,rejected_full,expired,abandoned,completed,failed}` | Trainer-placement request outcomes and overload behavior. |
| `value/checkpoint_seconds`, `value/service_{inference,training,idle}_seconds`, `value/service_inference_{batches,tokens}` | Trainer-placement checkpoint/scheduling time and inference volume. |
| `optim/lr`, `optim/grad_norm`, `optim/zero_grad_ratio` | Critic optimizer health. |
| `value/evaluator_{requests,sequences,tokens,errors,error_rate}` | Cumulative evaluator service volume and failures. |
| `value/evaluator_latency_seconds_{mean,max}` | End-to-end HTTP evaluation latency, including dynamic-batcher waiting. |
| `value/evaluator_version`, `value/evaluator_version_spread` | Maximum evaluator version and version spread represented in a policy batch. Siblings can retain different arrival-time versions without re-evaluation. |
| `value/privileged_conditioned_fraction`, `value/privileged_prefix_tokens_{mean,max}` | Fraction of value-backed policy rollouts carrying privileged context and the number of tokens inserted into each conditioned rollout. |
| `value/rollout_{prediction,advantage,target}_{mean,std,min,max}` | Values used on the actual policy rollouts, before the critic optimizer update. |
| `algorithm/<env>/tether/*` | Adaptive coefficients, raw batch fits, fit validity, exact-window progress, regression MSE, and position-conditioning diagnostics. |
| `value/rollout_queue_{enqueued,sent,dropped_oldest,pending,capacity}`, `value/rollout_queue_drop_rate` | Producer-side rollout flow and bounded-queue pressure. `sent` means the credited response was accepted by ZeroMQ, not acknowledged as replay admission; a nonzero drop rate means critic training lost old pending rollouts, not that policy inference stopped. |
| `value/rollout_queue_pending_{bytes,tokens}`, `value/rollout_responder_failures` | Encoded host-memory pressure and pull-responder health. The local FIFO remains within its configured rollout capacity while the trainer is not admitting data. |

## Warmup

`warmup_updates` is a value-version barrier, not a fixed number of rollout
batches. For value-scored samples it is checked against the minimum evaluator
version in the exact post-filter cohort being shipped, not the evaluator's
current version. Advancing the evaluator therefore does not retroactively make
an already-scored stale cohort safe; that cohort is discarded. In a mixed
algorithm run, a candidate batch with no value-scored samples uses the live
evaluator version, preserving the explicitly configured global barrier.

Replay admission, refill, sampling, and per-rollout update caps are unchanged
during warmup. The dispatcher and policy inference keep generating and
publishing critic rollouts while policy batches are withheld. Normal shipping
begins once candidate cohorts were scored at or above the required version.
With a replay larger than one batch, initial warmup therefore waits for the
configured refill threshold, and stale in-flight groups may cause additional
batch drops after the evaluator advances. Loading a value checkpoint may
satisfy some or all of the version barrier, but replay still starts cold.

## Initialization and checkpoints

By default the value transformer is initialized from the policy base model and
uses a newly initialized scalar or categorical value head. `model.name` can
select a different compatible base model. Because the evaluator consumes policy
token IDs directly, a different model must use the identical tokenizer
vocabulary and ID mapping. The launcher compares both vocabularies and special
token IDs before starting; `value_function.tokenizer_name` can name the
tokenizer a critic expects when it is not stored with the critic model. Its
`seq_len` must cover the orchestrator sequence length. A value checkpoint
restores the value model, optimizer, scheduler, and independent value version.

Policy and value checkpoints have separate directories and progress counters.
On a fixed launch, choose `value_function.ckpt.resume_step` independently of the policy.
Its default starts a fresh critic, an integer chooses that value version, and `-1`
chooses the latest stable value version with complete DCP shards. A value checkpoint
does not record the last actor shipment it consumed. After an actor rewind, the
latest critic can include learning from later rollouts.
Resuming one never rewrites the other's step. Dedicated evaluator weights are a
serving copy reconstructed from the value checkpoint plus subsequent trainer
publications; trainer placement serves directly from the restored live model.
Replay contents, sampling RNG state, and the producer queue are not
checkpointed. A resumed value trainer restores model, optimizer, scheduler, and
version, then refills a new replay from fresh finalized rollouts.
On normal policy completion, the value trainer finishes its selected operation
and writes a final value checkpoint before the launcher tears down the value
plane.

## Multi-node layout

The critic trainer uses the same FSDP/`torchrun` substrate as the policy trainer
and can span multiple dedicated nodes. Evaluators can be replicated on separate
nodes:

```toml
[deployment]
type = "multi_node"
gpus_per_node = 8
num_infer_nodes = 1
num_train_nodes = 1
num_value_train_nodes = 2
num_value_eval_nodes = 2

[value_function.weight_broadcast]
evaluator_world_size = 2

[value_function.evaluator]
base_url = ["http://value-eval-0:29612", "http://value-eval-1:29612"]
```

Omit `value_function.model` to inherit the compatible policy backbone. With an
explicit policy `dp_replicate` or `deployment.nodes_per_fsdp_group`, the
dedicated critic uses the same number of GPUs per FSDP group on its own training
allocation. For example, a 24-GPU policy with three 8-GPU groups gives an
8-GPU critic one group and a 16-GPU critic two groups. A smaller critic uses
one group. A larger allocation must divide evenly into groups of the policy
width. The group width counts physical training GPUs, including policy context-parallel
ranks. The inherited critic uses `cp = 1`. Without an authored policy mesh, the critic
uses one group. Trainer placement also uses one group.

To configure a separate backbone or group count, supply the critic model
settings in `[value_function.model]`, including `name` for a distinct
backbone and `dp_replicate` for its replica count. Omit `name` and `seq_len`
to use the policy backbone and context length. Other fields in an explicit
critic model table use their own defaults. A LoRA policy needs an explicit
critic model table and enough memory to train the full critic. Resolved configs
retain the critic mesh across policy resizes.

The launcher replaces evaluator hosts with the allocated nodes. Each evaluator
replica is currently an unsharded, single-GPU model and must fit
on one GPU (twice with double buffering); the launcher starts one replica per
evaluator node, so remaining GPUs on that dedicated node are presently unused.

Trainer placement needs no evaluator nodes:

```toml
[value_function.evaluator]
placement = "trainer"

[deployment]
num_value_eval_nodes = 0 # optional; this is the resolved default
```

The launcher routes the orchestrator to the value-trainer master and omits the
evaluator process and weight broadcast. The value trainer stays alive after its
own `max_steps` in serve-only mode until the policy run finishes.

## Optional privileged value context

With the default `value_function.privileged_context = "task"`, a native
Verifiers v1 task-data object may expose the following optional typed field:

```python
import verifiers.v1 as vf


class MyTaskData(vf.TaskData):
    value_function_prompt: str | None = None
```

The taskset decides during task construction whether to populate `task.data.value_function_prompt` and
owns the context and prompt wording. A missing or `None` field uses the ordinary
policy and value token streams and credit calculation. Only algorithms with a
value evaluator use the field. A non-blank string enables conditioning for
that episode. Other types and blank strings fail before the
rollout enters group or batch state. Treat the value as the complete content of
one critic-only system message, fixed for the episode. Do not derive it from
the rollout response, rewards, `Trace.info`, or other post-action state.

The orchestrator renders the field as a closed leading system message with the
policy's canonical renderer and prepends it to every critic branch for that
rollout. The policy still samples and trains on its original token sequence;
only the value evaluator and value trainer see the extra context. Prefix tokens
are masked out of the critic loss, and evaluator outputs are projected back
onto the original policy positions before GAE and lambda returns are computed.
An environment-specific `TasksetConfig` flag is the natural place for an A/B
toggle; structured messages, online context, and per-turn insertions are not
part of this interface.

The critic inserts the independently rendered message after any initial BOS.
A renderer that generates a default system header can therefore expose both
headers to the critic. OPSD uses the branch's original messages and tools to
render its demonstration-conditioned system context. See [Reference
scoring](algorithms.md#reference-scoring).

Conditioned inputs are never truncated. The rendered prefix plus the complete
policy branch must fit `value_function.model.seq_len`; otherwise the
orchestrator fails before issuing a value request or admitting the rollout to a
batch. This prevents silent loss of late action values. Configure additional
critic context length when an environment supplies substantial privileged
information. Batch logs report `value/privileged_conditioned_fraction`,
`value/privileged_prefix_tokens_mean`, and
`value/privileged_prefix_tokens_max`.

Failure diagnostics report lengths and task coordinates without including the
prompt content.

For generally available leave-one-out group context, configure:

```toml
[value_function]
privileged_context = "group_leave_one_out"
```

At the complete-group barrier, each eligible GRPO-family or Duel rollout
receives a critic-only system prefix containing the other K-1 trajectories
and their scalar rollout rewards. In Duel the peer scalar is its Proposer's
selected verdict. Each recipient still trains against its own role's return.
An unresolved peer scalar is represented as JSON `null`. The versioned JSON preserves sampled reasoning and
output, later user/environment/tool turns, branch parent links, and finish
reasons. It omits the target rollout and reward, replaces the maximal unsampled
prompt shared by all K members with content-free structural stubs, and excludes
trace/task metadata, provider state and IDs, token and usage streams, routing
data, and image contents. Peer records are canonically sorted, so arrival order
does not change the prompt. Tokenizer control strings inside peer data are
Unicode-escaped, and a trusted postamble closes the payload. This mode requires
a typed renderer; the opaque `DefaultRenderer` fallback is rejected because its
chat-template control strings cannot be enumerated safely. Its leading shape is:

```text
You are estimating token-level values for the current attempt.

The JSON below contains K-1 independent attempts at the same task. ...
The current attempt and its reward are omitted. ...

BEGIN_PRIVILEGED_PEER_DATA
{"group_size":K,"peers":[{"nodes":[...],"reward":...}],
 "schema":"prime_rl.loo_group_context.v1"}
END_PRIVILEGED_PEER_DATA

The privileged peer data ends above. ...
```

This mode requires `group_size >= 2` and every member to finish with trainable
samples; partial groups are dropped before critic I/O. It is incompatible with
a task `value_function_prompt` and with environments that grade rewards through
an environment-side group scorer. The eligible targets share one request and one
value version. The automatic sequence-length and queue-token defaults are capacity
heuristics only: JSON overhead and branched trajectories can be larger, and
conditioned inputs are still never truncated. For multi-branch groups, set
`value_function.evaluator.max_pending_tokens` to cover the sum of every
conditioned branch in the group; the evaluator client checks this before HTTP I/O.

## Scope

The critic supports one policy run, a full-parameter text backbone and context-parallel size one. A policy with LoRA can use an explicitly configured full-parameter critic. Stable Qwen3.5 packing applies to the policy trainer only. When the critic inherits a policy model, the launcher clears that setting and gives the critic its own value head.

Trainer-placed evaluation supports dense FSDP on a single data-parallel replica and requires expert-parallel size one. The critic must fit without FSDP parameter CPU offload, DeepEP or FP8. Dedicated evaluation also supports the value model's qualified expert configurations. [Value capability checks](../packages/proximax-configs/src/prime_rl/configs/value.py) · [Model and deployment resolution](../packages/proximax-configs/src/prime_rl/configs/rl.py)

A distributed-rank failure or independent value-transport peer process
exit/restart is fatal rather than hot-recoverable; the managed launcher tears
down all child processes. In particular, restarting a rollout producer while
the trainer is awaiting its credited response does not repair that outstanding
REQ state. Rank 0 marks the HTTP service failed when it observes a distributed
error; a request already executing on a failed peer can remain pending until
the process-group or request timeout.
