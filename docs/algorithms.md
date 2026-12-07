# Algorithms

Choose the training signal with `orchestrator.algo.type`. With GRPO, the policy samples several answers to a prompt and learns from their relative rewards. With hard distillation, a frozen teacher generates answers and the policy learns to predict those tokens. The same trainer handles both. The orchestrator tells it which loss and weight to apply to each token.

Start with [the algorithm table](#the-algorithms) to choose a method. For group rewards, follow the [worked advantage example](#default-advantage) through the [default policy loss](#default-rl-loss). For training from a teacher, see [reference scoring](#reference-scoring).

## Table of Contents

- [Duel RL](#duel-rl)
- [The Algorithm Abstraction](#the-algorithm-abstraction)
  - [Model References](#model-references)
  - [The Algorithms](#the-algorithms)
  - [Customizing Components](#customizing-components)
  - [Per-Env Algorithms](#per-env-algorithms)
  - [The Algorithm Classes](#the-algorithm-classes)
- [Async / Off-Policy Training](#async--off-policy-training)
- [Loss](#loss)
  - [Loss Components](#loss-components)
  - [Default RL Loss](#default-rl-loss)
  - [REINFORCE and EMA KL](#reinforce-and-ema-kl)
  - [Score centering and Sampler Replay](#score-centering-and-sampler-replay)
  - [Custom Loss](#custom-loss)
- [Advantage](#advantage)
  - [Default Advantage](#default-advantage)
  - [Authoring an Algorithm](#authoring-an-algorithm)
  - [Reference Scoring](#reference-scoring)
- [Filters](#filters)
- [Multi-Turn Trajectories](#multi-turn-trajectories)
  - [Extension Property](#extension-property)
  - [Best-Effort Interleaving](#best-effort-interleaving)
  - [Renderers](#renderers)
  - [Discontinuous Trajectories](#discontinuous-trajectories)

## Duel RL

In `duel_rl`, one policy plays several roles. In the default proposer-first protocol a Proposer submits an answer, an Adversary challenges it and an Ally defends it. Each role receives credit from its own resolved verdicts. The same policy can also learn to judge from sparse grades on the original answer. [Duel credit and loss](duel-rl.md#credit-and-loss) · [Training the shared weak judge](duel-rl.md#training-the-shared-weak-judge) · [Nemotron preset](../tasks/nemotron/README.md)

## The Algorithm Abstraction

Set the default algorithm in `[orchestrator.algo]`. An environment can override it. Two settings determine what the trainer sees.

1. **Who samples.** The default `sampling.source = "policy"` uses the current serving policy. Hard distillation uses an externally hosted frozen model. The environment's `group_size` sets the number of rollouts per prompt.
2. **Which tokens train.** The algorithm assigns action tokens to policy gradient (`rl`), cross-entropy (`ce`) or reference-model distillation (`ref_kl`). It can also assign observation tokens to a loss. For example, ECHO uses reward-based credit for actions and CE for selected tool replies.

The orchestrator sends the per-token advantages, weights and any reference scores with each training sample. The trainer sums the component losses and normalizes each by its own global token count. [Loss components](#loss-components)

### Model References

An algorithm can sample or score with the live policy (`"policy"`) or use a frozen model hosted at an OpenAI-compatible endpoint. Declare a frozen model where the algorithm uses it. An OPD teacher looks like this.

```toml
[orchestrator.algo]
type = "opd"

[orchestrator.algo.teacher]   # opd's teacher: the frozen model it scores against
name = "Qwen/Qwen3-32B"
base_url = ["http://localhost:8001/v1"]
```

For `opd`, `teacher` scores the policy's sampled tokens. For `sft`, `sampling.source` generates the examples the policy imitates. In `opsd`, the live policy scores its own actions with an expert demonstration in context. A trainer-managed EMA reference has a separate configuration under `trainer.loss.ema_kl`. [EMA placement](ema-placement.md)

The model reference controls versioning. Rollouts sampled from `"policy"` carry sampling log probabilities for importance ratios and become off-policy as the weights change. Their prefix cache is keyed by policy version. Frozen models keep a stable cache because their weights stay fixed. Supply a `base_url` for each externally hosted frozen model. Each environment’s algorithm builds a client pool for the endpoints it declares.

Startup rejects a frozen reference that uses the live policy's mutable model name at one of its known serving endpoints. A multiplexed endpoint can serve a distinct frozen model name, and a separate direct endpoint can serve a frozen copy under the policy's model name. Give the frozen deployment a distinct served name if either pool uses a configured DNS router. OPD uses static teacher endpoints.

For direct routes that share the policy's model name, Proximax checks the selected address before sending an SFT episode or an OPD scoring request. The built-in pools watch that address through the response, including SDK retries. A policy worker joining elsewhere leaves the request running. If the policy briefly claims and releases the frozen address, SFT discards the affected attempt and OPD retries within its scoring deadline. An overlap still present at a route check stops the run. These checks see the addresses the policy pool has discovered. The external service owns DNS aliases and proxy routing and must keep the declared weights frozen.

### The Algorithms

GRPO is the default. Set `type` explicitly when comparing methods. Distillation with a frozen model also requires its endpoint.

```toml
[orchestrator.algo]
type = "grpo"  # the default
```

| `type` | Sampling | Loss | What it is |
|---|---|---|---|
| `grpo` | policy | `rl` on actions | Standard group-relative RL. |
| `max_rl` | policy | `rl` on actions | Divide each centered reward by the group's mean reward. A success earns more credit on prompts with a low pass rate. [MaxRL](https://arxiv.org/abs/2602.02710) |
| `duel_rl` | policy | `rl` on eligible role actions | Group-relative or learned credit for the Proposer and debate roles. [Duel RL](duel-rl.md#credit-and-loss) |
| `opd` | policy | `ref_kl` on actions | On-policy distillation ([Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)): the policy samples, per-token reverse KL against a reference model as the gradient signal. Needs a `teacher`. |
| `sft` | *(the teacher)* | `ce` on actions | Hard distillation: a frozen model generates rollouts, the policy trains with CE on its tokens. Needs a frozen `sampling.source` (the teacher it samples from). |
| `opsd` | policy | `ref_kl` on actions | SDFT ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)): the model is its own reference, conditioned on an expert demonstration. The teacher *is* the live policy (the paper's setting, no extra deployment) — no model to configure. |
| `echo` | policy | `rl` on actions + weighted `ce` on observations | ECHO: standard GRPO plus a cross-entropy loss on env-provided tokens already present in the rollout, selected by message role (needs the renderer's role attribution). Defaults to tool-response bodies at `alpha = 0.1` (ECHO's λ); set `roles` to train other roles, each at its own weight. |

### Customizing Components

Algorithm-specific parameters live in the same table. For ECHO, supplying any role replaces the default role table. Here tool replies receive five times the CE weight of user feedback.

```toml
# echo on tool AND user feedback tokens, each at its own weight.
# Setting any role replaces the whole table.
[orchestrator.algo]
type = "echo"

[orchestrator.algo.roles.tool]
alpha = 0.25

[orchestrator.algo.roles.user]
alpha = 0.05
```

A new algorithm is a named class in code, not a config that points at an import path — see [Authoring an Algorithm](#authoring-an-algorithm).

Echo also takes an optional user-supplied token filter that narrows the role selection per rollout — e.g. dropping warning lines from tool output, or tokens the sampler found unlikely:

```toml
[orchestrator.algo.filter]
import_path = "my_module.drop_warnings"
kwargs = { patterns = ["WARNING"] }
```

```python
# my_module.py — sees the raw rollout (message text, sampling logprobs);
# Return one mask per physical branch, spanning its token_ids. False excludes a token.
# Existing action-branch-only filters retain their original branch coverage.
def drop_warnings(rollout, *, patterns: list[str]) -> list[list[bool]]: ...
```

Config validation requires a frozen teacher for `opd` and a frozen sampling source for `sft`. Frozen-model sampling feeds the `ce` loss component. The `rl` and `ref_kl` components require the live policy’s sampling log probabilities for their importance ratios. With group-mean GRPO or ordinary MaxRL, a singleton has zero advantage. An all-zero group with the default filters produces no policy-gradient update. Value-backed credit and ECHO observation supervision can still provide a signal on a singleton.

Trainable episodes must name the model and client chosen at dispatch. Each sampled action from an RL or reference-KL run carries its call's finite, positive temperature. The learner uses that temperature to score the corresponding target token. Hard-label SFT uses unit temperature for the student's cross-entropy, including when the frozen teacher decodes greedily. The sampling and learner tokenizers must agree on physical token IDs. SFT and OPD also require matching token IDs, added tokens, special roles and decoder semantics across teacher and student. Set the frozen endpoint's `tokenizer_name` when its served name is an alias.

On a uniform-reward ECHO group, an enforcing zero-advantage filter excludes the action tokens from the RL loss and its denominator. Observation tokens with nonzero CE weights still train. Each observation token shared by forked branches receives CE weight once, in the first branch whose filter selects it. A terminal tool reply can contribute observation targets even when a sibling already owns every preceding action. These additional rows carry zero action targets and do not participate in critic credit. Groups with neither signal follow the usual zero-advantage filtering behavior.


### Per-Env Algorithms

Each training environment inherits the global algorithm unless it sets an `algo` of its own. For example, in a run with GRPO as the default, this native reverse-text entry switches to MaxRL. Other environments in the same run keep GRPO.

```toml
[orchestrator.algo]
type = "grpo"

[[orchestrator.train.env]]
name = "reverse_text"
group_size = 8
env.taskset = { id = "reverse-text" }
env.agent = { harness = { id = "null" }, runtime = { type = "subprocess" } }
algo = { type = "max_rl" }
```

A group size of eight gives the algorithm eight sibling rewards to compare. [Native environment settings](configuration.md#environments-orchestratortrainenv)

### The Algorithm Classes

The orchestrator builds a sampler and a scoring algorithm for each environment. The sampler selects the generation endpoint. The algorithm has two opportunities to attach a training signal to the recorded tokens.

| `algo.type` | Class | Where credit is assigned |
|---|---|---|
| `grpo` | `GRPOAlgorithm` | Applies the configured group, value or TETHER baseline in `score_group`. |
| `echo` | `EchoAlgorithm` | Assigns CE weights to selected observations in `score_rollout` and inherits GRPO's action credit in `score_group`. |
| `max_rl` | `MaxRLAlgorithm` | `score_group`: mean-normalized group credit |
| `duel_rl` | `DuelRLAlgorithm` | Assigns credit by speaker and resolved verdict in `score_group`. [Role credit](duel-rl.md#credit-and-loss) |
| `opd` | `OPDAlgorithm` | `score_rollout`: own-context prefill under the teacher |
| `opsd` | `OPSDAlgorithm` | `score_rollout`: demo-conditioned prefill under the live policy |
| `sft` | `SFTDistillAlgorithm` | Routes sampled teacher tokens to CE. Leaves advantages unset. |

- `async score_rollout(rollout)` runs as a tokenized rollout arrives. ECHO attaches observation weights here. OPD and OPSD can query their reference and attach token scores while sibling rollouts are still running.
- `async score_group(group)` runs when the cohort is complete, before filtering. GRPO and MaxRL compare sibling rewards here. A custom group hook can await a judge that needs the entire cohort.

`Algorithm.finalize_rollout` and `finalize_group` call these hooks and prepare the records for training. An algorithm declares the action loss in `action_loss_type` and opens any frozen model connections in `setup()`. Both hooks receive the rollout's recorded trace and training samples. Scoring before a filter means even a subsequently excluded rollout can incur model calls. [Algorithm lifecycle](../src/prime_rl/orchestrator/algo/base.py)

## Async / Off-Policy Training

Inference can generate new rollouts while the trainer updates the policy on an earlier batch. A rollout records the probabilities from the policy that actually sampled its tokens. The trainer scores the same tokens with its current weights and uses both scores in the policy loss.

![Trainer and inference overlapping across updates](assets/async-pipeline.png)

The diagram illustrates a possible schedule. Policy version 0 is the initial model and optimizer steps start at 1. In practice, requests may span weight publications. The orchestrator pauses new dispatch when the number of shipped batches exceeds the live policy version by more than one. For each pending publication it also ages live-policy training requests and cancels outstanding members of groups past `max_off_policy_steps`. Frozen-source requests keep their original sampler. [Dispatch gate](../src/prime_rl/orchestrator/orchestrator.py) · [In-flight requests](../src/prime_rl/orchestrator/dispatcher.py)

## Loss

### Loss Components

The training loss is a **sum of three components**, each with its own per-token weight stream and its own normalization:

$$
\mathcal{L} = \frac{\sum \mathcal{L}_{rl}}{N_{rl}} + \frac{\sum \mathcal{L}_{ce}}{N_{ce}} + \frac{\sum \mathcal{L}_{ref\_kl}}{N_{ref\_kl}}
$$

- `rl` takes action credit from GRPO, MaxRL, Duel RL and ECHO. The trainer defaults to DPPO with a squared-log-ratio penalty. Other choices include IPO, REINFORCE, Sampler Replay and a [custom loss](#custom-loss).
- `ce` — masked NLL. Used for frozen-model tokens (`sft`) and env-observation tokens (`echo`).
- `ref_kl` uses the sampled token's signed log-probability difference ($\log \pi_{\text{ref}}-\log \pi$) as a detached policy-gradient signal for reverse-KL distillation. OPD and OPSD supply `ref_logprobs` by rescoring the submitted token IDs. A one-sided probability gate applies to the ratio-weighted gradient term, and a squared-log-ratio penalty applies to every member token. [Reference scoring](#reference-scoring) · [Trainer implementation](../src/prime_rl/trainer/rl/loss.py)

Read `rl_weights`, `ce_weights` and `ref_kl_weights` independently. A nonzero weight scales the token's loss in that component. A zero excludes it from both the numerator and the token count. If a token belongs to two components, their gradients add. Each $N$ counts its own eligible tokens across ranks, so adding tool replies to ECHO's cross-entropy loss leaves the RL denominator unchanged.

Ordinary GRPO can omit all three weight streams. The trainer then assigns unit RL weight to each token selected by the action mask. For algorithms that supply policy credit, the `advantages` stream contains per-token values. Group-based credit repeats a rollout's advantage across its eligible actions. OPD and OPSD supply reference scores and omit advantages. [Component routing and loss](../src/prime_rl/trainer/rl/loss.py) · [Global token counts](../src/prime_rl/trainer/rl/normalization.py)

### Default RL Loss

With EMA KL off (the default), the RL loss combines a DPPO policy-gradient term with a squared-log-ratio penalty against the sampler. Let $M$ contain the RL member tokens: tokens selected by `loss_mask` whose RL weight $w_t$ is nonzero. An absent weight stream means $w_t=1$. Define $N_{rl}=\max(1, |M|_{\mathrm{global}})$, the all-reduced member count, and

$$
\ell_t=\log\pi_t-\log\mu_t, \qquad \Delta p_t=\pi_t-\mu_t,
$$

where $\mu_t$ is the recorded sampling probability and $\pi_t$ is the current trainer probability of the same token. The advantage-sign-dependent gate is

$$
k_t=1-\mathbf{1}\!\left[
(\hat A_t>0\ \land\ \Delta p_t>h)
\ \lor\ (\hat A_t\leq0\ \land\ \Delta p_t<-l)
\right].
$$

Here $h$ is `dppo_mask_high` and $l$ is `dppo_mask_low`. The RL component is

$$
\mathcal{L}_{rl}(\theta)
=\frac{1}{N_{rl}}\sum_{t\in M}w_t\left[
-\tau_A k_t\hat A_t\exp(\ell_t)+\tau_{KL}\ell_t^2
\right].
$$

Here $\tau_A$ is `adv_tau` and $\tau_{KL}$ is `kl_tau`. The gate uses strict probability-difference thresholds and applies only to the policy-gradient term. The KL term includes every RL member token, including tokens excluded by the gate. The denominator counts all RL members; it is neither the sum of their weights nor the number that pass the gate. Zero advantages contribute no policy-gradient term. Disabled terms and excluded policy-gradient entries are skipped before exponentiation; multiplying a masked infinite value by zero is not used.

The accepted policy-gradient importance ratio $\exp(\ell_t)$ is uncapped. Bounds used for reported mismatch or importance-ratio diagnostics do not cap the optimization objective.

The knobs (under `[trainer.loss]` with `type = "default"`):

| Knob | Default | What it does |
|---|---|---|
| `dppo_mask_low` / `dppo_mask_high` | 0.2 / 0.2 | Lower / upper probability-difference thresholds for the advantage-sign gate. |
| `adv_tau` | 1.0 | Scale of the policy-gradient term. Set to 0 to drop that term. |
| `kl_tau` | 1e-3 | Scale of the squared-log-ratio penalty against the sampler. Set to 0 to disable that penalty. |

Set `[trainer.loss] type = "default"` and configure via the knobs above. The `ce` and `ref_kl` components are fixed and unaffected by `[trainer.loss]`.

Choose `trainer.loss.type = "ipo"` for a symmetric probability-change gate. It skips the policy-gradient term when the absolute difference between current and sampler token probabilities exceeds `ipo_threshold` (default `0.1`). The squared-log-ratio penalty still covers every eligible RL token. The trainer supports EMA KL with the default and REINFORCE losses. [Typed loss settings](../packages/proximax-configs/src/prime_rl/configs/trainer.py)

### REINFORCE and EMA KL

`trainer.loss.type = "reinforce"` selects a token REINFORCE objective,
`-advantage * weight * policy_logprob`, with detached importance weights.
`importance_cap` defaults to `2.0`. Set it to `"None"` to use unit weights.

Both the default policy loss (including Duel MaxRL) and REINFORCE can regularize
the policy against an exponential moving average (EMA) of its weights. **EMA KL is
the preferred starting point for asynchronous RL.** It works with the sampled
action and a reference log probability per token. Keep the run's loss type and
add this table to enable a coefficient of 0.01.

```toml
[trainer.loss.ema_kl]
coefficient = 0.01
decay = 0.95
```

The coefficient defaults to zero. Omitting the table, setting `ema_kl = "None"`
or choosing a zero coefficient skips the penalty, reference allocation and
reference forward. Decay defaults to `0.95` and must be in `[0, 1)`.

For a sampled token, let `p`, `q` and `e` be its probabilities under the live
policy, sampler and EMA reference. The penalty is
`(p/q) * (e/p - log(e/p) - 1)`. At a given history and sampling temperature,
its expectation is `KL(p || e)` when the recorded `q` is the actual sampling
distribution and covers every action with policy or reference mass. Top-k,
top-p and min-p filters can remove that support.
The trainer treats the sampler and reference as constants. It uses the analytic derivative `(p/q) * log(p/e)` with respect to the live log probability, including the contribution of the uncapped importance ratio. This avoids floating-point cancellation when the reference assigns much higher probability to a token. [Sampled reverse KL](../src/prime_rl/trainer/rl/loss.py) An individual token
penalty larger than the FP32 range can still overflow before batch reduction.

The trainer multiplies the penalty by the coefficient and each token's RL
weight, adds it to the RL numerator and divides once by the global count of
eligible RL action tokens. Positive, negative and zero advantages all receive
the same penalty for the same probabilities and weight. MaxRL's pass-rate
scaling and the DPPO gate apply only to the policy gradient. Rollout filters
run before the trainer sees the batch. By default an all-zero-advantage
rollout counts toward the batch and its RL tokens are filtered before shipping.
A zero-advantage RL token in a retained rollout can still contribute. The
sampler mismatch penalty still compares the live policy to the sampler. CE and
external distillation use their own token streams and denominators. [Rollout filters](#filters)

The reference is a frozen model sharded like the policy. By default it shares
the trainer GPUs. An equally wide dedicated GPU group can also host it.
Before each optimizer step, it scores the same packed tokens, positions and
temperatures in evaluation mode without gradients. After the step and any
scheduled weight publication, it updates the reference once, even if the final
NCCL publication is skipped. Both initialization and updates use policy
parameters in serving precision (BF16 except for parameters the serving
model keeps in FP32). The update computes `decay * reference + (1 - decay) * policy`
in the configured optimization dtype and copies buffers directly. FP32
optimization preserves small changes that can round away in BF16. The live
policy keeps its training settings. With active dropout, equal weights can
give different scores on the two forwards. Use deterministic forwards to
measure drift from weight updates alone.

A full trainer checkpoint saves the reference weights and persistent buffers, update
count, last update step and decay. Resume requires matching EMA state and decay.
The first resumed step scores against that restored reference. Synchronizing
restored policy weights for serving does not advance it. Weight-only exports
lack the reference state. The trainer reports `ema_kl`, `ema/updates` and the
last update step under the historical name `ema/last_publication`.
Models with history-dependent, nonpersistent caches can give different scores
after a restart. One example is dynamic RoPE after a longer context has
changed its rotary frequencies.

Use one full-parameter text run with unquantized serving weights. The reference
supports the model’s native expert, context and data parallelism. Both chunked and dense vocabulary heads are supported. LoRA,
router replay, FP8 and quantized weight transfer are unsupported. EMA runs use
ordinary sequence packing with binary-prefix reuse disabled. Colocated runs
need memory for the extra model and one reference forward per microbatch on
the trainer GPUs. Dedicated runs exchange packed records, token scores and
updated policy shards with the reference group. An external distillation
reference can independently supply the `ref_kl` component.
[Default RL loss](#default-rl-loss) · [Reference scoring](#reference-scoring) · [EMA placement and configuration](ema-placement.md)

### Score centering and Sampler Replay

These are two opt-in alternatives from the RG Mix experiments. Both use ordinary
group rewards and advantages. The choice changes what the learner does with each
sampled action, and what the inference workers must record. The standard RL
configuration enables neither method.

**Score centering** uses the behavior policy's most likely tokens to estimate
the mean of the importance-weighted policy score. To use the RG Mix settings,
add this to a policy-training config.

```toml
[trainer.loss]
type = "reinforce"
importance_cap = 2.0

[trainer.loss.score_centering]
top_k = 128
tail_epsilon = 1e-6
```

At each generated action, the server records the top 128 token IDs and their
log probabilities under the full sampling distribution. Generation can still
draw any token. The learner scores **the same IDs** at that action's temperature.
It computes the expected capped score explicitly over the head and approximates
the remaining tokens with a common behavior-to-policy probability ratio. The
head and tail masses determine detached coefficients. The gradient flows through
the learner log probabilities. This distinction matters when the drawn token is
outside the head. Use `reinforce/sampler_tail_mass` and
`reinforce/trainer_tail_mass` to see how much probability the approximation covers.
The RG Mix comparison used a mean group baseline and zero EMA coefficient. At
K=128 each sampled token adds 1 KiB of binary IDs and log probabilities before
wire encoding. The chunked learner head uses its multi-target PyTorch backward
path for these candidates.

**Sampler Replay with activation trust weighting (ATW)** records the activations
that actually produced a rollout. Select this objective to run the replay arm.

```toml
[trainer.loss]
type = "sampler_replay"
atw_threshold = 0.001
# For multi-host runs, choose one run-specific path mounted at the same location on every role.
directory = "/shared/rl/my-run/sampler-replay"
```

The trainer substitutes the recorded residual stream at each decoder boundary
and the normalized hidden state used by the vocabulary head for each sampled
action. A straight-through derivative lets the current model learn from those
values. Before each substitution it measures the cosine similarity of the
live layer output to the recorded one. The largest layer discrepancy
`d = max(0, 1 - min_cosine)` gives a detached trust weight
`max(0, 1 - d / atw_threshold)`. The per-action loss is
`-advantage * trust * replayed_policy_logprob`. It has no importance-ratio or
KL multiplier. The denominator counts every eligible RL action across learners,
including actions with zero trust. Inspect `replay/atw` and `replay/zero_weight`.

Both methods use a Proximax-managed environment worker and positive-temperature,
unfiltered text generation. Score centering runs on vLLM and on supported SGLang
policy deployments. Replay currently supports single-request sequences on a full-parameter dense
BF16 Qwen3, vLLM with one complete decoder per worker, and the native learner
with CP=1 and an FP32-output vocabulary head. You can use multiple independent
inference replicas and shard the trainer with FSDP. Prefix caching, speculative
decoding and binary-prefix packing cannot supply the activation history used here.

Replay storage scales with the number of **predictor tokens, including the prompt**.
A model with 36 layers and width 2,560 writes about 181 GiB per million predictor
tokens. Shared-filesystem write bandwidth can limit inference throughput.
The default `retention = "auto"` reclaims trained records after all learner ranks
finish the update on a built-in fixed launch. Fixed recovery resamples future
batches. Elastic and standalone trainers keep accepted records for batch replay.
Use `"retained"` on a fixed run to keep them deliberately. Elastic requires an
explicit directory inside its registered output or checkpoint root. Remove the
run's replay directory once you retire its batches and checkpoints. A crash can
leave partial captures or complete records if a trainer saves a checkpoint and
exits before reclaiming that update's files.

The port keeps Proximax's configured head precision and gradient accumulation.
Matching the historical loss does not guarantee a bitwise repeat of a training run.
[Original Sampler Replay implementation](https://github.com/chandar-lab/Sampler-Replay/tree/c20dbfb17e5ab189367432a2112d22a168a71e4d)

### Custom Loss

`[trainer.loss] type = "custom"` replaces the `rl` component. The loss is computed **per sequence**: you write a function that takes one sequence's tensors and returns a scalar loss. The trainer iterates and aggregates. `inputs.loss_mask` selects exactly the rl member tokens (for a plain GRPO run, all trainable tokens).

```python
# my_module.py
import torch
from prime_rl.trainer.rl.loss import LossInputs, LossOutputs

def ppo_clip_loss(inputs: LossInputs, clip_eps: float = 0.2) -> LossOutputs:
    mask = inputs.loss_mask
    log_ratio = inputs.trainer_logprobs[mask] - inputs.inference_logprobs[mask]
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    advantages = inputs.advantages[mask]
    objective = torch.minimum(ratio * advantages, clipped * advantages)
    if inputs.loss_weights is not None:
        objective = objective * inputs.loss_weights[mask]
    return LossOutputs(
        loss=-objective.sum(),
        metrics={"clip_indicator": (ratio != clipped).float()},
    )
```

Configure the import path in the trainer.

```toml
[trainer.loss]
type = "custom"
import_path = "my_module.ppo_clip_loss"
kwargs = { clip_eps = 0.2 }
```

Custom RL losses commonly read these fields. The full input type also exposes optional tensors for score centering and Sampler Replay. [Loss input and output types](../src/prime_rl/trainer/rl/loss.py)

```python
@dataclass
class LossInputs:
    trainer_logprobs: Float[Tensor, "seq"]      # current policy
    inference_logprobs: Float[Tensor, "seq"]    # rollout-time policy
    ref_logprobs: Float[Tensor, "seq"] | None   # set by reference-scoring algorithms
    advantages: Float[Tensor, "seq"]
    loss_mask: Bool[Tensor, "seq"]              # this component's member tokens
    loss_weights: Float[Tensor, "seq"] | None   # the component's weight stream (None = 1.0)
    ema_ref_logprobs: Float[Tensor, "seq"] | None  # trainer-scored EMA stream when enabled

@dataclass
class LossOutputs:
    loss: Float[Tensor, ""]
    metrics: dict[str, Tensor]
```

Return a summed loss. The trainer applies the component denominator. For metrics, a scalar contributes one observation per sequence and a vector contributes its individual observations. The example's mean clip indicator is the fraction of included token ratios that were clipped.

Keep a custom loss stateless if you can. It runs once per local sequence on each rank, so state must not change inside the call. If the imported callable has `state_dict`/`load_state_dict`, it is checkpointed as the owner `loss` only through a state registry: under elastic execution, or when a fixed run resumes a checkpoint with an exported `state-owners.json` sidecar. A fresh fixed run does not save that state. The [elastic contributor guide](../internal/ELASTIC_CONTRACTS.md#contributor-guide) covers update-level state, resident models, extra optimizers and metrics, with links to the source.

## Advantage

Each algorithm supplies the inputs its trainer loss needs. Group-based RL sends advantages, hard distillation sends CE weights, and reference-based distillation sends teacher log probabilities.

| Type | Component | Effect |
|---|---|---|
| `grpo` | `rl` | Configurable group or value-function baseline, with an optional length penalty for group-only credit. |
| `max_rl` | `rl` | Mean-normalized group credit (maximum-likelihood RL). |
| `echo` | `rl` + `ce` | Group-norm on action tokens, plus weighted CE on env-provided tokens selected by message role (each role's `alpha` is its ECHO λ), optionally narrowed by a user filter. |
| `opd` | `ref_kl` | On-policy distillation: per-token reverse KL to a reference model (`teacher`, an inline frozen hosted model), evaluated in the trainer from shipped reference logprobs. No credit — rollouts keep `advantages = None` (advantage-based filters never fire) and ship no advantage stream; `group_size` only fans out sampling. |
| `opsd` | `ref_kl` | SDFT: per-token reverse KL to a demo-conditioned reference. No credit — rollouts keep `advantages = None` (advantage-based filters never fire) and ship no advantage stream. |
| `sft` | `ce` | Cross-entropy on the sampled tokens. Assigns no advantage — trains on every sampled token. |

### Default Advantage

Without `[value_function]`, the default advantage is per-group reward minus
per-group baseline (DR-GRPO without std normalization). For each prompt's group
of `group_size` rollouts, every token in rollout $i$ receives advantage
$s_i - \bar{s}$ where $\bar{s}$ is the group mean. When `[value_function]` is
enabled, an omitted GRPO baseline instead resolves to pure per-token GAE.

For one prompt with rewards `[1, 0, 0, 0]`, the group mean is `0.25`. Mean-baseline GRPO assigns `[0.75, -0.25, -0.25, -0.25]`. MaxRL divides those values by `0.25`, giving `[3, -1, -1, -1]`. MaxRL assumes nonnegative rewards and returns zero advantages when the mean is zero. For a group of size $N$ with independent, on-policy binary draws, the centered MaxRL score estimator corresponds in expectation to the order-$(N-1)$ truncation of the log-success objective before filtering, clipping or token weighting. [MaxRL implementation](../src/prime_rl/orchestrator/algo/max_rl.py)

`[orchestrator.algo.baseline]` selects the credit rule:

| `baseline.type` | Credit |
|---|---|
| `mean` | Reward minus the full group mean; the GRPO default without `[value_function]`. |
| `leave_one_out` | Reward minus the mean of the other group members. |
| `value` | Per-token GAE from the async critic. |
| `tether` | Critic policy lambda-return minus `B + rho * (V-B)`, adaptively fit with a leave-one-out anchor by default; optional fixed action-position buckets learn separate coefficients. |

Both value-backed baselines require `[value_function]`. Their topology,
losses, targets, configuration, and monitoring are documented in
[Value Functions](value-functions.md).
Length penalties are compatible only with `mean` and `leave_one_out`; because
an omitted baseline becomes `value` when the value function is enabled, select
one of those group baselines explicitly when using a length penalty.

This is intentionally simple — it does the right thing for most envs. Write a named algorithm class when you need group-aware shaping that depends on trajectory metadata (sub-agent rollouts, relative-rank shaping, …) — see [Authoring an Algorithm](#authoring-an-algorithm).

A **length penalty** (`length_penalty` on the `grpo`-family algorithms) can be layered on top to discourage rambling. The `linear` penalty subtracts a single `pass_rate`-scaled penalty from each reward before the GRPO baseline, combining output tokens (`num_output_tokens_weight`), input / context tokens (`num_input_tokens_weight`), and turns (`num_turns_weight`) — each normalized by the group's own max for that quantity, with `num_input_tokens_weight` and `num_turns_weight` defaulting to `0.1`.

```toml
[orchestrator.algo]
type = "grpo"

[orchestrator.algo.length_penalty]
type = "linear"
```


### Authoring an Algorithm

There is no config hook that points at user code — a new credit-assignment scheme is a new named algorithm in the repo. Subclass `Algorithm`, assign credit in the scoring hook whose timing fits your signal, and register the class. The hook receives the group's `Rollout`s (each the env's typed `verifiers.Trace` — turns, tool calls, metadata in `info` — with `samples` attached) and writes credit via `assign_advantages`:

```python
# src/prime_rl/orchestrator/algo/my_algo.py
import torch

from prime_rl.orchestrator.algo.base import Algorithm


class MyAlgorithm(Algorithm):
    async def score_group(self, group):
        rewards = torch.tensor([rollout.reward for rollout in group], dtype=torch.float32)
        advantages = ...  # one value per rollout
        for rollout, advantage in zip(group, advantages.tolist(), strict=True):
            rollout.assign_advantages(advantage)
```

Add a typed `MyAlgoConfig` to `prime_rl.configs.algorithm` and its discriminated union, then register `"my_algo": MyAlgorithm` in the built-in class table in [the factory](../src/prime_rl/orchestrator/algo/registry.py). Pick the hook by *when* your signal is ready: `score_rollout` for per-arrival credit or credit that needs a model call (it's `async`), `score_group` for group-relative credit (GRPO/MaxRL). `assign_advantages` takes a scalar (broadcast over the rollout's trainable tokens — the common case) or a full-length per-token list aligned to the concatenated sample token_ids (process rewards, step-level credit; `0.0` off-mask).

For a per-token list, include every position of every sample in order, including prompt positions. The rollout checks the list against the total length of the concatenated `token_ids`. The loss mask controls which positions train. For scalar credit, `assign_advantages` broadcasts the scalar to trainable positions and writes zero elsewhere. [Rollout contract](../src/prime_rl/orchestrator/types.py)

If the algorithm keeps state across groups (fitted coefficients, running statistics), override `state_dict`/`load_state_dict` on `Algorithm`. The orchestrator saves it per environment with its progress. On restore a missing entry is skipped and an unknown environment only logs a warning; elastic cold resume and recovery use the same path ([contributor guide](../internal/ELASTIC_CONTRACTS.md#contributor-guide)).

### Reference Scoring

OPD and OPSD start reference scoring as each tokenized rollout arrives. They attach the teacher's per-token log probabilities to each sample. Scoring can overlap across rollouts. The orchestrator waits for a group's outstanding scores before computing its credit.

OPD and OPSD score the teacher at `temperature=top_p=1`. For each sampled action, the reverse-KL signal compares $\log p_{\mathrm{teacher},1}$ with $\log p_{\mathrm{student},T}$, where $T$ is the effective sampling temperature recorded for that action. Even with identical raw logits, a different actor temperature can produce a distillation signal.

- `opd` scores each sample’s original token sequence under its frozen teacher. Those scores populate `ref_logprobs` for the learner’s `ref_kl` loss. [Model references](#model-references)
- `opsd` scores the recorded actions under the live policy. It renders the initial prompt with the demonstration at the beginning of the system message, followed by the original system instruction when present. The renderer supplies its usual system scaffold and includes the branch tools and the sampling renderer’s effective chat-template options. OPSD checks the entire original prompt through the generation header against the physical tokens before scoring. It copies every later token verbatim and maps the teacher scores back to the original action positions. OPSD formats `template` with `{demonstration}` from the trace's `info[demo_key]` or the field of that name on the task data. It uses the live policy tokenizer. Set `renderer` to match the policy when it uses a non-default renderer. For GPT-OSS, pin `conversation_start_date` to the same date on the policy and OPSD renderers so replay works across days and hosts.

The serving endpoint must fit the complete conditioned branch and one requested output token. For example, a vLLM endpoint with an 8,192-token context can score an original branch of at most 7,951 tokens when conditioning adds 240 tokens. Leave that headroom when setting rollout lengths. SGLang also enforces a per-request input limit based on its KV cache. The selected endpoint enforces its own limit, including when Elastic changes serving members. A rejected scoring request propagates through group finalization to the orchestrator. Its traceback includes the backend diagnostic and the original and conditioned token counts.

For an older detached row with no message nodes, OPSD accepts a tool-free task prompt (text or a message list, with an optional leading `system_prompt`) when the trace has no recorded calls and the complete rendered prompt ends at the first sampled token on every branch. Rows with missing messages, unknown tools, or a different physical prefix need the original trace to reproduce their teacher context.

```toml
[orchestrator.algo]
type = "opsd"
demo_key = "demonstration"
```

vLLM and the dense Qwen3.5 SGLang worker support prompt-token scoring. OPSD uses the live policy. OPD uses the frozen model and endpoints in its teacher config. [Worker scoring contract](inference.md#request-seeds-and-prompt-scoring)

Reference scoring runs before pre-batch filtering, so filtered rollouts still incur their scoring cost.

## Filters

Filters drop rollouts between scoring and training. Built-ins (composable):

| Filter | Effect |
|---|---|
| `gibberish` | Drops rollouts whose mean log-prob fall below a threshold — usually a sign of degenerate output. |
| `repetition` | Drops rollouts with high n-gram repetition. |
| `zero_advantage` | Drops rollouts whose advantage is zero, so the trainer doesn't waste tokens on them. |

The default `[orchestrator]` config registers all three in both filter slots. `gibberish` and `repetition` run in monitor mode (`enforce = false`) in both slots. `zero_advantage` monitors in `pre_batch_filters` and enforces in `post_batch_filters`. At each stage, the first matching filter receives the detection attribution. A rollout is dropped if any enforcing filter matches, even when an earlier monitor-only filter matched first. Enforcement in `pre_batch_filters` drops the rollout before it fills a batch slot, and the drop is counted under the attributed filter's name. Rollouts kept after the pre-batch stage have their annotations cleared, and `post_batch_filters` computes attribution afresh. Enforcement in `post_batch_filters` leaves the rollout out of the trainer payload. Rollouts dropped at either stage stay in the all-arrival metrics. Setting a slot replaces its defaults wholesale:

```toml
[[orchestrator.post_batch_filters]]
type = "zero_advantage"

[[orchestrator.post_batch_filters]]
type = "repetition"
threshold = 0.4
```

Filtered rollouts still appear in W&B distributions, just not in the trainer batch — useful for spotting whether filtering is doing its job.

## Multi-Turn Trajectories

Proximax records each model request and response in a multi-turn rollout as a separate **trajectory step**. At training time, steps can share a sample when their token prefixes agree. Keeping the original steps preserves the sampling log probabilities used for importance ratios, including when a chat template changes an earlier turn. [Renderers](#renderers) · [Upstream Verifiers v0.1.8 release](https://github.com/PrimeIntellect-ai/verifiers/releases/tag/v0.1.8)

### Extension Property

A sequence of trajectory steps has the **extension property** when each successive prompt contains all previous prompts and completions as an exact token prefix. Those steps can share one training record, so the trainer processes the shared history once. If the history changes, the next step starts a new record with its actual context. Repeated breaks can duplicate long prefixes across records. Total token positions processed can grow quadratically with the number of turns when each turn adds a similar number of tokens.

### Best-Effort Interleaving

Concretely:

```
5-step trajectory where extension breaks at step 4:

steps 1–3: extension holds   → merged into Sample 1
step 4:    extension breaks  (e.g. thinking stripped from history)
steps 4–5: extension holds   → merged into Sample 2

result: 2 training samples instead of 5
```

The orchestrator enforces an **exact prefix invariant**: the prompt at turn $t$ must be the exact concatenation of prior messages exactly as the LLM originally generated them. If turn 2's prompt is `U1, A1', U2` while `A1' ≠ A1`, the orchestrator can't safely merge — either choice produces logprob drift between trainer and inference. Starting a fresh sample is the only correct behavior, so that's what happens.

### Renderers

A renderer translates a model's chat format into token IDs and parses sampled IDs back into messages. On the next turn it can reuse previous token IDs and append the new environment message. That preserves the exact history the model saw.

- `render_ids(messages)` tokenizes the messages for inference.
- `parse_response(completion_ids)` recovers response content, reasoning and tool calls.
- `bridge_to_next_turn(prev_prompt_ids, prev_completion_ids, new_messages)` extends the recorded history when the renderer supports it.

If the renderer cannot safely extend the history, it returns `None` and the next prompt is rendered in full. Interleaving can still merge the steps when the resulting prefix matches exactly.

A common source of breakage in the absence of a hand-coded renderer is models like Qwen3 whose chat templates strip past `<think>` blocks across user turns:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
messages = [
    {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "<think>R1</think>A1"},
    {"role": "user", "content": "U2"},
]
tok.apply_chat_template(messages[:1], tokenize=False)
# <|im_start|>user
# U1<|im_end|>

tok.apply_chat_template(messages, tokenize=False)
# <|im_start|>user\nU1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n<|im_start|>user\nU2<|im_end|>
# (the <think>R1</think> from turn 2 is gone)
```

Hand-coded renderers ship for `qwen3`, `qwen3-vl`, `qwen3.5`, `glm5`, `glm4.5`, `minimax-m2`, `deepseek-v3`, `kimi-k2`, `kimi-k2.5`, `nemotron-3`, `gpt-oss`; anything else falls back to `DefaultRenderer` (a generic `apply_chat_template` wrapper). Pick one via:

```toml
[orchestrator.renderer]
name = "auto"   # detect from tokenizer; pass an explicit name for fine-tunes
```

For the full design rationale (failure modes ruled out, empirical token-identity comparison against `apply_chat_template`, when to write a hand-coded renderer), see [the renderers writeup on the Prime Intellect blog](https://www.primeintellect.ai/blog/renderers) — the canonical reference.

### Discontinuous Trajectories

A native text trace can contain ordinary branches with different physical histories. The trainer uses each branch's actual tokens. A prefix shared by siblings can supply context to both while its sampled action receives credit once. Sequential branches with discounting or bootstrapping need an explicit ordering contract. The native producer rejects traces with semantic-parent links or failed compaction. [Training trace validation](../src/prime_rl/orchestrator/episodes.py) · [Branched value credit](value-functions.md#branched-rollouts)
