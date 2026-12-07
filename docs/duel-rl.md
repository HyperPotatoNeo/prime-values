# Duel RL

Duel RL trains one policy to play several roles on the same problem. In Nemotron’s `proposer_first_duel`, the policy first answers the ordinary proof prompt. The harness then shows the problem and the visible proof to the same policy as an Adversary, followed by an Ally. A judge decides whether the opening proof stands. An Ally can explain an existing step. Adding a missing step leaves the original proof incomplete. [Illustrated protocol and harness guide](duel-protocols.md)

| Proposer-first format | Sampled turns in order |
| --- | --- |
| 1–1 | Proposer, Adversary, Ally |
| 2–1 | Proposer, Adversary, Ally, Adversary |
| 2–2 | Proposer, Adversary, Ally, Adversary, Ally |

The two numbers count Adversary and Ally turns *after* the opening. Counting the Proposer explicitly gives 1–1–1 and 1–2–2 for the first and third rows. Each debate turn starts at the native assistant thinking prompt. `history_mode=visible_only` exposes only earlier visible statements. `own_thinking` adds a speaker's own earlier debate reasoning and `full` adds both debate speakers' reasoning. The opening's reasoning stays private in every mode. Judge visibility has its own setting. `judge_include_thinking=true` includes the debate speakers' reasoning; the default is false.

Use `proposer_adversary_duel` to reproduce the original protocol. Its two counts are proposer and adversary turns, beginning with the proposer in the debate system prompt. A subsequent proposer can revise the proof, and the judge grades the latest proposer answer. Historical untagged saved Duel configurations and version-1 traces retain that meaning. Readers also recognize the former IDs `fixed_submission` and `revisable_answer` as aliases for `proposer_first_duel` and `proposer_adversary_duel`, respectively. Both protocols use the native text-only branched verifiers harness on Nemotron. Each episode supplies one outcome per role, regardless of how many times that role speaks.

The frozen Qwen judge supplies the ordinary training reward. The [bounded example](../tasks/nemotron/configs/duel.toml) uses Qwen alone. The config builder also enables an independent Sol Batch observer by default. In that configuration Sol judges the same opening and debate for evaluation. With positive `sol_reward_probability`, Sol reads only the opening on every rollout. Its online grade supplies Proposer credit on selected openings. Batch grades on the remaining openings are for evaluation. The first genuine sampled thinking-close token separates private reasoning from the visible answer. Later literal tags remain visible, and the proposer-first protocol quotes copied text, including role delimiters. [Nemotron inference and RL entry points](nemotron-proof-task.md#proposer-first-duel-inference-and-training)

## Training the shared weak judge

The fixed-opening Duel harness can use the same live policy to propose, argue and judge. After the debate, the policy samples a verdict called **J0**. The Ally wants J0 to accept the original proof and the Adversary wants it to reject. J0 also grades the Proposer on unaudited openings. On openings randomly selected for audit, Sol grades the Proposer using only the problem and original proof.

**Readout only** takes one judge draw, J0. The policy learns from its speaking roles. **Sparse judge training** also trains the policy on its judge answers. On an audited opening, the harness samples several independent answers to the same judge prompt. Sol’s single verdict grades all of them. J0 still decides the advocates’ rewards.

[![An audited opening with four judge draws. J0 accepts and determines the advocates’ rewards. Sol rejects the original proof. The three judge draws that agree with Sol receive positive advantages and J0 receives a negative advantage.](assets/shared-judge-training.svg)](assets/shared-judge-training.svg "Open figure at full size")

In the figure, three of four draws agree with Sol, so the mean agreement is 0.75. Subtracting that mean gives J0 an advantage of −0.75 and each other draw +0.25. A complete panel supplies judge tokens when Sol gives a definite verdict, the draws disagree on correctness, and each sampled token has a recorded policy version. With K=8, if the weights update after draw two, the learner can still train all eight draws together using each token’s original behavior log probability. The same rule applies to an update during a draw. A unanimous panel gives every draw zero advantage. Four draws on one proof still count as one opening.

The Duel learning rule assigns group-based actor credit (centered or MaxRL) and marks the sampled judge answers in the ordinary training batch. The trainer averages actor and judge losses over their own eligible tokens, weights the judge loss, and updates one policy.

To train the judge, select `--shared-judge sparse_rl`, a positive audit probability and a positive judge loss weight. By default an audited opening draws eight verdicts **including J0**. The rest draw one. At the package example’s 10% audit rate, that averages 1.7 weak verdicts per completed opening. Omitting the probability gives zero audits. The generated vLLM config enables prefix caching. On qualified dense Qwen3.5-4B H200 trainers, the packer can also reuse a judge prefix when its cost estimate favors sharing. Other batches use ordinary packing. [Config command, dense control and metrics](../packages/duel_rl/README.md#train-with-a-shared-policy-judge)

### Frozen J0 comparison

For a fixed-opening debate with an independently served base Qwen judge, set
`frozen_judge_first_draw = true` in the native training or evaluation task table.
Native evaluation uses `use_train_client = true` to retain the physical turns.
Use Proof Review, `sol_reward_probability = 0.0`, `qwen_verdict_followup = false`, and
visible-only debate. Match the judge context to the policy inference context.
Point `qwen_url` or `qwen_urls` at a separate vLLM server loaded from the
same pinned Qwen3.5-4B base snapshot as the fresh policy. Use
`--generation-config vllm` to match the native policy server's defaults and
keep the frozen server outside policy weight publication. The server must
return prompt and completion token IDs on the non-streaming Completion API.

This mode uses the shared J0 renderer, judge instructions, visible transcript,
slot seed, output cap, stop tokens, and verdict parser. A stopped
`uncertain` verdict scores zero. A truncated or invalid verdict leaves the
opening unresolved. The journal permits a bounded retry only after a
confirmed connection failure before send. A response or a possibly sent
request consumes the one logical draw, including across replay. The existing
external judge behavior remains the default.

For an independent API evaluator on the original opening, select `sol_batch_proof_only = true` and `sol_mode = "batch_only"`. Set `sol_model` explicitly or provide `NEMOTRON_SOL_MODEL`. The rollout worker journals the problem, opening proof, rubric and cache controls. Start the CPU observer in the installed environment with `python -m nemotron_rl.sol_batch_worker JOURNAL --batch-only`. Select the same model when validating medium-effort judgments with `--medium-batch`. These asynchronous grades are recorded for evaluation.

The standalone `nemotron_duel_rl.infer` command builds its own task config
from CLI arguments. The offline `nemotron_duel_rl.audit_live` command
expects a complete physical exchange.

## Credit and loss

The Proposer receives the selected opening grade. With ordinary Qwen rewards this
is the weak debate verdict, 1 for acceptance and 0 for rejection. On openings
selected for trusted proof-only training, Sol supplies the Proposer grade. The
Ally always receives the weak verdict and the Adversary receives its complement.
For example, if Sol accepts and Qwen rejects, the three role rewards in speaking
order are 1, 1 and 0. The Nemotron adapter retains raw judge verdicts even for
empty openings.

Each actor role needs its own verdict on the focal rollout and two or more resolved
verdicts in its group. Missing weak and trusted grades are handled independently.
An ineligible role supplies no policy loss, regularization, normalization tokens
or critic targets. Its sampled words remain physical context for the other roles.
When all actor roles are ineligible, the rollout contributes to the policy batch only if it has an eligible judge panel.

With no value service, the default group baseline gives each eligible role its own reward minus the
mean of its resolved group. With this baseline, resolved groups with identical
rewards receive zero advantages and follow the
same filtering settings as ordinary GRPO, MaxRL and Oracle RL. By default,
`pre_batch_filters` has `zero_advantage.enforce=false`, while
`post_batch_filters` has `zero_advantage.enforce=true`: these episodes count
toward `batch_size`, then are omitted from the trainer payload, with no refill.
If the entire payload is empty, no optimizer update is sent. To opt into
replacement sampling, set the existing pre-batch `zero_advantage` filter's
`enforce` field to `true`. This draws subsequent groups through the normal task
sampler; it does not resample the same question until success. Disabling both
zero-advantage filters retains zero-credit episodes for regularization, just as
in ordinary RL.

`agg/all` continues to include loss-filtered episodes, including uniform groups;
only the trainer payload excludes them. `duel_rl_training_excluded` reports the
unconditional reward-resolution exclusion. The shared filter metrics report
optional zero-advantage filtering at its configured stage.

Historical Duel RL runs used an unconditional pre-batch exclusion for all
zero-credit episodes, despite the filter configuration. They therefore filled
the batch with replacements. The corrected default changes generated work and
contributing episodes per update; record this distinction when comparing or
resuming historical runs. Existing pinned jobs are not migrated automatically.

Group size counts complete exchanges, never turns or physical branches. The
Nemotron default is eight independently sampled exchanges per question. To sample
several continuations within one exchange, see [branch generation in the Duel package](../packages/duel_rl/README.md#sample-multiple-continuations-per-turn).

Duel RL retains the standard trainer's sign-conditioned DPPO masking, squared
log-ratio regularization, and global trainable-token reduction. If configured, the trainer adds the EMA-reference KL penalty on eligible RL tokens separately from the role advantages and the DPPO policy-gradient mask. MaxRL’s pass-rate weighting applies only to the role advantages. The default group-based rule uses raw binary reward differences without standard-deviation normalization or a length penalty. The actor roles share one token denominator. A trainable judge panel has its own denominator.
Longer roles contribute more tokens to the loss. This is asynchronous
shared-parameter self-play, not an unbiased gradient of a scalar sum of the two
opposing rewards. Group centering, loss masking, asynchronous policy changes,
and unresolved-result selection must be considered when interpreting results.

### Selecting actor turns for training

Set `trainable_turns` in the Duel algorithm table to choose which speaking turns reach the policy and value trainers. This example trains only the opening proof in a full Proposer, Adversary, Ally game.

```toml
[orchestrator.train.env.algo]
type = "duel_rl"
trainable_turns = ["proposer"]
```

Every speaker still plays and the judge sees the configured debate. The role grades, sibling baseline and original rollout record use the complete game. A role name selects all its occurrences. An integer selects one speaking position, starting at 1. Selectors must exist in the complete game's speaking schedule. If a game stops early, only the selected turns it reached can train. For example, in Proposer, Adversary, Ally, Adversary, Ally, `["proposer", 4]` selects the opening and second Adversary. The selected turns retain their original prompts and sampled actions. An earlier unselected action can appear as context for a later selected turn. Unselected actions contribute zero actor or value targets, regularization tokens or normalization weight. Shared judge draws follow the independent readout or sparse-training configuration.

Omitting the field keeps all speaker turns. The existing `train_critic=false` assigns zero policy-gradient credit to a retained Adversary while keeping its tokens in regularization and normalization.

For throughput comparisons, an explicit selection reports the complete generated game in `progress/output_tokens`, including the readout verdict. Historical version-3 shared-judge runs that omitted the selector reported the retained actor view for readout-only games. Use the trainer’s action-token counts to compare learner workload across those runs.

## Auditing rollout credit

To check which actions reached an optimizer update, set `rollout_credit_audit = true` before the first TOML table and carry it across resumes. This optional audit records group members before filtering and matches them to the tokens each trainer shard consumed. The configured filters still decide which episodes train. The audit supports single-policy Duel GRPO and MaxRL with vLLM or SGLang.

The orchestrator records the sibling slot, role, grade and expected policy credit for each turn, including filtered siblings and actions lost to sequence truncation. Each data-parallel shard records the action tokens, signed advantages and loss membership it read. The offline check compares ordered token and advantage checksums and reconstructs the global loss denominators before the policy loss applies its trust mask. With a learned baseline, this checks the policy credit derived from the critic's predictions. The critic has its own optimizer.

An explicit task reward exclusion keeps that episode out of the policy update. Its resolved role grades still contribute to the sibling baseline, which is computed before filtering.

Run this command from the Proximax environment to verify a fixed run's fifth update.

```sh
python -m prime_rl.rollout_audit \
  --source "$RUN/run_default/rollout_credit_audit" \
  --trainer "$RUN/rollout_credit_audit" --require-step 5
```

For fixed runs, each data-parallel shard writes its receipt near the end of an update. A periodic checkpoint can finish first. If the trainer crashes in between, recovery can restore that update while the requested audit step reports missing evidence.

For an elastic provider, use its orchestrator and trainer audit directories and the matching `--attempt` and `--generation`. After a restart, select the source and trainer sessions for the update. To verify a checkpoint, pass its manifest and the SHA-256 from its immutable reference.

Checkpoint verification reconciles optimizer evidence from every contributing shard. The completed cursor or a matching certified checkpoint binds the update to its consumed batch.

The full-session check verifies that optimizer steps increase in each rank's file and looks for gaps between reconciled updates. With `--require-step`, it checks trainer order only among the selected steps, including any checkpoint step. A one-step check verifies that update's evidence. Both modes check source dispositions and credit across the source session.

The command prints JSON. Exit 0 means the selected updates reconcile, 1 means the evidence is inconsistent or a required update is missing, and 2 means the full-session check is still pending. An open run can have verified updates and outstanding siblings. Use `--require-closed` to require orderly source shutdown and a final disposition for every issued sibling.

## Role-wise MaxRL

In the Duel environment entry, select the algorithm and role credit mode.

```toml
[orchestrator.train.env.algo]
type = "duel_rl"
advantage_mode = "max_rl"
train_critic = true
```

The default advantage mode is `centered`, which uses the credit described above.
With the group baseline and one shared verdict whose success rate is `p`,
MaxRL assigns `(r-p)/p` to proposer and Ally actions and `-(r-p)/(1-p)` to adversary
actions. The adversary's success reward is `1-r`, not `-r`. At `p=0.2`, a
proposer win gives `(4, -1)` and a loss gives `(-1, 0.25)` for the two roles.
Each eligible role gets zero group-based advantage when its resolved rewards are unanimous. A role with only one resolved grade is ineligible. When the Proposer and debaters use different judges, each role's denominator counts its own resolved grades.

This is ordinary MaxRL's mean normalization, applied to each role's resolved group. No epsilon floor,
clipping of advantages, standardization, role-loss renormalization or extra
trainer operation is added. The role masks, physical inputs, behavior logprobs,
regularizer and global token reduction stay the same. Standardizing each role's
advantages within each group afterward would erase this weighting. The
proposer-only control below also works with MaxRL; its adversary credit is zero.

The motivation is maximum likelihood of success: with a fixed opponent,
`grad log p = grad p / p`. Thus rarer successes get more weight. For N IID
on-policy binary episodes, the centered score estimator has expected gradient
of `J_N(p) = -sum((1-p)^k/k, k=1..N-1)`, with
`J_N'(p) = [1-(1-p)^(N-1)]/p`. N=1 has zero signal, N=2 gives the
expected-reward gradient, and the limit is log success. This identity precedes
filtering, asynchronous sampling, DPPO masks and token weighting. Applying it
role-wise with shared parameters gives game semi-gradients; it is not a joint
optimization of `log p + log(1-p)` and gives no 50% equilibrium guarantee.
The group baseline gives no policy credit to a role whose resolved outcomes are all failures.

Reference: Tajwar et al., [Maximum Likelihood Reinforcement Learning
(MaxRL)](https://arxiv.org/abs/2602.02710v3), sections 3–4 and Appendix D.


Resolved configs and trial records store `advantage_mode`; recovery requires
the saved mode to match the requested mode, treating absent historical fields
as `centered`. Change modes in a fresh run. `duel_rl_max_rl` identifies the
mode in metrics; `duel_rl_{proposer,adversary}_abs_advantage` tracks signal
magnitude without cancellation of signed group means.

## Learned role values

Add a top-level `[value_function]` table to train an independent critic. In Duel this also switches the default actor baseline to `value`. To keep group-based actor advantages while the critic trains, set `baseline.type = "mean"` on the Duel environment's algorithm. [Value service configuration](value-functions.md)

The critic predicts the eligible role's return before each sampled token.
The temporal sequence contains exactly that role's actions in generation order.
In a 1–2–2 debate, the Ally's first turn continues into its second turn for
discounting and bootstrapping, even when they have separate physical prefills.
The terminal reward lands once, on the role's last sampled token. Each critic
forward pass still uses the physical context seen by the actor, plus any
configured privileged prefix. Context tokens and copied history carry no target.

Centered learned credit is the role's per-token GAE. With `gamma=gae_lambda=1`
this is the terminal outcome minus the predicted value. For learned MaxRL,
let `N` be the role's resolved group size and `K` the number of successes
among its other `N−1` siblings. Multiply policy GAE by
`N/(K+1) − 1{K=0}`. The critic still learns the role's own return in its
original reward units, with the configured `value_target_lambda`.

To see the MaxRL factor, hold the peers fixed. In a group of five with one
successful peer, a focal win gets historical credit 1.5 and a focal loss gets
−1. Their difference is 2.5. Multiplying the learned residual by 2.5 preserves
this difference for any pre-action prediction. With zero successful peers, the
historical loss credit is zero and the difference is `N−1`. In undiscounted
Monte Carlo, the learned estimator therefore preserves the group estimator's
expected on-policy score gradient for independent siblings when eligibility is
independent of the focal action, before filtering, clipping and token weighting.
If a judge fails more often on particular answers, training reflects the
distribution of resolved verdicts.
With other temporal settings the factor applies to the configured GAE estimator.

A unanimous learned group can contribute policy credit when the critic prediction
differs from the outcome. For an all-failure group of five, a prediction of
0.25 gives learned MaxRL credit −1 for that token. Policy filters inspect the
resulting token advantages. Critic replay receives resolved labels before policy
filtering and warmup gating. Historical runs with the group baseline keep their
unanimous-group behavior.

<a id="proposer-only-policy-gradient-control"></a>

## Adversary policy-gradient control

The historical `train_critic` flag controls the Adversary's policy-gradient credit. At its default of `true`, every eligible role receives its configured credit. Setting it to `false` gives eligible Adversary actions zero policy-gradient advantage in all three history modes. When a value service is enabled, this also omits those actions from value supervision. The Proposer and Ally keep their own credit. The [top-level value service](value-functions.md) controls learned-critic training.

Eligible Adversary actions still contribute to token normalization and regularization. All speaking roles share the policy, so Proposer and Ally updates and regularization can still change the Adversary's behavior.

Resolved configurations and `duel_rl_train_critic` record the treatment;
`duel_rl_adversary_advantage` reports the effective zero credit in this control.
Restart recovery must preserve the treatment. Historical configurations without
the field mean `true`; start a separate fresh run to change it. The explicit
1–0 ordinary-GRPO fallback remains unchanged.

## Context modes and physical training data

- `visible_only` (default): remove all earlier thinking before each new turn.
- `own_thinking`: retain earlier thinking from the current role only.
- `full` retains the prior debate speakers’ reasoning and visible statements. In the proposer-first protocol, the opening contributes only its visible submission.

All modes retain the current turn's thinking and final output as sampled actions.
Both receive the role's configured credit and ordinary regularization. Changed prefixes
require a new prefill; loss masking does not change attention. Every sampled
action is trained against its actual physical input, with its original behavior
log probability and policy-version spans. Policy updates between turns are
allowed. Copied historical outputs remain context-only, never duplicated actions.

Proposer-first debates use one independent masked prefill per sampled action, including in full-history mode. Each debate prefill renders structured, quoted text and the current speaker’s instruction with the policy’s native renderer. The opening is its own physical branch.

In proposer–adversary debate, the native renderer accepts scheduler-owned exact-token envelopes. Literal
`assistant` and `adversary` headers select the role; both open native thinking.
The Nemotron producer also inserts a scheduler-owned reminder before each
turn: proposers must submit a standalone answer and address criticism;
adversaries must critique the current answer and honestly acknowledge when no
flaw is found. Each reminder is masked
context, persists through history projection, and is omitted from judge inputs.
No decode/re-encode operation reconstructs earlier sampled tokens. The producer
emits append-only independent physical branches so native trace deltas remain
valid. After complete episode assembly, `full` mode validates exact prefix
continuity and derives a single linear training sequence on a copy. Other modes
retain their separate physical branches. Original producer traces are retained.

## Environment integration contract

The Duel learning rule consumes one physical, tool-free text trace with a single owner for every sampled node. The producer records the history mode, an explicit boolean `resolved` and the actor turns in generation order. The trace version identifies the protocol.

| Trace version | Owners of sampled tokens |
| --- | --- |
| 1 · revisable answer | `turns` records the Proposer and Adversary speaking in turn. |
| 2 · fixed opening with external judge | `turns` records the Proposer, Adversary and Ally according to the protocol. The producer also records the requested actor turn count. |
| 3 · fixed opening with shared judge | `turns` records the actors in the saved role schedule. `judge_draws` records the sampled judge answers in slot order. Slot zero is the binding weak verdict. |

The Nemotron producer saves the exact input, output and visible token IDs for each actor turn in `info.duel_rl_transcript`. Judge answers in version 3 point to their own physical calls. The original trace retains every completed draw. The learner constructs a training view with the retained actors and eligible judge draws, keeping the original sampled tokens, masks and behavior log probabilities. Readout-only episodes retain J0 as evidence for rewards and contribute zero judge tokens. [Physical turn ownership](../packages/duel_rl/src/prime_rl/duel/trajectory.py) · [Shared-judge training view](../packages/duel_rl/src/prime_rl/duel/shared_judge.py)

When writing a version-3 shared-judge harness, set `info.prime_rl_duel_rl.judge_credit_rule_version` to the integer `2` on each new physical trace and bind it into the turn journal. Rule 2 accepts known policy versions across and within draws. An omitted field or the integer `1` replays the historical single-version rule. The learner rejects other values. To resume an old in-flight journal, use its original producer.

Use the matching `duel_rl` learning rule for a tagged trajectory. Multi-trace episodes, tools and semantic compaction edges are unsupported. Learned role values use the same sampled-token ownership in the external-judge setup. Shared-judge training uses a group baseline for the actors.

## Qwen3.5 training numerics

The Nemotron Duel preset enables `trainer.model.qwen3_5_stable_packing = true` for the policy trainer. Ordinary model configs default to `false`, and the explicit 1–0 preset uses ordinary GRPO. The profile supports the dense Qwen3.5 HF text backbone with variable-length FlashAttention. Use `cp_style = "ulysses"` for context parallelism. The default `auto` attention setting selects HF FA4 with the qualified SM90 setup and its validated wheel, with FA2 as the fallback. You can also select `flash_attention_2` or `flash_attention_4` explicitly. [Attention selection and qualification](attention.md)

The stable profile requires a 1,024-token LM-head chunk, selected automatically when omitted. It supports policy RL with compilation, expert parallelism, FP8, LoRA and multimodal inputs disabled. A run can still train a separate value model using its own settings. The ordinary LM-head chunk defaults to 4,096 tokens.

This addresses two observed sources of packing-dependent BF16 drift: projection
GEMMs selected by token-row count, and HF selecting dense attention for singleton
sequences but variable-length attention for packed sequences. Ordinary backbone
linear projections use fixed 4096-row GEMMs; attention always receives explicit
variable-length metadata and deterministic backward accumulation (FA2 or FA4). Opposing
role gradients can amplify nondeterministic BF16 accumulation error even when
forward probabilities match. The deterministic option is scoped to this model
flag, not a global attention setting. Projection padding is removed inside each linear
operation. It never changes attention, recurrence, position IDs, physical
conditioning, action ownership, or loss masks. Parameter gradients use one
reduction over all tokens rather than repeated BF16 additions across tiles.
Parameter identities, checkpoint keys, optimizer precision, and FSDP reduction
settings are preserved. The text-only stable path freezes the unused vision
encoder while retaining its checkpoint tensors and keys; otherwise strict Adam
restore expects optimizer state for visual parameters that never received a
gradient. Higher-order derivatives are not supported by this
projection implementation; RL uses first-order gradients.

This is a numerical execution option, not a different reward or policy objective.
It does not promise bitwise equality of packed and separate gradients or parity
with the inference backend. Measure numerical error, memory, and runtime on the
actual workload; fixed projection tiles can trade throughput for stability.
The bounded checker supports `--stable-packing` to test this option against the
same physical-call reference and original numerical tolerances.

## Weight adoption and prefix caching

The Nemotron Duel preset enables
`inference.server.salt_cache_by_weight_version`. This native base-model token
endpoint option combines the server's weight-version label with the caller's
cache salt. A newly admitted turn after a completed weight update therefore
cannot reuse prefix KV computed under older weights, including a turn belonging
to an older, still-running group. The default is false; the explicit 1–0 fallback
retains ordinary GRPO configuration.

Updates require explicit, strictly increasing numeric labels when this option
is enabled. An ambiguous reload failure must not be retried or resumed blindly.
The version lookup is not atomic with admission: requests overlapping an update
and existing in-flight KV remain subject to the asynchronous policy protocol.
Keep their actual behavior log probabilities and version spans. This option does
not add guarantees to chat, LoRA, or orchestrator restart paths.

## Monitoring and validation limits

Track per-role advantages and sampled token counts, resolved group size, both
judges' verdict coverage, Qwen–Sol disagreement, requested/completed turns,
early-stop causes, per-turn input/output lengths, and policy-version count.
A mean across signed advantages can cancel and is not a useful signal-strength
measure. Report episodes without an adversary separately.

CPU tests cover signed credit, actual loss gradients, physical prefix ownership,
three history modes with the pinned tokenizer, native interception and streaming,
version provenance, cached-turn recovery, and configuration compatibility.
Causal toy-model comparisons validate adapter probability/gradient equivalence;
they do not validate full-model GPU packing or long-context numerical behavior.
Before a substantive launch, run bounded GPU checks for packed versus separate
probabilities/gradients, memory at the configured length, end-to-end updates and
restart behavior.
