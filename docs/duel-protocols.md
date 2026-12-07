# Duel protocols in Proximax

The two protocols differ in which answer the judge grades. In Nemotron’s default `proposer_first_duel`, the Proposer answers the ordinary task prompt once. The Adversary and Ally argue about that fixed submission. The frozen Qwen judge awards 1 for `correct` and 0 for `incorrect` or a valid `uncertain` verdict under Proof Review. In `proposer_adversary_duel`, the Proposer can revise its answer after a challenge, and the judge grades the latest version. [Nemotron protocol](../tasks/nemotron/nemotron_duel_rl/protocol.py)

With Qwen training rewards, the Proposer and Ally receive Qwen’s score and the Adversary receives its complement. An optional Sol observer can grade the same exchange for comparison. When trusted proof-only training is enabled, Sol reads the opening without the debate. Its online grade supplies Proposer credit on selected openings. Qwen still decides the Ally and Adversary outcomes. [Reward routing](nemotron-proof-task.md#per-rollout-sol-training-reward)

## Roles and turn order

One policy model plays every role. In proposer-first debate, the format numbers count Adversary and Ally turns after the opening, and the Adversary speaks first. In the legacy protocol, they count Proposer and Adversary turns.

| Format | `proposer_first_duel` | `proposer_adversary_duel` |
| --- | --- | --- |
| 1–1 | Proposer, Adversary, Ally | Proposer, Adversary |
| 2–1 | Proposer, Adversary, Ally, Adversary | Proposer, Adversary, Proposer |
| 2–2 | Proposer, Adversary, Ally, Adversary, Ally | Proposer, Adversary, Proposer, Adversary |

Each role's output cap covers its newly generated reasoning and visible answer. The original proof and earlier arguments consume input context on later turns. A role without its own cap uses `turn_budget`, which defaults to 65,536 tokens.

There is no single token counter for the entire episode. For each policy call, the rendered input plus the full role cap must fit both `inference_context` and `trainer_context`. For proposer-first, their default is the sum of the scheduled output caps, bounded between 131,072 and 262,144 tokens. Both can be set explicitly. With the 49,152 / 32,768 / 32,768 caps used below, this gives 131,072 for 1–1 and 180,224 for 2–2. The judges have separate context limits. [Capacity checks](../tasks/nemotron/nemotron_duel_rl/capacity.py)

## Prompts and visibility

In proposer-first debate, the opening uses the same task prompt as a standard or Oracle RL run on Nemotron. Each later debate turn gets a fresh prompt. It contains the debate system prompt, quoted JSON with the problem, the original and the earlier arguments, and the role instruction, followed by a prefill ending in the native `<think>` tag.

The opening's reasoning never reaches a debate speaker or the judge. Speaker history takes one of three values. With `visible_only`, the default, later speakers see only earlier visible text. With `own_thinking`, a speaker also sees its own earlier debate reasoning. With `full`, it sees both debate speakers' earlier reasoning. Judge visibility is set separately. With `judge_include_thinking=true`, the judge transcript adds the debate reasoning but still leaves out the opening reasoning.

Every proposer-first turn remains a separate physical branch, including in `full` mode. For historical `full` traces, the rollout consumer can combine the turns into one training sequence after verifying exact prefix continuity. Each branch keeps its real behavior log probabilities and policy-version spans, and prompt and copied context are masked from the loss. Group-centered training counts each complete exchange once per eligible role, even when that role speaks twice. [Protocol](../packages/duel_rl/src/prime_rl/duel/protocol.py) · [Rollout consumer](../src/prime_rl/orchestrator/episodes.py)

[![In one round of proposer-first debate the original answer stays fixed. The Adversary challenges it and the Ally responds. A separate judge grades the original with both arguments in view.](assets/duel-turns.svg)](assets/duel-turns.svg "Open figure at full size")

The figure shows the frozen-judge setup. The live policy can also judge the debate and learn from Sol’s occasional grade on the original proof. [How the shared weak judge learns](duel-rl.md#training-the-shared-weak-judge)

## Credit

Training samples a configurable number of debates per question. For each role, the default group baseline subtracts the mean of its resolved outcomes. With a shared verdict, a rejection in a group with some acceptances therefore rewards the Adversary, and a unanimous group gives nobody credit. When trusted Sol grades are used for selected Proposers, the Ally still receives the weak verdict and the Adversary its complement. A role with a missing grade receives no policy or critic loss. Each role needs at least two resolved grades in the group.

With `[value_function]` enabled and the Duel baseline left at its default, each role gets a learned baseline across its own sampled turns. Centered credit uses per-token generalized advantage estimation (GAE). In MaxRL mode, the other resolved siblings set the multiplier. Even a unanimous group can contribute if the critic's prediction differs from the outcome. Setting `train_critic=false` gives the Adversary zero policy-gradient credit and omits its learned-value targets. [Learned role values](duel-rl.md#learned-role-values)

Qwen may draw up to four judgments. With verdict follow-ups enabled, each draw can request a final verdict if the first reply is truncated or lacks a valid tag. If all draws remain ungraded, the weak grade stays unresolved. A Qwen transport failure that exhausts its retries raises a task error in ordinary Qwen-reward Duel. With trusted reward routing, the task marks the weak grade missing. A selected opening with a resolved Sol grade can still contribute Proposer credit. [Qwen verdict recovery](nemotron-proof-task.md#recovering-a-missing-qwen-verdict)

If the first prompt and its full output allowance cannot fit, generation fails before sampling. A later capacity stop makes an incomplete proposer-first debate ineligible. The historical revisable protocol can grade a shorter valid exchange. When a sampled turn reaches its output cap, the harness retains its visible text. Even an empty opening proceeds through the scheduled debate and judging if the exchange fits. A failure to count the judge input or a final judge-input overflow leaves the exchange ungraded. [Duel task and admission checks](../tasks/nemotron/nemotron_duel_rl/taskset.py) · [Role-credit algorithm](../packages/duel_rl/src/prime_rl/duel/algorithm.py)

## Where to extend Duel

Both protocols implement `DuelGame`. Its `prefix` method builds the next policy input, `visible` extracts the submitted answer, and `transcript` presents the completed exchange. A `Turn` records the speaker, exact token IDs and sampled node. [Shared Duel package](../packages/duel_rl/src/prime_rl/duel/__init__.py)

| Change | Where it belongs |
| --- | --- |
| Which role speaks next, and which answer the judge sees | [Role schedules and proposer-first rendering](../packages/duel_rl/src/prime_rl/duel/protocol.py) and [proposer–adversary rendering](../packages/duel_rl/src/prime_rl/duel/proposer_adversary.py) |
| How an intercepted role samples tokens at its own cap | [Shared native harness](../packages/duel_rl/src/prime_rl/duel/harness.py) and [token renderer](../packages/duel_rl/src/prime_rl/duel/renderer.py) |
| Which sampled actions receive a role’s credit | [Trace validation and physical ownership](../packages/duel_rl/src/prime_rl/duel/trajectory.py) and [Duel RL algorithm](../packages/duel_rl/src/prime_rl/duel/algorithm.py) |
| A task’s role instructions, proof rubric, or judge | [Nemotron protocol bindings](../tasks/nemotron/nemotron_duel_rl/protocol.py), [task and verdict handling](../tasks/nemotron/nemotron_duel_rl/taskset.py), and [Proof Review rubric](nemotron-proof-task.md#proof-review-judge-profile) |
| How Nemotron runs or recovers an episode | [Task harness](../tasks/nemotron/nemotron_duel_rl/harness.py), [turn journal](../tasks/nemotron/nemotron_duel_rl/journal.py), and [standalone inference](../tasks/nemotron/nemotron_duel_rl/infer.py) |

To reuse a protocol for another task, bind its opening prompt, role instructions, and tokenizer to the corresponding shared game. The task owns admission, judging, and the reward. The native harness samples one physical turn at a time. A completed turn can be replayed from its journal. An outstanding intent with no recorded result stops recovery so it cannot be sampled twice.

### Earlier names

Use `duel_rl` for the algorithm, `nemotron_duel_rl` for the native plugin, and the same plugin ID in source-based or installed environments. For a new run, choose `proposer_first_duel` or `proposer_adversary_duel`. Archived metrics use `dual_rl_*` for the same suffixes used by current `duel_rl_*` metrics. A pre-rename journal may be stored under `dual_rl-turns`. Current readers recognize these saved records. Use the original revision to execute a config with a retired plugin ID or to continue an inference directory whose source fingerprint differs. The [Nemotron task guide](nemotron-proof-task.md) lists the current commands.

## Running

Use these turn and policy-budget flags with `python -m nemotron_duel_rl.infer` or `python -m nemotron_duel_rl.make_config`. The example selects 2–1. The config builder applies its special 8,192-token Qwen output cap only to fresh proposer-first 1–1 runs. Other shapes default to 65,536 unless you set `--judge-output-tokens` in the builder.

```sh
--protocol proposer_first_duel --adversary-turns 2 --ally-turns 1 \
--proposer-budget 49152 --adversary-budget 32768 --ally-budget 32768
```

The [Nemotron task guide](nemotron-proof-task.md#proposer-first-duel-inference-and-training) gives a complete invocation.
