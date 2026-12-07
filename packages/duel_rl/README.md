# Duel RL

Duel is a bundled rollout harness with a matching role-credit algorithm. In its proposer-first protocol, one policy proposes an answer, challenges it and defends it. The harness controls turn order and visible history. The task supplies the prompts, data and judge. The algorithm assigns role rewards to the tokens each speaker actually sampled. Both use Prime Values’s existing environment and learner interfaces. [How a harness fits into a run](../../docs/configuration.md#rollout-harnesses)

| To change | Start here |
| --- | --- |
| Turn order, history visibility or the answer under judgment | [Proposer-first game](src/prime_rl/duel/protocol.py) and [revisable-answer game](src/prime_rl/duel/proposer_adversary.py) |
| Exact model inputs and generation | [Native harness](src/prime_rl/duel/harness.py) and [token renderer](src/prime_rl/duel/renderer.py) |
| Role credit, MaxRL or learned role values | [Training algorithm](src/prime_rl/duel/algorithm.py) and [physical trajectory contract](src/prime_rl/duel/trajectory.py) |
| Branch generation and offline selection over independently sampled game trees | [Best-of-N tree](src/prime_rl/duel/best_of_n.py) |
| Nemotron problems, proof prompts, rubrics or judges | [Ordinary proof task](../../tasks/nemotron/nemotron_rl/taskset.py), [dataset](../../tasks/nemotron/nemotron_rl/dataset.py) and [rubrics](../../tasks/nemotron/nemotron_rl/rubrics.py) |
| Nemotron debate prompts, verifier or role budgets | [Protocol binding](../../tasks/nemotron/nemotron_duel_rl/protocol.py), [task](../../tasks/nemotron/nemotron_duel_rl/taskset.py) and [harness](../../tasks/nemotron/nemotron_duel_rl/harness.py) |

## Train with a shared policy judge

Duel v2 uses one live policy for the proposer, advocates and terminal judge. In the shorthand `1-A-L`, the counts refer to proposer openings, adversary turns and ally turns. Each episode starts with a fixed submission. Alternate adversary and ally while both have turns, then finish the remaining role's turns before asking the judge. [Illustrated example of one opening and its training update](../../docs/duel-rl.md#training-the-shared-weak-judge)

| Geometry | Arguments to the config builder | Policy calls before any extra judge draws |
|---|---|---|
| `1-0-0` | `--adversary-turns 0 --ally-turns 0` | `P → J0` |
| `1-0-2` | `--adversary-turns 0 --ally-turns 2` | `P → Ally → Ally → J0` |
| `1-2-1` | `--adversary-turns 2 --ally-turns 1` | `P → Adv → Ally → Adv → J0` |
| `1-1-1` | `--adversary-turns 1 --ally-turns 1` | `P → Adv → Ally → J0` |

In `1-0-0` the proposer receives the standard RL opening and the weak judge receives the standard first judge prompt for the selected profile. The policy samples a single terminal verdict per judge draw. Choose `--judge-profile proof_review` (the default), `proof_validity_v2`, or `legacy`. For a custom standard legacy system prompt, also pass `--weak-judge-rubric /path/to/prompt.txt`. Keep the standard verdict tags in a custom prompt. An audited opening uses the separate proof-only Proof Review rubric for its strong label.

To generate a training configuration for 10% uniform proof-only audits, run the Nemotron Duel config builder in the Prime Values environment. The value 0.25 illustrates the required judge loss weight. Choose and record that weight before an experimental comparison.

```sh
uv run python -m nemotron_duel_rl.make_config --snapshot "$MODEL" --dataset tasks/nemotron/examples/proofs.jsonl \
  --dataset-sha256 67bc196e7dd665c34107bcd76ab0e15d899eaacf1f54c0870ab0065d71a62861 \
  --output outputs/sparse --sol-model "$NEMOTRON_SOL_MODEL" --shared-judge sparse_rl --sol-reward-probability 0.1 --judge-loss-weight 0.25
```

Each opening draws one binding weak verdict, J0. On an audited opening, sparse RL draws **eight** independent judge completions including J0. Set `--judge-k` to override the sparse harness instance. All eight count as one opening for batch and group size. The strong judge sees the problem and original proof. Its verdict supplies the proposer's reward on that opening. The adversary and ally continue to receive rewards from J0. Only a complete panel with a definite strong label, known policy versions for all sampled judge tokens and mixed agreement supplies judge training tokens.

For the shared-policy control, pass `--shared-judge readout_only` with the same audit probability and omit the loss weight. J0 supplies actor feedback and the trainer receives zero judge rows. Setting the audit probability to zero also gives one J0 and zero judge rows in either mode. Omit `--sol-reward-probability` for the zero-audit default.

To measure the judge, `duel_rl_judge_panel_accuracy` reports agreement across complete sparse panels with a definite strong label, including unanimous panels. A missing verdict tag counts as a disagreement. The `duel_rl_judge_panel_all_wrong` and `duel_rl_judge_panel_all_correct` rates count panels where centering gives every draw zero advantage. `duel_rl_judge_group_mean` averages agreement over mixed panels eligible for judge credit, before the learner’s sample filters.

Check how often the judge actually trains. The shared harness sends the sibling requests in slot order. The same serving endpoint can adopt new weights between requests or while generating a single response. The full panel can train together in either case. Each token keeps the log probability and version recorded when it was sampled. Older runs excluded panels that crossed a weight update, and their saved exposure counts reflect that rule. Compare the saved `duel_rl_judge_disposition` counts with the learner’s eligible judge tokens per completed update. The trainer counts judge tokens assigned to the loss before per-token policy clipping. A position still counts if clipping removes its policy-gradient contribution. [Sizing and exposure](../../internal/pipeline_sizing/README.md#learn-from-completed-runs)

Standalone `nemotron_duel_rl.infer` ranks independent openings by J0. Its `sol` field is populated only for audited openings with a usable grade. For a proof-only Sol grade on every admitted evaluation opening, use `--shared-judge readout_only --sol-reward-probability 1` in a separate evaluation output directory.

### Sharing the judge prompt

The generated vLLM configuration enables prefix caching. All siblings request the same tokenized problem, public debate and rubric on the same endpoint, with a separate seed for each draw. The server includes the active weight version in the cache key. Siblings can reuse blocks that are still resident. The saved-episode audit reports cached tokens when the serving client preserves those counters.

Fresh sparse judge runs resolve `trainer.data.judge_prefix_sharing` to `"auto"`, which enables sharing on qualified dense Qwen3.5-4B H200 trainers. On an ordinary checkpoint import or a same-source Elastic resume, leave the setting at `"auto"` to inherit the saved choice. Older checkpoints with no enrollment use ordinary packing. An explicit conflict rejects the checkpoint. To start a dense control, pass `--no-judge-prefix-sharing` or set the trainer field to `false`.

Judge completions with an identical masked prompt can share the aligned part of that prompt through the policy backbone. Each suffix attends to its own history, keeps its own advantage and contributes its own tokens to the loss denominator. The reference model scores the ordinary packed sequences. In BF16, summing sibling gradients at the shared prompt changes where rounding happens. Dense and shared updates can differ even when their predictions match.

The planner bounds recurrent-state memory, respects the sequence cap and estimates work across the training ranks. The trainer uses ordinary packing when the planner declines sharing. To check how often a workload benefits, read the shared rows and reused backbone positions per rank alongside measured step time.

## Use another task

For a fixed-submission game, supply the ordinary task's opening prompt, the problem, its native renderer and three role instructions. The first policy call uses the same opening as ordinary RL. Later calls see quoted evidence about that submission.

```python
from prime_rl.duel import DuelPrompts, ProposerFirstDuel

instructions = DuelPrompts(
    system="Assess the submitted answer against the problem.",
    adversary="Identify an error with evidence from the problem.",
    ally="Defend the submitted answer and acknowledge any valid objection.",
)
game = ProposerFirstDuel(tokenizer, opening_prompt, problem, renderer, instructions)
opening_token_ids = game.prefix([], "proposer", "visible_only")
```

Here `opening_prompt` and `problem` are strings. The tokenizer and renderer belong to the policy and must implement the native chat and thinking-token conventions used by the game. A new task binds its own judge and emits ordered, sampled turn ownership in the trace. The shared learner reads this contract for group-centered, MaxRL or learned-value training. [Protocol and trace guide](../../docs/duel-protocols.md) · [Role credit and training](../../docs/duel-rl.md)

## Seed a policy turn

`sample_turn(..., seed=branch_seed)` sets a seed for one turn through the native Duel harness. The next turn inherits its episode’s sampling settings. Concurrent branches each need their own episode context. If an intercepted request is cancelled or loses its connection, close the affected episode before issuing a replacement, since its request can still reach the trace. [Worker seed and replay semantics](../../docs/inference.md#request-seeds-and-prompt-scoring)

## Sample multiple continuations per turn

`BestOfNTree.proposer_first_duel((2, 3, 1))` samples two openings, three attacks per opening and one reply per attack. By default, `await tree.generate(sample)` waits for every turn at one depth before starting the next. Use `await tree.generate(sample, schedule="parent-ready")` when each continuation depends only on its ancestors. An attack can then start as soon as its opening returns, even while another opening is still running.

Both schedules expand every configured branch once and return histories in the same depth and slot order. Sampling order can differ. For reproducible comparisons, key each seed or saved draw by problem and branch path. A shared random stream assigns draws according to which requests run first. The sampler controls concurrency. To stop all outstanding samples, cancel the task running `generate`. A single cancelled sample can leave siblings running. For score-dependent branching, wait for the sibling scores the selection rule needs. [Best-of-N implementation](src/prime_rl/duel/best_of_n.py)

In Duel GRPO, `group_size` counts independent complete exchanges. Tree widths count continuations that can share an opening. Two attacks on the same sampled opening belong to the same tree. For offline evaluation, `tree.leaf_weights(weak_scores, budgets)` computes the selection probability of each completed branch. The Proposer and Ally maximize the weak verdict, the Adversary minimizes it, and ties split uniformly at each move. Apply those weights to the strong judge’s scores to evaluate the selections. Missing weak verdicts can leave some probability unassigned.

## Run the proof task

For the frozen-judge setup, copy the [elastic proof example](../../tasks/nemotron/configs/duel.toml), set its dataset, model snapshot, journal and frozen Qwen judge URL, then preview or submit it using the [launch instructions](../../docs/nemotron-proof-task.md#run-a-duel-recipe). The shared-judge recipe above uses the live policy’s inference workers for weak judging and uses the configured Responses judge for a positive audit probability. The example selects the model’s native Qwen renderer for the run and assigns the `duel_rl` learning rule to its own environment. The selected Duel harness wraps a private copy of the client to submit its exact prompt tokens. A sibling harness can use the native client and GRPO on the same inference workers. Match the task’s renderer and thinking settings to the model. Existing configurations that supply the exact-token renderer explicitly also work.

The Prime Values installation includes the `prime_rl.duel` API and the Verifiers plugins `nemotron_rl`, `nemotron_duel_rl`, `nemotron_buckets` and `nemotron_duel_buckets`. Keep these import names in saved configs and custom renderer paths. The ordinary and Oracle proof tasks use the same source as the Duel binding for dataset loading, opening prompts and grading. [Proof task, inference and config examples](../../docs/nemotron-proof-task.md)

The wheel, editable install and managed workers include this package automatically. If you set `PYTHONPATH` by hand for an uninstalled checkout, include `packages/duel_rl/src` alongside `src` to import `prime_rl.duel` or the historical `prime_rl.debate` module.
