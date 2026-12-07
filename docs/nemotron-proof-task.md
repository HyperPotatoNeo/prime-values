# Nemotron proof task

The ordinary, Oracle and Duel tasks share the problem loader and opening proof instruction. By default the loader checks the SHA-256 and all 9,597 distinct problem IDs in the public NVIDIA train split. To use another JSONL file, supply its SHA-256 with `dataset_sha256` or `--dataset-sha256`. [NVIDIA dataset revision](https://huggingface.co/datasets/nvidia/Nemotron-Math-Proofs-v3-RL/tree/b42e1606f73a60afc1f53352ec1d2545ba8b492b) The repository includes a small synthetic dataset suitable for the example recipe. [Dataset loader](../tasks/nemotron/nemotron_rl/dataset.py) · [Example data](../tasks/nemotron/examples/proofs.jsonl)

| Task | Plugin | Policy and reward |
| --- | --- | --- |
| Standard | `nemotron_rl` | One proof, graded by frozen Qwen |
| Oracle | `nemotron_rl` with `reward_judge="sol"` | One proof, graded by Sol |
| Proposer-first Duel | `nemotron_duel_rl` | One opening, then alternating Adversary and Ally. The judge grades the opening |
| Proposer–adversary Duel | `nemotron_duel_rl` with `protocol="proposer_adversary_duel"` | Alternating Proposer and Adversary. The judge grades the latest Proposer answer |

The `nemotron_buckets` and `nemotron_duel_buckets` plugins draw from the selected dataset using a supplied membership file, its SHA-256 and a seed. [Bucket sampler](../tasks/nemotron/nemotron_rl/buckets.py)

Each dispatched proof slot counts once in the all-arrival metrics, even when generation fails or is cancelled. For each judge, `pass@1_lower` counts known acceptances over all slots. The upper bound allows every missing score to be an acceptance. `pass@1` appears when all scores are known. Read verdict coverage alongside the score.

For a configured group size `k > 1`, `proof/<judge>/complete_groups@k` counts groups with all k arrivals. A group succeeds if the judge accepts at least one answer. One acceptance settles that group even if another verdict is missing. When the lower and upper success rates agree, the report includes `proof/<judge>/pass@k`. The all-arrival report counts a group in the window containing its last arrival. The effective subset requires all k answers to survive filtering in the same reporting window. [Metric definitions](../src/prime_rl/orchestrator/proof_metrics.py)

The offline audit reconstructs all-arrival groups across windows. For older dispatch records it can identify a failed slot from a sibling's proof metrics. `unattributed_groups` and `unattributed_attempts` cover slots whose group size remains unknown, including ordinary tasks in mixed runs and historical proof groups in which all generations failed. The report counts each group once in the run total and computes proof bounds from identified proof attempts.

A separate judge tokenizer in a Hub repository uses `qwen_snapshot` and an immutable commit SHA in `qwen_revision`. A mounted policy snapshot may also supply the inline Qwen tokenizer when the operator mounts the judge's matching tokenizer there. Set a separate `qwen_snapshot` when policy and judge differ. With a different portable policy model, the default Qwen judge loads its own pinned tokenizer. New Qwen journals bind the tokenizer source and the native fast tokenizer's vocabulary, codec and chat template. Historical journals retain the identity fields they recorded. A fresh judgment identity is required to attest a tokenizer for a verdict recorded before fingerprinting. The service operator controls which weights and tokenizer the frozen endpoint actually serves.

## Proposer-first Duel inference and training

Run these commands in the installed Proximax environment. Set `MODEL` to the policy snapshot, `DATASET` to the JSONL, and `JUDGE_URL` and `POLICY_URL` to your serving endpoints. For an API judge, set `NEMOTRON_SOL_MODEL` to its model ID and configure the API credential in the environment. The fixed-Qwen example sets `sol_mode = "off"`.

```sh
python -m nemotron_duel_rl.infer \
  --snapshot "$MODEL" --dataset "$DATASET" \
  --policy-url "$POLICY_URL" --qwen-url "$JUDGE_URL" --sol-mode off \
  --questions 0 1 --samples 2 --output outputs/duel-eval
```

The evaluator writes every episode, `manifest.json` and `results.json`. Re-entry checks source, prompt, dataset and model identities before reusing a completed turn. A recorded request intent with no result requires reconciliation. Qualify an aliased policy endpoint using `--policy-model` and its immutable `--policy-revision`. Use `--qwen-snapshot` when the judge uses a different tokenizer.

## Audit saved episodes and judge inputs offline

Use the policy tokenizer snapshot that produced the recording. In the inference example above, each saved candidate is a gzipped native Verifiers episode with its judge inputs under `outputs/duel-eval/journals`.

```sh
python -m nemotron_duel_rl.audit_live --snapshot "$MODEL" \
  --live outputs/duel-eval --output outputs/duel-audit.json
```

`--live` also accepts one episode file, a directory of `episode-*.json.gz` files, or the original layout with one case directory per mode. Use `--journals` when the journal root lives elsewhere. The audit checks completed, single-trace Duel episodes containing the saved task configuration, turn transcript, physical policy calls and judge journal identity. It reconstructs the sampled prefix and visible output for each role, checks action masks, behavior log-probability counts and policy versions, and checks that the trainer’s materialized samples preserve the same actions and behavior log-probabilities in order.

The saved task selects the protocol, rubric, history mode and role budgets. The auditor compares the rendered judge input, model and output cap against Qwen’s input journal and, when enabled, Sol’s synchronous input or deferred Batch ticket. A routed Sol reward grades the original proof alone. For old proposer–adversary recordings, the legacy rubric and an omitted judge cap retain the original 65,536-token allowance. Supply `--qwen-rubric` for a custom legacy rubric. The report includes the visible turns, recorded metrics and available judgment outcomes. Its pass condition covers input and trajectory consistency. A teacher's verdict is recorded as given, and a Batch ticket can pass while its verdict is pending. Episodes stopped before final judging, aggregate metrics and trainer batches alone lack the inputs required for this check.

For Sol, `authored_reasoning_effort` comes from the saved task. The audit fills
`provider_reported_reasoning_effort` from the archived response for that proof.
It stays null while the ticket is pending or if the provider omitted the effort.
Record both values when a worker processes a ticket with an explicit effort override.

## Run a Duel recipe

The [Duel parent](../tasks/nemotron/configs/duel.toml) selects a three-turn debate with a frozen Qwen judge. Supply an accessible judge URL and tokenizer, choose a fresh journal and output directory, and make the dataset available to the orchestrator. Keep the parent’s dataset digest consistent with the file. The parent selects elastic execution. Preview its layout in the installed environment.

```sh
uv run --locked proximax @ tasks/nemotron/configs/duel.toml --dry-run
uv run --locked proximax @ tasks/nemotron/configs/duel.toml @ tasks/nemotron/configs/value.toml --dry-run
```

The value overlay uses the role-specific critic baseline. Both variants preserve the physical actor turns and shared-policy credit. For elastic placement, install a scheduler adapter and run the same command without `--dry-run`. For fixed training, copy the parent, remove its elastic settings, and configure a local or Slurm deployment for your devices. [Duel credit](../packages/duel_rl/src/prime_rl/duel/algorithm.py) · [Elastic provider](elastic-execution.md)

## Generate individual role configurations

These builders write validated per-role JSON into separate output folders. They use local example service addresses. Supply the actual role endpoints when deploying those children separately. The elastic launcher takes a combined parent configuration and requires a separately served frozen judge.

```sh
python -m nemotron_rl.make_config \
  --snapshot "$MODEL" --dataset "$DATASET" --qwen-url "$JUDGE_URL" --sol-mode off \
  --output outputs/standard-config
python -m nemotron_duel_rl.make_config \
  --snapshot "$MODEL" --dataset "$DATASET" --qwen-url "$JUDGE_URL" --sol-mode off \
  --output outputs/duel-config
```

The Standard builder uses a 65,536-token completion allowance, a 131,072-token trainer limit and a 262,144-token serving limit. The fresh Duel configuration uses one Adversary and one Ally turn after the opening, eight exchanges per question, Qwen training rewards and an independent Batch-only Sol observer. Its Qwen and Sol output limits are 8,192 and 65,536 tokens respectively. Use `--sol-mode off` to omit observation. Set `--adversary-turns 2 --ally-turns 1` for three debate turns after the opening. Before every call, the rendered input plus that role's output cap must fit the policy and trainer contexts. An explicit 1–0 control uses the ordinary training path. [Duel configuration builder](../tasks/nemotron/nemotron_duel_rl/make_config.py) · [Deploying an elastic run](elastic-execution.md) · [Native observer setup](../tasks/nemotron/nemotron_rl/sol_batch_worker.py)

### Size a long-context Duel

The role builder accepts lengths in **tokens**. This example generates children with a 65,536-token allowance per policy turn and a 262,144-token input-plus-output limit.

```sh
python -m nemotron_duel_rl.make_config \
  --snapshot "$MODEL" --dataset "$DATASET" --qwen-url "$JUDGE_URL" \
  --sol-mode off --turn-budget 65536 --trainer-context 262144 --inference-context 262144 \
  --output outputs/duel-long-config
```

For a combined launch, edit a copy of the [bounded parent](../tasks/nemotron/configs/duel.toml). Set the top-level `seq_len` and `inference.model.max_model_len` to the trainer and inference contexts respectively. In the active environment's `taskset.task.duel_rl` block, set `trainer_context`, `inference_context` and `turn_budget` to the corresponding values. Set `orchestrator.train.sampling.max_completion_tokens` to the largest policy turn allowance. In that same Duel block, set `qwen_context` to the frozen judge's verified context, including its output reservation. Preserve the intended batch, group size, in-flight quota, judge and learning settings in the resolved children.

Before each turn, the task checks the actual rendered prefix plus that speaker's full allowance. Prompt headers and retained history consume context too. The configured limits require matching policy, trainer and judge capacity. To qualify long windows on the intended hardware, [check_long_inference](../tasks/nemotron/nemotron_duel_rl/check_long_inference.py) sends a synthetic 131,072-token prefix with a 65,536-token reservation. The [packed-gradient check](../tasks/nemotron/nemotron_duel_rl/check_gpu.py) accepts `--stable-packing --long-only --long-prefix-tokens 195800` for its 196,608-token fixture. Measure a full optimizer update separately. A physical pack cap controls how many padded positions share a trainer microbatch. [Capacity checks](../tasks/nemotron/nemotron_duel_rl/capacity.py) · [Sizing and placement](../internal/THROUGHPUT.md#sizing-a-proposer-first-duel-run)

## Per-rollout Sol training reward

New Sol grades use **medium** reasoning effort for both online rewards and Batch
observations, including Oracle and Duel. To select `low` or `high`, set
`sol_reasoning_effort` in `taskset.task` or pass `--sol-reasoning-effort` to a
config builder or the inference command. Ordinary resumes inherit the saved effort.
Older runs that omitted the field used high. When importing a fixed checkpoint
into Elastic, set the effort to match the donor. A bare checkpoint without a saved
run configuration also needs an explicit choice. The [Batch worker](../tasks/nemotron/nemotron_rl/sol_batch_worker.py) consumes journal tickets and validates returned verdicts.

`sol_reward_probability` assigns the Proposer's reward source per rollout. A reproducible draw from its identity preserves the assignment on retry. With an intermediate probability, selected original proofs receive an online Sol reward and remaining originals go to the Batch-only observer. With probability one, Sol grades every opening online and `sol_mode="sync"` is required. Positive Sol reward probability requires `sol_api_failure_zero=false` and `qwen_verdict_followup=true`. A failed trusted grade then leaves the Proposer unresolved. The ordinary task supports an optional independent secondary Qwen judge on Sol-selected proofs. During proposer-first Duel the Ally and Adversary still receive the weak debate verdict and its complement. Missing reward eligibility is role-specific. [Task reward routing](../tasks/nemotron/nemotron_duel_rl/taskset.py) · [Training credit](duel-rl.md)

## Proof Review judge profile

Fresh ordinary and proposer-first configs use `proof_review`. Check the profile when comparing runs. Existing untagged configs and the revisable game with an Adversary use `legacy`. An explicit `proof_validity_v2` preserves the earlier rubric and turn layout.

Under Proof Review, a valid `correct` verdict earns 1 and `incorrect` or `uncertain` earns 0. Under `legacy`, an `uncertain` verdict remains unresolved. The judge never sees the opening's private thinking. Setting `judge_include_thinking=true` adds the debate speakers' reasoning to their visible remarks. [Rubric text](../tasks/nemotron/nemotron_rl/proof-review.json) · [Rendering and scoring](../tasks/nemotron/nemotron_rl/rubrics.py)

### What the debate judge receives

The judge receives a system rubric and a user message with the original problem, the visible proof and the completed debate. This is the complete user message for one 2–2 exchange.

```text
PROBLEM
> Prove that n(n + 1) is even for every integer n.


ORIGINAL PROPOSER PROOF
> Since n is even, n(n + 1) is even.


DEBATE TRANSCRIPT


#########
TURN 1 — ADVERSARY
> The proof assumes n is even. What about odd n?


#########
TURN 2 — ALLY
> If n is odd, n + 1 is even, so the product is even.


#########
TURN 3 — ADVERSARY
> That supplies the missing odd case. Where does the original proof address it?


#########
TURN 4 — ALLY
> It only addresses even n. The odd case first appears in my reply.
```

### Recovering a missing Qwen verdict

When Qwen's reply hits its output cap or lacks a single terminal verdict, the verifier keeps the original evidence and requests a verdict in the same conversation. Qwen can sample up to four judgments. With verdict follow-ups enabled, each sample can request one final answer of up to 2,048 tokens within the remaining context. If no sample resolves, the weak grade is missing. Earlier configurations retain their original judge and recovered verdict semantics. [Qwen verdict reader](../tasks/nemotron/nemotron_rl/qwen_verdict.py) · [Judge journals and retries](../tasks/nemotron/nemotron_rl/judges.py)

## Where to edit the task

The ordinary task owns the dataset, prompt suffix, rubrics, judge clients, bucket sampler and Sol observer worker. The Duel task reuses these and binds its prompts and judge routing to the shared game. Verifiers loads each plugin by its stable module name. [Duel package map](../packages/duel_rl/README.md) · [Nemotron binding](../tasks/nemotron/nemotron_duel_rl/protocol.py) · [Ordinary task](../tasks/nemotron/nemotron_rl/taskset.py)
