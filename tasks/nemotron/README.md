# Nemotron proof tasks

The proof task grades an answer to a mathematical problem. The Duel task uses the same data and rubrics and can assign separate credit to a proposer, adversary, ally and shared policy judge. The bucketed variants draw with replacement from a checksum-pinned CSV. [Task and judge configuration](../../docs/nemotron-proof-task.md) · [Duel harness](../../packages/duel_rl/README.md)

The [example JSONL](examples/proofs.jsonl) contains two synthetic problems. Supply UTF-8 JSONL with one unique, nonempty string `uuid` and a nonempty string `problem` on each line. Only the problem and proof instruction enter the policy prompt. The default input is the public NVIDIA training split, containing 9,597 distinct problems. The loader verifies its SHA-256. For another dataset, supply both `dataset_path` and its explicit `dataset_sha256` on the taskset, or pass `--dataset` and `--dataset-sha256` through a command-line builder. Inference reuses its saved dataset pin on resume. [Pinned NVIDIA dataset](https://huggingface.co/datasets/nvidia/Nemotron-Math-Proofs-v3-RL/blob/b42e1606f73a60afc1f53352ec1d2545ba8b492b/data/train.jsonl) Bucketed tasks also require a CSV with columns `problem_uuid,bucket,accepted,binary_judgments` and one row per problem. Resolved buckets use 16 binary judgments per problem.

The [Duel training example](configs/duel.toml) selects the frozen Qwen judge. Serve it at the configured URL, separately from policy inference, and make the data, snapshot and journal accessible to workers. The [value overlay](configs/value.toml) adds a separately trained value baseline. For ordinary proof grading or Duel with a local frozen judge only, set `sol_mode = "off"`. For API grading, set `sol_model` (CLI `--sol-model`) or `NEMOTRON_SOL_MODEL` to your Responses-compatible model. Each enabled task saves its selected model in the validated configuration. Resumes inherit this model. An archive missing a model requires an explicit selection. Standalone inference checks that choice against the existing judge receipts and writes a model binding for subsequent resumes. Its manifest, dataset fingerprint and implementation fingerprints must still match. An archive produced by a different implementation requires its original code to resume. Online scoring and the batch worker read `OPENAI_API_KEY` from their process environment. Batch-only producers spool tickets locally. Run the worker separately against the same journal with `uv run python -m nemotron_rl.sol_batch_worker JOURNAL --batch-only`. API judges request explicit prompt caching without write breakpoints. A confirmed medium-effort Batch run also needs the provider to report an integer zero cache-write count for its confirmation. Select this policy with `--medium-batch --sol-model "$NEMOTRON_SOL_MODEL"`.

To check every rendered prompt against a local tokenizer and the trainer token budget, run

```sh
uv run python -m nemotron_rl.check_dataset --dataset tasks/nemotron/examples/proofs.jsonl \
  --dataset-sha256 67bc196e7dd665c34107bcd76ab0e15d899eaacf1f54c0870ab0065d71a62861 \
  --snapshot "$MODEL" --output-tokens 2048 --sequence-length 16384
```

For GPU gradient, update and throughput checks that take `--live`, generate a group of eight candidates for the same problem in each history mode. Point `MODEL` at a local tokenizer snapshot, and set `POLICY_URL` and `QWEN_URL` to distinct serving endpoints.

```sh
for mode in full visible_only own_thinking; do
  uv run python -m nemotron_duel_rl.infer --snapshot "$MODEL" --dataset tasks/nemotron/examples/proofs.jsonl \
  --dataset-sha256 67bc196e7dd665c34107bcd76ab0e15d899eaacf1f54c0870ab0065d71a62861 \
    --output "outputs/episodes/$mode" --policy-url "$POLICY_URL" --qwen-url "$QWEN_URL" --sol-mode off \
    --protocol proposer_adversary_duel --proposer-turns 2 --adversary-turns 1 --history-mode "$mode" \
    --questions 0 --samples 8
done
```

Supply `--live outputs/episodes` to the check. The update comparison requires a complete group with both reward outcomes.
