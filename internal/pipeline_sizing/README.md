# Pipeline sizing

The bundled H200 catalog records model, hardware, workload, serving engine, rollout geometry and measured rates. Use the workload and cohort names printed by the catalog to compare compatible rows. Each reference indexes a row in the bundled JSON. The two anonymous recurrent models identify distinct measurements and can only be compared at matching pass counts. Raw per-run records are outside the catalog.

```sh
uv run --no-project python internal/pipeline_sizing/plan.py --list
uv run --no-project python internal/pipeline_sizing/plan.py --model Qwen3.5-4B --backend vllm --workload rg-8k-6144 --cohort fixed-multinode --max-nodes 3
```

`--batch-size` counts rollout slots, `--group-size` counts siblings per problem, and `--quota` controls concurrent rollouts. Default ranking maximizes useful learner actions per second. Use `--objective efficiency` to rank GPU-hours per million useful actions. The `inference` mode compares fixed generation workloads.

## Choose a starting split

```sh
uv run python internal/pipeline_sizing/plan.py recommend --config tasks/nemotron/configs/duel.toml --hardware 8xH200 --max-nodes 5 --service-nodes 1
```

The node limit includes trainer, policy-serving and reserved service nodes. Repeat `--config` for overlays in launch order. Authored TOML resolution uses the installed training environment. For other workloads, supply a measured `--profile` JSON or select a bundled `--known-profile`. Reported split forecasts and proposed full-capacity layouts require matched timings before adoption.

## Learn from completed runs

Record warm, fixed-placement optimizer intervals spanning comparable steps and scientific settings. Match the GPU model, interconnect, backend, model, rewards, group size, role lengths and workload distribution. Count a comparison with the same replicate once. Keep admitted node widths and trace evidence alongside each measurement.

```sh
uv run python internal/pipeline_sizing/plan.py record --config run.toml --hardware 8xH200 \
  --trace metrics/trainer.jsonl --first-step 40 --last-step 60 \
  --trainer-nodes 2 --inference-nodes 2 --service-nodes 1 \
  --block example-comparison --replicate seed-42 --evidence measurements/window.json
```

Use `--feedback-dir` on both `record` and `recommend` to use a local collection. Sparse shared-judge comparisons require coverage of judge-token counts and some actual judge training in every arm. Supply the deployed journal's `--judge-credit-rule-version` when recording a sparse run.
