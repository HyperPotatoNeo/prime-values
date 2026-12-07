# Historical algorithm examples

These nine configs use the earlier Verifiers environment schema. The Proximax [compatibility inventory](../../compatibility.json) marks all nine as `rejected_legacy`. For a runnable example, use a [native training config](../../native/README.md). The table and commands below document the original setup with `PrimeIntellect/Qwen3-0.6B-Reverse-Text-SFT` as the policy.

| Config | Algorithm | Frozen model | Notes |
|---|---|---|---|
| `grpo.toml` | `grpo` | none | |
| `max_rl.toml` | `max_rl` | none | GRPO with mean-normalized advantages (maximum-likelihood RL) |
| `opd.toml` | `opd` | local vLLM (`Qwen3-0.6B-Reverse-Text-RL`) | |
| `opd_lora.toml` | `opd` | local vLLM (`Qwen3-0.6B-Reverse-Text-RL`) | trains a LoRA adapter (rank 8) |
| `sft_distill.toml` | `sft` | local vLLM (`Qwen3-0.6B-Reverse-Text-RL`) | |
| `sft_distill_lora.toml` | `sft` | local vLLM (`Qwen3-0.6B-Reverse-Text-RL`) | trains a LoRA adapter (rank 8) |
| `self_distill.toml` | `opsd` | none (self-distills against the live policy) | SDFT; demo from reverse-text's `answer` field |
| `echo.toml` | `echo` | none | multi-turn `alphabet-sort`; CE on observation tokens |
| `mixed_grpo_opd.toml` | `grpo` + `opd` (per env) | local vLLM (`Qwen3-0.6B-Reverse-Text-RL`) | two envs, one run; heterogeneous batches (with/without `ref_logprobs`) |

In the original setup, the launcher served the trainable policy on GPU 0 at `http://localhost:8000/v1` with `gpu_memory_utilization=0.5`. OPD and hard SFT distillation also used a separate frozen model on GPU 1. The OPD config named it under `orchestrator.algo.teacher`, and SFT used `orchestrator.algo.sampling.source`. OPSD used the live policy with a demonstration in context.

## Start the local frozen model

The historical teacher launch for OPD, hard distillation and mixed GRPO/OPD was

```bash
CUDA_VISIBLE_DEVICES=1 uv run inference \
  --model.name PrimeIntellect/Qwen3-0.6B-Reverse-Text-RL \
  --server.port 8001 \
  --gpu-memory-utilization 0.5 \
  --model.enforce-eager
```

## Run the debug configs

The native loader rejects the flat environment IDs in these nine files. To run reverse-text now, use a complete [native training profile](../../native/README.md#fixed-local-launch). When adapting a historical method, keep the native environment block and bring over the algorithm settings you need. Set up a compatible teacher endpoint for OPD or hard distillation. The table above names the original settings for comparison.

See [docs/algorithms.md](../../../docs/algorithms.md) for what each algorithm does and how to author your own.
