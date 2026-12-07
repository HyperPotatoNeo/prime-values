# Advanced

Use these notes when a run needs a model-specific kernel, a vision-language backbone, LoRA adapters or separate prefill and decode workers. For a new model family, start with the small checkpoint and conversion workflow. [Adding a model](development.md#adding-a-new-model)

## Custom Modeling

Proximax includes optimized implementations for several mixture-of-experts model families. With the default `model.impl = "auto"`, the trainer uses the registered implementation for the model’s Hugging Face config type and otherwise uses Hugging Face. Set `impl` to choose explicitly.

```toml
[trainer.model]
impl = "custom"        # or "hf" to force the HF path
```

| Model family | What the trainer selects |
| --- | --- |
| Dense Llama and Qwen3 | Registered custom causal language model for each config type. |
| Qwen3 MoE and Qwen3.5 MoE | Registered custom text models. Composite Qwen3.5 MoE also has a custom loader. |
| Dense Qwen3.5 | Hugging Face model with model-specific packed attention support. The stable packing profile requires explicit `impl = "hf"`. [Attention selection](attention.md) |
| GLM-4 MoE, GLM MoE DSA, AFMoE, Laguna, MiniMax M2 and GPT-OSS | Custom implementations keyed by the checkpoint config type. Match the config type when choosing a checkpoint. |
| Nemotron H | Custom hybrid attention and Mamba model. Context parallelism uses Ulysses. The Mamba head count and group count must each be divisible by the context-parallel degree. |

Model loading, training parallelism and serving support are separate choices. Check the model registry for the loader, the scaling guide for EP and CP, and the serving guide for the chosen engine. [Model registry](../src/prime_rl/trainer/models/__init__.py) · [Scaling](scaling.md) · [Inference](inference.md)

For GPT-OSS training with live checkpoint-format updates, use a dequantized BF16 model for the trainer and inference. The pinned vLLM worker can receive BF16 expert weights and TP-sharded attention sinks on every update. Standalone serving can also load a frozen MXFP4 checkpoint.

GLM-5.2 adds IndexShare: the DSA sparse-attention indexer runs only on a subset of layers and the remaining layers reuse the cached top-k indices. The trainer reads this schedule from the model's `indexer_types` config field and enables the index cache automatically, so no extra config is needed. To override the schedule manually, set `[trainer.model.index_cache]` (`topk_freq` or `topk_pattern`).

### Expert Parallelism Backends

Set `trainer.model.ep_comm_backend` to select how tokens travel between experts. The default, `torch`, uses TorchTitan’s all-to-all collectives. The `deepep` backend uses DeepEP dispatch and combine kernels. It requires a supported EP rank count and a compatible kernel build on every participating host. The optional `disagg` dependency group includes DeepEP on x86_64. [Trainer configuration](../packages/proximax-configs/src/prime_rl/configs/trainer.py) · [Dependency groups](../pyproject.toml)

Policy, SFT and value training honor the optimizer's `max_norm` with either backend. The norm includes dense and expert gradients after batch normalization, counting each replicated shard once. The trainers apply one coefficient before the optimizer step. Fresh DeepEP configurations use the shared default of `1.0` when the setting is omitted. An explicit `None` disables clipping and `0.0` zeros finite gradients before the optimizer step. Trainer checkpoints record the effective threshold. An ordinary DeepEP resume with an older checkpoint that lacks this field must set `optim.max_norm` to `null` in the JSON configuration to preserve historical disabled clipping. For resumes involving DeepEP with a recorded threshold, the configured value must match the saved value.

Use a launcher and trainer that understand `training_config.gradient_clipping` when importing or continuing a newly written checkpoint. Older checkpoint readers that enforce the previous metadata schema reject the new field.

The `deepep_num_sms` and `deepep_token_chunk_size` controls trade communication against expert compute. Compare them on the deployment’s actual interconnect before carrying a setting into a larger run.

## Multimodal Training

The trainer can load a vision-language backbone and address the text and vision components separately. The native RL rollout path currently admits **text traces only**. A text conversation can use a multimodal-capable model. An episode containing image tokens or a non-text message part is rejected before it reaches the trainer. [Episode admission](../src/prime_rl/orchestrator/episodes.py) · [Training sample construction](../src/prime_rl/orchestrator/trajectories.py)

### Supported Families

| Checkpoint `model_type` | Vision module | Language module |
| --- | --- | --- |
| `qwen3_vl`, `qwen3_vl_moe`, `qwen3_5`, `qwen3_5_moe` | `model.visual` | `model.language_model` |
| `gemma4` | `model.vision_tower` | `model.language_model` |

The registry records module locations. For a different layout, inspect the loaded model and supply the attribute paths in the trainer config. [VLM registry](../src/prime_rl/utils/vlm.py)

### Enabling VLM Mode

In a combined RL config put the model name under `[model]` and trainer options under `[trainer.model]`. For standalone SFT or a standalone trainer use `[model]` and `[model.vlm]` for the same trainer options.

```toml
[model]
name = "Qwen/Qwen3-VL-4B-Instruct"

[trainer.model]
impl = "hf"
optimization_dtype = "bfloat16"
reduce_dtype = "bfloat16"

[trainer.model.vlm]
vision_encoder_attr = "model.visual"
language_model_attr = "model.language_model"
```

### Limitations

The trainer requires bfloat16 optimization and reduction for an explicitly configured VLM. The vision encoder is frozen by default. When a training path supplies vision inputs, full-parameter training can set `freeze_vision_encoder = false`. The config rejects that combination with LoRA. [Trainer validation](../packages/proximax-configs/src/prime_rl/configs/trainer.py)

## LoRA Training

In a combined RL recipe, configure the adapter under `[trainer.model.lora]`. For standalone SFT, use `[model.lora]`.

```toml
[trainer.model.lora]
rank = 16
alpha = 32
dropout = 0.0
```

The defaults target common attention, MLP and expert projections. Extend `target_modules` when a model uses other names, such as `in_proj` or `out_proj` for Mamba. The trainer logs the number of matching modules at debug level and warns when it finds none. [Adapter configuration](../packages/proximax-configs/src/prime_rl/configs/trainer.py) · [Target matching](../src/prime_rl/trainer/lora.py)

Use filesystem policy publication for LoRA RL. To save the raw adapter alongside merged Hugging Face weights, enable `save_adapter_separately` under `[trainer.ckpt.weights]` in a combined recipe or `[ckpt.weights]` for SFT.

LoRA pairs naturally with [multi-tenant training](#multi-tenant-training) — each tenant gets its own adapter and the backbone is shared across all of them in trainer memory.

## Multi-Tenant Training

Concurrent LoRA runs can share a trainer, backbone weights and a vLLM server. Each run has its own orchestrator, adapter, optimizer, scheduler, checkpoints and progress tracking.

Set `trainer.max_concurrent_runs` above 1 to enable the trainer’s `MultiRunManager`. [Trainer implementation](../src/prime_rl/trainer/runs.py)

When `trainer.max_concurrent_runs > 1`, publish weights through the filesystem. With fixed NCCL, the trainer notifies each run in turn. A failed notification can leave an earlier receiver waiting for a transfer. To restart a multi-tenant run from a checkpoint, stop the trainer and its inference workers together first.

## Disaggregated Prefill/Decode Inference

Prefill processes prompt tokens. Decode generates new tokens. Separate vLLM groups let you give each stage a different allocation. These ratios are starting points for measuring a workload.

| Workload | P:D ratio | Why |
|---|---|---|
| Agentic (SWE, Lean) | 3:1 | Long growing contexts → prefill-heavy |
| Non-agentic (math, chat) | 1:2 | Short prompts, long generations → decode-heavy |

The historical GLM-5 recipe illustrates a vLLM router, FP8 inference and explicit NCCL policy publication. Its task configuration uses the earlier Verifiers interface. [Deployment example](../examples/glm5_pd_disag/rl.toml) · [Example compatibility](../examples/README.md)

Monitor live queue depths to detect imbalance:

```bash
curl -s http://<prefill_node>:8100/metrics | grep num_requests_waiting
curl -s http://<decode_node>:8200/metrics | grep num_requests_waiting
```

If prefill queues and decode is idle, add prefill nodes (and vice versa).

The stock Slurm templates use NIXL to transfer the KV cache from prefill to decode. The CUDA 13 optional dependency group pins `nixl-cu13==0.10.1` on x86_64. Before scaling, send a request through both roles and verify that decode receives the cache on the deployment’s actual network. Process readiness alone cannot check that transfer. [Serving guide](inference.md) · [Dependency pins](../pyproject.toml)

Earlier vLLM 0.22 and 0.23 deployments hit a UCX segmentation fault during transfer. For a site that needs a compatible source build, the supplied script builds UCX 1.19.x and NIXL against the local CUDA toolkit. On RDMA hosts it checks for verbs and RDMA development headers. [NIXL and UCX build script](../scripts/install_nixl_from_source.sh)
