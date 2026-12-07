# Scaling

Start with the machines you have. On one GPU host, assign devices to each RL role. On a fixed Slurm allocation, set the trainer and serving node counts and preview the rendered job. For a deployment with its own elastic scheduler adapter, follow the [provider guide](elastic-execution.md).

Use the [offline sizing advisor](../internal/pipeline_sizing/README.md) to pick an initial split when it has comparable measurements. The [trainer guide](training.md) and [inference guide](inference.md) cover per-role settings.

## Table of Contents

- [Single-Node vs. Multi-Node Deployment](#single-node-vs-multi-node-deployment)
  - [Single-Node](#single-node)
    - [RL Placement](#rl-placement)
    - [SFT and Torchrun](#sft-and-torchrun)
  - [Multi-Node](#multi-node)
- [Parallelism Knobs](#parallelism-knobs)
  - [FSDP](#fsdp)
  - [Expert Parallelism](#expert-parallelism)
  - [Context Parallelism](#context-parallelism)
  - [Activation Checkpointing and Offloading](#activation-checkpointing-and-offloading)
  - [Optimizer Offloading](#optimizer-offloading)
  - [LM Head Chunking](#lm-head-chunking)
- [Memory-Tight Recipe](#memory-tight-recipe)
- [SLURM](#slurm)
  - [Activation](#activation)
  - [`[deployment]` Block](#deployment-block)
  - [Examples](#examples)
  - [Custom Templates](#custom-templates)
- [Benchmarking](#benchmarking)

## Single-Node vs. Multi-Node Deployment

Set `[deployment]` in the configuration for the command you will run. A local single-node launch is the fixed default. Adding `[slurm]` submits a fixed job. The stock multi-node templates use Slurm to place the processes and configure their rendezvous addresses and shared paths.

### Single-Node

#### RL Placement

`rl` defaults to 1 trainer GPU and 1 inference GPU. To give inference 6 GPUs with data parallelism and the trainer the remaining 2 on an 8-GPU node:

```bash
uv run --locked proximax @ rl.toml \
  --deployment.gpus-per-node 8 \
  --deployment.num-infer-gpus 6 \
  --deployment.num-train-gpus 2 \
  --inference.parallel.dp 6
```

The launcher assigns GPUs in the order given by `CUDA_VISIBLE_DEVICES`, starting with inference and then the trainer. With an ordinal mask, CUDA stops at the first invalid index. For example, `0,2,-1,1` makes only GPUs 0 and 2 available. You can also supply full `GPU-…` UUIDs. For SGLang, the launcher verifies once at startup that the numeric selectors derived from those UUIDs identify the same GPUs in CUDA and NVML. [CUDA device selection](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices)

For side-by-side fixed runs, give each one its own visible GPUs, output root and listening ports. For example, a second two-GPU run can use `CUDA_VISIBLE_DEVICES=2,3` and `--inference.server.port 8001` when the first run uses GPUs 0–1 and port 8000. A managed local client picks up the worker’s port automatically. If both runs publish weights over NCCL, assign separate `weight_broadcast.port` values as well.

#### SFT and Torchrun

The SFT launcher starts one trainer process per requested GPU. To train on eight GPUs on one host, set the allocation in an SFT TOML.

```toml
[deployment]
type = "single_node"
gpus_per_node = 8
num_gpus = 8
```

Run `uv run --locked sft @ sft.toml`. The launcher passes `num_gpus` to `torchrun --nproc-per-node` and captures per-rank output under `<output_dir>/logs/trainer/torchrun/`. Use `log.ranks_filter` to choose which ranks appear in the console.

### Multi-Node

Fixed multi-node deployments (RL or SFT) are launched via [SLURM](#slurm) — set `[deployment] type = "multi_node"` plus the matching `[slurm]` block, and the launcher writes the sbatch script that places inference, orchestrator, and trainer across the requested nodes with the inter-process wiring set up correctly. See [SLURM § Examples](#examples) for full configs.

## Parallelism Knobs

### FSDP

FSDP2 is the default model sharding strategy. By default the trainer fully shards parameters, gradients, and optimizer state across the data-parallel mesh. Tweakable knobs:

| Knob | Effect |
|---|---|
| `trainer.model.dp_replicate` | Number of data-parallel replicas. Each replica shards the model across its own group. Set to 2 to run 2-way DP replication × FSDP sharding within each replica — useful for very large clusters where pure FSDP communication dominates. |
| `trainer.model.reshard_after_forward` | If `true` (default), parameters are resharded after the forward pass to free memory; the backward pass re-gathers. Set `false` to keep params resident — faster but more memory. |
| `trainer.model.fsdp_cpu_offload` | Offload params + grads + optimizer state to CPU. Big memory win, large throughput hit. |
| `trainer.model.optim_cpu_offload` | Offload only optimizer state. Mid-ground — small throughput cost, decent memory savings, especially at low GPU count. |

For single-run dense Llama, Qwen3 and Qwen3.5 text RL with HSDP, the policy trainer reduce-scatters gradients within each shard group on every microbatch and averages the accumulated shards across replicas on the final backward. This requires FP32 reduction and applies with optimizer-state offload. Other model families, FSDP CPU offload, expert parallelism, LoRA, FP8, multimodal batches and concurrent-run training keep the per-microbatch all-reduce.

### Expert Parallelism

EP shards MoE expert weights across the EP mesh, dramatically reducing the FSDP communication volume per layer and improving the training throughput. EP is only available with the custom model implementation (`model.impl = "custom"` or `"auto"` for supported families).

`ep` defaults to `"auto"`, which resolves at startup to the largest valid EP degree up to 8. It loads the model config to read `num_experts`, then picks the biggest divisor of `num_experts` that also divides the FSDP island size (`world_size // dp_replicate`), is a multiple of `cp`, and is <= 8. The selected implementation must contain a routed layer after any `model.debug.num_layers` truncation. Dense-only selections use EP1. The pinned DeepEP backend supports automatic EP2, EP4 or EP8 and requires at least one compatible width. Set `ep` to an explicit integer to override:

```toml
[trainer.model]
impl = "custom"
ep = 8                     # explicit EP degree; must divide num_experts
ep_comm_backend = "torch"  # or "deepep"
```

`ep_comm_backend = "deepep"` uses DeepEP's custom dispatch/combine kernels for speed, with two extra knobs (`deepep_num_sms`, `deepep_token_chunk_size`) — tune on your hardware.

### Context Parallelism

Context parallelism (CP) divides a physical token row across GPUs. At a fixed GPU count, CP2 halves the number of independent rows the trainer processes concurrently. It can reduce activation memory for long sequences. Compare useful tokens per second on the same training batch when choosing a degree.

```toml
[trainer.model]
cp = 2
cp_style = "ulysses"
```

For dense Qwen3.5 text, use the HF backbone. For Qwen3.5 MoE, use the native model with `impl = "auto"` or `"custom"`. The trainer passes the full row's sequence boundaries to each layer. A DeltaNet layer exchanges recurrent state and the causal convolution's preceding tokens when a sequence continues across GPUs. Both operations reset at the start of an independent packed sequence. Full-attention layers redistribute heads, apply varlen causal attention to each original sequence and return the local token slice. RL and concatenated SFT use the same kernels.

The packed full-attention backend also supports Qwen3 and Qwen3-MoE, plus the HF Qwen2, Llama and Mistral text decoders. The CP degree must divide the number of query heads. Grouped-query attention repeats KV heads only as needed. Use shard-independent rotary frequencies. Qwen3-MoE custom FlashAttention supports sliding windows. Automatic model selection uses HF for eager attention, sliding-window SDPA, attention dropout or routed expert activations other than SiLU. HF sliding windows and attention dropout with CP require Ulysses. Positive dropout with FlashAttention requires FA2. CP defaults to one. [Kernel selection](attention.md)

For an exact continuation, resume historical native Qwen3-MoE runs on their original code if their configuration now selects HF, enables attention bias, or requests sliding windows. HF stores expert weights and optimizer slots under different parameter names. Its router computes logits in the model's compute dtype, which can change near-tied expert choices from native FP32 routing. Earlier native runs with `attention_bias = true` also lack the current output-projection bias, and earlier native sliding-window runs used full attention. For a new run with corrected semantics, use a compatible HF-format weight export and initialize fresh optimizer state.

### Activation Checkpointing and Offloading

By default, full activation checkpointing recomputes transformer blocks during backward. Activation offloading also moves saved activations to host memory. To reduce recomputation in a supported custom model, checkpoint selected submodules.

```toml
[trainer.model.ac]
mode = "selective"
targets = ["norm", "attn_proj"]  # see Reference for the full list per architecture
```

The offloader keeps up to five activations in flight by default. Lower `max_inflight_activations` to save GPU memory at the possible cost of less overlap. To turn off activation checkpointing entirely, pass `--trainer.model.ac None --trainer.model.ac-offloading None` to the RL launcher. Offloading depends on checkpointing, so leaving it enabled turns checkpointing back on. [Trainer config](../packages/proximax-configs/src/prime_rl/configs/trainer.py)

### Optimizer Offloading

Fixed runs offload optimizer state to host memory by default. Measure the effect on update time on your own host. Native Elastic requires optimizer CPU offload to be disabled.

```toml
[trainer.model]
optim_cpu_offload = true   # already the default
```

Mutually exclusive with `fsdp_cpu_offload`. Also incompatible with `trainer.max_concurrent_runs > 1` (multi-tenant training) — set `optim_cpu_offload = false` for multi-run. Muon doesn't support `fsdp_cpu_offload` but does support `optim_cpu_offload`.

### LM Head Chunking

The vanilla LM head materializes a `[batch * seq, vocab]` logits tensor on every step — a major memory tax when the vocabulary is large (often >100K). `fused_lm_head_token_chunk_size` swaps in a custom fused linear + logprob/entropy kernel that streams through `chunk_size` tokens at a time, avoiding the materialization. It defaults to `4096` for RL training (`1024` when `qwen3_5_stable_packing = true` leaves it unset, the only value that mode accepts):

```toml
[trainer.model]
fused_lm_head_token_chunk_size = 4096       # default
# fused_lm_head_token_chunk_size = "disabled"  # vanilla LM head
```

For ordinary text RL, the fused head projects only rows needed by the policy loss, token metrics, weighted cross-entropy or reference KL. The backbone still processes every prompt token. Nearly fully scored shards, full-token export, custom losses, multimodal batches and qualified stable packing use dense projections.

The head tiles the vocabulary in blocks of up to 8192 entries. A single FP32 logits tile at that width uses 128 MiB with 4096 tokens or 32 MiB with 1024 tokens. Total peak memory also includes intermediate tensors and gradients. RL supports both the head injected into Hugging Face models and the heads in the trainer’s native model implementations. SFT selects its own loss implementation.

## Memory-Tight Recipe

For a large MoE under memory pressure, use a smaller vocabulary-head chunk and limit in-flight activations. Adjust EP and CP for the available GPUs.

```toml
[trainer.model]
impl = "custom"
ep = 8
cp = 2
fused_lm_head_token_chunk_size = 1024

[trainer.model.ac]
freq = 1

[trainer.model.ac_offloading]
max_inflight_activations = 1
```

For an ordinary fixed RL run, the defaults already enable a 4,096-token fused head, compilation with `fullgraph = false`, full activation checkpointing, activation offloading and optimizer-state offloading. Change one setting at a time and compare peak memory and completed-update time on the same batch.

## SLURM

The `rl`, `sft`, and `inference` entrypoints all submit to SLURM when a `[slurm]` table is present — there's no separate entrypoint.

> Prepare the [training environment](../skills/install/SKILL.md) and any backend-specific extras before submitting. Each node must see the checkout, configs and run outputs at the same paths. The bundled scripts source the project’s `.env`, activate `UV_PROJECT_ENVIRONMENT` (default `.venv`) and run with dependency syncing disabled. Run-relative paths in child configs resolve from the directory where the job script was generated, including when that directory differs from the checkout. For a node-local environment, prepare it on every node and set `slurm.shared_fs = false` to check each node before starting the workers.

### Activation

A SLURM config is usually a thin overlay that adds `[slurm]` (and `[deployment]` for multi-node) on top of a base config. Configs are composed left-to-right via the `@` CLI syntax — see [Configuration § TOML Composition](configuration.md#toml-composition):

```toml
# my_slurm.toml
output_dir = "/shared/outputs/my-rl"

[slurm]
job_name = "my-rl-run"
```

Launch:

```bash
uv run --locked proximax @ base_rl.toml @ my_slurm.toml             # submits via sbatch
uv run --locked proximax @ base_rl.toml @ my_slurm.toml --dry-run   # writes the sbatch script + resolved config, exits
```

### `[deployment]` Block

`[deployment]` is a discriminated union picked by `type` — `single_node` or `multi_node` for RL/SFT, with an extra disaggregated variant for inference. RL multi-node:

```toml
[deployment]
type = "multi_node"
num_train_nodes = 2
num_infer_nodes = 1              # optional when inference.deployment defines the node topology
gpus_per_node = 8                # default
nodes_per_fsdp_group = 1         # optional — controls FSDP island size
```

SFT multi-node:

```toml
[deployment]
type = "multi_node"
num_nodes = 2
gpus_per_node = 8
```

### Examples

The [multi-node SFT example](../examples/multinode/sft.toml) requests two nodes for a Qwen MoE. The [historical RL example](../examples/multinode/rl.toml) illustrates a one-trainer-node, one-inference-node NCCL layout. Its legacy `math-env` declaration is rejected by this checkout. [Compatibility inventory](../configs/compatibility.json)

#### Fixed two-node Qwen3-30B-A3B RL

The [native reverse-text recipe](../configs/native/reverse_text_moe_slurm.toml) requests two eight-GPU nodes. One node trains with FSDP and EP8 using FlashAttention 2. The other runs two independent TP4 vLLM servers behind a router. Sampling goes through the router. The orchestrator sends weight update requests to both servers directly. The NCCL group contains one trainer sender and eight inference receivers.

Use a shared checkout and output directory. Prepare the [locked training environment](../skills/install/SKILL.md#native-training-environment), including the FlashAttention 2 extra. Install the pinned `vllm-router` executable from the lock's `disagg` extra on the serving node. Make the model weights available to both nodes, and allow traffic between the allocated nodes for routing, PyTorch rendezvous and NCCL. The trainer node also runs the orchestrator and its local rollout worker. Prepare the [locked chat runtime](../internal/chat_runtime/README.md) where that node can open it at its original absolute path, with the same main Python used to prepare it.

From the repository root on the submission host:

```bash
export PROXIMAX_SLURM_CHAT_ROOT=/absolute/owned/run-chat-runtime
export WANDB_MODE=offline
uv run --locked --no-sync proximax @ configs/native/reverse_text_moe_slurm.toml \
  --slurm.partition YOUR_GPU_PARTITION --output-dir /shared/outputs/reverse-text-moe --dry-run
```

Inspect the generated `rl.sbatch` and role configs. Submit that script with `sbatch --export=ALL /shared/outputs/reverse-text-moe/rl.sbatch` from the same shell. The bundled multi-node template uses `PROXIMAX_SLURM_CHAT_ROOT` to start the orchestrator through the prepared runtime with the configured main Python. Trainer and inference startup use the regular project environment. Use a fresh output directory for each run.

The preview establishes placement and config resolution. The recipe leaves optimizer state on the GPUs, so check trainer and inference peak memory on the selected hardware. Confirm that both servers join NCCL and that the trainer completes a finite update with a non-empty training batch. Check that `GET /weight_info` reports version 1 on both serving backends and observe a new rollout started after both adopted it. With three steps this recipe needs only one intermediate NCCL publication. A group with uniform rewards supplies no GRPO gradient and may be filtered before the trainer receives it.

For standalone multi-node vLLM, set `[deployment].type = "multi_node"` in an inference TOML. Each complete TP group on a host serves one endpoint. The job prints one router URL for clients. [Worked two-node example](inference.md#multi-replica)

### Custom Templates

For unusual partitions, module loads, or environment setup, supply your own Jinja2 template:

```bash
uv run --locked proximax @ my_config.toml --slurm.template-path path/to/my_template.sbatch.j2
```

The default templates live under [`src/prime_rl/templates/`](../src/prime_rl/templates/) — copy one as a starting point.

## Benchmarking

Choose the benchmark for the part of the pipeline you want to measure. The standalone trainer and SFT commands can write trainer throughput to JSON.

```bash
uv run --locked trainer @ train.toml --bench --bench.output-json trainer-bench.json
uv run --locked sft @ sft.toml --data.type fake --data.length variable --bench
```

To time rollouts on an existing endpoint, start inference normally and run the orchestrator in benchmark mode with its client pointed at that endpoint. Run these commands in separate shells.

```bash
uv run --locked inference @ infer.toml
uv run --locked orchestrator @ orch.toml --bench
```

`uv run --locked proximax @ rl.toml --bench` runs the two benchmarks together. The trainer consumes synthetic batches while the orchestrator drives the inference workers. For end-to-end production throughput, time completed optimizer updates on real training batches, including the cost of publishing weights. [Throughput measurement](../internal/THROUGHPUT.md)
