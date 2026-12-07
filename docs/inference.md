# Inference

Use vLLM (the default) to serve a policy on one host or across a fixed Slurm allocation. For a dense Qwen3.5 text policy, SGLang is also available in fixed RL and provider-managed elastic RL. Start with the launcher that will own your workers.

<a id="table-of-contents"></a>

| What you want to run | Where to start |
| --- | --- |
| A trainer and policy on one machine | Choose the [RL GPU split](scaling.md#rl-placement), then set [inference parallelism](#single-node). |
| A standalone vLLM endpoint | Preview the [inference config](#overview), then choose [one host](#single-node), [multiple hosts](#multi-node) or [separate prefill and decode workers](#prefilldecode-disaggregation). |
| A dense Qwen3.5 policy on SGLang | Configure the [serving runtime and publication](#using-sglang-for-rl). |
| An RL run that grows as a provider allocates resources | Use the [Elastic guide](elastic-execution.md). The provider supplies the worker roles and endpoints. |

## Overview

A standalone `inference` command reads the worker configuration directly. Save this as `infer.toml` and run `uv run --locked inference @ infer.toml --dry-run` in a prepared checkout. Remove `--dry-run` to start the server. A local preview validates the configuration and exits before loading weights.

```toml
[model]
name = "Qwen/Qwen3-4B-Instruct-2507"

[server]
host = "127.0.0.1"
port = 8000
```

In an **RL run TOML**, worker settings go under `[inference]`, for example `[inference.model]` and `[inference.parallel]`. The shared `[model].name` can supply the policy model to all roles. In a **standalone inference TOML**, drop the `inference.` prefix from worker tables. Multi-node and disaggregated standalone configs also need a `[slurm]` table. Previewing those configs renders the submission script so you can inspect the allocation and routing. [Deployment and Slurm setup](scaling.md#slurm)

### AllenAI Olmicro

Start a text-completion worker for any released size with the normal inference entry point. This example caps the context for a small task.

```bash
uv run --locked inference --model.name allenai/olmicro-275m-base --model.max-model-len 2048
```

Use `/v1/completions` for raw continuation. Standard `/v1/chat/completions` and held-out chat evaluations use Proximax's text-only fallback when the checkpoint has no chat template. It uses the tokenizer's role delimiters and stops at the end of the assistant turn or EOS. An explicit chat template takes precedence. The managed rollout endpoint also accepts token IDs. The default recurrent cache uses FP32, matching AllenAI's inference setting. The short-convolution state follows the model dtype. Olmicro requires the vLLM backend. [AllenAI inference settings](https://github.com/allenai/olmicro/blob/7bb974d2687be22a6d3b8f43d82e1c66dab600b9/docs/inference.md) · [Training and value functions](training.md#allenai-olmicro)

Use Proximax's managed weight publication for running workers. A checkpoint missing a projection or convolution shard fails adoption and leaves generation paused. A fixed worker needs a restart after a failed adoption. A recoverable Elastic transfer can resume once the worker loads the complete verified filesystem publication. [Elastic weight publication](elastic-execution.md)

## Single-Node

Tensor parallelism (`tp`) divides one model across GPUs. Data parallelism (`dp`) serves requests with multiple copies. For instance, on eight inference GPUs this RL worker configuration creates four two-GPU groups. Set the [deployment allocation](scaling.md#rl-placement) to supply all eight.

```toml
[inference.parallel]
tp = 2
dp = 4
```

Choose a TP size that fits the weights and leaves room for the KV cache at the desired context length. Then measure throughput and response time at the actual concurrency. The global RL limit is `orchestrator.max_inflight_rollouts`. Monitoring waiting requests and KV-cache pressure on each endpoint helps distinguish a busy replica from a shortage of incoming work. [KV cache offload](#kv-cache-offload)

A fixed single-node RL launch derives its default client URL from the worker's
effective bind address and port, including vLLM overrides and a configured TLS
key and certificate. Set `orchestrator.model.client.base_url` explicitly for a
proxy, a Unix socket frontend, a custom API mount or a headless worker. The
launcher reserves the worker's TCP port when it assigns local rendezvous ports.

## Multi-Node

### Multi-replica

The stock standalone Slurm launcher starts one vLLM server for each complete TP group on each node. For example, add these tables to the standalone `infer.toml` above to request two eight-GPU nodes. TP2 gives four servers per node and eight in total. Any GPUs left over after forming complete groups remain idle.

```toml
[slurm]
job_name = "policy-inference"

[deployment]
type = "multi_node"
num_nodes = 2
gpus_per_node = 8

[parallel]
tp = 2
```

Clients use the router URL printed by the job. The router on the first node distributes requests across the rank endpoints. Its listener defaults to port 8000. Individual workers listen at `deployment.backend_port` plus their local rank. [Router options](#router)

### Wide-EP

Fixed multi-node **RL** can spread a mixture-of-experts policy's experts over all the inference nodes in one replica. For two eight-GPU inference nodes at TP2, set `dp = 8` so that `tp × dp` covers all sixteen GPUs. Apply this fragment to a fixed Slurm RL run with a compatible MoE policy.

```toml
[deployment]
type = "multi_node"
num_train_nodes = 1
num_infer_nodes = 2
gpus_per_node = 8

[inference]
enable_expert_parallel = true

[inference.parallel]
tp = 2
dp = 8
```

In this example the RL template starts four TP2 server processes on each inference node. Their expert group spans both nodes. In the standalone multi-node template, enabling expert parallelism forms a separate group **within each node**. [RL Slurm template](../src/prime_rl/templates/multi_node_rl.sbatch.j2) · [Standalone template](../src/prime_rl/templates/inference.sbatch.j2)

<a id="pd-dissagregation"></a>

## Prefill/decode disaggregation

Separate prefill workers process prompts and pass their KV cache to decode workers, which generate the answers. Choose the node count of each group and how many replicas will handle each stage. These fragments use RL table names.

```toml
[inference.deployment]
type = "disaggregated"
prefill_nodes_per_replica = 2
decode_nodes_per_replica = 2
```

Sometimes, you may want to run multiple independent vLLM instances within the prefill and decode stages. You can do this by setting `inference.deployment.num_prefill_replicas` and `inference.deployment.num_decode_replicas` to the number of role replicas you want to run.

```toml
[inference.deployment]
type = "disaggregated"
prefill_nodes_per_replica = 2
num_prefill_replicas = 2
decode_nodes_per_replica = 2
num_decode_replicas = 1
```

Now each prefill replica spans 2 nodes and each decode replica spans 2 nodes. With 2 prefill replicas and 1 decode replica, one inference island spans 6 nodes.

For RL runs, the top-level deployment can multiply that whole inference island by setting `deployment.num_infer_replicas`. `deployment.num_infer_nodes` is inferred from the nested inference deployment when you omit it.

```toml
[deployment] # this is a top-level RL deployment, not inference.deployment!!
type = "multi_node"
num_train_nodes = 4

num_infer_replicas = 3
```

This will run 3 inference islands, each running on 6 nodes. The total inference deployment will span 18 nodes and start 3 separate router instances.


## Router

Multi-node and disaggregated deployments front their vLLM backends with a router, configured via a discriminated `[...deployment.router]` block (`type = "vllm-router" | "llm-d"`):

```toml
[inference.deployment.router]   # or [deployment.router] for the standalone inference entrypoint
type = "llm-d"                  # "vllm-router" (default) or "llm-d"
# llm-d-only knobs (all optional):
scorers = { "prefix-cache-scorer" = 3.0, "active-request-scorer" = 2.0 }   # base, applied to every profile
prefill_scorer_overrides = { "queue-scorer" = 2.0, "kv-cache-utilization-scorer" = 2.0 }  # merged onto the P/D prefill profile
decode_scorer_overrides = {}    # merged onto the P/D decode profile
non_cached_tokens = 16          # below this many non-cached prompt tokens, skip remote prefill (P/D)
```

- **`vllm-router`** (default) uses Prime Intellect’s fork. Set `policy` to choose the routing policy. [Router source](https://github.com/PrimeIntellect-ai/router)
- **`llm-d`** — the upstream [llm-d](https://llm-d.ai) Endpoint Picker (EPP) + Envoy proxy. Routing combines **prefix-cache affinity** (grouped rollouts reuse a cached prefix and skip prefill) with the **`active-request-scorer`** — an in-flight load balancer that spreads requests across ranks immediately, unlike the metrics-scraped `queue-scorer` / `kv-cache-utilization-scorer` / `load-aware-scorer` (which lag and concentrate bursts of same-prefix requests). The scorer weights follow the upstream llm-d P/D guide; tune via `scorers` (base) + `prefill_scorer_overrides` / `decode_scorer_overrides` (per-profile, P/D). Does not support `enable_return_routed_experts` (router replay).

Both routers can distribute ordinary requests or route prefill and decode separately.

### Routing policies

With `vllm-router`, the default `consistent_hash` policy sends requests with the same session header to the same backend. This can reuse the prefix across turns. The orchestrator fills in the following mapping by default.

```toml
[orchestrator.model.client.extra_headers_from_state]
X-Session-ID = "trajectory_id"
```

Set `policy = "round_robin"` in the `vllm-router` table to rotate among backends. Compare this with sticky routing if a few long trajectories concentrate work on one replica.

<a id="using-sglang-for-fixed-allocation-rl"></a>

## Using SGLang for RL

To use SGLang for dense Qwen3.5 text rollouts, set `inference.backend = "sglang"` in the RL config. This path supports BF16 weights, an FP32 LM head and full-weight NCCL updates. The trainer, policy renderer and orchestrator use the same entry points and weight-publication protocol as with vLLM. vLLM is the default backend.

```toml
[weight_broadcast]
type = "nccl"

[inference]
backend = "sglang"
enable_fp32_lm_head = true
```

Add these lines to an existing production RL config and start it with `uv run --locked proximax @ rl.toml`. Keep the experiment's usual model, context, rollout limits and trainer settings. Engine-specific options go in `inference.sglang` or `inference.vllm_extra`. Each SGLang endpoint serves one tensor-parallel group. The fixed RL launcher assigns a URL to each group, and each group receives its own range of NCCL ranks. With an elastic provider, the role-side runtime discovers placed replicas and routes requests after every rank has adopted the policy. Its file transport supports startup and recovery, and its live NCCL transport publishes updates. The standalone inference Slurm template requires vLLM. [Elastic setup](elastic-execution.md)

### Runtime and publication

The serving node needs a Proximax runtime and SGLang **0.5.23**. Set `PV_SGLANG_PYTHON` to its interpreter and make the same Proximax source and config package importable there. For NCCL publication, point the trainer’s `VLLM_NCCL_SO_PATH` and the worker’s `SGLANG_NCCL_SO_PATH` at the qualified NCCL 2.32.3 build. For an endpoint reachable across nodes, supply the same `VLLM_API_KEY` to the orchestrator and serving workers through the site's secret mechanism. The Proximax worker serves the configured address and calls the native SGLang engine directly on the same event loop.

On a loopback-only endpoint, `VLLM_API_KEY=EMPTY` or `PV_SGL_API_KEY=EMPTY` means no key. The launcher removes that value from the worker environment, so the orchestrator's headerless admin and rollout clients are accepted. A non-loopback serving address still requires a real key.

The rollout endpoint, `/inference/v1/generate`, takes the renderer's token IDs. It returns sampled token IDs and a weight-version span identifying which policy produced each action. Request `logprobs` to receive the action probabilities in log space. `GET /weight_info` reports the committed version, the publication state and the effective `capabilities.kv_on_update`. A healthy worker can return 200 from `GET /health` while a publication is in progress. Restart a replica that enters the `failed` state from a certified checkpoint.

### What happens to an in-flight rollout?

Fixed and Elastic SGLang workers default to `keep`. At a weight update, a running rollout can continue with its existing attention and recurrent state. A token already computed but still queued for delivery keeps its producing version. A request already dispatched to SGLang keeps its prefix-cache namespace, even if its first prefill is still waiting. Requests dispatched after publication use a new namespace. The engine can still recompute an active prefix under memory pressure.

This distinction matters when you score the same action twice. Its recorded behavior log probability describes the draw that actually happened. Recomputing the entire prefix from scratch at the recorded checkpoint can give a different probability. To rebuild active prefixes under the new weights, select `retract` explicitly. Older SGLang recipes that omitted this setting used retraction. Use the pinned source and resolved config to reproduce those runs.

```toml
[inference.sglang]
kv_on_update = "retract"
```

Use `[sglang]` in a standalone inference config. The setting applies to fixed NCCL and to Elastic NCCL and filesystem publications. In both modes, prompt scoring that crosses a publication returns a retryable HTTP 503. [Request seeds and prompt scoring](#request-seeds-and-prompt-scoring)

### Size each replica

With `inference.model.max_model_len` set to 131,072 tokens or more, the default is 64 running requests **per replica**. Shorter or unspecified contexts use 256. Both use 8,192-token prefill chunks. The run's batch size, group size and orchestrator-wide `max_inflight_rollouts` are separate settings.

Each replica serves waiting prefills in queue order by default (`fcfs`). To favor requests whose prompt has a longer cached prefix, set `schedule_policy = "lpm"` under `[inference.sglang]` and leave prefix caching enabled. When more than 128 requests are waiting on that replica, SGLang 0.5.23 skips prefix sorting and keeps the existing queue order. Both scheduling policies respect the configured `kv_on_update` mode.

At a 262,144-token serving context and a cap of 64 requests or fewer, the worker selects the following ratios on full H200s. The ratio is the memory for recurrent state divided by the memory for the full KV cache. The worker identifies the dense Qwen model from its checkpoint configuration, so a trained checkpoint can use the same settings as its base model.

| Model | Tensor parallelism per replica | `mamba_full_memory_ratio` |
| --- | --- | --- |
| Qwen3.5-4B | TP1 | 0.10 |
| Qwen3.8-27B | TP2 | 0.18 |

Other layouts retain SGLang's model-specific ratio. Set `max_running_requests`, `chunked_prefill_size` or `mamba_full_memory_ratio` under `[inference.sglang]` to override a default. Choose TP and GPU allocation for the workload. [Pipeline sizing guide](../internal/pipeline_sizing/README.md)

### Distillation and evaluation

For on-policy self-distillation (OPSD), the live policy scores the sampled actions in their demonstration context. For on-policy distillation (OPD), configure an independent teacher that can return prompt-token log probabilities. The SGLang worker serves a dense text policy through the renderer token API. Runtime LoRA, direct chat completions, streaming and routed-expert output require a different serving setup.

When the teacher and learner use the same served model name, give the teacher a separate listener. Proximax checks known policy addresses as workers join and accounts for local wildcard binds and equivalent HTTP paths. For a local IPv6 wildcard, vLLM follows the kernel’s dual-stack setting and SGLang accepts IPv6 only. Stock single-node Slurm checks IPv6 overlap at submission and IPv4 overlap for that vLLM bind on the compute node at startup. On stock multi-node Slurm, the orchestrator resolves allocated worker, router, and llm-d decode sidecar hostnames at startup so it can recognize their numeric addresses during frozen sampling and scoring. For a remote vLLM IPv6 wildcard it checks both possible address families. If your deployment uses other DNS aliases or a reverse proxy, configure its routes so that teacher requests can reach only the frozen service.

Policy evaluation on a managed SGLang endpoint uses the same renderer token client as training. Each evaluation environment keeps its sampling settings. Omitting the completion limit lets the engine generate until EOS or its available context and KV budget. A tensor-parallel group must fit on one serving node and satisfy the model’s native sharding constraints, including attention-head divisibility.

### Request seeds and prompt scoring

`inference.seed` initializes the engine. Set `sampling_params.seed` for an individual draw. Omission, `null` and signed `-1` request a fresh draw. Other signed or unsigned 64-bit integers select their bit pattern, including unsigned `18446744073709551615`. Record the actual tokens, action log probabilities and policy versions for replay. Changes in batching or prefix-cache state can move probabilities enough to change a sampled token.

The native workers use a minimum temperature of `0.01` for positive requests.
On a verified route, training uses that effective temperature for the action
likelihood and keeps the requested value on the trace. Zero requests greedy
decoding. For a separately launched worker, declare its direct HTTP or HTTPS
listener, for example `orchestrator --native-policy-urls https://infer:8443/v1`.

For fixed local runs, an explicit policy client URL is preserved, including
the hostname used to verify a TLS certificate. The orchestrator resolves
configured client hostnames on the listener's scheme and port at startup.
It applies the floor when every destination belongs to the native listener.
If a hostname can reach both the native worker and another service, or the
worker's bind hostname has several possible addresses, training stops on an
ambiguous sampled policy action with a temperature between zero and `0.01`.
Use a dedicated address for the worker and its client, or
request at least `0.01`. For example, `localhost` may resolve to both IPv4
and IPv6 when the native listener accepts IPv4 alone. A fixed SGLang worker
uses Uvicorn, which binds each available local address of the configured
hostname. On a dual-stack host, an explicit `localhost` SGLang bind owns
both `127.0.0.1` and `::1` for policy sampling and frozen-teacher checks.
Use a loopback address to reach a wildcard listener. A successful subfloor
request to an unspecified address such as `0.0.0.0` is ambiguous.

On fixed multi-node Slurm, the stock launcher identifies its own routes when
the nodes share the prepared environment and the router and worker wiring is
known. A sourced project `.env`, node-local environments or custom backend
wiring can change the destination. Those routes keep their requested
temperatures. When a custom route leads to a native worker, use at least
`0.01` for stochastic training.

Request `prompt_logprobs` on `/inference/v1/generate` to score the supplied token IDs. The first row is null. Each subsequent row includes the submitted token, even when it falls outside the requested top candidates. Prompt scores use the raw model distribution. With positive temperature, action scores use the sampled distribution after filtering. Greedy actions carry their raw score. A prompt that spans a weight update is retried on a single policy version. For filtered sampling, compare log probabilities using the same backend, filters and temperature. [Reference scoring](algorithms.md#reference-scoring)

### Comparing serving configurations

Keep the checkpoint, prompt set, generation budgets, sampling settings, tensor-parallel layout and concurrency fixed. Record output tokens, completed requests, wall time, engine queue depth and losses to preemption. For a changing policy, include weight publication and the completion of requests that span an update. Compare recorded behavior probabilities and version spans when testing cache retention or switching backends. [Throughput diagnosis](../internal/THROUGHPUT.md)

## Advanced Configuration

### Compressing the KV cache

KV compression changes the serving budget and can change action probabilities. Measure request capacity, end-to-end throughput and the difference from trainer log probabilities at a fixed checkpoint.

### KV Cache Offload

Use host memory for cached keys and values when the GPU cache limits concurrency. All three options require a CPU tier and enable prefix caching. Choose one of the following configurations.

#### Use host RAM on one vLLM instance

The native `OffloadingConnector` manages a local pool. Here vLLM divides 128 GB of host RAM among the instance’s workers.

```toml
[inference.kv_cache_offload]
type = "native"

[inference.kv_cache_offload.cpu]
num_bytes = 128_000_000_000
```

#### Add a disk tier behind host RAM

The native `TieringOffloadingSpec` uses CPU memory as the primary tier and a filesystem directory as the secondary tier. The filesystem bounds the disk capacity.

```toml
[inference.kv_cache_offload]
type = "native"

[inference.kv_cache_offload.cpu]
num_bytes = 128_000_000_000

[inference.kv_cache_offload.disk]
path = "/scratch/kv"
```

#### Share cache across Slurm nodes

On an RDMA-capable fabric, Mooncake can serve cached prefixes across replicas. A master and metadata server run on the head inference node. Each node’s client contributes the specified RAM to the shared pool, plus local disk if configured. The lookup uses model, parallel rank and content hash. [Mooncake](https://github.com/kvcache-ai/Mooncake)

```toml
[inference.kv_cache_offload]
type = "mooncake"

[inference.kv_cache_offload.cpu]
num_bytes = 128_000_000_000

[inference.kv_cache_offload.disk]
path = "/scratch/kv"
```

### Optimized P/D disaggregation deployment

On standalone disaggregated Slurm jobs, a staged `$OUTPUT_DIR/nvshmem/lib` is added to the job’s library search path after any inherited directories. The bundled Slurm templates default to `deepep_low_latency` for decode and `deepep_high_throughput` for prefill. Set `decode_vllm_overrides.all2all_backend` or `prefill_vllm_overrides.all2all_backend` under `inference.deployment` to select a different supported backend for either role.

The stock templates use NIXL for KV transfer. Verify prefill-to-decode transfer with the installed NIXL and UCX libraries. [Disaggregated inference](advanced.md#disaggregated-prefilldecode-inference)

Set environment variables for each stage in its own table.

```toml
[inference.deployment]
type = "disaggregated"

prefill_env_vars = {"VLLM_ENABLE_MOE_DP_CHUNK"="0", "VLLM_DEEP_GEMM_WARMUP"="skip"}
decode_env_vars = {"VLLM_DEEP_GEMM_WARMUP"="skip"}
```

These are role-specific and layer on top of [`env_vars`](configuration.md#environment-variables) shared by all inference processes regardless of role.

Disaggregated Slurm workers select NIXL interfaces on the compute node. Set `UCX_NET_DEVICES` or `GLOO_SOCKET_IFNAME` in the role environment, shared inference environment, or the checkout’s `.env`, in decreasing order of precedence. With no explicit selection, each node discovers its active InfiniBand or RoCE ports and the interface owning its rendezvous address.

### Other vLLM features

Use the named inference fields for supported settings such as `enable_dbo` and `enable_eplb`. Additional vLLM engine arguments go in `inference.vllm_extra`.

```toml
[inference.vllm_extra]
headless = true
```

Proximax enables FP32 for the output head and supported MoE routers by default.
Entries in `inference.vllm_extra.additional_config` override individual worker
settings. For example, `fp32_router_logits = false` disables that router setting
and preserves the configured output-head precision.

### Router Replay

On a supported MoE trainer, router replay makes the trainer reuse the expert choices that vLLM recorded for the sampled tokens. Enable it in the RL trainer config. The launcher also enables routed-expert return on its managed inference workers.

```toml
[trainer]
enable_router_replay = true
```

Expert choices add data to each rollout response. Measure response transfer time and rollout throughput with your model and sequence lengths. The fixed RL configuration rejects router replay with KV cache offload or the llm-d router. [RL configuration checks](../packages/proximax-configs/src/prime_rl/configs/rl.py)
