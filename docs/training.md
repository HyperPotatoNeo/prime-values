# Training

For a first RL run, use the two-GPU [reverse-text example](#launch). Check the resolved config before launch and the trainer's first completed update afterward. For supervised training on an existing dataset, start with [the SFT trainer](#sft-trainer). To continue an interrupted run, use the [checkpoint guide](#resuming-a-run).

[Scaling](scaling.md) covers deployment and parallelism. [Algorithms](algorithms.md) explains the training signal. [Value functions](value-functions.md) covers the optional critic. Agents can use the [launch](../skills/training/start-run/SKILL.md) and [monitoring](../skills/training/monitor-run/SKILL.md) runbooks.

<a id="table-of-contents"></a>

| While working on a run | Go to |
| --- | --- |
| Choose the command and model settings | [Entrypoints](#entrypoints) · [RL trainer](#rl-trainer) · [SFT trainer](#sft-trainer) |
| Check the loss, reward or progress | [RL metrics](#important-metrics) · [SFT metrics](#important-metrics-1) · [Log files](#log-files) |
| Resume training or serve saved weights | [Checkpointing](#checkpointing) · [Serving checkpoints](#serving-checkpoints) |

## Entrypoints

| Command | Purpose | Notes |
|---|---|---|
| `uv run --locked proximax` | Wraps the trainer, orchestrator, and inference server in one launch from a merged TOML. | The default for any RL run. Runs locally for single-node experiments; submits to SLURM for single- or multi-node when `[slurm]` is set (see [Scaling § SLURM](scaling.md#slurm)). |
| `uv run sft` | Supervised fine-tuning on a HF dataset. | Launches torchrun internally; never call torchrun directly. |
| `uv run --locked inference` | Standalone policy serving with vLLM by default. | The managed server adds the routes for policy publication. Check the backend guide for supported SGLang configurations. [Inference](inference.md) |
| `uv run trainer` | Standalone trainer process group. | Use only when launching the trainer separately from the orchestrator (e.g. multi-node RL without the `rl` wrapper). |
| `uv run orchestrator` | Standalone orchestrator process. | Pair with a separately-launched trainer + inference. |
| `uv run value-trainer` / `uv run value-evaluator` | Standalone value-plane roles. | Dedicated evaluation can be debugged directly. Trainer-placed evaluation must use `uv run --locked proximax`, which owns its serve-only shutdown. |

## RL Trainer

### Launch

The native example trains Qwen3-4B on reverse-text for up to three updates. One GPU serves the policy and one trains it. Run this preview from the component directory.

```bash
uv run --locked proximax @ configs/native/reverse_text_policy.toml --dry-run
```

The example requests eight answers per prompt, counts eight rollouts toward a batch and allows eight in flight. These are separate controls. Even when eight rollouts fill a batch, post-batch filtering can reduce how many reach the trainer.

For a live run, prepare the chat runtime and use the launch function in the [fixed local instructions](../configs/native/README.md#fixed-local-launch). Watch `logs/orchestrator.log` for a step line with reward and trainable counts. Then look for a step line with finite loss in `logs/trainer.log`, which confirms the optimizer update. A preview only resolves configuration.

### AllenAI Olmicro

Proximax loads the Hugging Face checkpoints for all five Olmicro base sizes (275M, 450M, 810M, 1.4B and 2.7B) through `model.impl = "auto"` or `"custom"`. The native trainer uses the locked Flash Linear Attention convolution and Gated DeltaNet kernels on CUDA. FlashAttention handles full-attention layers when selected. Packing resets all three operations at each example boundary. Keep context parallelism at one. [AllenAI collection](https://huggingface.co/collections/allenai/olmicro) · [Native example](../configs/native/README.md#allenai-olmicro)

AllenAI publishes text-completion models without a chat template. For text-only RL and SFT, Proximax supplies a role-delimited prompt convention using the tokenizer's `<|im_start|>` and `<|im_end|>` tokens. The RL overlay sets the renderer under `[orchestrator.renderer]`. For supervised chat data, use the same renderer at the top level of the SFT config.

```toml
[renderer]
name = "custom"
import_path = "prime_rl.utils.olmicro_renderer.OlmicroRenderer"
```

The renderer trains the final assistant stop once. Enabling SFT loss on user or system turns adds their message text to the targets. To reproduce the training prompt exactly in policy evaluations, set `use_train_client = true` on the evaluation environment. For on-policy self-distillation, repeat the renderer settings under `[orchestrator.algo.renderer]` so the reference scorer replays the same prompt. [Serving Olmicro](inference.md#allenai-olmicro)

### Useful Knobs

A condensed view of the knobs you'll most often tune. For trainer-side parallelism, sampling, optimizer, and loss knobs see [Scaling](scaling.md) and [Algorithms](algorithms.md).

**Data and algorithm:**

| Knob | What it does |
|---|---|
| `orchestrator.batch_size` | Rollouts counted toward a batch before post-batch filtering. With a batch size and group size of eight, one complete group fills the batch. |
| `orchestrator.group_size` | Rollouts generated per task. |
| `orchestrator.max_inflight_rollouts` | Maximum number of rollouts in progress at once. |
| `orchestrator.max_off_policy_steps` | Maximum pending policy publications a live-policy training request can span (default 8). When a request exceeds the limit, the dispatcher cancels outstanding members of its group. Check cancellations and trainer mismatch when tuning. |
| `[orchestrator.algo]` | Training algorithm — its `type` names it (`grpo` default, `max_rl`, `duel_rl`, `opd`, `opsd`, `sft`, `echo`). See [Algorithms](#algorithms). |
| `[[orchestrator.train.env]]` | Training environments. List multiple tables for multi-env training; weight them via `ratio`. See [Configuration § Environments](configuration.md#environments-orchestratortrainenv). |
| `[[orchestrator.eval.env]]` + `orchestrator.eval.interval` | Eval environments and cadence (default every 100 steps). |

**Monitoring:**

| Knob | What it does |
|---|---|
| `log.level` | Process log level for trainer + orchestrator (`info` default; falls back to `$PRIME_LOG_LEVEL`). Set per-process via `trainer.log.level` / `orchestrator.log.level`, or globally on the `rl` entrypoint to propagate to both. |
| `orchestrator.log.vf_level` | Env-worker / [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) log level (`info` default; `debug` is noisy but useful for env debugging). |
| `--wandb` (+ `--wandb.project`, `--wandb.name`) | Enable Weights & Biases logging. See [Weights & Biases](#weights--biases). |
| `--orchestrator.prime-monitor` | Stream metrics to the Prime Intellect platform (Prime Lab). See [Platform monitoring](#platform-monitoring). |

**Run management:**

| Knob | What it does |
|---|---|
| `--clean-output-dir` | Wipe `<output_dir>` before starting. Useful when re-running an experiment with the same name during iteration. |
| `--output-dir outputs/<name>` | Per-run output directory. Always set this when running more than one experiment in parallel. |
| `--max-steps N` | Stop after `N` trainer steps. Overrides the config value. |
| `--dry-run` | Validate the config and write per-process JSON under the printed preview directory. A new or empty output directory receives the preview directly. An occupied directory gets a separate sibling preview. |

### Packed rank files

The filesystem packer writes `rollouts/step_N/rank_R.bin`. Trainers and replay tools should use
`prime_rl.transport.filesystem.decode_rank_file(data)` to read both historical files and the compact
`seq_env_v1` rows, which store one environment name per sequence. Update readers before starting
an updated packer. Older readers reject compact rows.

For rollback, stop the packer and trainers. In the run's working copy, convert every pending rank
file from the resume step onward before restarting the old versions. Decode each file with
`decode_rank_file` and atomically replace it with `msgspec.msgpack.encode(batches)`. Archived
checksums refer to the bytes in the original file.

### Shared training prefixes

Fresh RL trainers use ordinary packing. To try sharing a common backbone prefix between two training records, set `trainer.data.binary_prefix = "auto"` in a combined launch or `data.binary_prefix = "auto"` in a standalone trainer. Each record keeps its labels, behavior scores and signed credit. Automatic prefix reuse has narrower requirements than stable Qwen packing. Reuse enrolls eligible eager Qwen3.5-4B policy trainers on H200 with stable packing, context-parallel size one and a 131,072-token context. It measures the first ordinary update and uses a shared schedule only when every data rank accepts its workload and memory cost. Omit the setting on resume to inherit the checkpoint's choice, or set it to `"off"` to force ordinary packing. [Enrollment conditions](../src/prime_rl/trainer/rl/auto_prefix.py)

Compare total update time across first use and steady state on representative batches. Record peak reserved memory on each rank before increasing the physical pack limit.

### Chunked policy head precision

On CUDA, the chunked RL head projects BF16 or FP16 activations and vocabulary weights directly to FP32 logits. The backward pass recomputes logits at the same precision. In a combined RL launch the trainer follows the launch-level vLLM head setting. For separately configured decode workers that write BF16 logits, set `trainer.model.lm_head_fp32_logits = false`. An explicit trainer setting takes precedence.

The gradient matrix multiplies also use BF16 or FP16 operands. By default each hidden-state and vocabulary-weight gradient accumulates across tiles in FP32 and rounds once to its input dtype. Set `trainer.model.lm_head_fp32_grad_accumulation = false` to accumulate in the input dtype. This knob controls accumulation within one head backward pass. FSDP reduction and optimizer precision use their own settings.

Fresh single-run training uses `trainer.model.lm_head_stats_backend = "auto"`. On H200, the chunked policy head uses a Triton backward kernel for eligible BF16 projections with FP32 logits and gradient accumulation. It operates on complete tiles of 1,024 or 4,096 rows and 8,192 vocabulary entries. PyTorch handles the forward pass, partial tiles and deterministic execution. Set the backend to `"torch"` to force PyTorch throughout.

When a sampled token is nearly certain, adding its tiny competitors to the leading probability can round their contribution away in FP32. The chunked head sums the competitors separately and uses that sum for the log probability and its gradient. For example, a logit gap of 20 between two tokens gives the winner a log probability of about −2.06 × 10⁻⁹. The winner still receives a small signed gradient. Both the PyTorch and eligible Triton paths apply the correction automatically.

With score centering, the trainer also scores the sampler’s candidate tokens. The head combines gradient contributions for repeated token IDs and tracks probability mass outside the selected set. This adds one reduction per vocabulary tile when candidates are present. [Score centering](algorithms.md#score-centering-and-sampler-replay)

To check the policy head, compare target log probabilities and gradient signs against an FP64 reference, including actions whose probabilities approach one.

Include first-use compilation time when comparing backends. Restored checkpoints inherit their saved backend. A checkpoint without a recorded choice and a multi-run adapter service both use PyTorch.

### Algorithms

The RL entrypoint supports several training algorithms, switched via `[orchestrator.algo]`'s `type` (see [Algorithms](algorithms.md#the-algorithm-abstraction) for the full reference, model references, and per-algorithm customization):

| `algo.type` | Frozen model | Use case |
|---|---|---|
| `grpo` (default) | None | Standard group-relative RL |
| `max_rl` | None | [MaxRL](https://arxiv.org/abs/2602.02710): GRPO with mean-normalized advantages (maximum-likelihood RL) |
| `opd` | An independent teacher that [scores the supplied token IDs](inference.md#request-seeds-and-prompt-scoring) | [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/): the policy generates rollouts, the trainer minimizes per-token reverse KL to a reference model |
| `duel_rl` | Task-dependent judge | One policy plays multiple roles and learns from their resolved verdicts. [Duel RL](duel-rl.md) |
| `sft` | Frozen generation endpoint with a compatible tokenizer | Hard-distill: a frozen model generates rollouts, the policy trains on its tokens |
| `opsd` | None — the live policy is its own reference (no deployment) | [SDFT](https://arxiv.org/abs/2601.19897): the model is its own reference conditioned on expert demonstrations |
| `echo` | None | GRPO plus cross-entropy on env-observation tokens |

A new algorithm is a named class in code, not a config — see [Algorithms § Authoring an Algorithm](algorithms.md#authoring-an-algorithm).

Frozen models are declared inline on the algorithm, named where the model is used — `[orchestrator.algo.teacher]` for `opd` (the frozen model scored against), `[orchestrator.algo.sampling.source]` for `sft` (the model it samples from) — each with `name` + `base_url`. `opsd` declares no frozen model: it self-distills against the live policy. The `rl` entrypoint only manages policy inference — start frozen-model servers yourself and point `base_url` at them:

```bash
CUDA_VISIBLE_DEVICES=1 uv run inference \
  --model.name <frozen-model> --server.port 8001
```

The standalone `uv run sft` entrypoint is the more traditional SFT path — pure dataset-based, no orchestrator. Use the `sft` algorithm only when you want a frozen model to generate the supervision on the fly.

### Important Metrics

The orchestrator console summarizes each shipment. Its reward and truncation use clean arrivals. Its error rate uses all arrivals. The trainer has its own step counter and logs loss and entropy after an optimizer update. For detailed series, use the run's configured monitor. [Arrival windows](#arrival-windows-and-excluded-trajectories)

| What to check | Metric | Population |
| --- | --- | --- |
| Training reward | `train/agg/all/reward/mean` | Every training arrival in the window. Replace `all` with `effective` for arrivals that passed error and filter checks. |
| Length and truncation | `train/agg/effective/num_output_tokens/mean`, `train/agg/effective/is_truncated/mean` | Clean arrivals. Use the environment name in place of `agg` to isolate one task. |
| Errors and filtering | `train/agg/all/has_error/mean`, `train/agg/all/is_filtered/mean` | All arrivals, including the affected episodes. |
| Evaluation | `eval/<env>/effective/avg@<group_size>`, `eval/<env>/effective/pass@<k>` | Non-errored evaluation rollouts. Pass rates require binary rewards. |
| Policy drift | `mismatch_kl/all/mean`, `mismatch_kl/all/max` | Sampled RL and reference-KL tokens. Compare with policy age and watch the tails. |
| Update stability | `entropy/all/mean`, `optim/grad_norm` | Policy entropy on trainable tokens and the trainer's gradient norm when available. |

Under Elastic, `loss/update_objective` reports the globally scaled update loss. The console's `Loss` field uses `loss/mean`, the historical microbatch summary. Use the same statistic when comparing runs. [Trainer metrics](../src/prime_rl/trainer/rl/train.py)

To see which tokens survive the trust-region gate, compare `all` (every eligible token in the component) with `accepted` (those that pass). Both `importance_ratio/{all,accepted}` and `log_importance_ratio/{all,accepted}` report `count`, `mean`, `min` and `max`. The `/above_5/mean`, `/above_10/mean`, `/above_100/mean` and `/above_10000/mean` series give the globally token-weighted fractions above those ratios. Reference-KL diagnostics start with `ref_kl/`.

Ratio and mismatch diagnostics saturate at `1e30`; this does not cap the policy
objective. Inspect ratio `/saturated/mean`, `/nonfinite/mean`, raw log ratios,
`loss_mismatch_kl/{all,accepted}/saturated/mean`, and
`mismatch_kl/all/saturated/mean` alongside their averages. Empty populations
have count zero and undefined statistics. New importance diagnostics use
streaming summaries, without per-token gathering or median/std estimates.

Entropy and mismatch statistics use globally token-weighted means, sample
standard deviations (Bessel correction), and extrema. They are accumulated as
GPU summaries; entropy/mismatch medians are not collected. Scalar, per-sample
and custom metric streams retain their existing median statistics. Frozen CE and padding observations excluded by the mismatch mask cannot
introduce nonfinite mismatch values; included
NaNs remain visible. A step without policy-sampled mismatch observations omits
those keys. Scalar metric copies and other trainer paths can still synchronize;
this collection method does not imply a full-step throughput improvement.

**Performance** (trainer + orchestrator step independently):

| Source | Metric | Reading |
|---|---|---|
| trainer | `time/wait_for_batch` | Includes input arrival, packing and waiting for rank files. Compare manifest arrival with `time/load_data` and `time/forward_backward`. |
| orchestrator | `time/wait_for_policy` | Time accumulated when the dispatcher reopens after waiting for a newer policy. Check requests still running and weight adoption. |

Use matched trainer and serving windows when deciding whether to move GPUs. [Throughput diagnosis](../internal/THROUGHPUT.md#measure-the-pipeline-before-moving-gpus)

## SFT Trainer

`uv run sft` runs supervised fine-tuning from a HF dataset. It shares model loaders, FSDP setup, checkpointing, and the chat-template plumbing with the RL trainer, so a typical workflow is _SFT → RL → SFT → …_ without any reformatting.

### Dataset Format

The SFT loader accepts either a `messages` column or both `prompt` and `completion`. If a row has both layouts, `messages` takes precedence. In a split row, plain prompt text gets the user role and plain completion text gets the assistant role. Lists of chat messages keep their existing roles.

The role mask selects the supervision in both layouts. By default only assistant turns train, including earlier assistant turns inside a multi-turn prompt. Set `data.loss_mask.user`, `data.loss_mask.system` or `data.loss_mask.tool` to include those roles. [SFT loader](../src/prime_rl/trainer/sft/data.py) · [Role defaults](../packages/proximax-configs/src/prime_rl/configs/sft.py)

For tool-use SFT, supply `tools` in OpenAI function-calling format or `tool_defs` in Verifiers format. Either column can contain a list of dictionaries or a JSON string encoding that list. The tokenizer's chat-template path forwards row-level `chat_template_kwargs`. A configured renderer uses its own template behavior and warns once when a row supplies those options.

Without a renderer, the loader tokenizes the conversation incrementally. Each new turn must preserve the token IDs of earlier turns. A template that strips past thinking can violate this condition. The loader logs the mismatch and skips the example. Two common ways to preserve these examples are

- **Enable the renderer** (set a typed `[renderer]` config, e.g. `name = "qwen3"`, recommended; defaults to `"auto"` for RL). The [`renderers`](algorithms.md#renderers) package owns tokenization end-to-end and is robust to position-dependent templates. Hand-coded renderers ship for Qwen3, Qwen3.5, GLM-5, GLM-4.5, Kimi K2/K2.5, MiniMax M2, DeepSeek V3, Nemotron 3, GPT-OSS. Not supported for VLMs.
- **Patched chat template.** Prime Intellect’s `PrimeIntellect/Qwen3-0.6B` checkpoint ships a template that preserves thinking. You can also supply your own. [Reverse-text SFT example](../examples/reverse_text/sft.toml)

See [Algorithms § Multi-Turn Trajectories](algorithms.md#multi-turn-trajectories) for the full picture.

### Launch

The minimal SFT run trains `Qwen3-0.6B` on the `reverse-text` SFT dataset:

```bash
uv run sft @ examples/reverse_text/sft.toml --wandb
```

Multi-GPU and multi-node use torchrun under the hood (the `sft` entrypoint manages this for you — see [Scaling § SFT and Torchrun](scaling.md#sft-and-torchrun) for non-default layouts; multi-node SFT goes through [SLURM](scaling.md#slurm)).

### SFT-Specific Knobs

| Knob | What it controls |
|---|---|
| `data.name` | HF dataset name or local path |
| `data.batch_size` | Global batch in units of `data.seq_len`. Packing and masking determine the number of examples and supervised tokens per optimizer step. |
| `data.seq_len` | Per-sample sequence length |
| `data.loss_mask.*` | Which roles contribute to loss (system / user / assistant / tool). |
| `val.interval` | Run validation every N steps; `val.data` mirrors `data` |

The attention implementation determines how SFT can batch independent documents. With variable-length attention, `data.pack_function = "cat"` fills a fixed token budget and can truncate the final document in a training row. Eager attention, SDPA, and backbones that require one sequence use separate right-padded rows. Each document has a `seq_len` context window. Earlier versions could extend a single document to `seq_len × micro_batch_size` on some paths. Padding has zero loss. Short examples on eager attention or SDPA can now contribute fewer targets per update; the throughput metric includes physical padding. The stacked option buckets documents by length.

For weighted mixes of multiple subsets or splits, fresh runs use `data.seed` to interleave sources and `data.seed + epoch` to shuffle rows. With `data.stopping_strategy = "all_exhausted"`, a zero probability disables that source. The loader reads every source with positive probability until each one has been exhausted. New cursors save the effective interleave seed. Older stack cursors identify the convention through their stored bucket format. To resume an older `cat` cursor with a nonzero shuffle seed, set `data.interleave_seed` to the value used for the original mix. For older cursors, the writer may have used either zero or `data.seed`. Check the original training configuration and source. This override leaves epoch shuffling on its original seed.

Validation uses evaluation mode and counts every supervised target within the per-document window, including partially filled batches and uneven rank tails. `val/tokens` gives the denominator for `val/loss`. This can change validation loss relative to older runs that dropped tails. With compilation enabled, the first validation of a new shape may compile an evaluation graph. A globally empty or nonfinite training loss stops the step before the optimizer can modify the weights.

`uv run sft --bench` uses synthetic data by default. Selecting a real SFT dataset explicitly benchmarks that dataset. For `uv run trainer --data.fake --bench`, an omitted synthetic batch size uses two rows or one per data-parallel rank, whichever is larger. An explicit global size must divide evenly across those ranks. Top-level `rl --bench` benchmarks rollouts and the synthetic trainer independently. When the rollout count is implicit, the trainer rounds its default count down to a whole number of rows per data rank, with at least one per rank. Seven data ranks benchmark 126 synthetic rows per update alongside the default 128-rollout batch. An explicit `orchestrator.batch_size` sets the trainer size unless `trainer.data.fake.batch_size` is supplied.

### Important Metrics

Pulled from the console log and mirrored to W&B.

**Progress and loss:**

- `loss/mean` tracks the current training batch. Compare it with held-out `val/loss` over several updates.
- `val/loss` — validation loss when `[val]` is set, logged every `val.interval` steps.
- `progress/epoch` — the dataset epoch on the reporting rank.
- `progress/num_samples` — cumulative raw dataset entries visited across data-parallel ranks, including filtered entries.
- `progress/num_tokens` — cumulative configured token slots, including masked prompt positions and padding.
- `progress/<subset>/ratio_{samples,tokens}` — when training on multiple HF subsets/splits, the realized mixing ratio.

**Stability and optimization:**

- `optim/grad_norm` shows the size of the update gradient. Inspect an abrupt change alongside the loss and learning rate.
- `optim/lr` records the current learning rate. `optim/zero_grad_ratio` counts zero gradient elements among trainable parameters, including parameters that received no gradient this update. Inactive MoE experts can raise this fraction.
- For MoE: `max_vio/mean` (load-balancing violation), `routing_confidence/mean` — both are logged when non-zero.

**Performance:**

| Metric | Reading |
|---|---|
| `perf/throughput`, `perf/throughput_per_gpu` | tokens/s overall and per GPU |
| `perf/mfu` | MFU |
| `perf/peak_memory` | peak GPU memory (GiB) |
| `time/step`, `time/forward_backward`, `time/save_ckpt` | step breakdown |

## Checkpointing

Checkpointing is split across processes because the orchestrator and trainer can be on different machines and on different steps at any given time. Inference is stateless.

| Process | What's saved | Where |
|---|---|---|
| Trainer | FSDP-sharded model (DCP), optimizer, scheduler, progress | `<trainer.ckpt.output_dir or trainer.output_dir>/checkpoints/step_N/trainer/` |
| Orchestrator | Step counter, total tokens / samples / problems, adaptive algorithm state | `<orchestrator.output_dir>/checkpoints/step_N/orchestrator/` (normally under `run_default/`) |
| Inference | _nothing_ — re-pushed from the latest checkpoint on restart | n/a |
| Trainer (HF weights) | HF-compatible weight snapshot for serving | `<output_dir>/weights/step_N/` |

RL trainer checkpoints include counters for the completed update: samples count
packed microbatches and tokens count their padded lengths. Orchestrator progress
and algorithm state are published together through atomic file replacement.
Policy and critic checkpoint versions remain independent; see [Value Functions](value-functions.md).

### Enabling Checkpoints

Checkpointing is **off by default** to save disk. Enable it with `--ckpt`:

```bash
uv run --locked proximax @ rl.toml --ckpt                              # default: end-of-training only
uv run --locked proximax @ rl.toml --ckpt.interval 25                  # every 25 steps
uv run --locked proximax @ rl.toml --ckpt.interval 25 --ckpt.keep-last 3  # rolling window of 3
uv run --locked proximax @ rl.toml --ckpt.interval 25 --ckpt.keep-interval 100  # …plus permanent every 100
```

### Resuming a Run

AdamW creates a parameter's momentum buffers and step counter on its first
gradient. An ordinary Proximax checkpoint can therefore contain all model
weights and optimizer state for only some of them. Resume preserves that
distinction. For example, after text-only training, a previously unused vision
parameter starts at AdamW step 1 when it first receives an image gradient.

For an elastic resume, supply the same scientific configuration and a certified checkpoint. The selected allocation provider owns recovery, including checkpoint selection and launching replacement roles. [Provider and checkpoint contracts](../internal/elastic_run/README.md)

For an ordinary fixed run, repeat its launch with the original output directory and `--ckpt.resume-step N`. Use `-1` to select the latest complete cut. Set `--max-steps` to the desired final step. For example, a run saved at step 10 needs ten more updates to reach step 20.

```bash
# Save step 10 in the original run.
uv run --locked proximax @ rl.toml --max-steps 10 --ckpt.interval 10

# Continue that run to step 20.
uv run --locked proximax @ rl.toml --max-steps 20 --ckpt.interval 10 --ckpt.resume-step 10
```

For a fixed single-run launch, `-1` selects the newest shared policy step with a committed trainer DCP and orchestrator progress. Filesystem inference also needs a readable weight publication at that step. The launcher checks the stored cursors and DCP shard extents before giving the same step to both workers. Portable resume also checks the owner sidecar against the configured owner's name, implementation and version and the saved DCP layout. New portable saves declare that inventory in the DCP commit even with optimizer CPU offload. The worker still validates the full load against the constructed trainer. An empty checkpoint history starts fresh. A history containing only incomplete steps stops the launch, as does an incomplete explicit selection.

When resuming an interrupted run or rewinding explicitly, stop the old writers first. Before starting workers, the launcher moves later trainer and orchestrator checkpoint artifacts into `checkpoints/fixed-history/<rewind-id>/step_N/` on each role’s storage volume. Later portable HF exports move to `weights/fixed-history/<rewind-id>/step_N/`. An interrupted archival resumes on the next launch. The archived updates stay outside future latest searches. A dry run only previews the selection. The usual cleanup also removes later rollouts and broadcasts. Fixed recovery assumes exclusive use of those role directories during launch and training.

The value trainer has its own checkpoint selector. A policy rewind alone starts the critic fresh. To reuse critic training state, select an independent stable value version explicitly or use `value_function.ckpt.resume_step = -1` for the latest stable value version. Historic checkpoints carry no record of the latest policy shipment used to train a critic, so that version can include rollouts from after the restored policy cut. See [value initialization and checkpoints](value-functions.md#initialization-and-checkpoints).

### Restarting training state

SFT checkpoints record progress through the saved update. Each update adds `data.batch_size × data.seq_len` to `total_tokens`, including masked prompt positions and padding. The loss and gradient denominator is the number of supervised targets across the data- and context-parallel ranks. The `total_samples` counter adds the raw dataset entries visited on each data-parallel rank, including filtered entries. Context-parallel peers read the same entries, so only one peer counts them.

Older SFT interval checkpoints saved progress before adding the completed update's counts. Older `total_samples` values also came from a single rank's dataset traversal cursor. When ranks read different numbers of entries, that value can differ from the global count by more than one update, even at a final checkpoint. Resume adds new counts to the stored values, so the historical offset persists. The dataloader restores its position from its own saved state.

For SFT, `ckpt.skip_scheduler = true` restarts the configured schedule over the updates left after the selected step. Adding `ckpt.skip_progress = true` restarts numbering at one and gives the schedule the full `max_steps`. To reset numbering or rewind past existing history, set `ckpt.resume_from` to the source run root and choose a fresh `output_dir` (or fresh `ckpt.output_dir`). The source root contains `checkpoints/step_N/trainer`. Set `ckpt.resume_step` to `N` or `-1` for the latest complete trainer checkpoint. In-place latest recovery archives newer interrupted writes under `fixed-history`. To restart the fork after it has saved its own checkpoints, remove `ckpt.resume_from`, set `ckpt.resume_step = -1` and turn off any one-time reset flags. To retain a cosine schedule while resetting progress, keep the new run within the saved schedule’s remaining updates.

Ordinary SFT can resume a trusted copy of a native PyTorch DCP with new file timestamps. The launcher checks for conflicting destination history before writing job files. When a relocated shard appears newer than its metadata, trainer rank zero reads its serialized records once to verify their embedded CRCs. Other ranks wait outside training collectives, so a healthy checksum scan can run longer than `dist_timeout_seconds`. A relative writer path carries no original working-directory identity and receives the same check. At a known original absolute path, newer shard timestamps still indicate a possible interrupted overwrite. For historical writers with CRCs disabled or without a recorded source path, preserve the original file timestamps when copying. The legacy format records shard extents and record checksums but cannot identify a different complete shard with the same layout and internally consistent checksums.

Single-run RL restores its update cursor and scheduler together. Set `trainer.ckpt.skip_optimizer = true` to discard optimizer moments and keep the scheduled learning rate. The trainer flags `skip_scheduler`, `skip_progress` and `skip_dataloader` are SFT-specific.

Multi-run RL reads each orchestrator's checkpoint settings and restores its per-rank adapter at the original trainer world size. Its joint cut lives under that run's `output_dir/checkpoints`. The shared `ckpt.output_dir` override applies to single-run placement. For a protocol upgrade, stop the previous trainer and all previous orchestrators before starting matching runtime versions. The combined launcher selects the protocol from the trainer topology. Set `ckpt.shared_adapter = true` for a fresh standalone orchestrator using a shared trainer. A standalone LoRA orchestrator otherwise uses ordinary single-run checkpoints unless its directory already has shared adapter rank files or a trainer lease file.

Each orchestrator holds an advisory lease for its lifetime and can queue work while waiting for a trainer slot. Before a clean exit it waits for the trainer to acknowledge that attempt. The trainer admits a live producer before packing its rows and holds its own lease until it forgets the tenant or exits. At a checkpoint interval the trainer saves the rank files and serving weights. The trainer and orchestrator can save at the same time. Whichever finishes last publishes `STABLE` after both records identify the same attempt. Historical `STABLE` cuts need orchestrator progress. Shared storage must support advisory locks and atomic renames across clients, with a common writable directory and compatible file permissions.

An orchestrator saving during its own admission waits for that admission to finish. If an exclusive registry or maintenance lock blocks a trainer publication for two seconds, the trainer records the failure in the tenant's `control/evicted.txt` and continues serving other tenants.

**Restarting a tenant on a running trainer.** A second live orchestrator is refused before it can publish configuration or rollouts. After the first orchestrator exits, a replacement checks its selected checkpoint and training target before attempting to evict an admitted tenant. A valid in-place replacement evicts that tenant before shipping data. The other tenants stay admitted. Stop the old tenant and copy its last `checkpoints/step_N` joint cut into a fresh `run_<id>/checkpoints/`. Start the replacement in that directory with `ckpt.resume_step = -1`. The fresh directory gives its future rollouts and broadcasts new paths.

Restarting the trainer while an admitted producer is still live also requires recovery. Stop the producer and fork its latest joint cut, or stop both writers for an in-place cold restart. If a tenant was evicted, its `control/evicted.txt` records the reason. Clear that notice once both old roles have stopped. For a cold restart each shared orchestrator removes its own rollouts and broadcasts newer than its selected joint cut before publishing its configuration. The shared trainer clears its packed microbatches because its service step restarts at one. These steps run at role startup for combined, standalone and Slurm deployments. If the first cut was interrupted, latest starts fresh.

A process killed during a save can leave `checkpoints/.trainer-<admission>-<step>` holding staged rank files and weights. Incomplete canonical halves live under `checkpoints/step_N/{trainer,weight,orchestrator}`. Admission moves abandoned trainer halves to `checkpoints/fixed-history` and preserves orchestrator progress. Retention handles completed cuts. After all old trainer ranks and the orchestrator have stopped, operators can inspect and remove abandoned staging directories, retired `.retired-*` directories and unneeded archives to reclaim disk. Preserve certified cuts and the lease files at the run root.

### Serving Checkpoints

HF-compatible weight snapshots are written under `<output_dir>/weights/step_N/` whenever a full checkpoint runs (or you can write weights-only via `--ckpt.weights-only` for cheaper snapshots). Upload directly:

```bash
uv run hf upload <user>/<model>-RL outputs/weights/step_100
```

For LoRA runs, set `ckpt.weights.save_adapter_separately = true` to also write the raw adapter alongside the merged weights — useful when serving the adapter through a separate `/load_lora_adapter` call.

## Observability

### Log Files

The launcher tees every process's stdout/stderr into `<output_dir>/logs/`. The full layout (single-node runs skip the `node_*.log` and `router_*.log` files):

```
<output_dir>/logs/
├── trainer.log                  # rank 0 only; symlink → trainer/node_0.log on multi-node
├── orchestrator.log             # single instance, single file
├── inference.log                # symlink → inference/node_0.log on multi-node
├── trainer/
│   ├── node_*.log               # per-node trainer stdout (multi-node only)
│   └── torchrun/<rdzv>/attempt_0/<rank>/{stdout,stderr}.log   # per-rank
├── inference/
│   ├── node_*.log               # per-node inference stdout (multi-node only)
│   └── router_*.log             # vllm-router per replica (multi-node only)
└── envs/{train,eval}/<env_name>.log   # locally spawned native environment server
```

Env worker logs are the first place to look for env-side errors (most user code lives there). Verbosity is controlled by `orchestrator.log.vf_level`. For multi-rank trainer debugging, drop into `logs/trainer/torchrun/<rdzv>/attempt_0/<rank>/{stdout,stderr}.log` — verbose and per-rank.

Live tailing from a single point (works on the head node for multi-node runs over a shared filesystem):

```bash
tail -F <output_dir>/logs/{trainer,orchestrator,inference}.log
tail -F <output_dir>/logs/trainer/node_*.log     # multi-node only
tail -F <output_dir>/logs/inference/router_*.log # multi-node only
```

### Console Output

`scripts/tmux.sh` opens a 4-pane tmux session that follows `trainer.log`, `orchestrator.log`, `inference.log`, and the union of env worker logs. Start it before launching:

```bash
bash scripts/tmux.sh -o outputs/my-run
# then in the Launcher window:
uv run --locked proximax @ ... --output-dir outputs/my-run
```

Pass `-s <session>` and `-o <output_dir>` to run multiple parallel experiments side-by-side in different sessions. The helper also works on a SLURM head node — `bash scripts/tmux.sh my-rl-job /shared/outputs/my-rl-job`.

### Weights & Biases

W&B is off by default. For a new run, choose a project with `--wandb.project`. To continue an existing online fixed run’s W&B history, use its original entity and project and export its original run ID as `WANDB_SHARED_RUN_ID`. Otherwise the fixed launcher generates a new ID. An elastic provider can supply stable role IDs across restarts.

```bash
uv run --locked proximax @ rl.toml --wandb                               # default project, random name
uv run --locked proximax @ rl.toml --wandb.project my-proj --wandb.name run-42
uv run --locked proximax @ rl.toml --no-wandb                            # force-disable even if the TOML enables it
```

In a connected fixed run, the combined launcher groups trainer and orchestrator metrics in one shared W&B run. Shared mode requires W&B SDK 0.19.9 or later. The native examples set `WANDB_MODE=offline` in their launch instructions and write logs locally. Elastic role workers reuse the per-role W&B identities supplied in their execution context. [Native examples](../configs/native/README.md#fixed-local-launch) · [Elastic metrics](elastic-execution.md)

By default, every 10 steps each process also logs a sample of prompts/completions (with rewards and advantages) and reward/advantage/entropy distributions as W&B tables. Tune via `--wandb.log-extras.interval` and `--wandb.log-extras.sample-ratio`, or disable subsets:

```bash
uv run --locked proximax @ rl.toml --wandb \
  --orchestrator.wandb.log-extras.interval 50 \
  --no-trainer.wandb.log-extras.distributions
```

Online runs try to create a saved `overview` view with sections for training, evaluation, stability and performance. It includes breakdowns by environment. A different set of environments can get a versioned view such as `overview-v2`. If W&B cannot create a view, training continues.

For a closer look, rollout metrics report the `all` and `effective` subsets, with means, minima, maxima and the 10th and 90th percentiles. Proximax logs them for each environment and across environments, so a multi-environment run can produce thousands of series.

### Arrival windows and excluded trajectories

`train/agg/all` and the per-environment `all` slices include every arrival returned
by the training sink in the policy-step window, including errored, filtered and
zero-signal groups drained while the batch fills. Means and percentiles are
computed over individual observations, not averaged across drain batches. Each
custom metric uses only observations that report that metric. For proof judges,
use `proof/<judge>/reward_resolved` with its verdict coverage; disagreement uses
only episodes where both judges resolved. Missing verdicts are not rejections.

`effective` keeps the historical **non-errored, non-filtered arrival** definition;
it is not a claim that those episodes were all shipped to the trainer. Overflow,
algorithm-specific exclusion and group eligibility can differ. Sample tables,
value diagnostics and usage reporting retain their existing current-batch scope.
Training payloads, losses, filtering and dispatch decisions are unchanged.

A diagnostic drain does not reset `time/step` or pre-filter counters. The next
successful shipment reports the complete window. Cumulative progress includes
that window before checkpointing. Task counts are unique groups within each
window; a group spanning windows may contribute to more than one window count.

Under the orchestrator's output directory (normally `run_default/` inside the combined run), records stream to `rollouts/step_N/train_rollouts.<window_id>.open.jsonl` before
large traces are released. Every record includes `info.prime_rl_observation`
(step, window id, part, reason and timestamp). The timestamp is shared by one part
and is sampled after its last rollout is projected, just before the journal opens.
The writer stages earlier rows in a temporary file that spills to `TMPDIR` above
1 MiB and closes during the append. Allow temporary space for the largest part
per concurrent writer. Rows still owned by active scorers are snapshotted in memory.

An acknowledged shipment seals this file
as `.shipped.jsonl` and atomically publishes `train_rollouts.jsonl` as a hard link
to it (a copy on filesystems without hard-link support). Read the canonical file **once**, not both hard links. Earlier attempts
remain under their unique names if the same step is repeated within the directory.
This does not override explicit output cleaning or the CLI's future-step cleanup
on resume; use a separate attempt directory when retaining superseded artifacts. Warmup, drain and
interrupted/tail files are separate observations, not completed policy steps;
a process crash can leave an `.open.jsonl` file with an incomplete final line.
Do not silently merge these or superseded attempts into the canonical curve.
Compact scalar summaries, rather than token histories, bridge diagnostic drains
in memory. Sol Batch cohorts use this same complete population and a unique
window suffix and `window_id`, matching the canonical rollout file's `info.prime_rl_observation.window_id`; join
late results to that exact window, not just
training survivors or an arbitrary same-step file from another attempt.

Historical runs predating this fix may omit drained groups from their native
metrics. Reconstruct from per-episode judge journals, deduplicate attempts, show
coverage, and label timestamp-based step assignment as approximate. Do not
present historical native `all` metrics as a complete rollout census.

### Sampled policy diagnostics

The trainer reports `observed_policy_version/` coverage over its RL/reference-KL token population. Missing or opaque labels remain unknown. For single-run training without LoRA, `sampled_weight_age/` compares known nonfuture labels with the policy version used for the forward pass, before its optimizer update. Future labels are reported separately. Context-parallel replicas contribute once to these token counts.

`mismatch_kl_by_sampled_age/` reports count, mean, maximum and saturation fraction for age groups `0`, `1`, `2-3`, `4-7`, `8-15`, `16-31`, `32-63` and `64+`, plus separate unknown/future populations. These use the existing stable mismatch diagnostic and its numerical ceiling; the saturation fraction identifies values reaching that ceiling. Empty populations have counts but no mean or maximum. Valid NaNs remain visible. Without a comparable version namespace, numeric age groups are omitted.

These metrics observe sampled weights. They do not describe critic versions or all weights that produced an in-flight request's cached context. They do not change training masks, losses, concurrency or sampling.

### Platform Monitoring

Register a run on the Prime Intellect platform (Prime Lab) and stream training metrics, samples, and distributions to the platform dashboard. Bare flag uses defaults:

```bash
uv run --locked proximax @ rl.toml --orchestrator.prime-monitor
```

Or set it in TOML:

```toml
[orchestrator.prime_monitor]
run_name = "my-experiment"
```

Requires `PRIME_API_KEY` (set via `prime login` or env var) and an allowlisted team. Currently internal-only.

## Rules of Thumb

- Use the [native reverse-text config](../configs/native/reverse_text_policy.toml) to check the launcher, rollout producer and first optimizer update together.
- Choose group size for the credit rule. Group-mean GRPO and MaxRL need reward variation among siblings. Inspect how often groups have both successes and failures before increasing the number of samples per prompt.
- Choose batch size for the number of prompts and rollouts you want each update to cover. Set the in-flight limit separately for available serving capacity. Post-batch filters can reduce the final token count.
- Give each run its own output directory and preview the resolved config with `--dry-run` before submitting it to Slurm.
