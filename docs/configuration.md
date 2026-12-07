# Configuration

A Proximax training recipe is a TOML file. The installed RL, SFT and inference commands resolve it with pydantic-config. A recipe can set shared values such as the model name and role-specific settings such as the trainer’s learning rate. The checkout’s laptop preview only inventories input files. [Laptop preview](../README.md#preview-a-run-on-a-laptop) · [Agent config guide](../skills/configs/SKILL.md)

<a id="worked-example-compose-override-dry-run"></a>

## Preview a recipe

From the repository root on a provisioned host, set the run name and learning rate for the reverse-text recipe. This command resolves the config before any workers start.

```bash
uv run --locked proximax @ configs/native/reverse_text_policy.toml \
  --trainer.wandb.name my-experiment \
  --trainer.optim.lr 5e-6 \
  --output-dir outputs/reverse-preview \
  --dry-run
```

Open `trainer.json` in the directory named by the **Wrote subconfigs to** message. For this example, `optim.lr` should be `0.000005` and `wandb.name` should be `my-experiment`. The launcher uses a fresh sibling for the preview if the requested directory is occupied.

## Sources and Precedence

Field values come from three sources — Pydantic defaults, TOML files (passed with `@`), and CLI flags. They're layered in this order, with later sources winning:

1. **Defaults** declared on the Pydantic model.
2. **TOML files** passed with `@`, left to right — later files override earlier ones.
3. **CLI flags** in dotted, kebab-case form (`--model.name`).

## TOML Composition

The `@` token introduces a TOML file. Multiple `@` arguments compose left-to-right, deep-merged — unset fields in an overlay keep the base value:

```bash
uv run --locked proximax @ configs/native/reverse_text_policy.toml --dry-run            # one file
uv run --locked proximax @ base.toml @ overlay.toml                           # left to right
uv run --locked proximax --trainer @ trainer.toml --orchestrator @ orch.toml  # per-section
uv run --locked proximax @ base.toml --trainer @ trainer.toml                 # mixed
```

> Mind the space: `@ path/to/x.toml`, not `@path/to/x.toml`.

## CLI Overrides

CLI flags mirror the TOML tree using dots:

```bash
--max-steps 50                              # top-level
--model.name Qwen/Qwen3-4B                  # nested
--trainer.optim.lr 1e-5                     # double-nested
--inference.parallel.tp 4
```

> Field names are snake_case in TOML (`max_model_len`) and kebab-case on the CLI (`--max-model-len`).

Use `group_size` in new training recipes. The configuration also accepts the earlier spelling `rollouts_per_example` for that field.

## Inspecting and Validating

```bash
uv run --locked proximax --help                                       # full schema
uv run --locked proximax @ rl.toml --dry-run --output-dir /tmp/check  # write resolved configs
```

The paths below are relative to the preview’s output directory. The launcher prints the path to the config or submission script it writes.

| Launcher | Files to inspect |
| --- | --- |
| Local fixed RL | `configs/trainer.json`, `configs/orchestrator.json`, plus `configs/inference.json` and `configs/value.json` when enabled |
| Single-node Slurm RL | `configs/rl.json` and `rl.sbatch`. The job starts the local launcher from the parent config. |
| Multi-node Slurm RL | Role JSON files in `configs/` and `rl.sbatch` |
| Standalone SFT or Slurm inference | The resolved `sft.json` or `inference.json` under `configs/` |

To debug an overlay, preview the base recipe and compare its saved JSON with the preview that includes the overlay. Both include defaults and explicit nulls. If the requested output directory is occupied, the launcher writes the preview to a unique sibling. The JSON still names the original directory as the runtime destination. Standalone Slurm templates receive `{{ config_path }}` and multi-node RL templates receive `{{ config_dir }}`. [RL launcher](../src/prime_rl/entrypoints/rl.py)

## Syntax

### Booleans

Use the field name to turn a boolean on, or place `no-` before the dotted name to turn it off. For example, to preview a fixed inference role with prefix caching enabled or disabled, add `--inference.enable-prefix-caching` or `--no-inference.enable-prefix-caching` to the dry-run command. In TOML, write the boolean explicitly.

```toml
[inference]
enable_prefix_caching = true
```

### Lists

CLI accepts space-separated values or a JSON literal. TOML uses an array literal. Both forms target the same field:

```bash
uv run --locked proximax @ rl.toml --trainer.model.lora.target-modules q_proj k_proj v_proj
uv run --locked proximax @ rl.toml --trainer.model.lora.target-modules '["q_proj", "k_proj", "v_proj"]'
```

```toml
[trainer.model.lora]
target_modules = ["q_proj", "k_proj", "v_proj"]
```

Overlay TOMLs **replace** lists wholesale — an overlay that wants to add one item must still spell out the full list. For arrays of tables (e.g. environments), see [Environments](#environments-orchestratortrainenv).

### Dicts

CLI takes a JSON literal. TOML uses a table or inline-table. CLI dicts deep-merge with TOML dicts — CLI keys win on conflict but don't wipe the file's keys:

```bash
uv run --locked proximax @ rl.toml --trainer.env-vars '{"TOKENIZERS_PARALLELISM": "false"}'
```

```toml
[trainer.env_vars]
TOKENIZERS_PARALLELISM = "false"
```

### Optional Sub-Configs

An optional table can turn on a feature using its defaults. In a combined RL recipe, an empty `[trainer.model.compile]` enables trainer compilation. Put `fullgraph = true` inside that table to select the full-graph option, or use `--trainer.model.compile.fullgraph` on the CLI. The equivalent standalone trainer table is `[model.compile]`.

To disable a default optional component, use its negated flag or assign the string `"None"` to the field. [Optional values](#none)

### None

TOML has no `null`. Use the string `"None"`, which the loader coerces:

```toml
[inference.model]
max_model_len = "None"
```

On the CLI: `--inference.model.max-model-len None`.

### Discriminated Unions

Loss, advantage, optimizer, scheduler, weight broadcast transport, and several others are discriminated unions. Set the `type` field to pick a variant:

```toml
[trainer.optim]
type = "muon"
lr = 1e-5
mu = 0.95
```

Omit `type` to keep the default variant.

### Environments (`[[orchestrator.train.env]]`)

Training environments are an array of tables. Each native entry owns a typed taskset and agent configuration:

```toml
[[orchestrator.train.env]]
name = "reverse_text"
ratio = 1
pool = { type = "static", num_workers = 1 }
env.taskset = { id = "reverse-text" }
env.agent.harness = { id = "null" }
env.agent.runtime = { type = "subprocess" }
```

For cached RG, set `env.taskset.id = "rg-mix-v1"` and provide `dataset_path` in that same taskset table. The [native profile](../configs/native/README.md) supplies complete examples and the artifact contract. Taskset-specific fields are validated by the selected package. An optional private `value_function_prompt` must be declared by the task's own data type; it is not a global setting. See [privileged context](value-functions.md#optional-privileged-value-context).

`ratio` defaults to `1`; relative weights determine selection across environments. Give entries distinct names when reusing a taskset. Edit environment-list entries in TOML or replace the complete list; numeric indexed CLI overrides are not supported.

### Rollout harnesses

Each environment composes three choices. `env.taskset.id` selects the problems, data and grading. `env.agent.harness.id` selects the interaction. `algo` on that training environment selects how rewards become token credit and inherits the orchestrator default when omitted.

For example, a review harness can ask for an answer, present feedback and ask for a revision. The same task can grade the last answer. Standard GRPO can train on that scalar reward. A protocol that assigns different rewards to different speakers needs a learning rule that understands which sampled tokens belong to each speaker. [Algorithm hooks](../src/prime_rl/orchestrator/algo/base.py) · [Bundled role-credit example](../packages/duel_rl/)

Implement an interaction as a Verifiers `Harness` and expose the class from an importable package. Select its package ID in `env.agent.harness` and put its typed settings in the same table. A shared harness can live under `packages/` or in a separately installed package. Task-specific instructions and grading stay with the task. The worker must have the selected package installed. [Task bindings](../tasks/) · [Native environment construction](../src/prime_rl/orchestrator/envs.py)

Send policy calls through the intercepted endpoint supplied to the harness. The learner accepts a completed episode with one trainable physical text trace, which can contain multiple turns or branches. The trace carries the sampled token IDs, masks, behavior log probabilities and policy versions. The shared orchestrator validates and batches it. Reuse an existing learning rule when those rewards already have the intended meaning. [Trace validation](../src/prime_rl/orchestrator/episodes.py) · [Training samples](../src/prime_rl/orchestrator/trajectories.py)

### Environment Variables

The fixed RL launcher passes top-level `[env_vars]` to its workers, including the policy trainer, orchestrator, inference and enabled value workers. A dedicated EMA scorer inherits the trainer environment.

```toml
[env_vars]
HF_HUB_OFFLINE = "1"
TOKENIZERS_PARALLELISM = "false"
```

Component-specific tables layer on top:

```toml
[trainer.env_vars]
NCCL_DEBUG = "INFO"
PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:False"

[inference.env_vars]
VLLM_USE_DEEP_GEMM = "1"

[orchestrator.env_vars]
PRIME_VF_LOG_LEVEL = "debug"
```

The `rl` launcher applies these the same way in both single-node and multi-node (SLURM) runs. Precedence, low to high:

1. The launcher's own defaults — **your `env_vars` override these**.
2. Your top-level `[env_vars]`.
3. Your `[component.env_vars]`.
4. The launcher reserves device selection, shared W&B identity, value networking and lifecycle, and the dedicated EMA endpoint and session. Overriding a reserved variable from `env_vars` fails config validation. [Reserved variable names](../packages/proximax-configs/src/prime_rl/configs/shared.py)

For standalone `sft` and `inference` configs, `[env_vars]` applies to that entrypoint's process(es). For disaggregated P/D inference, the role-specific [`deployment.{prefill,decode}_env_vars`](inference.md) layer on top of any shared inference env vars.

## Examples

Start with reverse-text or the cached Reasoning Gym mix, each available with or without an independent value function. For cluster placement, compare the Elastic allocation methods and their defaults. [Native recipes](../configs/native/README.md) · [Elastic allocation methods](elastic-execution.md#choosing-the-split) · [Older recipe compatibility](../configs/compatibility.json)
