<p align="left"><img src="docs/assets/proximax.svg" alt="Proximax. The proxy reward keeps rising as the true objective turns down." width="560"></p>

[**Read the Proximax handbook**](docs/README.md) · [First training run](docs/start/first-run.md) · [Technical reference](docs/reference.md)

Proximax trains language models with asynchronous reinforcement learning. A task supplies a problem and grades the response. A rollout harness controls the interaction. A learning rule such as GRPO turns the grades into a policy update. A recipe brings those choices together. Proximax runs on a fixed allocation and exposes an adapter for elastic schedulers. [Follow one policy update](docs/package-guide.md#follow-one-policy-update)

For a first run, the reverse-text recipe asks Qwen3-4B-Instruct-2507 for eight answers to the same prompt, scores them, and trains for up to three updates. All commands below start at the repository root.

<a id="run-a-first-configuration"></a>

| What you have | Where to start |
| --- | --- |
| A laptop with Python 3.12 | [Preview the recipe inputs](#preview-a-run-on-a-laptop) |
| A provisioned Linux host with two GPUs | [Train the reverse-text policy](#train-on-a-provisioned-machine) |
| A deployment with its own scheduler adapter | [Submit an elastic run](#run-on-a-cluster) |

## Preview a run on a laptop

The checkout includes a standard-library preview. It needs neither a package install nor a GPU.

```bash
python3.12 rl.py @ configs/native/reverse_text_policy.toml --elastic-execution --dry-run
```

Look for `"status": "UNVERIFIED_PREVIEW"` and `"submitted": false`. The JSON lists the input files, their destination paths and their SHA-256 hashes. Use the installed launcher below to resolve the actual training configuration.

## Train on a provisioned machine

Install the pinned CUDA 13 environment on the supported Linux x86_64 host, then preview the two-GPU recipe. The fixed launcher writes `trainer.json`, `orchestrator.json` and `inference.json` under the config directory named in its output. [Installation guide](skills/install/SKILL.md#native-training-environment)

```bash
uv run --locked proximax @ configs/native/reverse_text_policy.toml --dry-run
```

One GPU serves the policy and one trains it. For this example, prepare the locked chat runtime and define `run_native_rl` in your shell using the [fixed local launch instructions](configs/native/README.md#fixed-local-launch). Then launch into a fresh output directory.

```bash
run_native_rl @ configs/native/reverse_text_policy.toml --output-dir outputs/my-first-run
```

In `outputs/my-first-run/logs/trainer.log`, the first full `Step 1` line with a finite loss and gradient norm confirms an optimizer update. `Micro Step` lines report work within an update. To add a critic trainer and a dedicated evaluator on two more GPUs, choose the value-enabled recipe. [Four-GPU recipe](configs/native/reverse_text_value.toml) · [Value functions](docs/value-functions.md)

## Run on a cluster

The packaged launcher can calculate a capacity plan for the configured trainer, inference and value roles. To submit work, install a provider registered under `prime_rl.elastic_providers` and select it with `PRIME_RL_ELASTIC_PROVIDER`. The provider supplies admission, monitoring and worker lifecycle. A submission returns the provider’s receipt ID. [Elastic execution](docs/elastic-execution.md)

## Where to work

| What you want to do | Start here |
| --- | --- |
| Understand the pipeline or find the code to change | [Inside Proximax](docs/package-guide.md) |
| Change a learning rule, critic or KL reference | [Algorithms](docs/algorithms.md) · [Value functions](docs/value-functions.md) · [EMA placement](docs/ema-placement.md) |
| Choose an async RL objective | [EMA KL (preferred)](docs/algorithms.md#reinforce-and-ema-kl) · [Score centering and Sampler Replay](docs/algorithms.md#score-centering-and-sampler-replay) |
| Train on a new task or change its grader | [Task packages](tasks/README.md) · [Native recipes](configs/native/README.md) |
| Add a debate, review or tool interaction | [Rollout harnesses](docs/configuration.md#rollout-harnesses) · [Duel package](packages/duel_rl/README.md) |
| Choose an inference backend, size an allocation or diagnose idle GPUs | [Inference](docs/inference.md) · [Sizing](internal/pipeline_sizing/README.md) · [Throughput](internal/THROUGHPUT.md) |
| Change the engine or run its tests | [Development guide](docs/development.md) · [Contributor instructions](AGENTS.md) |

## Names, provenance and license

Install and run `proximax`. The Proximax packages provide the `prime_rl` Python imports used by existing configs, plugins and checkpoints. The `rl`, `sft` and role-specific commands also remain available. A fixed run can use an installed wheel and an external config. The restricted local harness in these examples uses the checkout’s source verifier.

Proximax derives from Prime Values and Prime Intellect's PRIME-RL under Apache 2.0. [License](LICENSE) · [Upstream citation](CITATION.cff) · [Source provenance and backports](integration/README.md)
