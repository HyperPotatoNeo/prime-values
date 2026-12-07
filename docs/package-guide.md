# Inside Proximax

A Proximax recipe answers three questions. Each points to a different part of the checkout.

| Question | Where the answer lives | Example |
| --- | --- | --- |
| What counts as success, and how does the model interact? | [Tasks](../tasks/README.md) supply problems, prompts and graders. A [harness](configuration.md#rollout-harnesses) controls the interaction. | The same proof grader can score a single answer or the final answer after a debate. |
| How does an interaction teach the policy? | The [learning rule](algorithms.md) assigns credit. The [training engine](../src/prime_rl/) turns it into an update. | GRPO compares answers to the same prompt. An optional [critic](value-functions.md) supplies a learned baseline. |
| Where does the run execute? | A [recipe](../configs/native/README.md) describes the roles. The fixed launcher or a configured [elastic provider](elastic-execution.md) places them. | Move a critic evaluator to dedicated GPUs or change the trainer/inference split. |

For the physical directory layout, jump to [Read the checkout](#read-the-checkout). For a new feature, use [Find the owner of a change](#find-the-owner-of-a-change). The engine’s Python import path is `prime_rl`.

## Follow one policy update

[![Inference samples answers, the orchestrator assigns credit and the trainer updates the policy. Earlier rollouts can still be in flight when new weights reach inference.](assets/policy-update.svg)](assets/policy-update.svg "Open figure at full size")

The reverse-text recipe pairs a single-response harness with GRPO. Suppose it asks the policy to reverse `abc`. [Recipe](../configs/native/reverse_text_policy.toml)

1. **Resolve the recipe.** The installed `proximax` command expands defaults and CLI overrides. A local fixed preview writes one JSON file per enabled role. [Config schema](../packages/proximax-configs/src/prime_rl/configs/rl.py) · [Launcher](../src/prime_rl/entrypoints/rl.py)
2. **Choose work.** The orchestrator selects the example. Its dispatcher gives workers permits to sample a group of answers. [Example selection](../src/prime_rl/orchestrator/train_source.py) · [Dispatcher](../src/prime_rl/orchestrator/dispatcher.py)
3. **Generate and grade.** The harness calls inference for each answer. The task grades it. Each episode carries the sampled tokens, masks and sampling log probabilities, plus policy-version information when available. [Workers](../src/prime_rl/orchestrator/envs.py) · [Inference](../src/prime_rl/inference/) · [Episode validation](../src/prime_rl/orchestrator/episodes.py)
4. **Assign credit.** Suppose `<reversed_text>cba</reversed_text>` scores 1 and the other seven answers omit the tags and score 0. With this recipe’s mean baseline, the correct answer earns positive credit and the others earn negative credit. The orchestrator applies the configured filters and builds a training batch. [GRPO](../src/prime_rl/orchestrator/algo/grpo.py) · [Batch assembly](../src/prime_rl/orchestrator/train_sink.py) · [Batch format](../src/prime_rl/transport/types.py)
5. **Update the policy.** The trainer packs the samples, computes loss on the selected tokens and takes an optimizer step. [Packer](../src/prime_rl/trainer/rl/packer.py) · [Loss](../src/prime_rl/trainer/rl/loss.py) · [Training loop](../src/prime_rl/trainer/rl/train.py)
6. **Serve the update.** The trainer publishes weights at the configured cadence. Inference adopts the new version for later calls. Rollouts already in flight can still carry tokens from an earlier version. [Policy publication](../src/prime_rl/trainer/rl/broadcast/) · [Inference receivers](../src/prime_rl/inference/vllm/worker/) · [Async training](algorithms.md#async--off-policy-training)

The recipe sets three different counts to eight. **Group size** gives one prompt eight independently sampled answers. **Batch size** counts eight rollouts toward a training batch, before post-batch filtering. **Maximum in flight** lets eight rollouts be in progress at once. If all eight answers in a group earn the same reward, group-mean credit is zero. The default post-batch filter can then leave the batch with nothing to train on. A learned value baseline is optional and described in the next section. See the [batch settings](../packages/proximax-configs/src/prime_rl/configs/orchestrator.py) and [filter behavior](algorithms.md#filters).

## What runs alongside the policy

The learning rule decides which tokens earn credit. The deployment layer decides where those computations run, how weights reach workers and which saved step can be recovered.

**Learned value baseline.** The [value recipe](../configs/native/reverse_text_value.toml) keeps the same task and harness. A critic trainer learns from rollout replay. In this recipe a dedicated evaluator sends per-token values back to the orchestrator, which computes policy credit. The policy trainer still consumes prepared advantages. The recipe gives the critic two warmup updates. See [replay](../src/prime_rl/value/replay.py), [value serving](../src/prime_rl/value/evaluator.py) and [warmup and placement](value-functions.md).

**Evaluation.** Evaluation environments use their own examples, sampling settings and cadence. Their results go to evaluation metrics. Training environments supply the rows that reach the optimizer. See the [eval source](../src/prime_rl/orchestrator/eval_source.py) and [eval sink](../src/prime_rl/orchestrator/eval_sink.py).

**Checkpoint and resume.** The trainer saves model and optimizer state. The orchestrator saves compatible progress. Elastic execution also records which saved states belong together, so it can restore a consistent step after a worker is lost. See [trainer checkpoints](../src/prime_rl/trainer/ckpt.py), [orchestrator checkpoints](../src/prime_rl/orchestrator/ckpt.py) and [elastic recovery](../internal/elastic_run/recovery.py).

**Placement and throughput.** The fixed launcher starts the configured roles. An elastic provider owns worker placement and replacement. On a laptop, the Elastic dry-run inventories its input files and never submits. Sizing tools estimate how to split capacity between training and serving. To investigate throughput, first find which role is waiting. See the [elastic operator guide](../internal/elastic_run/README.md) and [throughput notes](../internal/THROUGHPUT.md).

**Batches and weights travel separately.** If the trainer is waiting for samples, follow the shared files or ZMQ connection from the orchestrator. If inference workers are serving an older policy, follow the filesystem or NCCL publication from the trainer. A dedicated value evaluator receives critic weights over its own link. [Sample transport](../src/prime_rl/transport/) · [Policy weight transport](overview.md)

## Find the owner of a change

| You want to change | Start in |
| --- | --- |
| Which problems count and how answers score | A [task](../tasks/README.md), such as the [Nemotron rubric](../tasks/nemotron/nemotron_rl/rubrics.py) or the [RG scorer](../tasks/rg_mix/rg_mix_v1/scoring.py) |
| Who speaks, what they see and when the interaction ends | The environment’s [rollout harness](configuration.md#rollout-harnesses) |
| How reward becomes credit for individual tokens | The environment’s [learning rule](algorithms.md#authoring-an-algorithm) |
| What the optimizer does with that credit | The [policy loss](../src/prime_rl/trainer/rl/loss.py) and [model implementations](../src/prime_rl/trainer/models/) |
| How many workers run, how large their queues are, or how they recover | The [recipe](../configs/native/), [sizing advisor](../internal/pipeline_sizing/README.md) and [elastic provider interface](../src/prime_rl/entrypoints/elastic.py) |

The same proof task can serve ordinary RL and debate. A review-and-revise harness can use ordinary GRPO. Workers must be able to import the harness and return one trainable text trace per episode, which can contain several turns or branches. Some proof-specific reporting lives in the orchestrator. [Harness contract](configuration.md#rollout-harnesses) · [Proof metrics](../src/prime_rl/orchestrator/proof_metrics.py)

**Learning rules** are selected per environment. A new named rule needs its [typed config](../packages/proximax-configs/src/prime_rl/configs/algorithm.py) and a [factory entry](../src/prime_rl/orchestrator/algo/registry.py). [Authoring an algorithm](algorithms.md#authoring-an-algorithm) walks through both.

Ordinary GRPO and Duel use the same `proximax @ recipe.toml` command. In the proof example, one environment selects the Nemotron task, the Duel harness for turn-taking, and the `duel_rl` learning rule for role-specific credit. Its centered setting uses each role’s group mean as the baseline. Before building a training batch, the learner checks that a trace tagged with Duel role ownership uses this rule. A harness that emits ordinary scalar-reward traces can use GRPO directly. [Duel recipe](../tasks/nemotron/configs/duel.toml) · [Role credit](../packages/duel_rl/src/prime_rl/duel/algorithm.py) · [Learner check](../src/prime_rl/orchestrator/train_sink.py)

## Read the checkout

```text
prime-values/
├── configs/native/          Starting recipes for fixed training
├── tasks/                   Datasets, prompts, graders and task bindings
│   ├── nemotron/            Proof tasks used by ordinary RL and debate
│   └── rg_mix/              Reasoning Gym mix and its scorer
├── packages/
│   ├── proximax-configs/    Typed config shared by launchers and workers
│   └── duel_rl/             Optional harness and role-level credit
├── src/prime_rl/            The training engine
│   ├── entrypoints/         Launch the configured processes
│   ├── orchestrator/        Select work, collect episodes and form batches
│   ├── inference/           Serve the policy
│   ├── trainer/             Optimize the policy and publish weights
│   ├── value/               Train and serve an independent critic
│   └── transport/           Move batches between processes
├── internal/                Elastic placement, recovery and runtime setup
├── scripts/                 Install dependencies and export source
├── tests/                   Engine, tasks, elastic recovery and integration
└── benchmarks/              Trainer measurements and comparisons
```

- **Choose an example.** Start with the maintained native recipes. Older templates are in `configs/` and `examples/`. The compatibility inventory records which ones run on the pinned environment. The small reverse-text task comes from Verifiers. [Native recipes](../configs/native/) · [Config inventory](../configs/compatibility.json) · [Task-specific recipes](../tasks/nemotron/configs/)
- **Run and operate.** The checkout launchers are `rl.py` and `elastic.py`. Launch templates and runtime clients live under `src/prime_rl/`. `internal/` holds checkpoint utilities, sizing tools and runtime preparation. [Templates](../src/prime_rl/templates/) · [Runtime clients](../src/prime_rl/utils/) · [Elastic adapter](../internal/elastic_run/README.md) · [Native dependencies](../internal/native_tls/) · [Verified chat runtime](../internal/chat_runtime/)
- **Develop and test.** The trainer also supports standalone supervised fine-tuning. Use the integration tests for changes that cross process boundaries. Contributor instructions link to the relevant checks and agent runbooks. [SFT trainer](../src/prime_rl/trainer/sft/) · [Integration tests](../tests/integration/) · [Benchmarks](../benchmarks/) · [Contributor guide](../AGENTS.md) · [Agent runbooks](../skills/)
- **Package and backport.** Install and launch as `proximax`. The engine, config and Duel packages share the `prime_rl` import namespace. The engine wheel includes the bundled Duel and Nemotron implementations. Elastic runs need the checkout or an exported source tree with an installed scheduler adapter. [Wheel contents](../pyproject.toml) · [Dependency lock](../uv.lock) · [Source history](../integration/README.md)
