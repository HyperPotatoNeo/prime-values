# Technical reference

Each guide below covers a contract you may need to inspect or change. If you are tracing an unfamiliar recipe, start with its resolved role configs and follow an individual rollout into the trainer. The package guide maps those steps to the files that implement them. [Resolve a recipe](configuration.md#preview-a-recipe) · [Trace an update](package-guide.md#follow-one-policy-update)

## Training methods

| Question | Guide | Implementation |
| --- | --- | --- |
| Who owns each sampled token, and how does it contribute to the gradient? | [Algorithms, objectives and filters](algorithms.md) | [Orchestrator learning rules](../src/prime_rl/orchestrator/algo/) · [Trainer loss](../src/prime_rl/trainer/rl/loss.py) |
| How do RL and supervised training construct a batch, log progress and resume? | [Training](training.md) | [RL trainer](../src/prime_rl/trainer/rl/) · [SFT trainer](../src/prime_rl/trainer/sft/) |
| Which actions enter the critic's replay, and which value version supplies the baseline? | [Value functions](value-functions.md) | [Trajectories and action ownership](../src/prime_rl/value/trajectory.py) · [Replay](../src/prime_rl/value/replay.py) |
| When does the moving policy reference update, where is it scored, and how is it restored? | [EMA reference placement](ema-placement.md) | [EMA state](../src/prime_rl/trainer/rl/ema.py) · [Dedicated worker](../src/prime_rl/trainer/rl/ema_worker.py) |

## Running and extending the engine

| Question | Guide | Implementation or operator instructions |
| --- | --- | --- |
| Which TOML setting wins, and what does each role receive? | [Configuration](configuration.md) | [Typed schemas](../packages/proximax-configs/src/prime_rl/configs/) · [Maintained recipes](../configs/native/README.md) |
| How do batches travel to the trainer and weights get back to inference? | [Runtime architecture](overview.md) | [Batch transport](../src/prime_rl/transport/) · [Weight publication](../src/prime_rl/trainer/rl/broadcast/) |
| Which model and backend combinations can serve and train? | [Inference engines](inference.md) · [Attention selection](attention.md) · [Modeling, LoRA and multimodal](advanced.md) | [Serving adapters](../src/prime_rl/inference/) · [Trainer models](../src/prime_rl/trainer/models/) |
| How should I split a fixed allocation, or investigate a throughput drop? | [Scaling and parallelism](scaling.md) | [Pipeline sizing](../internal/pipeline_sizing/README.md) · [Throughput diagnosis](../internal/THROUGHPUT.md) |
| What happens to workers, samples and checkpoints when an elastic node leaves? | [Elastic execution](elastic-execution.md) | [Operator guide](../internal/elastic_run/README.md) · [Recovery utilities](../internal/elastic_run/recovery.py) |

## Tasks and harnesses

Single-response runs and multi-turn debates can share the same proof questions. To change how answers are scored, start with the task's grader. To change who sees each argument, start with the harness. To change which tokens receive credit for that score, start with the learning rule. [Task packages](../tasks/README.md) · [Harness configuration](configuration.md#rollout-harnesses)

| Example | Where to look |
| --- | --- |
| Reasoning Gym puzzles, generator and scoring | [Adapting the task](start/adapt-a-task.md) · [Task source](../tasks/rg_mix/) |
| Nemotron proof questions, rubrics and judge inputs | [Nemotron proof task](nemotron-proof-task.md) · [Task source](../tasks/nemotron/) |
| Proposer, Adversary and Ally turns, visibility and role credit | [Duel protocols](duel-protocols.md) · [Duel role credit](duel-rl.md) · [Extension package](../packages/duel_rl/) |

## Changing the implementation

Start with the smallest test that crosses the boundary you changed. The value-target tests cover token alignment and returns. The native lifecycle test verifies that separately launched roles train, save and resume together. The development guide also covers adding a model and testing weight publication. [Value checks](../tests/unit/value/) · [Native lifecycle test](../tests/integration/test_native_profile.py) · [Development guide](development.md) · [Contributor instructions](../AGENTS.md)
