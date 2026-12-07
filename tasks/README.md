# Tasks

Choose a task for the questions and grader, a harness for the interaction, and an algorithm for how the policy learns from the result. For example, Nemotron can grade one proof directly, or the Duel harness can ask the policy to challenge and defend it before grading. The `duel_rl` algorithm then assigns each role credit for its own sampled tokens. [Configure a task and harness](../docs/configuration.md#rollout-harnesses)

| Task | Inputs | Examples |
| --- | --- | --- |
| [Nemotron proof](nemotron/) | Proof problems, prompt templates and judge rubrics | Grade a submitted proof directly, use the Oracle task, or consider a debate about the opening proof |
| [RG mix](rg_mix/) | A cached reasoning-gym dataset and its scorers | Score a single answer against a generated problem |

Reverse-text comes from the pinned Verifiers dependency. [Runnable configurations](../configs/native/README.md) · [Reusable Duel protocols](../packages/duel_rl/)
