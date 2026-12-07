# Choosing an objective

For a task with a grader, make two choices. Under `[orchestrator.algo]`, choose how the policy earns credit, such as mean-baseline GRPO or MaxRL. Under `[trainer.loss]`, choose how the learner uses that credit. Both algorithms work with the default policy loss. If one policy plays several roles with opposing rewards, a per-environment `duel_rl` rule can assign each speaker credit for its own actions. [From rewards to a policy update](from-rewards-to-updates.md) · [Duel role credit](../duel-rl.md)

To try MaxRL in the policy-only reverse-text recipe, replace the entire `[orchestrator.algo]` table below the renderer settings. The previous `baseline` field belongs to GRPO. [Reverse-text policy recipe](../../configs/native/reverse_text_policy.toml)

```toml
[orchestrator.algo]
type = "max_rl"
```

## Regularize an asynchronous policy

For asynchronous RL, **EMA KL is the preferred starting point**. Keep the chosen credit rule and add this table to the combined recipe.

```toml
[trainer.loss.ema_kl]
coefficient = 0.01
decay = 0.95
```

For one sampled action at its recorded history, let $q$ be its probability under the serving policy, $p$ its probability under the current policy and $e$ its probability under an exponential moving average (EMA) of the policy weights. The trainer compares $p$ with two different policies.

- **The policy that sampled the answer.** Serving workers can be behind the trainer. The default loss skips the policy-gradient term when the action probability has already moved too far in the direction its advantage encourages. Accepted terms use the full $p/q$. A separate squared log-ratio penalty measures drift from the sampler, with coefficient `kl_tau = 0.001`.
- **The moving reference.** EMA KL adds a penalty on each eligible RL token using its token weight, even if the policy-gradient gate skipped that action. The sampled estimate uses an uncapped $p/q$. Its expectation gives the reverse KL from the current policy to the EMA if the sampler can generate every action with positive policy or reference probability. Top-k sampling can exclude such actions.

The EMA coefficient defaults to zero. In the example above it is 0.01, including when MaxRL rescales the advantage by the group's pass rate. [Loss and assumptions](../algorithms.md#reinforce-and-ema-kl)

The trainer scores a microbatch against frozen EMA weights and advances the reference after each optimizer update. By default the reference shares the policy trainer GPUs. A dedicated group with its own parallel layout can score it when memory is tight. Full checkpoints carry the reference forward on resume. [EMA placement](../ema-placement.md)

## Change how sampled actions train

**Score centering** adjusts the policy score, the gradient of an action's log probability. Capping importance weights can shift its weighted mean. Select `trainer.loss.type = "reinforce"` and enable `score_centering` to subtract an estimate of that mean. The default `importance_cap` is 2. The sampler records its most likely token IDs and their probabilities, and the trainer scores those same IDs. It sums over these candidates and approximates the remaining probability mass. The reported tail masses show how much mass needs approximating.

**Sampler Replay** lets the learner reuse the activations that generated the rollout. It substitutes them during the learner's forward pass. Activation trust weighting reduces a token's gradient when the live and recorded states disagree. The update weights the replayed token's log probability by its advantage and trust. Capture includes prompt positions and can dominate storage. Check the supported model, inference layout and shared-directory requirements before choosing it. [Sampler objectives and settings](../algorithms.md#score-centering-and-sampler-replay)

## Choose a baseline for long answers

A critic predicts return **before each action**. Under the default discount and lambda settings, an action in a successful answer with reward $1$ and predicted value $0.7$ earns advantage $0.3$. The independent value trainer learns the target $1$ from its own replay buffer. [Using a critic](using-a-critic.md)

Generalized advantage estimation (GAE) can bootstrap from later value predictions. Separate lambda settings govern policy credit and critic targets. An omitted GRPO baseline resolves to `value` when the critic is enabled. Explicit `mean` keeps group credit while training the critic. [Targets](../value-functions.md#trajectory-and-target-contract) · [Value evaluator placement](../value-functions.md#runtime-topology)

Privileged critic inputs can include a task-provided reference answer or other attempts and their rewards. Only the critic sees that context. TETHER mixes a group baseline with the critic prediction and, in adaptive mode, fits the mixing coefficient on earlier rollouts. [Privileged context](../value-functions.md#optional-privileged-value-context) · [TETHER](../value-functions.md#baselines)

## Learn from demonstrations or observations

| Available supervision | What to use |
| --- | --- |
| A frozen teacher can score tokens the policy sampled | `opd` compares the policy with the teacher on those tokens. |
| An expert demonstration can guide a second scoring pass | `opsd` uses the same policy to rescore its tokens with the demonstration in context. |
| A frozen model generates answers to imitate | Online `sft` trains on those answers. |
| A dataset already contains the answers | Standalone SFT trains on the saved examples. |
| The environment returns observations worth predicting, such as tool replies | ECHO adds cross-entropy on selected observation tokens to reward-based action credit. |

The algorithm reference lists the model and configuration requirements for each option. [Algorithm choices](../algorithms.md#the-algorithms) · [Dataset SFT](../training.md#sft-trainer)
