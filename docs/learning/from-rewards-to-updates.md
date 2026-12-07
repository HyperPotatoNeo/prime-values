# From rewards to a policy update

Imagine asking a model to reverse the string `abc` four times. One reply contains `<reversed_text>cba</reversed_text>`. The other three omit the tags. The grader gives the exact reversal a **reward** of 1 and the untagged replies 0. Tagged near matches can also earn partial credit. To update the policy, Proximax has to decide how much credit each answer earns, which tokens belong to it, and how likely the current policy is to produce them.

## Give each answer credit

The four attempts at the same prompt form a **group**. A baseline estimates the reward an answer would ordinarily earn. Subtracting it gives the **advantage**. A positive advantage encourages the policy to repeat the sampled actions and a negative one discourages them.

[![Four answers receive rewards of 1, 0, 0 and 0. Subtracting the group mean of 0.25 gives advantages of 0.75, −0.25, −0.25 and −0.25.](../assets/group-credit.svg)](../assets/group-credit.svg "Open figure at full size")

The rewards are $[1,0,0,0]$, so the group mean is $0.25$. The choice of credit rule changes how strongly each answer affects the update.

| Credit rule | Advantage of the successful answer | Advantage of each failed answer |
| --- | --- | --- |
| GRPO with the group mean | $1-0.25=0.75$ | $0-0.25=-0.25$ |
| GRPO with a leave-one-out baseline | $1-0=1$, since all three siblings failed | $0-1/3=-1/3$, since one sibling succeeded |
| MaxRL | $0.75/0.25=3$ | $-0.25/0.25=-1$ |

Mean-baseline GRPO uses the reward difference directly. MaxRL divides that difference by the mean, giving a rare success more weight. It gives zero credit when the group mean is zero. If all four answers succeed, all three rules give them zero relative advantage, and the task still records four successes. [Group baselines](../../src/prime_rl/orchestrator/algo/advantage.py) · [MaxRL](../../src/prime_rl/orchestrator/algo/max_rl.py)

## Follow one sampled token

### Which tokens earn credit?

Take one token from the successful answer. Under mean-baseline GRPO, every eligible action token in that answer receives the same advantage of $0.75$. The prompt is also in the training record because the model needs it to predict the answer. An action mask identifies the tokens the model generated. If the interaction branches, two continuations may need the same earlier model response as context. Proximax gives each shared action one owner for credit while preserving its tokens in both histories. [Training sample construction](../../src/prime_rl/orchestrator/trajectories.py)

### How much has the policy changed?

Suppose the serving policy assigned our token probability $q=0.50$ when it sampled it. The record preserves that score. By the time the trainer reads the batch, the current policy may have changed. It scores the same token after the same history and finds $p=0.55$. The **importance ratio** is $p/q=1.10$. At unit token weight, this token contributes $-0.75\times1.10=-0.825$ to the policy-gradient loss before adding the drift penalty and dividing by the eligible-token count. The optimizer minimizes this loss.

If $p$ had already risen to $0.80$, the probability increase $p-q=0.30$ would exceed the default positive-advantage threshold of $0.20$. The trainer would skip that token's policy-gradient term. Its drift penalty and its place in the denominator would still count. [Default RL loss](../algorithms.md#default-rl-loss)

### What sets the scale of the loss?

The trainer divides the summed RL loss by the global number of eligible RL tokens. A longer answer can therefore contribute more terms than a shorter one with the same advantage. [Token counts](../../src/prime_rl/trainer/rl/normalization.py)

Other algorithms can send additional supervision in the same batch. For example, ECHO can teach the model to predict a tool reply using cross-entropy. That term has its own eligible-token count, so adding tool tokens leaves the scale of the action gradient unchanged. [Loss components](../algorithms.md#loss-components)

## Read a recipe

The reverse-text recipe sets `group_size`, `batch_size` and `max_inflight_rollouts` to eight. To compare four answers at a time, set `group_size = 4` and keep the other two settings at eight. Two groups now fill one batch. For sixteen answers per prompt, the rollout batch size must be a multiple of sixteen and the in-flight limit must allow at least one full group. Raising only the in-flight limit allows more work to overlap without changing group or batch size. A rollout can count toward the batch and still supply zero tokens to the trainer if the default post-batch filter removes it because all of its advantages are zero. [Reverse-text recipe](../../configs/native/reverse_text_policy.toml) · [Filters](../algorithms.md#filters)

Next, choose how the trainer uses the credit and what additional evidence it needs. [Choosing an objective](choosing-an-objective.md)
