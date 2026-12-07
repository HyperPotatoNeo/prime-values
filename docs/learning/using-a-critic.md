# Using a critic

Suppose the policy is halfway through a solution. Given what it has written so far, how much reward should it expect? A **critic**, or value function, predicts that return before the next sampled action. It can give two tokens in the same answer different advantages, even when the grader awards a single point at the end.

With the default discount and lambda settings, a correct answer with reward 1 gives each eligible action a critic target of 1. If the critic predicted 0.7 before one of those actions, that action receives policy advantage $1 - 0.7 = 0.3$. If it predicted only 0.2 before an earlier action, that action receives 0.8. A separate critic optimizer learns from the targets. [Target and action-mask contract](../value-functions.md#trajectory-and-target-contract)

## Give the critic extra information

[![The policy sees the original prompt and its own prefix. The critic can also see private context and evaluates the same action positions.](../assets/value-context.svg)](../assets/value-context.svg "Open figure at full size")

Consider a math task with a reference solution. The task author can set `task.data.value_function_prompt` to that solution when building the task. The policy still has to solve the problem itself. The critic can compare the partial answer with the reference when estimating how likely the policy is to succeed. Only the critic receives the reference solution as an extra system message. The added prefix and the full policy branch must fit in the critic's context window. The critic computes no loss on the added prefix. The evaluator maps each prediction back to its original policy action. If the run also uses an EMA KL reference, it scores the ordinary policy inputs.

Another option, `value_function.privileged_context = "group_leave_one_out"`, shows the critic the other attempts in the group and their grades, excluding the attempt being evaluated and its grade. The evaluator must therefore wait for the whole group. The similarly named `leave_one_out` **reward baseline** simply subtracts the other attempts' mean reward and needs no critic. [Privileged inputs](../value-functions.md#optional-privileged-value-context) · [Group baselines](../value-functions.md#baselines)

## Add a critic to the first run

The four-GPU reverse-text recipe keeps the task and policy from the first tutorial. It adds one GPU to train the critic from rollout replay and one to evaluate requests while the critic trains. It selects the `value` baseline and sets `warmup_updates = 2`. During warmup, the policy keeps sampling to supply training data for the critic. The policy trainer starts receiving batches once the evaluator versions that scored the eligible samples reach the threshold. [Four-GPU recipe](../../configs/native/reverse_text_value.toml) · [Warmup and versions](../value-functions.md#warmup)

To measure what the critic learns while keeping GRPO's original credit assignment, explicitly set `baseline = {type = "mean"}` under `[orchestrator.algo]`. Compare critic predictions with targets on the same optimizer batches. To save an evaluator GPU with a supported dense critic, set `value_function.evaluator.placement = "trainer"`. Evaluation requests then share the value trainer's time and can queue behind an optimizer step. [Value metrics](../value-functions.md#monitoring) · [Placement and costs](../value-functions.md#runtime-topology)
