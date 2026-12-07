# Proximax handbook

Proximax trains language models from scored interactions. A **task** supplies a problem and grades the answer. A **harness** controls how the model interacts with that problem. A **learning rule** turns the graded outcome into credit for the model’s actions. You choose all three in a recipe, which also defines the workers that generate answers and update the policy.

## Start here

1. **Run your first policy update.** Ask a model to reverse a string. Preview the recipe on a laptop, then run it on a two-GPU host through the first completed optimizer step. [First run](start/first-run.md)
2. **Follow one prompt through the code.** See which component picks the problem, which grades the eight answers, and how updated weights reach the next round of inference. Each step links to its implementation. [Inside Proximax](package-guide.md)
3. **Change the task.** Generate a small Reasoning Gym dataset, change the instruction, then score two answers to the same puzzle. Both match the requested format. Only one solves the puzzle. [Adapt a task](start/adapt-a-task.md)

## How learning works

| If you want to understand… | Read |
| --- | --- |
| Why one correct answer and three failures can supply a gradient, and which tokens get that credit | [From rewards to a policy update](learning/from-rewards-to-updates.md) |
| How a grader, a teacher or an older policy can shape the update, and when to use EMA KL | [Choosing an objective](learning/choosing-an-objective.md) |
| How to estimate the return halfway through an answer, including when the critic can see more than the policy | [Using a critic](learning/using-a-critic.md) |

## Running experiments

Start with the two-GPU layout, then follow a four-node example as workers arrive. Once your run is underway, read the trainer log alongside the rollout metrics to tell whether the policy is learning, the grader is failing or the trainer is waiting for data. [Placing workers](experiments/placing-workers.md) · [Read a run](experiments/read-a-run.md)

## Technical reference

Look up a configuration field, a checkpoint guarantee or a model restriction. The reference connects each guide to the code that owns the behavior. It also shows where to add a task, extend a harness or change the learning rule. [Technical reference](reference.md) · [Repository layout](package-guide.md#read-the-checkout) · [Proximax source](../README.md) · [Build and browse the handbook locally](development.md#build-the-handbook)
