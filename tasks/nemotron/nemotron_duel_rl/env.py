"""Native verifiers environment exported by the Nemotron Duel plugin."""

import asyncio
import os
from contextlib import AsyncExitStack, asynccontextmanager

from pydantic import BaseModel, Field, model_validator
from verifiers.v1.env import Env
from verifiers.v1.envs.single_agent.env import SingleAgentEnvConfig
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.runtimes import runtime_is_local

from prime_rl.duel.harness import DuelEnv as BaseDuelEnv

__all__ = ["DuelEnv", "NemotronDuelEnvConfig"]


def _fields(value):
    # A plugin may be constructed with already-validated taskset or agent models.
    return value.model_dump(exclude_unset=True) if isinstance(value, BaseModel) else value or {}


class NemotronDuelEnvConfig(SingleAgentEnvConfig):
    """Bind the concrete harness to its task before verifiers validates the taskset."""

    game: dict | None = Field(default=None, exclude_if=lambda game: game is None)
    """Derived, persisted schedule for comparing resolved shared-judge recipes."""

    @model_validator(mode="after")
    def resolve_game(self):
        expected = self.taskset.task.duel_rl.shared_game if getattr(self.agent.harness, "shared_judge", None) else None
        if self.game is not None and self.game != expected:
            raise ValueError("Persisted game descriptor differs from the resolved Duel schedule")
        self.game = expected
        return self

    @model_validator(mode="before")
    @classmethod
    def bind_shared_judge(cls, data):
        raw = _fields(data)
        agent = _fields(raw.get("agent"))
        harness = _fields(agent.get("harness"))
        taskset = _fields(raw.get("taskset"))
        task = _fields(taskset.get("task"))
        if harness.get("shared_judge") is None:
            if task.get("shared_policy_judge"):
                raise ValueError("shared_policy_judge requires the shared_judge harness configuration")
            return data
        if harness.get("id") != "nemotron_duel_rl" or taskset.get("id") not in (
            "nemotron_duel_rl",
            "nemotron_duel_buckets",
        ):
            raise ValueError("shared_judge requires the Nemotron Duel harness and taskset")
        if task.get("shared_policy_judge", True) is not True:
            raise ValueError("The task and harness disagree on shared_policy_judge")
        probability = task.get("sol_reward_probability", 0)
        task = {
            "judge_profile": "proof_review",
            "qwen_verdict_followup": False,
            "sol_api_failure_zero": False,
            "sol_reward_probability": probability,
            "sol_mode": "sync" if probability else "off",
            **task,
            "shared_policy_judge": True,
        }
        return {**raw, "taskset": {**taskset, "task": task}}

    @property
    def trains_judge_groups(self) -> bool:
        shared = getattr(self.agent.harness, "shared_judge", None)
        return shared is not None and shared.mode == "sparse_rl" and self.taskset.task.probability > 0

    def validate_training_algorithm(self, algo, *, value_function=False):
        shared = getattr(self.agent.harness, "shared_judge", None)
        weight = getattr(algo, "judge_loss_weight", None)
        if shared is None:
            if weight is not None:
                raise ValueError("judge_loss_weight requires a shared_judge harness")
            return
        if value_function:
            raise ValueError("The shared judge requires group actor credit without a value service")
        if algo.type != "duel_rl" or algo.sampling.source != "policy" or algo.baseline.type != "mean":
            raise ValueError("Shared-judge training requires policy-sourced duel_rl with a mean actor baseline")
        if self.agent.model is not None or self.agent.client is not None:
            raise ValueError("A shared training judge must inherit the live training policy and client")
        if getattr(self.taskset.task.duel_rl.standard_renderer, "enable_thinking", True) is False:
            raise ValueError("A shared training judge requires thinking-enabled policy rendering")
        sampling = self.agent.sampling
        if (
            sampling is not None
            and sampling.max_tokens is not None
            and sampling.max_tokens != self.taskset.task.duel_rl.max_turn_budget
        ):
            raise ValueError("Shared policy sampling.max_tokens must match the harness's maximum actor budget")
        if self.trains_judge_groups and weight is None:
            raise ValueError("Sparse judge training at positive audit probability requires judge_loss_weight")
        if shared.mode == "readout_only" and weight is not None:
            raise ValueError("judge_loss_weight applies only to sparse_rl")


class _SealableInterception:
    """Borrow the native slot; only its owning episode may seal an ambiguous terminal call."""

    def __init__(self, agent):
        self.delegate = agent.interception
        self.local = runtime_is_local(agent.runtime_config)

    @asynccontextmanager
    async def acquire(self, session):
        async def seal():
            handlers = tuple(session.tasks)
            session.release()
            if handlers:
                await asyncio.gather(*handlers, return_exceptions=True)

        async with AsyncExitStack() as stack:
            delegate = self.delegate
            if delegate is None:
                delegate = await stack.enter_async_context(InterceptionServer(requires_tunnel=not self.local))
            slot = await stack.enter_async_context(delegate.acquire(session))
            session.ctx._turn.seal = seal
            try:
                yield slot
            finally:
                session.ctx._turn.seal = None


class DuelEnv(BaseDuelEnv, Env[NemotronDuelEnvConfig]):
    def __init__(self, config):
        if type(config) is SingleAgentEnvConfig:
            # Old native callers construct this plugin with the base verifier config.
            config = NemotronDuelEnvConfig.model_validate(
                {name: getattr(config, name) for name in config.model_fields_set}
            )
        super().__init__(config)

    async def start(self):
        task = getattr(self.config.taskset, "task", None)
        if getattr(task, "shared_policy_judge", False) and task.probability and not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Positive shared-judge audit probability requires OPENAI_API_KEY in the rollout worker")
        await super().start()

    async def run(self, task, agents):
        shared = getattr(agents.agent.config.harness, "shared_judge", None)
        if shared is not None:
            roles = len(task.config.duel_rl.roles)
            timeout = task.data.timeout
            # Native tasksets allow two hours per sequential call. Preserve caller overrides.
            if timeout.agent == 7200 * roles:
                draws = shared.target_draws(task.config.probability > 0)
                timeout = timeout.model_copy(update={"agent": 7200 * (roles + draws)})
                task = type(task)(task.data.model_copy(update={"timeout": timeout}), task.config)
            agent = agents.agent
            original = agent.interception
            agent.interception = _SealableInterception(agent)
            try:
                return await super().run(task, agents)
            finally:
                agent.interception = original
        return await super().run(task, agents)
