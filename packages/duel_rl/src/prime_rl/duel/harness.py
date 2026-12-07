"""Native verifiers environment and exact-token policy turns shared by Duel tasks."""

import json
from asyncio import CancelledError
from collections.abc import Awaitable, Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field

from openai import APIConnectionError
from renderers.configs import AutoRendererConfig, CustomRendererConfig
from renderers.custom import load_custom_renderer
from verifiers.v1.clients import ModelContext, TrainClientConfig
from verifiers.v1.envs.single_agent.env import SingleAgentEnv

from .protocol import Turn
from .renderer import DuelRLRenderer
from .trajectory import sampled_turn_calls


@dataclass
class _TurnState:
    active: bool = False
    ambiguous: bool = False
    seal: Callable[[], Awaitable[None]] | None = None


@dataclass(frozen=True)
class DuelModelContext(ModelContext):
    """The native harness and interceptor share this episode's private sampling object."""

    _turn: _TurnState = field(default_factory=_TurnState, init=False, repr=False, compare=False)


class DuelEnv(SingleAgentEnv):
    async def run(self, task, agents):
        agent = agents.agent
        ctx = agent.ctx
        config = agent.config
        client = ctx.client
        # Existing Duel harnesses use the private turn budget even with an explicitly
        # configured renderer. Installing the envelope renderer is a separate opt-in.
        if getattr(agent.harness, "USES_DUEL_TOKEN_ENVELOPE", False) and isinstance(client, TrainClientConfig):
            native = client.renderer or AutoRendererConfig()
            if not (
                isinstance(native, CustomRendererConfig) and load_custom_renderer(native.import_path) is DuelRLRenderer
            ):
                # Only this episode intercepts token envelopes. Keep the selected endpoint and model,
                # and record the very same client on the wire trace before the agent starts.
                wrapped = CustomRendererConfig(
                    import_path="prime_rl.duel.renderer.DuelRLRenderer",
                    standard_renderer={**native.model_dump(mode="json", exclude_unset=True), "name": native.name},
                )
                client = client.model_copy(update={"renderer": wrapped})
                agent.config = agent.config.model_copy(update={"client": client})
        # Keep the caller's config, the persisted AgentInfo and concurrent episodes
        # isolated from turn-local caps. verifiers imposes ctx.sampling on its wire.
        agent.ctx = DuelModelContext(ctx.model, client, ctx.sampling.model_copy(deep=True))
        try:
            await agent.run(task)
        finally:
            agent.ctx = ctx
            agent.config = config


@contextmanager
def turn_sampling(ctx, budget, *, seed: int | None = None):
    """Scope an optional seed and token cap to one sequential intercepted turn."""
    with ExitStack() as restore:
        if isinstance(ctx, DuelModelContext):
            # Check and mark synchronously on this episode's event loop.
            if ctx._turn.ambiguous:
                raise RuntimeError(
                    "A Duel turn with an unknown outcome may still reach its trace; close the episode before continuing"
                )
            if ctx._turn.active:
                raise ValueError("Concurrent Duel turns require a separate episode context for each branch")
            ctx._turn.active = True
            restore.callback(setattr, ctx._turn, "active", False)
        elif budget != ctx.sampling.max_tokens or seed is not None:
            raise ValueError("Turn-specific sampling requires the native DuelEnv")

        if budget != ctx.sampling.max_tokens:
            restore.callback(setattr, ctx.sampling, "max_tokens", ctx.sampling.max_tokens)
            ctx.sampling.max_tokens = budget
        if seed is not None:
            if type(seed) is not int or not -(2**63) <= seed < 2**64:
                raise ValueError("Turn seed must be an integer in the supported 64-bit range")
            # The pinned verifiers SamplingConfig keeps provider knobs in model_extra.
            # Its TrainClient reads this episode's sampling object for each intercepted turn.
            extras = ctx.sampling.model_extra
            if "seed" in extras:
                restore.callback(extras.__setitem__, "seed", extras["seed"])
            else:
                restore.callback(extras.pop, "seed")
            extras["seed"] = seed
        yield


async def sample_turn(client, ctx, trace, protocol, role, prompt, budget, *, seed: int | None = None):
    """Sample one intercepted policy turn and verify its physical tokens and policy provenance."""
    old_calls = len(trace.calls)
    # The envelope is scheduler data, never shown as text to the model.
    with turn_sampling(ctx, budget, seed=seed):
        try:
            await client.chat.completions.create(
                model=ctx.model,
                messages=[{"role": "user", "content": json.dumps({"version": 1, "prompt_ids": prompt})}],
                max_tokens=budget,
            )
        except (CancelledError, APIConnectionError):
            # Disconnecting the harness cannot retract an intercepted request. The episode
            # owner releases the session and seals its trace during teardown.
            if isinstance(ctx, DuelModelContext):
                ctx._turn.ambiguous = True
            raise
    calls = sampled_turn_calls(trace.calls[old_calls:])
    if len(calls) != 1:
        raise ValueError("interception did not record exactly one sampled duel_rl call")
    node_index = calls[0].node
    node = trace.nodes[node_index]
    branch = next((b for b in trace.branches if b.nodes[-1] is node), None)
    if branch is None:
        raise ValueError(f"duel_rl call has no terminal branch for sampled node {node_index}")
    output = [t for t, m in zip(node.token_ids, node.mask, strict=True) if m]
    if not output or len(node.logprobs) != len(output):
        raise ValueError("duel_rl response lacks physical samples/logprobs")
    if branch.token_ids != prompt + output:
        raise ValueError("native generation changed duel_rl's intended physical prefix")
    if len(output) > budget:
        raise ValueError("native generation exceeded duel_rl output budget")
    if not node.weight_versions:
        raise ValueError("duel RL requires actual per-token policy-version provenance")
    return Turn(role, prompt, output, protocol.visible(output), node_index)
