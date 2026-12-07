from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from prime_rl.configs.algorithm import OPSDAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.utils.async_utils import wait_for_scoring

if TYPE_CHECKING:
    from renderers.base import Renderer, Tokenizer

    from prime_rl.orchestrator.types import Rollout
    from prime_rl.transport import TrainingSample
    from prime_rl.utils.client import InferencePool


@dataclass(frozen=True)
class _PromptEdit:
    original: list[int]
    conditioned: list[int]

    def score_input(self, sample: TrainingSample, context: str) -> list[int]:
        end = len(self.original)
        if True not in sample.mask:
            raise ValueError(f"OPSD needs at least one recorded action to score ({context})")
        if not end or sample.token_ids[:end] != self.original or any(sample.mask[:end]):
            raise ValueError(f"OPSD renderer does not match the recorded unsampled prompt ({context})")
        if not self.conditioned or self.conditioned == self.original:
            raise ValueError(f"OPSD demonstration produced no conditioned prompt change ({context})")
        return self.conditioned + sample.token_ids[end:]

    def project(self, scores: list[float]) -> list[float]:
        # Rewritten prompt tokens have no actor targets. The first action is
        # scored with the complete conditioned prompt as its causal context.
        return [0.0] * len(self.original) + scores[len(self.conditioned) :]


def _render_prompt_edit(renderer: Renderer, hint: dict, messages: list[dict], tools: list[dict] | None) -> _PromptEdit:
    conditioned = [hint, *messages]
    if messages[0]["role"] == "system":
        original = messages[0]["content"]
        if isinstance(original, list):
            # Preserve part boundaries. Each renderer owns their separators.
            if original and original[0]["type"] == "text":
                first, *rest = original
                content = [{**first, "text": hint["content"] + "\n\n" + first["text"]}, *rest]
            else:
                content = [{"type": "text", "text": hint["content"]}, *original]
        else:
            content = hint["content"] + ("\n\n" + original if original else "")
        conditioned = [{**messages[0], "content": content}, *messages[1:]]
    return _PromptEdit(
        renderer.render_ids(messages, tools=tools, add_generation_prompt=True),
        renderer.render_ids(conditioned, tools=tools, add_generation_prompt=True),
    )


class OPSDAlgorithm(Algorithm):
    """On-policy self-distillation (SDFT). The teacher *is* the live policy,
    conditioned on an expert demonstration — no separate model, no extra
    deployment.

    Each sample is prefill-scored under the policy with the demonstration
    rendered in the initial system context. Projecting the
    demo-conditioned logprobs back onto the physical action positions
    yields ``ref_logprobs`` for the trainer. No scalar advantage is assigned."""

    action_loss_type = "ref_kl"

    def __init__(self, config: OPSDAlgoConfig, policy_pool: InferencePool):
        super().__init__(config, policy_pool)
        self.pending_reference_cleanup: set[asyncio.Future] = set()
        self.demo_key = config.demo_key
        self.template = config.template
        self.renderer_config = config.renderer
        self._option_renderers: OrderedDict[str, Renderer] = OrderedDict()
        self._render_lock = asyncio.Lock()
        self.tokenizer: Tokenizer | None = None
        self.renderer: Renderer | None = None  # opsd builds its own in setup()
        # Self-distillation: the teacher *is* the live policy. Scoring against
        # the shared policy pool tracks its current weights, model name, and
        # endpoint churn for free.
        self.teacher_pool = self.policy_pool

    async def setup(self) -> None:
        """Load the policy tokenizer and the renderer used to replay branch prompts."""
        from renderers.base import create_renderer, load_tokenizer

        self.tokenizer = load_tokenizer(self.policy_pool.tokenizer_name)
        self.renderer = create_renderer(self.tokenizer, self.renderer_config)
        self._option_renderers.clear()

    def _renderer_for(self, kwargs) -> Renderer:
        from renderers.base import create_renderer

        assert self.renderer is not None, "renderer not built — Algorithm.setup() must run first"
        if not kwargs:
            return self.renderer
        key = json.dumps(kwargs, sort_keys=True)
        if key not in self._option_renderers:
            self._option_renderers[key] = create_renderer(
                self.tokenizer, self.renderer_config, chat_template_kwargs=kwargs
            )
            if len(self._option_renderers) > 8:
                self._option_renderers.popitem(last=False)
        self._option_renderers.move_to_end(key)
        return self._option_renderers[key]

    def _demonstration(self, rollout: Rollout) -> str:
        demonstration = rollout.info.get(self.demo_key)
        if demonstration is None:
            demonstration = getattr(rollout.task.data, self.demo_key, None)
        if demonstration is None:
            raise ValueError(
                f"opsd requires '{self.demo_key}' in the trace info dict or on the task "
                f"(env '{rollout.env_name}', task {rollout.task.data.idx})."
            )
        return demonstration

    def _prompt_edits(self, rollout: Rollout, hint: dict, context: str) -> list[_PromptEdit]:
        from verifiers.v1.clients.train import tool_to_wire
        from verifiers.v1.dialects.chat import message_to_wire

        agent = rollout.agent.config
        inherited = getattr(agent.sampling, "chat_template_kwargs", None)
        if not rollout.nodes:
            # Legacy token rows can use the task prompt only if its complete
            # render matches the physical boundary on every branch.
            task = rollout.task.data
            if rollout.tools or task.prompt is None or task.prompt == [] or rollout.calls:
                raise ValueError(f"OPSD needs recorded prompt messages, tools and call ownership ({context})")
            messages = (
                [{"role": "user", "content": task.prompt}]
                if isinstance(task.prompt, str)
                else [message_to_wire(m) for m in task.prompt]
            )
            if task.system_prompt is not None:
                messages.insert(0, {"role": "system", "content": task.system_prompt})
            edit = _render_prompt_edit(self._renderer_for(inherited), hint, messages, None)
            end = len(edit.original)
            if any(end >= len(sample.mask) or not sample.mask[end] for sample in rollout.samples):
                raise ValueError(f"OPSD task prompt does not match the first recorded action boundary ({context})")
            return [edit] * len(rollout.samples)

        # Materialization records node paths whenever a physical trace forks.
        layout = rollout.training_layout
        paths = layout.sample_node_indices if layout is not None else [range(len(rollout.nodes))]
        # The pinned native train client renders with the agent's resolved
        # sampling settings. ModelCall.sampling records a filtered request body.
        # Other producers can record effective renderer options on each call.
        options = {}
        if getattr(agent.client, "type", None) != "train":
            options = {call.node: getattr(call.sampling, "chat_template_kwargs", inherited) for call in rollout.calls}
        cached: dict[int, _PromptEdit] = {}
        edits = []
        for path in paths:
            first = next((offset for offset, i in enumerate(path) if rollout.nodes[i].sampled), None)
            if not first:
                raise ValueError(f"OPSD needs a recorded prompt followed by a sampled node ({context})")
            sampled = path[first]
            if sampled not in cached:
                nodes = [rollout.nodes[i] for i in path[:first]]
                messages = [message_to_wire(node.message) for node in nodes]
                tools = [tool_to_wire(tool) for tool in nodes[0].tools]
                renderer = self._renderer_for(options.get(sampled, inherited))
                edit = _render_prompt_edit(renderer, hint, messages, tools or None)
                # Verifiers stores the generation header on the sampled node,
                # where its physical (pre-deduplication) mask is false.
                mask = rollout.nodes[sampled].mask
                header_len = mask.index(True) if True in mask else len(mask)
                if len(edit.original) != sum(len(node.token_ids) for node in nodes) + header_len:
                    raise ValueError(f"OPSD renderer does not match the recorded generation boundary ({context})")
                cached[sampled] = edit
            edits.append(cached[sampled])
        return edits

    async def score_rollout(self, rollout: Rollout) -> None:
        if not rollout.samples:
            return
        pool = self.teacher_pool
        hint = {"role": "system", "content": self.template.format(demonstration=self._demonstration(rollout))}
        context = f"env={rollout.env_name!r}, task={rollout.task.data.idx}"

        def prepare():
            edits = self._prompt_edits(rollout, hint, context)
            return [
                (sample, edit, edit.score_input(sample, context))
                for edit, sample in zip(edits, rollout.samples, strict=True)
            ]

        # Queue on the event loop. A cancelled waiter cannot stop a running
        # encode, so the worker owns the tokenizer until it has actually exited.
        await self._render_lock.acquire()
        work = asyncio.create_task(asyncio.to_thread(prepare))
        self.pending_reference_cleanup.add(work)

        def render_done(future: asyncio.Future) -> None:
            self._render_lock.release()
            self.pending_reference_cleanup.discard(future)
            if not future.cancelled():
                future.exception()  # Retrieve errors even when the waiter was cancelled.

        work.add_done_callback(render_done)
        inputs = await asyncio.shield(work)

        async def score_sample(sample: TrainingSample, edit: _PromptEdit, token_ids: list[int]) -> None:
            from openai import APIStatusError

            try:
                scores = await pool.score(token_ids)
            except APIStatusError as error:
                error.add_note(
                    f"OPSD reference request ({context}, physical_tokens={len(sample.token_ids)}, "
                    f"conditioned_tokens={len(token_ids)}, requested_output_tokens=1)"
                )
                raise
            if len(scores) != len(token_ids):
                raise ValueError(f"OPSD reference score count differs from input length ({context})")
            sample.ref_logprobs = edit.project(scores)

        await wait_for_scoring(
            [asyncio.create_task(score_sample(*args)) for args in inputs],
            reference_cleanup=self.pending_reference_cleanup,
        )
