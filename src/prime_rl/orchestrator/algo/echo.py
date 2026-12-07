from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Callable

from prime_rl.configs.algorithm import EchoAlgoConfig
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.trajectories import iter_trainable_branches, materialize_branch_sample
from prime_rl.utils.utils import import_object

if TYPE_CHECKING:
    import verifiers.v1 as vf

    from prime_rl.configs.value import ValueFunctionConfig
    from prime_rl.orchestrator.types import Rollout
    from prime_rl.utils.client import InferencePool
    from prime_rl.value.client import ValueEvaluatorClient


class EchoAlgorithm(GRPOAlgorithm):
    """GRPO on action tokens, plus weighted CE on env-provided tokens of
    later turns (tool output, user feedback), selected by message role —
    tool-response bodies at the vetted default. Selected tokens feed the
    ``ce`` loss component at their role's ``alpha`` and stay outside the rl
    mask and its denominator. An optional user filter narrows the selection
    per rollout (e.g. dropping tool-output warnings)."""

    def __init__(
        self,
        config: EchoAlgoConfig,
        policy_pool: InferencePool,
        *,
        value_evaluator: ValueEvaluatorClient | None = None,
        value_config: ValueFunctionConfig | None = None,
        policy_seq_len: int | None = None,
    ):
        super().__init__(
            config,
            policy_pool,
            value_evaluator=value_evaluator,
            value_config=value_config,
            policy_seq_len=policy_seq_len,
        )
        self.role_weights = {
            role: role_config.alpha
            for role in ("system", "user", "assistant", "tool")
            if (role_config := getattr(config.roles, role)) is not None
        }
        self.filter_fn: Callable[..., list[list[bool]]] | None = None
        if config.filter is not None:
            self.filter_fn = partial(import_object(config.filter.import_path), **config.filter.kwargs)

    async def score_rollout(self, rollout: Rollout) -> None:
        # Observation weighting is rollout-local; the group-relative GRPO
        # baseline is inherited unchanged as ``score_group``.
        self._weight_observations(rollout)

    def _weight_observations(self, rollout: Rollout) -> None:
        """Write each sample's ``ce_weights`` stream over the env-provided
        observation tokens of later turns. Provenance is structural under v1:
        within a branch, the non-sampled nodes that follow the first model
        response (tool output, user feedback) are the env-provided
        observations — each such node's tokens get its message role's weight,
        narrowed by the optional user filter. The initial prompt (before the
        first response) is excluded. Selected tokens have ``mask`` False, so ce
        is the only component that trains them; samples where nothing is
        selected ship no ce stream.

        Content granularity: when a node carries the renderer's per-token
        ``is_content`` (``MessageNode.is_content``, parallel to ``token_ids``),
        only the message-body tokens are weighted — the chat-template scaffold
        (role tags, separators, tool-response wraps) is excluded. Nodes without
        attribution (the default renderer, or relay turns with no token ids)
        fall back to weighting the whole non-sampled span."""
        branches = list(iter_trainable_branches(rollout, include_context=True))
        action_branches = [branch for branch, mask in branches if any(mask)]
        action_samples = {branch.index: sample for branch, sample in zip(action_branches, rollout.samples, strict=True)}
        filter_masks = self._filter_masks(rollout, branches, action_branches) if self.filter_fn is not None else None
        # A shared prefix has one physical observation even when the trace forks.
        # Branch-specific filters may retain different portions. Give each selected
        # token to the first eligible branch rather than counting each copy.
        claimed = {} if len(branches) > 1 else None
        observation_samples = []
        for branch, mask in branches:
            sample = action_samples.get(branch.index)
            if filter_masks is not None and branch.index not in filter_masks:
                continue
            keep_mask = filter_masks[branch.index] if filter_masks is not None else None
            weights = [0.0] * len(mask)
            offset = 0
            seen_response = False
            for node in branch.nodes:
                span = len(node.token_ids)
                role = node.message.role
                if seen_response and not node.sampled and role in self.role_weights:
                    weight = self.role_weights[role]
                    # Per-token content granularity when the renderer attributed it; otherwise
                    # the whole node span (is_content empty -> fall back to current behavior).
                    has_content = len(node.is_content) == span
                    if claimed is not None and id(node) not in claimed:
                        claimed[id(node)] = bytearray(span)
                    owned = claimed[id(node)] if claimed is not None else None
                    for i in range(offset, offset + span):
                        if has_content and not node.is_content[i - offset]:
                            continue
                        if keep_mask is not None and not keep_mask[i]:
                            continue
                        if owned is not None:
                            if owned[i - offset]:
                                continue
                            owned[i - offset] = 1
                        weights[i] = weight
                if node.sampled and span:
                    seen_response = True
                offset += span
            if sample is not None:
                sample.ce_weights = weights if any(weights) else None
            elif any(weights):
                sample = materialize_branch_sample(
                    branch,
                    mask,
                    env_name=rollout.env_name,
                    temperatures=[1.0] * len(mask),
                    capture_policy_versions=True,
                )
                sample.ce_weights = weights
                observation_samples.append(sample)
        rollout.observation_samples = tuple(observation_samples)

    def _filter_masks(self, trace: vf.Trace, branches: list, action_branches: list) -> dict[int, list[bool]]:
        """Physical-branch masks can select new observation-only leaves. An older
        action-branch filter retains exactly the target set it explicitly selected."""
        assert self.filter_fn is not None
        masks = self.filter_fn(trace)
        selected = [branch for branch, _ in branches]
        if isinstance(masks, list) and len(masks) == len(action_branches):
            selected = action_branches
        if not isinstance(masks, list) or len(masks) != len(selected):
            got = len(masks) if isinstance(masks, list) else type(masks).__name__
            raise ValueError(
                f"echo filter must return one keep-mask per trainable branch: got {got}, expected {len(selected)}"
            )
        for branch, mask in zip(selected, masks, strict=True):
            expected = len(branch.token_ids)
            if not isinstance(mask, list) or len(mask) != expected:
                got = len(mask) if isinstance(mask, list) else type(mask).__name__
                raise ValueError(
                    f"echo filter mask for branch {branch.index} must span the branch's tokens: "
                    f"got {got}, expected {expected}"
                )
        return {branch.index: mask for branch, mask in zip(selected, masks, strict=True)}
