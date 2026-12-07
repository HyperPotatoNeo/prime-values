"""Orchestrator-side rollout filters for detecting degenerate generations.

Filters run after rollouts complete, inspecting token IDs and logprobs to
detect gibberish or repetition. Detection metrics are always tracked.
When enforce=True, detected rollouts are skipped entirely during training and
are not sent to the trainer. Reward is kept as-is for baseline calculation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol

from prime_rl.configs.orchestrator import FilterConfig
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.orchestrator.types import Rollout


@dataclass
class FilterResult:
    detected: bool
    keep_non_rl: bool = False


class RolloutFilter(Protocol):
    name: str
    enforce: bool

    def check(self, rollout: Rollout) -> FilterResult: ...


@dataclass
class GibberishFilter:
    """Flags rollouts containing rare tokens generated at high entropy.

    A token is flagged when both:
      - id(token) > token_id_threshold  (rare BPE token)
      - logprob(token) < -log(vocab_size) - logprob_offset  (high entropy)

    References:
      Section 5.2, https://arxiv.org/abs/2510.02387
    """

    name: str
    token_id_threshold: int
    logprob_threshold: float
    enforce: bool = False

    def check(self, rollout: Rollout) -> FilterResult:
        for branch in rollout.branches:
            # branch.{token_ids,logprobs,sampled_mask} are flat and mutually aligned; the raw
            # node arrays are not (node.logprobs covers only the sampled suffix, not the
            # generation-prompt scaffold that token_ids/mask also span).
            for token_id, logprob, sampled in zip(branch.token_ids, branch.logprobs, branch.sampled_mask):
                if not sampled:
                    continue
                if token_id > self.token_id_threshold and logprob < self.logprob_threshold:
                    return FilterResult(detected=True)
        return FilterResult(detected=False)


@dataclass
class RepetitionFilter:
    """Flags rollouts with pathological repetition loops.

    Counts consecutive tokens where logprob > log(prob_threshold), indicating
    the model is generating with very high confidence. When the streak reaches
    the window size, the rollout is flagged.

    References:
      Section 3.2, https://arxiv.org/abs/2506.13585
    """

    name: str
    window: int
    logprob_threshold: float
    enforce: bool = False

    def check(self, rollout: Rollout) -> FilterResult:
        for branch in rollout.branches:
            # Aligned branch streams (see GibberishFilter), and reset the streak per branch:
            # flat rollout.nodes interleaves distinct root->leaf paths (compaction/subagents),
            # so a per-node walk would run a streak across a branch boundary.
            consecutive = 0
            for logprob, sampled in zip(branch.logprobs, branch.sampled_mask):
                if not sampled:
                    continue
                if logprob > self.logprob_threshold:
                    consecutive += 1
                else:
                    consecutive = 0
                if consecutive >= self.window:
                    return FilterResult(detected=True)
        return FilterResult(detected=False)


@dataclass
class ZeroAdvantageFilter:
    """Flags rollouts whose advantage stream is all zero (e.g. all rollouts in
    a GRPO group earned the same reward, so the centered advantage collapses)."""

    name: str
    enforce: bool = True

    def check(self, rollout: Rollout) -> FilterResult:
        if rollout.advantages is not None and all(a == 0.0 for a in rollout.advantages):
            has_other_targets = bool(getattr(rollout, "observation_samples", ())) or any(
                any(weights)
                for sample in rollout.samples
                for weights in (sample.ce_weights, sample.ref_kl_weights)
                if weights is not None
            )
            return FilterResult(detected=True, keep_non_rl=has_other_targets)
        return FilterResult(detected=False)


def setup_filter(config: FilterConfig, vocab_size: int) -> RolloutFilter:
    """Create a RolloutFilter from a filter config."""
    if config.type == "gibberish":
        return GibberishFilter(
            name="gibberish",
            token_id_threshold=config.token_id_threshold,
            logprob_threshold=-math.log(vocab_size) - config.logprob_offset,
            enforce=config.enforce,
        )
    elif config.type == "repetition":
        return RepetitionFilter(
            name="repetition",
            window=config.window,
            logprob_threshold=math.log(config.prob_threshold),
            enforce=config.enforce,
        )
    elif config.type == "zero_advantage":
        return ZeroAdvantageFilter(
            name="zero_advantage",
            enforce=config.enforce,
        )
    raise ValueError(f"Unknown filter type: {config.type}")


def setup_filters(configs: list[FilterConfig], vocab_size: int, *, kind: str) -> list[RolloutFilter]:
    """Create RolloutFilters from a list of filter configs."""
    filters = [setup_filter(config, vocab_size) for config in configs]
    if filters:
        get_logger().info(f"Configured {len(filters)} {kind} rollout filter(s):")
        for config, filt in zip(configs, filters):
            mode = "Enforcing" if filt.enforce else "Monitoring"
            params = ", ".join(f"{k}={v}" for k, v in config.model_dump().items())
            get_logger().info(f"  {mode} {filt.name} filter ({params})")
    return filters


def apply_filters(filters: list[RolloutFilter], rollouts: list[Rollout]) -> None:
    """Flag ``Rollout``\\ s in place with per-filter detection + drop decision.

    Each rollout's ``filter_results`` dict records per-filter detection bools;
    only the first filter (in configured order) that detects the rollout is
    marked True, so detections are never double-counted. ``is_filtered`` is
    True iff any enforcing filter drops the whole rollout, including an enforcer that
    matches after an earlier monitoring-only match. Once a rollout has been
    detected, later monitoring filters are skipped (they could not change
    attribution or the drop decision), and checking stops at the first
    enforcing match. Reward and trajectory tokens are left untouched so the
    rollout can still contribute to baseline calculations and metric
    aggregation.
    """
    for rollout in rollouts:
        rollout.filter_results = {f.name: False for f in filters}
        rollout.is_filtered = False

    if not filters:
        return

    for rollout in rollouts:
        if getattr(rollout, "info", {}).get("prime_rl_duel_rl", {}).get("version") == 3:
            _filter_shared_streams(filters, rollout)
        else:
            _apply_rollout_filters(filters, rollout)


def shared_filter_views(rollout):
    """Project filter inputs onto actor and judge rows without touching physical source evidence."""
    from prime_rl.orchestrator.trajectories import iter_trainable_branches

    streams = {}
    for (branch, _), sample in zip(iter_trainable_branches(rollout), rollout.samples, strict=True):
        stream = "judge" if sample.judge_loss_weight is not None else "actor"
        if stream not in streams:
            streams[stream] = SimpleNamespace(
                branches=[], samples=[], advantages=[], filter_results={}, is_filtered=False, observation_samples=()
            )
        view = streams[stream]
        view.samples.append(sample)
        view.branches.append(branch)
        view.advantages.extend(sample.advantages)
    return streams


def _filter_shared_streams(filters, rollout):
    views = shared_filter_views(rollout)
    for stream, view in views.items():
        if stream in rollout.duel_stream_drops:
            continue
        view.filter_results = {f.name: False for f in filters}
        reason = _apply_rollout_filters(filters, view)
        if reason is not None:
            rollout.duel_stream_drops[stream] = reason
        for name, hit in view.filter_results.items():
            rollout.filter_results[name] |= hit
    rollout.is_filtered = all(stream in rollout.duel_stream_drops for stream in views)


def _apply_rollout_filters(filters, rollout):
    detected = False
    for filt in filters:
        if detected and not filt.enforce:
            continue
        result = filt.check(rollout)
        if not result.detected:
            continue
        if not detected:
            rollout.filter_results[filt.name] = True
            detected = True
        if filt.enforce:
            if result.keep_non_rl:
                # An ECHO observation can train even when its action advantages
                # vanish. Exclude these actions from both the RL loss and its divisor.
                for sample in rollout.samples:
                    sample.rl_weights = [0.0] * len(sample.token_ids)
                continue
            rollout.is_filtered = True
            return filt.name
    return None
