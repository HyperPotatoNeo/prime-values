"""Explicit missing-reward contract shared by scalar group-credit algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prime_rl.orchestrator.types import Rollout


def resolved_reward_group(group: list[Rollout], *, required: bool) -> list[Rollout]:
    if not required:
        if any("prime_rl_reward" in rollout.info for rollout in group):
            raise ValueError("info.prime_rl_reward requires require_resolved_reward=true")
        return group
    resolved = []
    for rollout in group:
        contract = rollout.info.get("prime_rl_reward")
        if not isinstance(contract, dict) or type(contract.get("resolved")) is not bool:
            raise ValueError("require_resolved_reward needs info.prime_rl_reward.resolved as a boolean")
        if contract["resolved"]:
            resolved.append(rollout)
    for rollout in group:
        excluded = not rollout.info["prime_rl_reward"]["resolved"] or len(resolved) < 2
        rollout.info["prime_rl_reward_exclude"] = excluded
        if excluded:
            rollout.assign_advantages(0.0)
    return resolved if len(resolved) >= 2 else []
