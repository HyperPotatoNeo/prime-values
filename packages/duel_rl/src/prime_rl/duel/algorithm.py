"""Centered or role-wise MaxRL credit on physical Duel RL trajectories."""

from collections import defaultdict
from dataclasses import dataclass
from typing import cast

from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.duel.protocol import DuelProtocol
from prime_rl.duel.trajectory import duel_rl_roles
from prime_rl.duel.wire import canonical_duel_fields
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.trajectories import iter_trainable_branches
from prime_rl.value.credit import FLOAT32_MAX
from prime_rl.value.trajectory import RewardStream, ValueRewards


@dataclass(frozen=True)
class _RoleGrade:
    reward: float | None
    successes: int
    resolved: int
    train_policy: bool = True

    @property
    def eligible(self) -> bool:
        return self.reward is not None and self.resolved >= 2

    @property
    def uses_reward(self) -> bool:
        """The adversary opt-out retains KL and token weight on graded actions."""
        return self.eligible and self.train_policy

    @property
    def mean(self) -> float:
        return self.successes / self.resolved if self.resolved else 0.0

    def group_advantage(self, max_rl: bool) -> float:
        if not self.uses_reward:
            return 0.0
        centered = self.reward - self.mean
        if max_rl:
            return centered / self.mean if self.successes else 0.0
        return centered

    def max_rl_scale(self) -> float:
        """Difference of the two group MaxRL credits at fixed peer outcomes.

        With K peer wins and N resolved siblings, A(1) = N/(K+1) - 1.
        A(0) = -1 when K>0 and 0 otherwise. Thus scale*(R-V) differs
        from legacy MaxRL by a pre-action baseline at each policy token.
        This score-gradient identity is for undiscounted Monte Carlo credit.
        """
        if not self.uses_reward:
            return 0.0
        peer_wins = self.successes - self.reward
        return self.resolved / (peer_wins + 1) - float(peer_wins == 0)


def _grades(scores):
    resolved = [score for score in scores if score is not None]
    if any(score not in (0, 1) for score in resolved):
        raise ValueError("duel_rl requires binary resolved rewards")
    successes = int(sum(resolved))
    return [_RoleGrade(score, successes, len(resolved)) for score in scores]


def _role_grades(group, config: DuelRLAlgoConfig):
    """Resolve proposer and weak verdicts independently for both actor and critic."""
    role_mappings = []
    proposer_scores = []
    weak_scores = []
    shared_parents = set()
    for rollout in group:
        rollout.info = canonical_duel_fields(rollout.info)
        rollout.metrics = canonical_duel_fields(rollout.metrics)
        rollout.rewards = canonical_duel_fields(rollout.rewards)
        positions = getattr(rollout, "duel_actor_positions", None)
        if config.trainable_turns is not None and positions is None:
            raise ValueError("Select Duel trainable_turns before materializing training samples")
        role_mappings.append(duel_rl_roles(rollout, actor_positions=positions))
        spec = rollout.info["prime_rl_duel_rl"]
        if spec["version"] == 3:
            parent = spec["parent_id"]
            if parent in shared_parents:
                raise ValueError("shared judge parent received twice in the same outer group")
            shared_parents.add(parent)
        proposer = float(rollout.reward) if spec["resolved"] else None
        if rollout.metrics.get("duel_rl_sol_proof_only") and spec["resolved"] and "weak_score" not in spec:
            raise ValueError("Routed Duel reward is missing its independent weak verdict field")
        proposer_scores.append(proposer)
        # Historical traces carry one weak verdict for all roles.
        weak_scores.append(spec.get("weak_score", proposer))

    for rollout, roles, proposer, weak in zip(
        group, role_mappings, _grades(proposer_scores), _grades(weak_scores), strict=True
    ):
        spec = rollout.info["prime_rl_duel_rl"]
        adversary = _RoleGrade(
            None if weak.reward is None else 1 - weak.reward,
            weak.resolved - weak.successes,
            weak.resolved,
            config.train_critic,
        )
        row = {"proposer": proposer, "adversary": adversary}
        if DuelProtocol.from_trace(spec) == DuelProtocol.PROPOSER_FIRST_DUEL:
            row["ally"] = weak
        yield rollout, roles, row, weak


class DuelRLAlgorithm(Algorithm):
    value_rewards_need_group = True
    requires_value_layout = True

    def value_rewards(self, group) -> list[ValueRewards]:
        config = cast(DuelRLAlgoConfig, self.config)
        rewards = []
        for rollout, node_roles, grades, _ in _role_grades(group, config):
            layout = rollout.training_layout
            if layout is None:
                raise ValueError("duel_rl value rewards require the physical training layout")
            role_spans = defaultdict(list)
            for span in layout.trainable_spans:
                role = node_roles[id(rollout.nodes[span.node_index])]
                grade = grades[role]
                if grade.uses_reward:
                    role_spans[role].append(span)
            rewards.append(
                tuple(RewardStream.terminal(spans, grades[role].reward) for role, spans in role_spans.items())
            )
        return rewards

    async def score_group(self, group):
        config = cast(DuelRLAlgoConfig, self.config)
        learned = config.baseline.type == "value"
        max_rl = config.advantage_mode == "max_rl"
        for rollout, node_roles, grades, weak in _role_grades(group, config):
            group_credit = {role: grade.group_advantage(max_rl) for role, grade in grades.items()}
            if not max_rl and config.train_critic:
                # Preserve the exact historical negation, including its rounding.
                group_credit["adversary"] = -weak.group_advantage(False)
            scales = {role: grade.max_rl_scale() if max_rl else 1.0 for role, grade in grades.items()}
            counts = dict.fromkeys(grades, 0)
            signed_sums = dict.fromkeys(grades, 0.0)
            abs_sums = dict.fromkeys(grades, 0.0)
            values = []
            per_token = rollout.value_advantages
            spec = rollout.info["prime_rl_duel_rl"]
            shared = spec["version"] == 3
            if shared and learned:
                raise ValueError("shared-policy judge training requires the actor group baseline")
            judge_scores = {
                id(rollout.nodes[d["node"]]): float(d["verdict"] == spec["strong_verdict"])
                for d in (spec["judge_draws"] if shared else ())
            }
            if judge_scores and (config.judge_loss_weight is None or len(set(judge_scores.values())) != 2):
                raise ValueError("judge training rows require a positive coefficient and a mixed eligible panel")
            judge_mean = sum(judge_scores.values()) / len(judge_scores) if judge_scores else 0.0
            speaking_grades = [grades[role] for role in node_roles.values() if role != "judge"]
            needs_gae = learned and any(grade.uses_reward for grade in speaking_grades)
            if needs_gae and (per_token is None or len(per_token) != len(rollout.samples)):
                raise RuntimeError("duel_rl value baseline requires role-aligned GAE advantages")
            actor_eligible = any(grade.eligible for grade in speaking_grades)
            if shared and not actor_eligible:
                rollout.duel_stream_drops.setdefault("actor", "unresolved_reward")
            excluded = (not actor_eligible or (shared and "actor" in rollout.duel_stream_drops)) and not judge_scores
            branches = iter_trainable_branches(rollout)
            for index, ((branch, mask), sample) in enumerate(zip(branches, rollout.samples, strict=True)):
                if sample.token_ids != branch.token_ids or sample.mask != mask:
                    raise ValueError("duel_rl training sample changed its physical context")
                owner = id(branch.nodes[-1])
                if owner in judge_scores:
                    sample.judge_loss_weight = config.judge_loss_weight
                    advantage = judge_scores[owner] - judge_mean
                    values.extend(advantage if keep else 0.0 for keep in mask)
                    continue
                if needs_gae and len(per_token[index]) != len(mask):
                    raise ValueError("duel_rl value advantages must align with the physical sample")
                offset = 0
                for node in branch.nodes:
                    role = node_roles.get(id(node))
                    end = offset + len(node.token_ids)
                    if role is None:
                        if any(mask[offset:end]):
                            raise ValueError("duel_rl action has no role owner")
                        values.extend([0.0] * len(node.token_ids))
                        offset = end
                        continue
                    grade = grades[role]
                    if not excluded and not grade.eligible:
                        # Keep context for other roles while removing the missing role
                        # from PG, regularization and token normalization.
                        if sample.rl_weights is None:
                            sample.rl_weights = [float(keep) for keep in mask]
                        sample.rl_weights[offset:end] = [0.0] * len(node.token_ids)
                    use_gae = learned and grade.uses_reward
                    for position in range(offset, end):
                        credit = 0.0
                        if mask[position]:
                            credit = per_token[index][position] * scales[role] if use_gae else group_credit[role]
                            counts[role] += 1
                            if learned:
                                magnitude = abs(credit)
                                if not magnitude <= FLOAT32_MAX:
                                    raise ValueError(f"duel_rl {role} policy advantage exceeds finite FP32 range")
                                signed_sums[role] += credit
                                abs_sums[role] += magnitude
                        values.append(credit)
                    offset = end
            rollout.assign_advantages(values)
            rollout.info["prime_rl_duel_rl_exclude"] = excluded
            rollout.record_metric("duel_rl_training_excluded", float(excluded))
            if shared:
                rollout.record_metric("duel_rl_eligible_judge_rows", len(judge_scores))
                if judge_scores:
                    rollout.record_metric("duel_rl_judge_group_mean", judge_mean)
            rollout.record_metric("duel_rl_valid_group_size", grades["proposer"].resolved)
            if "weak_score" in rollout.info["prime_rl_duel_rl"]:
                rollout.record_metric("duel_rl_weak_valid_group_size", weak.resolved)
                rollout.record_metric("duel_rl_weak_group_mean", weak.mean)
            rollout.record_metric("duel_rl_group_mean", grades["proposer"].mean)
            rollout.record_metric("duel_rl_train_critic", float(config.train_critic))
            rollout.record_metric("duel_rl_max_rl", float(max_rl))
            for role, credit in group_credit.items():
                count = counts[role]
                mean = signed_sums[role] / max(count, 1) if learned else credit
                mean_abs = abs_sums[role] / max(count, 1) if learned else abs(credit)
                if getattr(rollout, "duel_actor_positions", None) is not None and not count:
                    mean = mean_abs = 0.0
                rollout.record_metric(f"duel_rl_{role}_advantage", mean)
                rollout.record_metric(f"duel_rl_{role}_abs_advantage", mean_abs)
                rollout.record_metric(f"duel_rl_{role}_action_tokens", count)
