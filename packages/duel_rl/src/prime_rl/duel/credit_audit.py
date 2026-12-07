"""Duel's source-side credit witness, independent of stamped policy advantages and weights."""

from __future__ import annotations

import asyncio
import struct
import zlib
from collections import defaultdict
from uuid import uuid4

import numpy as np

from prime_rl.duel.protocol import DuelProtocol, saved_fixed_game, saved_judge_credit_rule
from prime_rl.duel.wire import canonical_duel_fields
from prime_rl.orchestrator.filters import ZeroAdvantageFilter, apply_filters
from prime_rl.transport.types import CreditSpan


def _key(rollout):
    if rollout.credit_audit_slot is None:
        raise ValueError("audited Duel rollout is missing its dispatch slot")
    return {"group": str(rollout.group_id), "slot": rollout.credit_audit_slot}


def _outcomes(rollout):
    spec = canonical_duel_fields(rollout.info).get("prime_rl_duel_rl", {})
    proposer = float(rollout.reward) if spec.get("resolved") else None
    weak = spec.get("weak_score", proposer)
    return {"proposer": proposer, "ally": weak, "adversary": None if weak is None else 1.0 - weak}


def _reverse_discounted_sum(deltas: np.ndarray, decay: float) -> np.ndarray:
    """Accumulate residuals in native GAE order with FP64 arithmetic."""
    if decay == 0.0:
        return deltas
    if decay == 1.0:
        return np.cumsum(deltas[::-1])[::-1]

    # Independent blocks usually forget their initial value after a few dozen
    # actions. Seed each block with its predecessor's estimated final value,
    # then certify every boundary. Matching boundaries prove by induction
    # that every returned action has exactly the serial recurrence's value.
    width = 128
    if len(deltas) >= 8192:
        blocks = np.pad(deltas[::-1], (0, -len(deltas) % width)).reshape(-1, width).T.copy()
        ends = np.zeros(blocks.shape[1], dtype=np.float64)
        for row in blocks:
            ends = row + decay * ends
        starts = np.roll(ends, 1)
        starts[0] = 0.0
        credits = np.empty_like(blocks)
        state = starts
        for i, row in enumerate(blocks):
            state = credits[i] = row + decay * state
        if np.array_equal(starts[1:], credits[-1, :-1]):
            return credits.T.ravel()[: len(deltas)][::-1]

    # Short sequences or slowly decaying residuals take the serial path.
    values_in_reverse = deltas[::-1].tolist()
    state = 0.0
    for i, delta in enumerate(values_in_reverse):
        state = delta + decay * state
        values_in_reverse[i] = state
    return np.asarray(values_in_reverse)[::-1]


def _role_values(rollout, spans, reward, resolved, wins, algorithm, value_config):
    """Expected FP32 actor operands on this role's own ordered action timeline."""
    max_rl = algorithm.advantage_mode == "max_rl"
    # Critic predictions are observations. Reconstruct actor GAE from them and
    # the independent role payoff; never use policy advantages or critic targets.
    predictions = rollout.value_predictions
    if predictions is None or value_config is None:
        raise ValueError("learned Duel credit audit requires the pre-action critic predictions")
    if not spans:
        return np.empty(0, dtype=np.float64)
    values = np.concatenate([predictions[s.sample_index][s.sample_start : s.sample_start + s.length] for s in spans])
    deltas = np.empty_like(values, dtype=np.float64)
    deltas[:-1] = value_config.gamma * values[1:] - values[:-1]
    deltas[-1] = reward - values[-1]
    credits = _reverse_discounted_sum(deltas, value_config.gamma * value_config.gae_lambda)
    scale = 1.0
    if max_rl:
        peer_wins = wins - reward
        scale = resolved / (1.0 + peer_wins) - float(peer_wins == 0)
    return scale * credits


class _CachedFilter:
    """Share a token predicate between the independent decision and the native filter pass."""

    def __init__(self, filt):
        self.name = filt.name
        self.enforce = filt.enforce
        self.filter = filt
        self.results = {}

    def check(self, rollout):
        key = id(rollout)
        if key not in self.results:
            self.results[key] = self.filter.check(rollout)
        return self.results[key]


class DuelCreditAudit:
    def __init__(self, directory, *, seq_len: int, execution_context=None):
        from prime_rl.rollout_audit import AuditJournal

        self.seq_len = seq_len
        self.session = uuid4().hex
        self.journal = AuditJournal(directory, self.session, "source")
        context = execution_context or {}
        self.journal.write(
            {
                "kind": "start",
                "trainer_seq_len": seq_len,
                **{key: context.get(key) for key in ("run_uid", "attempt_uid", "generation")},
                "branch_id": context.get("branch_id") or context.get("attempt_uid"),
            }
        )

    def close(self, *, orderly: bool):
        try:
            if orderly:
                self.journal.write({"kind": "end"})
                self.journal.sync()
        finally:
            self.journal.close()

    async def close_async(self, *, orderly: bool):
        try:
            await self.journal.wait_for_sync()
        except Exception:
            await asyncio.to_thread(self.close, orderly=False)
            raise
        await asyncio.to_thread(self.close, orderly=orderly)

    def issue(self, group_id, group):
        self.journal.write(
            {
                "kind": "issue",
                "group": str(group_id),
                "slots": group.target_rollouts,
                "env": group.env_name,
                "task_idx": group.task_idx,
                "dispatch_policy_version": group.policy_version_at_start,
            }
        )

    def arrive(self, rollout, *, dispatched=True):
        key = _key(rollout)
        info = canonical_duel_fields(rollout.info)
        source_attempt = info.get("duel_rl_attempt_id")
        if source_attempt is not None and source_attempt != f"{key['group']}:{key['slot']}":
            self.journal.write({"kind": "violation", **key, "reason": "dispatch and returned attempt IDs disagree"})
        outcomes = _outcomes(rollout)
        # The proposer judge can differ from the Qwen debate judge.
        # Historical or custom traces may omit these observer metrics.
        proposer_judge = info.get("duel_rl_reward_judge", "qwen")
        turns = None
        judge_evidence = {}
        if not rollout.has_error:
            physical = rollout.source_physical_trace or rollout
            spec = canonical_duel_fields(physical.info).get("prime_rl_duel_rl")
            if spec is not None and rollout.trainable:
                turns = [{"role": t["role"], "sampled": len(physical.nodes[t["node"]].logprobs)} for t in spec["turns"]]
                if spec["version"] == 3:
                    from prime_rl.orchestrator.provenance import sampled_policy_steps

                    panel = spec["judge_draws"]
                    truth = spec["strong_verdict"]
                    scores = (
                        [int(draw["verdict"] == truth) for draw in panel] if truth in {"incorrect", "correct"} else []
                    )
                    versions = {v for d in panel for v in sampled_policy_steps(physical.nodes[d["node"]])}
                    credit_rule = saved_judge_credit_rule(spec)
                    sparse_route = spec["judge_mode"] == "sparse_rl" and spec["audit_selected"]
                    trainer_overflow = False
                    if sparse_route and panel and physical.info.get("duel_rl_config", {}).get("duel_rl") is not None:
                        owner = physical.nodes[panel[0]["node"]]
                        branch = next(b for b in physical.branches if b.nodes[-1] is owner)
                        cap = branch.calls[-1].sampling.max_tokens
                        trainer_overflow = len(branch.token_ids) - len(owner.token_ids) + cap > self.seq_len
                    if trainer_overflow != spec.get("judge_trainer_overflow", False):
                        self.journal.write(
                            {
                                "kind": "violation",
                                **key,
                                "reason": "judge trainer admission differs from the trainer sequence limit",
                            }
                        )
                    qualifies = (
                        sparse_route
                        and not trainer_overflow
                        and len(panel) == spec["judge_k"]
                        and bool(versions)
                        and -1 not in versions
                        and (credit_rule != 1 or len(versions) == 1)
                        and len(set(scores)) == 2
                    )
                    retained = rollout.info["prime_rl_duel_rl"]["judge_draws"]
                    if qualifies:
                        for draw in panel:
                            turns.append({"role": "judge", "sampled": len(physical.nodes[draw["node"]].logprobs)})
                    elif retained:
                        self.journal.write({"kind": "violation", **key, "reason": "ineligible judge rows materialized"})
                    judge_evidence = {
                        "judge_scores": scores,
                        "judge_verdict": spec["strong_verdict"],
                        "judge_trainer_overflow": trainer_overflow,
                    }
            for role, judge in (("proposer", proposer_judge), ("ally", "qwen")):
                valid = rollout.metrics.get(f"duel_rl_{judge}_verdict_valid")
                failed = rollout.metrics.get(f"proof_{judge}_api_failure")
                if failed and outcomes[role] is not None:
                    self.journal.write(
                        {
                            "kind": "violation",
                            **key,
                            "reason": f"{role} has a resolved reward despite {judge} API failure",
                        }
                    )
                elif valid is not None:
                    observed = rollout.metrics.get(f"proof_{judge}_score") if valid else None
                    if observed != outcomes[role]:
                        self.journal.write(
                            {"kind": "violation", **key, "reason": f"{role} reward disagrees with {judge} verdict"}
                        )
        self.journal.write(
            {
                "kind": "arrival",
                **key,
                "episode": info.get("prime_rl_episode", {}).get("id"),
                # Empty/error accounting markers can carry a locally generated Trace ID.
                "trace": str(rollout.id) if rollout.id is not None and rollout.nodes else None,
                "producer_attempt": source_attempt,
                "dispatched": dispatched,
                "trainable": rollout.trainable,
                **({"reward_exclude": True} if info.get("prime_rl_reward_exclude") else {}),
                "rewards": outcomes,
                "proposer_judge": proposer_judge,
                "turns": turns,
                **judge_evidence,
                "stop_condition": rollout.stop_condition,
                "error": rollout.error.type if rollout.has_error else None,
                "qwen_api_failure": bool(rollout.metrics.get("proof_qwen_api_failure")),
                "sol_api_failure": bool(rollout.metrics.get("proof_sol_api_failure")),
            }
        )

    def group_outcomes(self, group_id, survivors, algorithm):
        self.journal.write(
            {
                "kind": "cohort",
                "group": str(group_id),
                "slots": [_key(r)["slot"] for r in survivors],
                "baseline": algorithm.baseline.type,
                "advantage_mode": algorithm.advantage_mode,
                "train_critic": algorithm.train_critic,
                **(
                    {"trainable_turns": algorithm.trainable_turns}
                    if getattr(algorithm, "trainable_turns", None)
                    else {}
                ),
                **(
                    {"judge_loss_weight": algorithm.judge_loss_weight}
                    if getattr(algorithm, "judge_loss_weight", None)
                    else {}
                ),
            }
        )
        return [_outcomes(r) for r in survivors]

    def expect(self, survivors, outcomes, algorithm, value_config):
        populations = {}
        for role in outcomes[0]:
            scores = [outcome[role] for outcome in outcomes if outcome[role] is not None]
            populations[role] = len(scores), sum(scores)
        for rollout, rewards in zip(survivors, outcomes, strict=True):
            key = _key(rollout)
            spec = canonical_duel_fields(rollout.info)["prime_rl_duel_rl"]
            protocol = DuelProtocol.from_trace(spec)
            actor_turns = spec["turns"]
            draws = spec["judge_draws"] if spec["version"] == 3 else []
            source = rollout.source_physical_trace or rollout
            source_info = canonical_duel_fields(source.info)
            source_spec = source_info["prime_rl_duel_rl"]
            actor_count = len(source_spec["turns"])
            positions = getattr(rollout, "duel_actor_positions", None)
            if positions is None:
                positions = range(len(actor_turns))
            if spec["version"] == 3:
                assigned = saved_fixed_game(source_spec, source_info)["roles"][:-1]
                actor_roles = [assigned[i] for i in positions]
            else:
                actor_roles = [protocol.role_at(i) for i in positions]
            if [turn["role"] for turn in actor_turns] != actor_roles:
                raise ValueError("Duel credit audit speaker roles differ from the original game")
            turns = [*actor_turns, *draws]
            scores = [int(d["verdict"] == spec["strong_verdict"]) for d in draws]
            spans_by_node = defaultdict(list)
            for span in rollout.training_layout.trainable_spans:
                spans_by_node[span.node_index].append(span)
            for sample in rollout.samples:
                sample.credit_spans = []
            by_role = defaultdict(list)
            roles = []
            for i, turn in enumerate(turns):
                is_judge = i >= len(actor_turns)
                role = "judge" if is_judge else actor_roles[i]
                # The Duel trace contract already verified one behavior logprob per sampled action.
                node = rollout.nodes[turn["node"]]
                token_count = len(node.logprobs)
                spans = spans_by_node[turn["node"]]
                if sum(s.length for s in spans) != token_count:
                    self.journal.write({"kind": "violation", **key, "reason": f"turn {i} lost sampled actions"})
                original_position = actor_count + turn["slot"] if is_judge else positions[i]
                ident = f"{key['group']}:{key['slot']}:{original_position}"
                retained = 0
                token_crc = 0
                for s in spans:
                    count = min(s.length, max(0, self.seq_len - s.sample_start))
                    retained += count
                    tokens = node.token_ids
                    if s.node_start or count != len(tokens):
                        tokens = tokens[s.node_start : s.node_start + count]
                    token_crc = zlib.crc32(struct.pack(f"<{len(tokens)}q", *tokens), token_crc)
                    rollout.samples[s.sample_index].credit_spans.append(
                        CreditSpan(s.sample_start, s.sample_start + s.length, ident)
                    )
                by_role[(role, turn["slot"] if is_judge else None)].append((len(roles), spans))
                roles.append(
                    {
                        "id": ident,
                        "role": role,
                        **(
                            {"judge_slot": turn["slot"], "judge_loss_weight": algorithm.judge_loss_weight}
                            if is_judge
                            else {}
                        ),
                        "sampled": token_count,
                        "token_crc32": token_crc,
                        "adv_crc32": 0,
                        "truncated": token_count - retained,
                        "positive": 0,
                        "negative": 0,
                        "zero": 0,
                        "adv_sum": 0.0,
                    }
                )
            for sample in rollout.samples:
                sample.credit_spans.sort(key=lambda s: s.start)
            any_eligible = False
            policy_signal = False
            for (role, slot), turns_for_role in by_role.items():
                if role == "judge":
                    reward = scores[slot]
                    resolved, wins = len(scores), sum(scores)
                else:
                    reward = rewards[role]
                    resolved, wins = populations[role]
                eligible = reward is not None and resolved >= 2
                for index, _ in turns_for_role:
                    roles[index].update(reward=reward, resolved_siblings=resolved, eligible=eligible)
                if not eligible:
                    continue
                any_eligible = True
                spans = [s for _, turn_spans in turns_for_role for s in turn_spans]
                use_reward = role != "adversary" or algorithm.train_critic
                credits = None
                scalar = 0.0
                if use_reward and algorithm.baseline.type == "value":
                    credits = _role_values(rollout, spans, reward, resolved, wins, algorithm, value_config)
                elif use_reward:
                    mean = wins / resolved
                    scalar = reward - mean
                    if role != "judge" and algorithm.advantage_mode == "max_rl":
                        scalar = scalar / mean if mean else 0.0
                    policy_signal |= scalar != 0.0
                    scalar = float(np.float32(scalar))
                offset = 0
                for index, turn_spans in turns_for_role:
                    row = roles[index]
                    retained = row["sampled"] - row["truncated"]
                    if credits is None:
                        sign = "positive" if scalar > 0 else "negative" if scalar < 0 else "zero"
                        row[sign] = retained
                        row["adv_sum"] = scalar * retained
                        row["adv_crc32"] = zlib.crc32(np.full(retained, scalar or 0.0, dtype="<f4"))
                    else:
                        # Filter eligibility uses the full generated trajectory, even
                        # when the trainer truncates the last part of a physical sample.
                        for span in turn_spans:
                            end = offset + span.length
                            policy_signal |= bool(np.any(credits[offset:end]))
                            count = min(span.length, max(0, self.seq_len - span.sample_start))
                            part = credits[offset : offset + count].astype("<f4")
                            part[part == 0] = 0.0
                            row["adv_crc32"] = zlib.crc32(part, row["adv_crc32"])
                            row["positive"] += int(np.count_nonzero(part > 0))
                            row["negative"] += int(np.count_nonzero(part < 0))
                            row["zero"] += int(np.count_nonzero(part == 0))
                            row["adv_sum"] += float(part.sum(dtype=np.float64))
                            offset = end
            drop = None
            if not any_eligible:
                drop = "unresolved_reward"
            elif rollout.info.get("prime_rl_reward_exclude"):
                drop = "reward_exclude"
            rollout.credit_expectation = {
                **key,
                "drop": drop,
                "roles": roles,
                "nonzero_before_truncation": policy_signal,
                "value_version": rollout.value_version,
                "baseline": algorithm.baseline.type,
                "advantage_mode": algorithm.advantage_mode,
                "train_critic": algorithm.train_critic,
            }

    def cancel_slots(self, group_id, first_slot, count, reason):
        for slot in range(first_slot, first_slot + count):
            self.journal.write({"kind": "drop", "group": str(group_id), "slot": slot, "reason": reason})

    def drop_unmaterialized(self, rollout):
        if (
            not rollout.has_error
            and rollout.trainable
            and canonical_duel_fields(rollout.info).get("prime_rl_duel_rl", {}).get("turns")
        ):
            self.journal.write(
                {
                    "kind": "violation",
                    **_key(rollout),
                    "reason": "Duel returned policy actions but materialization produced no samples",
                }
            )
        self.drop(rollout, rollout.error.type if rollout.has_error else "no_samples")

    def drop(self, rollout, reason):
        self.journal.write({"kind": "drop", **(rollout.credit_expectation or _key(rollout)), "reason": reason})

    def apply_filters(self, rollouts, filters):
        # The declared token predicates need one scan. The zero-credit predicate
        # instead has independent source and stamped-advantage implementations.
        checks = [_CachedFilter(f) if f.enforce and not isinstance(f, ZeroAdvantageFilter) else f for f in filters]
        expected = {}
        for rollout in rollouts:
            if getattr(rollout, "info", {}).get("prime_rl_duel_rl", {}).get("version") != 3:
                expected[id(rollout)] = self.filter_reason(rollout, checks)
                if filters:
                    apply_filters(checks, [rollout])
                continue
            from prime_rl.orchestrator.filters import shared_filter_views

            expect = rollout.credit_expectation
            reasons = expect.setdefault("stream_drops", {})
            views = shared_filter_views(rollout)
            if not views and rollout.duel_stream_drops.get("actor") == "unresolved_reward":
                reasons["actor"] = "unresolved_reward"
            for stream, view in views.items():
                roles = [row for row in expect["roles"] if (row["role"] == "judge") == (stream == "judge")]
                if not any(row["eligible"] for row in roles):
                    reasons[stream] = "unresolved_reward"
                if rollout.duel_stream_drops.get(stream) in {"partial_group_score", "insufficient_siblings"}:
                    reasons[stream] = rollout.duel_stream_drops[stream]
                for filt in filters:
                    if not filt.enforce or stream in reasons:
                        continue
                    detected = (
                        not any(row["positive"] or row["negative"] for row in roles)
                        if isinstance(filt, ZeroAdvantageFilter)
                        else filt.check(view).detected
                    )
                    if detected:
                        reasons[stream] = filt.name
                if stream in reasons:
                    for row in roles:
                        row["stream_drop"] = reasons[stream]
            expected[id(rollout)] = (
                next(iter(reasons.values()), expect["drop"])
                if all(stream in reasons for stream in views)
                else expect["drop"]
            )
            if filters:
                apply_filters(filters, [rollout])
            if reasons != rollout.duel_stream_drops:
                self.journal.write(
                    {"kind": "violation", **_key(rollout), "reason": "Duel stream dispositions disagree"}
                )
        return expected

    def filter_reason(self, rollout, filters):
        expected = rollout.credit_expectation
        if expected["drop"]:
            return expected["drop"]
        for filt in filters:
            if not filt.enforce:
                continue
            if isinstance(filt, ZeroAdvantageFilter):
                detected = not expected["nonzero_before_truncation"]
            else:
                detected = filt.check(rollout).detected
            if detected:
                return filt.name
        return None

    def check_filter(self, rollout, reason, dropped):
        if bool(reason) != dropped:
            self.journal.write(
                {"kind": "violation", **_key(rollout), "reason": "policy filter disagrees with independent eligibility"}
            )

    def finish_unshipped(self, episodes, reason):
        for row in episodes:
            self.journal.write({"kind": "drop", **row, "reason": row["drop"] or reason})

    def _write_shipment(self, step, episodes):
        shipment = uuid4().hex
        self.journal.write({"kind": "shipment", "step": step, "shipment": shipment, "episodes": episodes})
        return shipment

    def shipment(self, step, episodes):
        shipment = self._write_shipment(step, episodes)
        self.journal.sync()
        return shipment

    async def shipment_async(self, step, episodes):
        shipment = self._write_shipment(step, episodes)
        await self.journal.sync_async()
        return shipment
