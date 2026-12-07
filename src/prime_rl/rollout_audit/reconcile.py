"""Offline reconciliation of the source's intended policy credit with trainer operands."""

import re
import struct
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from itertools import islice
from math import isclose, isfinite
from typing import NamedTuple

_MISSING_SLOT_REPORT_LIMIT = 128


@dataclass
class AuditResult:
    updates: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    source_closed: bool = False

    def error(self, code, **details):
        self.errors.append({"code": code, **details})

    def as_dict(self):
        status = "invalid" if self.errors else "pending"
        if not self.errors and self.updates and not self.pending.get("shipments"):
            status = "ok"
        return {"status": status, **asdict(self)}


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected a nonnegative integer, got {value!r}")
    return value


def _text(value):
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected a nonempty identifier, got {value!r}")
    return value


def _episode(row):
    return _text(row["group"]), _count(row["slot"])


def _turn(key):
    group, slot, turn = _text(key).rsplit(":", 2)
    if not group or f"{group}:{_count(int(slot))}:{_count(int(turn))}" != key:
        raise ValueError(f"Invalid turn identity {key!r}")
    return group, int(slot)


class _Credit(NamedTuple):
    signs: tuple
    advantage: float
    truncated: int
    sampled: int
    fingerprints: tuple[int, int] | None
    judge_loss_weight: float | None


def _credit(role):
    signs = tuple(_count(role[key]) for key in ("positive", "negative", "zero"))
    value = role["adv_sum"]
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("Expected a finite advantage sum")
    truncated = _count(role.get("truncated", 0))
    sampled = _count(role.get("sampled", sum(signs) + truncated))
    if sum(signs) + truncated > sampled:
        raise ValueError("Policy and truncated token counts exceed sampled tokens")
    fingerprints = None
    if "token_crc32" in role or "adv_crc32" in role:
        fingerprints = (_count(role["token_crc32"]), _count(role["adv_crc32"]))
        if max(fingerprints) > 0xFFFFFFFF:
            raise ValueError("Invalid rollout credit checksum")
    weight = role.get("judge_loss_weight")
    if weight is not None and (type(weight) not in (float, int) or not isfinite(weight) or weight <= 0):
        raise ValueError("Invalid judge loss coefficient")
    return _Credit(signs, float(value), truncated, sampled, fingerprints, weight)


class _Cohort(NamedTuple):
    settings: dict
    members: dict
    populations: dict[str, tuple[int, float]]


class _Source:
    def __init__(self, result, selected_steps):
        self.result = result
        self.selected_steps = selected_steps
        self.header = None
        self.groups = {}
        self.arrivals = set()
        self.traces = set()
        self.returned = {}
        self.cohorts = {}
        self.settled = set()
        self.settled_counts = defaultdict(int)
        self.shipments = {}
        self.steps = {}

    def member(self, row, duplicate, *, settle=False):
        group, slot = key = _episode(row)
        issued = slot < self.groups.get(group, 0)
        if not issued:
            self.result.error("unissued_sibling", group=group, slot=slot)
        seen = self.settled if settle else self.arrivals
        if key in seen:
            self.result.error(duplicate, group=group, slot=slot)
        elif issued or not settle:
            seen.add(key)
            if settle:
                self.settled_counts[group] += 1
        return key

    def release_group(self, group):
        # Drops can precede the cohort, including when it has no surviving members.
        if self.cohorts.get(group) is None or self.settled_counts.get(group, 0) != self.groups[group]:
            return
        for slot in range(self.groups[group]):
            self.returned.pop((group, slot), None)
        # Keep identity/disposition history so late duplicates still fail.
        self.cohorts[group] = None

    def check_drop(self, row, reason):
        if reason == "zero_advantage" and row.get("nonzero_before_truncation") is True:
            self.result.error("incorrect_zero_advantage_drop", group=row["group"], slot=row["slot"])

    def record(self, event):
        kind = event["kind"]
        if self.result.source_closed:
            raise ValueError("Source record follows the end of this incarnation")
        if self.header is None and kind != "start":
            raise ValueError("Missing start before source event")
        if kind == "start":
            if self.header is not None:
                self.result.error("duplicate_source_start")
            self.header = event
        elif kind == "issue":
            group, slots = _text(event["group"]), _count(event["slots"])
            if not slots or group in self.groups:
                self.result.error("duplicate_or_empty_group", group=group)
            else:
                self.groups[group] = slots
        elif kind == "arrival":
            group, slot = self.member(event, "duplicate_sibling")
            if (group, slot) in self.settled:
                self.result.error("arrival_after_disposition", group=group, slot=slot)
            if group not in self.cohorts or self.cohorts[group] is not None:
                self.returned[group, slot] = event
            trace = event.get("trace")
            if trace is not None:
                if _text(trace) in self.traces:
                    self.result.error("duplicate_trace", group=group, slot=slot, trace=trace)
                self.traces.add(trace)
        elif kind == "cohort":
            self.add_cohort(event)
        elif kind == "drop":
            self.check_drop(event, _text(event["reason"]))
            group, _ = self.member(event, "duplicate_disposition", settle=True)
            self.release_group(group)
        elif kind == "violation":
            self.result.error("source_violation", group=event["group"], slot=event["slot"], reason=event["reason"])
        elif kind == "end":
            self.result.source_closed = True
            for group, count in self.groups.items():
                if self.settled_counts.get(group, 0) == count:
                    continue
                missing_slots = (slot for slot in range(count) if (group, slot) not in self.settled)
                # A corrupt declaration can name arbitrarily many absent slots.
                limit = _MISSING_SLOT_REPORT_LIMIT
                missing = list(islice(missing_slots, limit + 1))
                if missing:
                    detail = {"more_missing_slots": True} if len(missing) > limit else {}
                    self.result.error("missing_disposition", group=group, slots=missing[:limit], **detail)
        elif kind == "shipment":
            self.add_shipment(event)
        else:
            raise ValueError(f"Unknown source event {kind!r}")

    def add_cohort(self, event):
        group = _text(event["group"])
        slots = [_count(slot) for slot in event["slots"]]
        if group not in self.groups or group in self.cohorts or len(slots) != len(set(slots)):
            raise ValueError(f"Invalid or duplicate cohort for {group}")
        if slots and (
            event["baseline"] not in ("mean", "value")
            or event["advantage_mode"] not in ("centered", "max_rl")
            or type(event["train_critic"]) is not bool
        ):
            raise ValueError(f"Unrecognized Duel credit settings for cohort {group}")
        members = {}
        for slot in slots:
            key = (group, slot)
            arrival = self.returned.get(key)
            if (
                key in self.settled
                or not arrival
                or arrival.get("error")
                or not arrival.get("dispatched")
                or not arrival.get("trainable")
            ):
                self.result.error("invalid_cohort_member", group=group, slot=slot)
                continue
            rewards = arrival["rewards"]
            if any(rewards[role] not in (None, 0, 1) for role in ("proposer", "adversary", "ally")):
                raise ValueError("Duel cohort contains a nonbinary verdict")
            members[slot] = rewards
        missing = 0
        for slot in range(self.groups[group]):
            if (group, slot) not in self.returned and (group, slot) not in self.settled:
                if missing == _MISSING_SLOT_REPORT_LIMIT:
                    self.result.error("premature_cohort", group=group, more_missing_slots=True)
                    break
                self.result.error("premature_cohort", group=group, slot=slot)
                missing += 1
            arrived = self.returned.get((group, slot), {})
            if (
                arrived.get("trainable")
                and arrived.get("dispatched")
                and not arrived.get("error")
                and any(t["sampled"] for t in arrived.get("turns") or ())
                and slot not in members
            ):
                self.result.error("missing_cohort_member", group=group, slot=slot)
        populations = {}
        for role in ("proposer", "adversary", "ally"):
            scores = [rewards[role] for rewards in members.values() if rewards[role] is not None]
            populations[role] = len(scores), sum(scores)
        self.cohorts[group] = _Cohort(event, members, populations)
        self.release_group(group)

    def intended_role(self, slot, role, credit, cohort, arrival):
        if slot not in cohort.members:
            return False
        name = role["role"]
        if name == "judge":
            scores = arrival["judge_scores"]
            resolved, wins = len(scores), sum(scores)
            draw_slot = _count(role["judge_slot"])
            if draw_slot >= resolved or any(type(v) is not int or v not in (0, 1) for v in scores):
                raise ValueError("Invalid same-prefix judge slot or correctness outcomes in source receipt")
            reward = scores[draw_slot]
            if (
                resolved < 2
                or not 0 < wins < resolved
                or credit.judge_loss_weight != cohort.settings["judge_loss_weight"]
            ):
                self.result.error("ineligible_judge_credit", id=role["id"])
            if credit.truncated:
                self.result.error("truncated_judge_draw", id=role["id"])
        else:
            resolved, wins = cohort.populations[name]
            reward = cohort.members[slot][name]
            if credit.judge_loss_weight is not None:
                self.result.error("actor_has_judge_weight", id=role["id"])
        eligible = reward is not None and resolved >= 2
        if (role["reward"], role["resolved_siblings"], role["eligible"]) != (reward, resolved, eligible):
            self.result.error("wrong_role_eligibility", id=role["id"])
        retained = credit.sampled - credit.truncated
        if sum(credit.signs) != (retained if eligible else 0):
            self.result.error("wrong_expected_policy_membership", id=role["id"])
        uses_reward = eligible and (name != "adversary" or cohort.settings["train_critic"])
        if eligible and (cohort.settings["baseline"] == "mean" or not uses_reward):
            mean = wins / resolved
            value = reward - mean if uses_reward else 0.0
            if name != "judge" and cohort.settings["advantage_mode"] == "max_rl":
                value = value / mean if mean else 0.0
            value = struct.unpack("<f", struct.pack("<f", value))[0]
            signs = (retained * (value > 0), retained * (value < 0), retained * (value == 0))
            if credit.signs != signs or not isclose(credit.advantage, value * retained, rel_tol=1e-7, abs_tol=1e-7):
                self.result.error("wrong_expected_advantage", id=role["id"])
        return eligible

    def add_shipment(self, event):
        shipment, step = _text(event["shipment"]), _count(event["step"])
        if shipment in self.shipments or step in self.steps:
            self.result.error("duplicate_shipment", step=step, shipment=shipment)
            return
        episodes, roles = {}, {}
        for episode in event["episodes"]:
            key = self.member(episode, "duplicate_sibling", settle=True)
            if key not in self.arrivals:
                self.result.error("missing_arrival", step=step, group=key[0], slot=key[1])
            episodes[key] = episode.get("drop")
            if episodes[key] is not None:
                self.check_drop(episode, _text(episodes[key]))
            cohort = self.cohorts.get(key[0])
            if cohort is None or key[1] not in cohort.members:
                self.result.error("episode_outside_cohort", group=key[0], slot=key[1])
            arrival = self.returned.get(key, {})
            selection = cohort.settings.get("trainable_turns") if cohort is not None else None
            expected_turns = [
                (i, r["role"], r["sampled"])
                for i, r in enumerate(arrival.get("turns", []))
                if selection is None or r["role"] == "judge" or r["role"] in selection or i + 1 in selection
            ]
            turns = [(role, sampled) for _, role, sampled in expected_turns]
            actual_turns = []
            next_judge_slot = 0
            eligible = False
            for index, role in enumerate(episode["roles"]):
                identity = role["id"]
                source_position = expected_turns[index][0] if index < len(expected_turns) else None
                if identity != f"{key[0]}:{key[1]}:{source_position}" or identity in roles:
                    self.result.error("duplicate_or_misassigned_role", step=step, id=identity)
                _text(role["role"])
                credit = _credit(role)
                actual_turns.append((role["role"], credit.sampled))
                stream = "judge" if role["role"] == "judge" else "actor"
                if stream == "judge":
                    if role["judge_slot"] != next_judge_slot:
                        self.result.error("misassigned_judge_slot", id=identity)
                    next_judge_slot += 1
                if role.get("stream_drop") != episode.get("stream_drops", {}).get(stream):
                    self.result.error("inconsistent_stream_disposition", id=identity)
                intended = cohort is not None and self.intended_role(key[1], role, credit, cohort, arrival)
                if not role.get("stream_drop"):
                    roles[identity] = credit
                    eligible |= intended
            if actual_turns != turns:
                self.result.error("wrong_source_turns", step=step, group=key[0], slot=key[1])
            if episodes[key] is None and (
                arrival.get("reward_exclude") or not eligible or not any(n for _, n in turns)
            ):
                self.result.error("ineligible_shipment", group=key[0], slot=key[1])
        if not any(drop is None for drop in episodes.values()):
            self.result.error("empty_shipment", step=step)
        for group in {group for group, _ in episodes}:
            self.release_group(group)
        self.steps[step] = shipment
        self.shipments[shipment] = (
            (step, episodes, roles) if self.selected_steps is None or step in self.selected_steps else None
        )


_EXECUTION = ("run_uid", "attempt_uid", "term", "generation")
_RANK_FIELDS = (
    "kind",
    "step",
    "optimizer_step",
    "world_size",
    "cp_size",
    "denominators",
    "rl_stream_counts",
    *_EXECUTION,
    "branch_id",
    "batch_sha256",
)


def _compare_credit(intended, actual, result, *, step, identity, archived):
    owner = {"step": step, "id": identity}
    if not archived:
        if intended.fingerprints is None or actual.fingerprints is None:
            result.error("missing_turn_checksum", **owner)
        elif intended.fingerprints != actual.fingerprints:
            result.error("wrong_turn_content", **owner, expected=intended.fingerprints, actual=actual.fingerprints)
    if actual.judge_loss_weight != intended.judge_loss_weight:
        result.error("wrong_judge_loss_weight", **owner)
    if actual.truncated != intended.truncated:
        result.error("wrong_truncation", **owner, expected=intended.truncated, actual=actual.truncated)
    if actual.signs != intended.signs:
        result.error("wrong_role_credit", **owner, expected=intended.signs, actual=actual.signs)
    elif not isclose(actual.advantage, intended.advantage, rel_tol=1e-7, abs_tol=1e-7):
        result.error("wrong_advantage_sum", **owner, expected=intended.advantage, actual=actual.advantage)


def _check_execution(record, first, header, result, *, step, archived):
    if any(record.get(k) != first.get(k) for k in _RANK_FIELDS):
        result.error("conflicting_rank_receipts", step=step)
    # The trainer may restart while the orchestrator remains live.
    for key in ("run_uid", "attempt_uid", "branch_id"):
        if header.get(key) is not None and record.get(key) != header[key]:
            result.error("stale_attempt", step=step, field=key)
    if not archived and header.get("attempt_uid") is not None:
        _text(record["branch_id"])
        _count(record["term"])
        _count(record["generation"])
        if not re.fullmatch("[0-9a-f]{64}", _text(record["batch_sha256"])):
            raise ValueError("Elastic receipt does not identify its committed canonical batch")


def _reconcile_step(source, records, result, *, archived, generation, checkpoint, completion):
    first = records[0]
    shipment = first["shipment"]
    step, episodes, expected = source.shipments[shipment]
    world, cp, optimizer_step = (_count(first[k]) for k in ("world_size", "cp_size", "optimizer_step"))
    scales = [_count(n) for n in first["denominators"]]
    if not world or not cp or len(scales) != 3:
        raise ValueError("Invalid trainer topology or component denominators")
    if step != optimizer_step:
        result.error("wrong_optimizer_step", step=step, actual=optimizer_step)
    if generation is not None and first.get("generation") != generation:
        result.error("stale_generation", step=step, expected=generation, actual=first.get("generation"))
    if checkpoint is not None and checkpoint["step"] == step:
        if first["optimizer_step"] != step or any(
            first.get(key) != value for key, value in checkpoint["receipt"].items()
        ):
            result.error("checkpoint_mismatch", step=step)
    ranks, observed = set(), set()
    truncated = 0
    judge_tokens = 0
    by_episode = defaultdict(int)
    actual_counts = [0, 0, 0]
    for record in records:
        _check_execution(record, first, source.header, result, step=step, archived=archived)
        if not archived:
            rank = _count(record["rank"])
            if rank >= world or rank in ranks:
                result.error("duplicate_or_foreign_rank", step=step, rank=rank)
            ranks.add(rank)
        untagged = _count(record.get("untagged_rl", 0))
        if untagged:
            result.error("unattributed_rl_tokens", step=step, tokens=untagged)
        nonunit = 0 if archived else _count(record["nonunit_rl"])
        if nonunit:
            result.error("nonunit_duel_weight", step=step, tokens=nonunit)
        actual_counts[0] += untagged
        actual_counts[1] += _count(record.get("local_ce", 0))
        actual_counts[2] += _count(record.get("local_ref_kl", 0))
        for row in record["roles"]:
            identity = row["id"]
            episode = _turn(identity)
            credit = _credit(row)
            n = sum(credit.signs)
            truncated += credit.truncated
            actual_counts[0] += n
            if credit.judge_loss_weight is not None:
                judge_tokens += n
            by_episode[episode] += n
            if identity in observed:
                result.error("duplicate_role", step=step, id=identity)
            observed.add(identity)
            if identity not in expected:
                result.error("unexpected_role", step=step, id=identity)
            elif episodes[episode] is None:
                _compare_credit(expected[identity], credit, result, step=step, identity=identity, archived=archived)
    if archived and len(records) != 1:
        result.error("invalid_archive_union", step=step)
        return
    if not archived and (len(ranks) != world or max(ranks, default=0) >= world):
        # Other writers may still be flushing. A partial union cannot establish
        # a denominator or the absence of a turn from the missing DP shards.
        result.pending.setdefault("ranks", {})[step] = {"received": sorted(ranks), "world_size": world}
        return
    for identity, intended in expected.items():
        if episodes[_turn(identity)] is None and intended.sampled and identity not in observed:
            result.error("missing_role", step=step, id=identity)
    ineligible = {key: n for key, n in by_episode.items() if episodes.get(key) is not None}
    for (group, slot), tokens in ineligible.items():
        result.error("ineligible_consumed", step=step, group=group, slot=slot, tokens=tokens)
    # Duel routes eligible actions solely to the policy objective.
    if actual_counts[1] or actual_counts[2]:
        result.error("unexpected_duel_loss_route", step=step, ce=actual_counts[1], ref_kl=actual_counts[2])
    recomputed = [max(1, count * cp) for count in actual_counts]
    stream_counts = {"actor": (actual_counts[0] - judge_tokens) * cp, "judge": judge_tokens * cp}
    if (judge_tokens or "rl_stream_counts" in first) and first.get("rl_stream_counts") != stream_counts:
        result.error(
            "wrong_stream_denominators", step=step, expected=stream_counts, actual=first.get("rl_stream_counts")
        )
    if scales != recomputed:
        result.error("wrong_denominator", step=step, expected=recomputed, actual=scales)
    if first["kind"] == "optimizer":
        if completion is None:
            if checkpoint is None or checkpoint["step"] != step:
                result.pending.setdefault("elastic_completion", []).append(step)
                return
        else:
            marker, preceding_optimizer = completion
            if preceding_optimizer != step:
                result.error("out_of_order_completion", step=step, preceding_optimizer=preceding_optimizer)
            if any(marker.get(k) != first.get(k) for k in (*_EXECUTION, "branch_id", "batch_sha256", "optimizer_step")):
                result.error("stale_completion", step=step)
    result.updates.append(
        dict(
            step=step,
            optimizer_step=optimizer_step,
            roles=len(observed),
            episodes=len(by_episode),
            rl_tokens=actual_counts[0],
            truncated_tokens=truncated,
            ineligible_episodes=len(ineligible),
            ineligible_rl_tokens=sum(ineligible.values()),
            denominator=scales,
            world_size=world,
            cp_size=cp,
            evidence="archived_union" if archived else "rank_receipts",
            **{k: first[k] for k in (*_EXECUTION, "branch_id", "batch_sha256") if k in first},
        )
    )


def _events(events, session, result, owner):
    for event in events:
        if not isinstance(event, dict) or type(event.get("schema_version")) is not int or event["schema_version"] != 1:
            result.error("invalid_schema", owner=owner)
        elif event.get("session") != session:
            result.error("stale_session", owner=owner, expected=session, actual=event.get("session"))
        else:
            yield event


def reconcile(
    source_events,
    commit_events,
    *,
    source_session,
    trainer_session,
    allow_archived_union=False,
    require_steps=(),
    attempt_uid=None,
    generation=None,
    checkpoint=None,
    require_closed=False,
):
    """Check one source/trainer incarnation pair. Unfinished work remains visible.

    Supply trainer rows in file order within each writer. Different writers may interleave.
    Retrospective inputs may explicitly supply an independently verified union when
    the original rank partition is gone. Production journals always need every rank.
    """
    result = AuditResult()
    selected_steps = set(require_steps)
    required = selected_steps.copy()
    if checkpoint is not None:
        required.add(checkpoint["step"])
    source = _Source(result, required if selected_steps else None)
    for event in _events(source_events, source_session, result, "source"):
        try:
            source.record(event)
        except (KeyError, TypeError, ValueError) as error:
            result.error("invalid_source_record", detail=str(error))
    if require_closed and not result.source_closed:
        result.error("missing_source_end")
    if source.header is None:
        result.error("missing_source_start")
        source.header = {}
    if attempt_uid is not None and source.header.get("attempt_uid") != attempt_uid:
        result.error("wrong_source_attempt", expected=attempt_uid, actual=source.header.get("attempt_uid"))
    commits = defaultdict(list)
    completions = {}
    last_optimizer_by_rank = {}
    elastic = source.header.get("attempt_uid") is not None
    for row in _events(commit_events, trainer_session, result, "trainer"):
        try:
            kind = row["kind"]
            shipment, step = _text(row["shipment"]), _count(row["step"])
            if selected_steps and step not in required:
                continue
            if row["source"] != source_session or source.steps.get(step) != shipment:
                result.error("stale_shipment", step=step, shipment=shipment)
                continue
            if elastic and kind == "completion":
                if _count(row["rank"]) != 0 or shipment in completions:
                    result.error("duplicate_or_foreign_completion", step=step)
                completions[shipment] = row, last_optimizer_by_rank.get(0)
            elif kind == ("optimizer" if elastic else "commit"):
                rank, cursor = _count(row["rank"]), _count(row["optimizer_step"])
                previous = last_optimizer_by_rank.get(rank)
                if previous is not None and cursor <= previous:
                    result.error("reused_or_reversed_optimizer_step", rank=rank, after=previous, actual=cursor)
                last_optimizer_by_rank[rank] = cursor
                commits[shipment].append(row)
            elif allow_archived_union and kind == "committed_union":
                commits[shipment].append(row)
            else:
                result.error("invalid_trainer_record", detail=f"Unexpected trainer event {kind!r}")
        except (KeyError, TypeError, ValueError) as error:
            result.error("invalid_trainer_record", detail=str(error))
    for step, shipment in sorted(source.steps.items()):
        if shipment not in commits:
            continue
        try:
            rows = commits[shipment]
            _reconcile_step(
                source,
                rows,
                result,
                archived=rows[0]["kind"] == "committed_union",
                generation=generation,
                checkpoint=checkpoint,
                completion=completions.get(shipment),
            )
        except (KeyError, TypeError, ValueError) as error:
            result.error("invalid_trainer_record", step=step, detail=str(error))
    optimizer_steps = [row["optimizer_step"] for row in result.updates]
    if not selected_steps:
        for previous, current in zip(optimizer_steps, optimizer_steps[1:]):
            if current > previous + 1:
                result.error("missing_optimizer_interval", after=previous, before=current)
    completed = {row["step"] for row in result.updates}
    scope = (set(source.steps) & required) if selected_steps else set(source.steps)
    for step, info in result.pending.get("ranks", {}).items():
        if require_closed or step in required or (completed and step < max(completed)):
            result.error("incomplete_rank_set", step=step, **info)
    if require_closed:
        required.update(scope)
    for step in sorted(required - completed):
        result.error("missing_commit", step=step)
    result.pending.update(
        {
            "siblings": sum(source.groups.values()) - len(source.settled),
            "shipments": sorted(scope - completed),
        }
    )
    return result
