"""Duel value and actor credit parity on deterministic token-level trajectories."""

import math
import struct
import sys
import uuid
import zlib
from dataclasses import dataclass, replace
from types import SimpleNamespace

import msgspec
import pytest
import torch
import verifiers.v1 as vf
from verifiers.v1.configs.agent import WireAgentConfig

from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import DefaultLossConfig
from prime_rl.configs.value import MSEValueLossConfig
from prime_rl.orchestrator.algo import registry
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.filters import ZeroAdvantageFilter
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.trainer.batch import prepare_sample
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn
from prime_rl.trainer.rl.normalization import count_loss_tokens
from prime_rl.value.batch import pack_value_samples
from prime_rl.value.math import align_value_logits, compute_value_loss
from prime_rl.value.replay import ValueReplayBuffer
from prime_rl.value.trajectory import RewardStream
from prime_rl.value.types import ValueEvaluationResponse, ValueTrainingRollout

SEQ_LEN = 196608
VERSION = 13
GAMMA = 0.91
POLICY_LAMBDA = 0.37
TARGET_LAMBDA = 0.73
KL_TAU = 0.125


@dataclass(frozen=True)
class Branch:
    role: str
    prompt: list[int]
    actions: list[int]
    logprobs: list[float]

    @property
    def tokens(self):
        return self.prompt + self.actions

    @property
    def behavior(self):
        return [0.0] * len(self.prompt) + self.logprobs

    @property
    def mask(self):
        return [False] * len(self.prompt) + [True] * len(self.actions)

    def excerpt(self, turn):
        count = 5 + turn
        return Branch(self.role, self.prompt[-6:], self.actions[:count], self.logprobs[:count])


@dataclass(frozen=True)
class Case:
    episode: vf.WireEpisode
    branches: list[Branch]


def excerpt_episode(branches, reward, *, duel):
    task = vf.TraceTask(type="fixture", data=vf.WireTaskData(idx=7, prompt="Fixture question"))
    nodes, calls, turns = [], [], []
    for branch in branches:
        nodes.append(
            vf.MessageNode(
                message=vf.UserMessage(content="Prompt excerpt"),
                token_ids=branch.prompt,
                mask=[False] * len(branch.prompt),
            )
        )
        node = len(nodes)
        nodes.append(
            vf.MessageNode(
                parent=node - 1,
                message=vf.AssistantMessage(content="Response excerpt"),
                token_ids=branch.actions,
                sampled=True,
                mask=[True] * len(branch.actions),
                logprobs=branch.logprobs,
            )
        )
        calls.append(vf.ModelCall(node=node, finish_reason="stop", sampling=vf.SamplingConfig(temperature=1)))
        turns.append({"node": node, "role": branch.role})
    info = (
        {
            "prime_rl_duel_rl": {
                "version": 2,
                "protocol": "proposer_first_duel",
                "history_mode": "visible_only",
                "requested_turns": len(turns),
                "resolved": True,
                "turns": turns,
            }
        }
        if duel
        else {}
    )
    trace = vf.WireTrace(
        id="duel-token-fixture",
        task=task,
        agent=vf.AgentInfo(config=WireAgentConfig(model="fixture-policy"), trainable=True),
        nodes=nodes,
        calls=calls,
        rewards={"reward": vf.Reward(score=reward)},
        info=info,
        ok=True,
    )
    return vf.WireEpisode(
        id="duel-token-fixture", task=task, traces=[trace], env=vf.EnvInfo(id="fixture", name="fixture"), ok=True
    )


@pytest.fixture(scope="module")
def duel_cases():
    groups = {}
    for rounds in (1, 2):
        roles = ["proposer"] + ["adversary", "ally"] * rounds
        for group in (0, 1):
            cases = []
            for slot in (0, 1):
                branches = []
                for turn, role in enumerate(roles):
                    offset = 32 + slot * 256 + turn * 32
                    actions = list(range(offset + 6, offset + 11 + turn))
                    branches.append(
                        Branch(
                            role=role,
                            prompt=list(range(offset, offset + 6)),
                            actions=actions,
                            logprobs=[-(i + 1) / 16 for i in range(len(actions))],
                        )
                    )
                reward = float(rounds == 2 and group == 0 and slot == 1)
                cases.append(Case(excerpt_episode(branches, reward, duel=True), branches))
            groups[f"{rounds}-{rounds}/{group}"] = cases
    return groups


def arrive(episode):
    rollout = from_episode(episode)
    rollout.env_name = "fixture"
    rollout.group_id = uuid.UUID(int=7)
    rollout.policy_version = 9
    return rollout


def predictions(tokens):
    return [0.0] + [0.015625 * ((token + 3 * j) % 17 - 8) for j, token in enumerate(tokens[:-1], start=1)]


class DeterministicEvaluator:
    async def evaluate(self, token_ids):
        return ValueEvaluationResponse([predictions(tokens) for tokens in token_ids], VERSION)


async def train(
    rollouts,
    algo,
    *,
    value=True,
    post_filter=False,
    evaluator=None,
    value_loss=None,
    credit_audit=None,
    value_parameters=None,
    token_batch_size=None,
):
    size = len(rollouts)
    config = RLConfig(
        trainer={},
        seq_len=SEQ_LEN,
        orchestrator={
            "renderer": {"name": "default"},
            "batch_size": size if token_batch_size is None else None,
            "token_batch_size": token_batch_size,
            "group_size": size,
            "max_inflight_rollouts": size,
            "train": {"env": [{"name": "fixture", "algo": algo, "env": {"taskset": {"id": "reverse-text"}}}]},
        },
        deployment={"type": "single_node", "gpus_per_node": 4},
        value_function={
            "model": {"seq_len": SEQ_LEN},
            "loss": value_loss if value_loss is not None else {"type": "mse"},
            "gamma": GAMMA,
            "gae_lambda": POLICY_LAMBDA,
            "value_target_lambda": TARGET_LAMBDA,
            **(value_parameters or {}),
        }
        if value
        else None,
    ).orchestrator
    if value and evaluator is None:
        evaluator = DeterministicEvaluator()
    envs = TrainEnvs(
        config.train.env,
        policy_pool=None,
        value_evaluator=evaluator if value else None,
        value_config=config.value_function,
        policy_seq_len=SEQ_LEN,
    )
    published = []

    def publish(rollout):
        wire = msgspec.msgpack.encode(rollout)
        published.append(msgspec.msgpack.decode(wire, type=ValueTrainingRollout))

    sink = TrainSink(
        config,
        train_envs=envs,
        tokenizer=SimpleNamespace(bos_token_id=None),
        renderer=None,
        mm_token_type_ids_mapping=None,
        batch_size=config.batch_size,
        token_batch_size=config.token_batch_size,
        pre_filters=[],
        post_filters=[ZeroAdvantageFilter(name="zero_advantage")] if post_filter else [],
        value_publisher=SimpleNamespace(publish=publish) if value else None,
        credit_audit=credit_audit,
    )
    try:
        outputs = [await sink.add(rollout) for rollout in rollouts]
    finally:
        await sink.stop()
    assert all(batch is None for batch in outputs[:-1])
    assert outputs[-1] is not None
    return outputs[-1], published


def action_lambda_returns(values, events, trace_lambda):
    """Forward discounted sum of TD errors in FP64, with a bounded geometric tail."""
    rewards = torch.zeros_like(values)
    for index, reward in events:
        rewards[index] += reward
    following = torch.cat((values[1:], values.new_zeros(1)))
    residuals = rewards + GAMMA * following - values
    result = residuals.clone()
    decay = GAMMA * trace_lambda
    horizon = min(len(values), 1 + math.ceil(math.log(1e-13) / math.log(decay)))
    for offset in range(1, horizon):
        result[:-offset] += decay**offset * residuals[offset:]
    return values + result


def expected_returns(branches, streams):
    """Project independent chronological action streams onto the physical branches."""
    masks = [torch.zeros(len(branch.tokens), dtype=torch.bool) for branch in branches]
    advantages = [torch.zeros_like(mask, dtype=torch.float64) for mask in masks]
    targets = [torch.zeros_like(row) for row in advantages]
    for spans, events in streams:
        pieces = [
            (sample, slice(len(branches[sample].prompt) + start, len(branches[sample].prompt) + stop))
            for sample, start, stop in spans
        ]
        values = torch.cat(
            [torch.tensor(predictions(branches[sample].tokens), dtype=torch.float64)[index] for sample, index in pieces]
        )
        policy = action_lambda_returns(values, events, POLICY_LAMBDA) - values
        critic = action_lambda_returns(values, events, TARGET_LAMBDA)
        cursor = 0
        for sample, index in pieces:
            end = cursor + index.stop - index.start
            masks[sample][index] = True
            advantages[sample][index] = policy[cursor:end]
            targets[sample][index] = critic[cursor:end]
            cursor = end
    return masks, advantages, targets


def check_policy(samples, expected):
    """Verify the trainer's selected tokens, denominator, scalar loss and each dL/dlogp."""
    assert len(samples) == len(expected)
    behaviors, trainers, masks, advantages, weights, gradients = [], [], [], [], [], []
    loss_sum = 0.0
    count = 0
    for sample, (branch, expected_adv, expected_mask) in zip(samples, expected, strict=True):
        assert sample.token_ids == branch.tokens
        assert sample.mask == branch.mask and sample.logprobs == branch.behavior
        micro = prepare_sample(sample, SEQ_LEN)
        mask = torch.tensor(micro.loss_mask)
        weight = None if micro.rl_weights is None else torch.tensor(micro.rl_weights, dtype=torch.float64)
        eligible = mask if weight is None else mask & (weight != 0)
        assert torch.equal(eligible, torch.as_tensor(expected_mask))
        if weight is not None:
            assert (weight[eligible] == 1).all()
        assert micro.input_ids == branch.tokens
        behavior = torch.tensor(micro.inference_logprobs, dtype=torch.float64)
        assert behavior.tolist() == branch.behavior
        advantage = torch.tensor(micro.advantages, dtype=torch.float64)
        torch.testing.assert_close(advantage, expected_adv, atol=2e-6, rtol=1e-6)
        # These offsets are in the trust region and exert positive KL pressure
        # even on positions with zero expected PG credit.
        delta = ((torch.arange(len(behavior), dtype=torch.float64) % 7) + 1) / 125
        loss_sum += float((-expected_adv[eligible] * delta[eligible].exp() + KL_TAU * delta[eligible].square()).sum())
        gradients.append(eligible * (-expected_adv * delta.exp() + 2 * KL_TAU * delta))
        count += int(eligible.sum())
        behaviors.append(behavior)
        trainers.append((behavior + delta).requires_grad_())
        masks.append(mask)
        weights.append(weight)
        advantages.append(advantage)
    assert count_loss_tokens(
        {"loss_mask": mask, "rl_weights": weight, "ce_weights": None, "ref_kl_weights": None}
        for mask, weight in zip(masks, weights, strict=True)
    ) == (count, 0, 0)
    loss, _ = compute_loss(
        trainer_logprobs=trainers,
        inference_logprobs=behaviors,
        ref_logprobs=None,
        advantages=advantages,
        loss_mask=masks,
        rl_weights=weights,
        ce_weights=None,
        ref_kl_weights=None,
        rl_loss_fn=setup_rl_loss_fn(DefaultLossConfig(kl_tau=KL_TAU)),
        rl_scale=count,
        ce_scale=1,
        ref_kl_scale=1,
    )
    torch.testing.assert_close(loss, loss.new_tensor(loss_sum / count), rtol=1e-6, atol=1e-8)
    loss.backward()
    for trainer, expected_gradient in zip(trainers, gradients, strict=True):
        torch.testing.assert_close(trainer.grad * count, expected_gradient, rtol=1e-6, atol=2e-6)
    return count


def check_critic(published, expected):
    assert published
    replay = ValueReplayBuffer(
        batch_size=len(published), capacity=len(published), refill_size=len(published), max_updates_per_rollout=1
    )
    replay.extend(published)
    batch = replay.sample()
    assert batch.num_rollouts == len(published)
    assert batch.rollout_id_min == 0 and batch.rollout_id_max == len(published) - 1
    assert batch.policy_version_min == batch.policy_version_max == 9
    assert batch.value_version_min == batch.value_version_max == VERSION
    expected = [
        (branch, expected_mask, expected_target)
        for branch, expected_mask, expected_target in expected
        if expected_mask.any()
    ]
    assert len(batch.samples) == len(expected)
    for sample, (branch, mask, target) in zip(batch.samples, expected, strict=True):
        assert sample.token_ids == branch.tokens
        assert sample.mask == mask.tolist()
        torch.testing.assert_close(torch.tensor(sample.targets, dtype=torch.float64), target, atol=2e-6, rtol=1e-6)
    for sample in batch.samples:
        assert all(mask or target == 0.0 for mask, target in zip(sample.mask, sample.targets, strict=True))

    scale = sum(sum(mask.tolist()) for _, mask, _ in expected)
    (packed,) = pack_value_samples(batch.samples, seq_len=SEQ_LEN)
    for micro in packed:
        assert sum(micro.sequence_lengths) == len(micro.input_ids)
        parameter = torch.nn.Parameter(torch.full((1, len(micro.input_ids), 1), 0.25))
        aligned = align_value_logits(parameter, micro.sequence_lengths)
        targets = torch.tensor([micro.targets])
        mask = torch.tensor([micro.mask])
        loss, _ = compute_value_loss(aligned, targets, mask, MSEValueLossConfig(), scale)
        expected_gradient = torch.zeros_like(parameter)
        index = mask[0].nonzero().flatten()
        expected_gradient[0, index - 1, 0] = 2 * (0.25 - targets[mask]) / scale
        torch.testing.assert_close(loss, ((0.25 - targets[mask]) ** 2).sum() / scale)
        loss.backward()
        torch.testing.assert_close(parameter.grad, expected_gradient)
    return scale


def role_streams(branches, outcome):
    for role, reward in outcome.items():
        if reward is not None:
            spans = [(i, 0, len(branch.actions)) for i, branch in enumerate(branches) if branch.role == role]
            yield spans, [(sum(stop - start for _, start, stop in spans) - 1, reward)]


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["1-1", "2-2"])
@pytest.mark.parametrize("mode", ["centered", "max_rl"])
async def test_terminal_duel_policy_parity_and_value_replay(duel_cases, shape, mode):
    cases = duel_cases[f"{shape}/0"]
    grades = [arrive(case.episode).reward for case in cases]
    algo = {"type": "duel_rl", "advantage_mode": mode}
    without, _ = await train([arrive(case.episode) for case in cases], algo, value=False)
    with_value, published = await train(
        [arrive(case.episode) for case in cases], {**algo, "baseline": {"type": "mean"}}
    )
    assert without.samples == with_value.samples
    assert without.shipped_value_version_min is None
    assert with_value.shipped_value_version_min == VERSION
    expected_policy, expected_critic = [], []
    mean = sum(grades) / len(grades)
    for case, grade in zip(cases, grades, strict=True):
        scores = {"proposer": grade, "adversary": 1 - grade, "ally": grade}
        masks, _, targets = expected_returns(case.branches, role_streams(case.branches, scores))
        expected_critic.extend(zip(case.branches, masks, targets, strict=True))
        for branch in case.branches:
            p = 1 - mean if branch.role == "adversary" else mean
            credit = scores[branch.role] - p
            if mode == "max_rl" and p > 0:
                credit /= p
            mask = torch.tensor(branch.mask)
            expected_policy.append((branch, credit * mask.to(torch.float64), mask))
    assert check_policy(with_value.samples, expected_policy) == check_critic(published, expected_critic)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["1-1", "2-2"])
async def test_policy_filter_does_not_drop_value_replay(duel_cases, shape):
    cases = duel_cases[f"{shape}/1"]
    batch, published = await train(
        [arrive(case.episode) for case in cases], {"type": "duel_rl", "baseline": {"type": "mean"}}, post_filter=True
    )
    assert not batch.samples and batch.shipped_value_version_min is None
    expected = []
    for case in cases:
        masks, _, targets = expected_returns(
            case.branches, role_streams(case.branches, {"proposer": 0.0, "adversary": 1.0, "ally": 0.0})
        )
        expected.extend(zip(case.branches, masks, targets, strict=True))
    assert check_critic(published, expected) > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape, mode, train_critic",
    [("1-1", "centered", True), ("2-2", "centered", True), ("2-2", "max_rl", True), ("2-2", "max_rl", False)],
)
async def test_learned_duel_routed_scores_and_independent_masks(duel_cases, shape, mode, train_critic):
    cases = duel_cases[f"{shape}/0"] * 2  # Reuse exact same-question traces across the controlled grade counterfactual.
    proposer = [0.0, None, 1.0, 1.0]
    weak = [None, 1.0, 0.0, 0.0]
    cohorts = {"proposer": proposer, "adversary": [None, 0.0, 1.0, 1.0], "ally": weak}
    rollouts, expected_policy, expected_critic = [], [], []
    for i, (case, proof_grade, debate_grade) in enumerate(zip(cases, proposer, weak, strict=True)):
        rollout = arrive(case.episode)
        spec = rollout.info["prime_rl_duel_rl"]
        rollout.info = {
            **rollout.info,
            "prime_rl_duel_rl": {
                **spec,
                "resolved": proof_grade is not None,
                "weak_score": debate_grade,
            },
        }
        rollout.metrics = {
            **rollout.metrics,
            "duel_rl_sol_proof_only": 1.0,
            "proof_group_size": len(cases),
            "proof_sol_score": proof_grade,
            "proof_rl_score": proof_grade,
            "proof_qwen_score": debate_grade,
        }
        rollout.rewards = {"reward": vf.Reward(score=proof_grade or 0.0)}
        rollouts.append(rollout)
        scores = {role: cohort[i] for role, cohort in cohorts.items()}
        if not train_critic:
            scores["adversary"] = None
        masks, advantages, targets = expected_returns(case.branches, role_streams(case.branches, scores))
        expected_critic.extend(zip(case.branches, masks, targets, strict=True))
        for branch, adv in zip(case.branches, advantages, strict=True):
            cohort = cohorts[branch.role]
            policy_mask = torch.tensor(branch.mask) & (cohort[i] is not None)
            if mode == "max_rl" and cohort[i] is not None:
                peers = [r for j, r in enumerate(cohort) if j != i and r is not None]
                successes = sum(peers)
                adv *= (len(peers) + 1) / (successes + 1) - int(successes == 0)
            expected_policy.append((branch, adv, policy_mask))
    batch, published = await train(rollouts, {"type": "duel_rl", "advantage_mode": mode, "train_critic": train_critic})
    assert batch.shipped_value_version_min == VERSION
    policy_count = check_policy(batch.samples, expected_policy)
    value_count = check_critic(published, expected_critic)
    assert (value_count == policy_count) is train_critic


@pytest.mark.parametrize("decay", [0.337, 0.9999, 1.0])
def test_long_source_gae_matches_scalar_through_cancellation(decay):
    import numpy as np

    from prime_rl.duel.credit_audit import _reverse_discounted_sum

    rng = np.random.default_rng(839)
    residuals = rng.normal(size=32_813)
    expected = np.empty_like(residuals)
    state = 0.0
    for i in reversed(range(len(residuals))):
        carry = decay * state
        if i % 263 == 0:
            residuals[i] = -carry
        elif i % 257 == 0:
            residuals[i] = np.nextafter(-carry, np.inf)
        state = expected[i] = residuals[i] + carry
    actual = _reverse_discounted_sum(residuals, decay)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(np.sign(actual.astype(np.float32)), np.sign(expected.astype(np.float32)), strict=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("baseline", "value_parameters", "train_critic"),
    [
        ("mean", None, False),
        ("mean", None, True),
        ("value", None, False),
        ("value", None, True),
        ("value", {"gamma": 1.0, "gae_lambda": 1.0}, True),
    ],
)
async def test_source_audit_recovers_role_credit_independently(
    duel_cases, baseline, value_parameters, train_critic, tmp_path
):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    audit = DuelCreditAudit(tmp_path, seq_len=196608)
    cases = duel_cases["1-1/0"] * 2
    rollouts = []
    for slot, (case, proposer, weak) in enumerate(zip(cases, [1, None, 0, 1], [None, 0, 1, 1], strict=True)):
        r = arrive(case.episode)
        r.credit_audit_slot = slot
        r.info = {
            **r.info,
            "prime_rl_duel_rl": {**r.info["prime_rl_duel_rl"], "resolved": proposer is not None, "weak_score": weak},
        }
        r.rewards = {"reward": vf.Reward(score=proposer or 0.0)}
        rollouts.append(r)

    batch, published = await train(
        rollouts,
        {"type": "duel_rl", "baseline": {"type": baseline}, "advantage_mode": "max_rl", "train_critic": train_critic},
        credit_audit=audit,
        value_parameters=value_parameters,
    )
    assert len(published) == 4
    (cohort,) = [r for r in read_journal(audit.journal.path) if r["kind"] == "cohort"]
    assert cohort["slots"] == [0, 1, 2, 3] and cohort["train_critic"] is train_critic
    for slot, (r, row) in enumerate(zip(rollouts, batch.credit_episodes, strict=True)):
        assert row["slot"] == slot and row["drop"] is None
        for i, (turn, sample) in enumerate(zip(row["roles"], r.samples, strict=True)):
            (span,) = sample.credit_spans
            assert turn["id"] == span.id == f"{r.group_id}:{slot}:{i}"
            assert (span.start, span.end) == (sample.mask.index(True), len(sample.mask))
            observed = torch.tensor(
                [
                    sample.advantages[j]
                    for j in range(span.start, span.end)
                    if sample.rl_weights is None or sample.rl_weights[j] != 0.0
                ],
                dtype=torch.float32,
            )
            assert (turn["positive"], turn["negative"], turn["zero"]) == (
                int((observed > 0).sum()),
                int((observed < 0).sum()),
                int((observed == 0).sum()),
            )
            assert turn["adv_sum"] == observed.double().sum().item()
            original = cases[slot].branches[i].actions
            assert turn["token_crc32"] == zlib.crc32(struct.pack(f"<{len(original)}q", *original))
            eligible = [v or 0.0 for v in observed.tolist()]
            assert turn["adv_crc32"] == zlib.crc32(struct.pack(f"<{len(eligible)}f", *eligible))
    first, second = batch.credit_episodes[:2]
    # Missing weak verdict gives no RL membership even though the actor spoke.
    assert [r["positive"] + r["negative"] + r["zero"] for r in first["roles"]] == [
        len(cases[0].branches[0].actions),
        0,
        0,
    ]
    adversary = second["roles"][1]
    assert adversary["reward"] == 1 and adversary["resolved_siblings"] == 3
    if not train_critic:
        # A graded but PG-disabled adversary keeps its action tokens for KL.
        assert adversary["zero"] == len(cases[1].branches[1].actions)
    elif baseline == "mean":
        assert adversary["adv_sum"] == 2 * len(cases[1].branches[1].actions)
    else:
        assert adversary["positive"] > 0


def test_source_arrival_keeps_physical_turns_and_rejects_explicit_failed_verdict(duel_cases, tmp_path):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    case = duel_cases["1-1/0"][0]
    audit = DuelCreditAudit(tmp_path, seq_len=SEQ_LEN)
    r = arrive(case.episode)
    r.credit_audit_slot = 0
    r.info = {**r.info, "duel_rl_reward_judge": "sol"}
    r.metrics = {"proof_qwen_api_failure": 1.0, "proof_sol_api_failure": 1.0}
    audit.arrive(r)
    records = list(read_journal(audit.journal.path))
    assert [v["reason"] for v in records if v["kind"] == "violation"] == [
        "proposer has a resolved reward despite sol API failure",
        "ally has a resolved reward despite qwen API failure",
    ]
    assert records[-1]["turns"] == [{"role": b.role, "sampled": len(b.actions)} for b in case.branches]
    assert records[-1]["trainable"] is True


def test_source_and_filter_share_one_enforced_token_scan(tmp_path):
    from unittest.mock import Mock

    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.orchestrator.filters import FilterResult

    rollouts = [SimpleNamespace(credit_expectation={"drop": None}) for _ in range(2)]
    check = Mock(side_effect=[FilterResult(False), FilterResult(True)])
    filt = SimpleNamespace(name="repetition", enforce=True, check=check)
    reasons = DuelCreditAudit(tmp_path, seq_len=SEQ_LEN).apply_filters(rollouts, [filt])
    assert [reasons[id(r)] for r in rollouts] == [None, "repetition"]
    assert [r.is_filtered for r in rollouts] == [False, True]
    assert check.call_count == 2


@pytest.mark.asyncio
async def test_task_reward_exclusion_preserves_duel_cohort(duel_cases, tmp_path):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    audit = DuelCreditAudit(tmp_path, seq_len=SEQ_LEN)
    cases = duel_cases["2-2/0"]
    rollouts = [arrive(case.episode) for case in cases]
    rollouts[0].info = {**rollouts[0].info, "prime_rl_reward_exclude": True}
    for slot, (rollout, case) in enumerate(zip(rollouts, cases, strict=True)):
        rollout.calls = [
            call.model_copy(
                update={"usage": vf.Usage(prompt_tokens=len(branch.prompt), completion_tokens=len(branch.actions))}
            )
            for call, branch in zip(rollout.calls, case.branches, strict=True)
        ]
        rollout.credit_audit_slot = slot
        audit.arrive(rollout)
    batch, _ = await train(
        rollouts,
        {"type": "duel_rl", "baseline": {"type": "mean"}, "advantage_mode": "centered"},
        value=False,
        credit_audit=audit,
        token_batch_size=1,
    )
    audit.close(orderly=True)
    records = list(read_journal(audit.journal.path))
    assert not [row for row in records if row["kind"] == "violation"]
    excluded, retained = [row for row in records if row["kind"] == "arrival"]
    assert excluded["reward_exclude"] is True and "reward_exclude" not in retained
    assert [row["slots"] for row in records if row["kind"] == "cohort"] == [[0, 1]]
    assert [(row["slot"], row["reason"]) for row in records if row["kind"] == "drop"] == [(0, "reward_exclude")]
    (episode,) = batch.credit_episodes
    assert episode["slot"] == 1 and episode["drop"] is None
    proposer = episode["roles"][0]
    assert proposer["resolved_siblings"] == 2 and proposer["adv_sum"] == 0.5 * proposer["sampled"]
    sample = batch.samples[0]
    assert {adv for adv, active in zip(sample.advantages, sample.mask, strict=True) if active} == {0.5}


@pytest.mark.asyncio
async def test_source_audit_distinguishes_zero_credit_drop_from_missing_reward(duel_cases, tmp_path):
    from prime_rl.duel.credit_audit import DuelCreditAudit

    rollouts = [arrive(case.episode) for case in duel_cases["1-1/1"]]
    for slot, r in enumerate(rollouts):
        r.credit_audit_slot = slot
    batch, published = await train(
        rollouts,
        {"type": "duel_rl", "baseline": {"type": "mean"}},
        post_filter=True,
        credit_audit=DuelCreditAudit(tmp_path, seq_len=196608),
    )
    assert not batch.samples and len(published) == 2
    for row, case in zip(batch.credit_episodes, duel_cases["1-1/1"], strict=True):
        assert row["drop"] == "zero_advantage"
        assert [turn["zero"] for turn in row["roles"]] == [len(branch.actions) for branch in case.branches]


@pytest.mark.asyncio
async def test_leaked_uniform_group_still_has_intentionally_excluded_source_expectation(
    duel_cases, tmp_path, monkeypatch
):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.orchestrator.filters import FilterResult
    from prime_rl.rollout_audit.journal import read_journal

    audit = DuelCreditAudit(tmp_path, seq_len=SEQ_LEN)
    rollouts = [arrive(case.episode) for case in duel_cases["1-1/1"]]
    for slot, r in enumerate(rollouts):
        r.credit_audit_slot = slot
    monkeypatch.setattr(ZeroAdvantageFilter, "check", lambda self, rollout: FilterResult(detected=False))
    batch, _ = await train(rollouts, {"type": "duel_rl"}, value=False, post_filter=True, credit_audit=audit)
    assert batch.samples
    assert [row["drop"] for row in batch.credit_episodes] == ["zero_advantage", "zero_advantage"]
    assert [(r["slot"], r["reason"]) for r in read_journal(audit.journal.path) if r["kind"] == "violation"] == [
        (0, "policy filter disagrees with independent eligibility"),
        (1, "policy filter disagrees with independent eligibility"),
    ]


@pytest.mark.asyncio
async def test_truncation_is_per_physical_branch_after_source_filters(duel_cases, tmp_path):
    from prime_rl.duel.credit_audit import DuelCreditAudit

    cases = duel_cases["1-1/0"]
    rollouts = []
    for slot, case in enumerate(cases):
        branches = [branch.excerpt(i) for i, branch in enumerate(case.branches)]
        branches[-1] = replace(branches[-1], prompt=[99] * 12)
        r = arrive(excerpt_episode(branches, float(slot), duel=True))
        r.rewards = {"reward": vf.Reward(score=float(slot))}
        r.credit_audit_slot = slot
        rollouts.append(r)
    batch, _ = await train(
        rollouts, {"type": "duel_rl"}, value=False, credit_audit=DuelCreditAudit(tmp_path, seq_len=8)
    )
    assert batch.samples
    for r, episode in zip(rollouts, batch.credit_episodes, strict=True):
        assert episode["drop"] is None
        assert [row["truncated"] for row in episode["roles"]] == [3, 4, 7]
        for sample, row in zip(r.samples, episode["roles"], strict=True):
            prepared = prepare_sample(sample, seq_len=8)
            kept = [adv for adv, use in zip(prepared.advantages, prepared.loss_mask, strict=True) if use]
            assert row["positive"] + row["negative"] == len(kept)
            assert row["adv_sum"] == sum(kept)
            ids = [token for token, use in zip(prepared.input_ids, prepared.loss_mask, strict=True) if use]
            assert row["token_crc32"] == zlib.crc32(struct.pack(f"<{len(ids)}q", *ids))
            assert row["adv_crc32"] == zlib.crc32(struct.pack(f"<{len(kept)}f", *(a or 0.0 for a in kept)))


@pytest.mark.asyncio
async def test_scalar_terminal_parity_and_true_sparse_rewards(duel_cases, monkeypatch):
    branch = duel_cases["1-1/0"][0].branches[0]
    episode = excerpt_episode([branch], 0.625, duel=False)
    algo = {"type": "grpo", "baseline": {"type": "value"}}
    scalar_batch, scalar_value = await train([arrive(episode)], algo)

    class ExplicitReturnAlgorithm(GRPOAlgorithm):
        requires_value_layout = True

        def value_rewards(self, group):
            streams = []
            for rollout in group:
                (span,) = rollout.training_layout.trainable_spans
                streams.append((RewardStream.terminal((span,), rollout.reward),))
            return streams

    monkeypatch.setitem(registry.ALGORITHM_CLASSES, "grpo", ExplicitReturnAlgorithm)
    explicit_batch, explicit_value = await train([arrive(episode)], algo)
    assert scalar_batch.samples == explicit_batch.samples and scalar_value == explicit_value
    masks, adv, targets = expected_returns(
        [branch], [([(0, 0, len(branch.actions))], [(len(branch.actions) - 1, 0.625)])]
    )
    assert check_policy(scalar_batch.samples, [(branch, adv[0], masks[0])]) == len(branch.actions)
    assert check_critic(scalar_value, [(branch, masks[0], targets[0])]) == len(branch.actions)

    class ProcessRewardAlgorithm(ExplicitReturnAlgorithm):
        def value_rewards(self, group):
            streams = []
            for rollout in group:
                (span,) = rollout.training_layout.trainable_spans
                initial = replace(span, length=2)
                end = span.length - 2
                last = replace(span, node_start=end, sample_start=span.sample_start + end, length=2)
                streams.append((RewardStream((initial, last), ((1, 0.75), (1, -0.25), (2, -0.125))),))
            return streams

    monkeypatch.setitem(registry.ALGORITHM_CLASSES, "grpo", ProcessRewardAlgorithm)
    process_batch, process_value = await train([arrive(episode)], algo)
    masks, adv, targets = expected_returns(
        [branch], [([(0, 0, 2), (0, len(branch.actions) - 2, len(branch.actions))], [(1, 0.5), (2, -0.125)])]
    )
    assert check_critic(process_value, [(branch, masks[0], targets[0])]) == 4
    assert check_policy(process_batch.samples, [(branch, adv[0], masks[0])]) == 4


@pytest.mark.asyncio
async def test_binary_qwen_critic_optimizer_step_and_causality(duel_cases):
    if sys.platform == "darwin":
        pytest.importorskip("triton", exc_type=ModuleNotFoundError)
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    from prime_rl.configs.value import ValueFunctionConfig
    from prime_rl.trainer.model import ValueFunctionModel, predict_value
    from prime_rl.value.batch import pack_value_inputs
    from prime_rl.value.inference import predict_value_microbatches, reassemble_value_outputs
    from prime_rl.value.math import value_head_output_size

    loss_config = ValueFunctionConfig().loss
    assert value_head_output_size(loss_config) == 2
    config = Qwen3_5TextConfig(
        vocab_size=250000,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=64,
        layer_types=["full_attention"],
        attention_dropout=0,
        use_cache=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [2, 1, 1]},
    )
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261129)
        model = ValueFunctionModel(Qwen3_5ForCausalLM._from_config(config), value_head_output_size(loss_config)).eval()

    @torch.no_grad()
    def predict(token_ids):
        (rows,) = pack_value_inputs(token_ids, seq_len=64, pack_sequences=False)
        indexed = predict_value_microbatches(model, rows, device=torch.device("cpu"), loss=loss_config)
        return reassemble_value_outputs(indexed, list(map(len, token_ids)))

    class NeuralEvaluator:
        async def evaluate(self, token_ids):
            return ValueEvaluationResponse(predict(token_ids), VERSION)

    rollouts = []
    for case in duel_cases["2-2/0"]:
        branches = [branch.excerpt(i) for i, branch in enumerate(case.branches)]
        episode = excerpt_episode(branches, case.episode.traces[0].reward, duel=True)
        rollouts.append(arrive(episode))
    actor, published = await train(
        rollouts, {"type": "duel_rl", "advantage_mode": "max_rl"}, evaluator=NeuralEvaluator(), value_loss=loss_config
    )
    assert actor.shipped_value_version_min == VERSION and len(published) == 2
    replay = ValueReplayBuffer(batch_size=2, capacity=2, refill_size=2, max_updates_per_rollout=1)
    replay.extend(published)
    batch = replay.sample()
    (rows,) = pack_value_samples(batch.samples, seq_len=64, pack_sequences=False)
    scale = sum(sum(sample.mask) for sample in batch.samples)
    assert len(rows) == 10 and scale == 70

    first = batch.samples[0]
    action = first.mask.index(True)
    tokens = first.token_ids
    new_actions = tokens[:action] + [9] * (len(tokens) - action)
    new_context = tokens[: action - 1] + [7] + tokens[action:]
    baseline, action_change, context_change = predict([tokens, new_actions, new_context])
    with torch.no_grad():
        raw = predict_value(model, torch.tensor([tokens]), torch.arange(len(tokens))[None])
        direct = raw[0, action - 1].softmax(-1)[1].item()
    assert baseline[action] == pytest.approx(direct, rel=0, abs=1e-7)
    assert action_change[action] == pytest.approx(baseline[action], rel=0, abs=1e-7)
    assert abs(context_change[action] - baseline[action]) > 1e-4

    def objective():
        losses = []
        for row in rows:
            raw = predict_value(model, torch.tensor([row.input_ids]), torch.tensor([row.position_ids]))
            aligned = align_value_logits(raw, row.sequence_lengths)
            loss, _ = compute_value_loss(
                aligned, torch.tensor([row.targets]), torch.tensor([row.mask]), loss_config, scale
            )
            losses.append(loss)
        return torch.stack(losses).sum()

    optimizer = torch.optim.AdamW(model.value_head.parameters(), lr=0.01, weight_decay=0)
    before = objective()
    before.backward()
    gradient = model.value_head.weight.grad
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    optimizer.step()
    with torch.no_grad():
        assert objective() < before.detach() - 1e-4
