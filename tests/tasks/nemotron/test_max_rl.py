"""Duel MaxRL: group estimators, physical credit and real loss gradients."""

import asyncio
import itertools
import math

import pytest
import torch
from nemotron_duel_rl.make_config import candidate
from nemotron_duel_rl.protocol import DuelRLSettings
from pydantic import ValidationError

from prime_rl.configs.algorithm import DuelRLAlgoConfig, MaxRLAlgoConfig
from prime_rl.configs.trainer import DefaultLossConfig
from prime_rl.duel.algorithm import DuelRLAlgorithm
from prime_rl.orchestrator.algo.max_rl import MaxRLAlgorithm, mean_normalized_advantages
from prime_rl.trainer.rl.loss import LossInputs, setup_rl_loss_fn

from .test_duel_rl import rollout


@pytest.mark.parametrize("size", [2, 3, 5, 8])
@pytest.mark.parametrize("p", [0.01, 0.2, 0.5, 0.8, 0.99])
def test_exact_expected_logit_gradient_matches_finite_sample_objective(size, p):
    # Independently enumerate every binary group. dlog pi(r)/dlogit(p)=r-p.
    expected = 0.0
    for outcomes in itertools.product((0.0, 1.0), repeat=size):
        rewards = torch.tensor(outcomes, dtype=torch.float64)
        gradient = (mean_normalized_advantages(rewards) * (rewards - p)).mean().item()
        wins = sum(outcomes)
        expected += p**wins * (1 - p) ** (size - wins) * gradient
    analytic = (1 - (1 - p) ** (size - 1)) * (1 - p)
    assert expected == pytest.approx(analytic, abs=2e-14)


@pytest.mark.parametrize("size,wins", [(8, w) for w in range(1, 8)] + [(16, 1), (16, 7), (16, 15)])
@pytest.mark.parametrize("train_critic", [True, False])
def test_role_maxrl_uses_resolved_complements_and_preserves_samples(size, wins, train_critic):
    rewards = [1] * wins + [0] * (size - wins)
    group = [rollout(r) for r in rewards]
    # Interleaved unresolved rewards must not enter either role's baseline.
    group.insert(2, rollout(1, False))
    before = [(list(s.token_ids), list(s.mask), list(s.logprobs)) for row in group for s in row.samples]
    asyncio.run(
        DuelRLAlgorithm(DuelRLAlgoConfig(advantage_mode="max_rl", train_critic=train_critic), None).finalize_group(
            group
        )
    )
    assert [(s.token_ids, s.mask, s.logprobs) for row in group for s in row.samples] == before
    p = wins / size
    for row in group:
        if not row.info["prime_rl_duel_rl"]["resolved"]:
            assert not any(row.advantages) and row.info["prime_rl_duel_rl_exclude"]
            continue
        a = (row.reward - p) / p
        d = -(row.reward - p) / (1 - p) if train_critic else 0
        actual = [v for s in row.samples for v, keep in zip(s.advantages, s.mask, strict=True) if keep]
        assert actual == pytest.approx([a, a, d])
        assert not row.info["prime_rl_duel_rl_exclude"]
        assert row.metrics["duel_rl_valid_group_size"] == size
        assert row.metrics["duel_rl_proposer_abs_advantage"] == abs(a)
        assert all(s.rl_weights is None for s in row.samples)


@pytest.mark.parametrize("rewards", [[], [0], [1], [0, 0, 0], [1, 1, 1]])
@pytest.mark.parametrize("resolved", [True, False])
def test_maxrl_no_signal_is_finite_and_respects_reward_resolution(rewards, resolved):
    group = [rollout(r, resolved) for r in rewards]
    asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(advantage_mode="max_rl"), None).finalize_group(group))
    assert all(not any(row.advantages) for row in group)
    assert all(row.info["prime_rl_duel_rl_exclude"] == (not resolved or len(group) < 2) for row in group)
    assert all(math.isfinite(a) for row in group for a in row.advantages)


@pytest.mark.parametrize("reward", [-1, 0.5, float("nan"), float("inf")])
def test_maxrl_rejects_nonbinary_resolved_rewards(reward):
    with pytest.raises(ValueError, match="binary"):
        asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(advantage_mode="max_rl"), None).finalize_group([rollout(reward)]))


@pytest.mark.parametrize("reward,expected", [(1, [-4, -4, 1]), (0, [1, 1, -0.25])])
def test_twenty_percent_credit_reaches_actual_trainer_gradient(reward, expected):
    group = [rollout(1)] + [rollout(0) for _ in range(4)]
    asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(advantage_mode="max_rl"), None).finalize_group(group))
    row = group[0 if reward else 1]
    advantages = torch.tensor(
        [a for s in row.samples for a, keep in zip(s.advantages, s.mask, strict=True) if keep], dtype=torch.float64
    )
    x = torch.full((3,), -0.5, dtype=torch.float64, requires_grad=True)
    result = setup_rl_loss_fn(DefaultLossConfig(kl_tau=0))(
        LossInputs(
            trainer_logprobs=x,
            inference_logprobs=x.detach().clone(),
            ref_logprobs=None,
            advantages=advantages,
            loss_mask=torch.ones(3, dtype=torch.bool),
        )
    )
    result.loss.backward()
    torch.testing.assert_close(x.grad, torch.tensor(expected, dtype=torch.float64))


def test_generic_maxrl_keeps_fp32_and_matches_duel_proposer():
    group = [rollout(1)] + [rollout(0) for _ in range(4)]
    # Exercise generic scoring only; the train sink rejects tagged Duel traces under ordinary MaxRL.
    asyncio.run(MaxRLAlgorithm(MaxRLAlgoConfig(), None).score_group(group))
    assert [row.advantages[2] for row in group] == [4, -1, -1, -1, -1]
    rewards = torch.tensor([0.1, 0.7, 0.2], dtype=torch.float32)
    assert torch.equal(mean_normalized_advantages(rewards), (rewards - rewards.mean()) / rewards.mean())


@pytest.mark.parametrize("mode,algorithm", [("centered", "grpo"), ("max_rl", "max_rl")])
def test_mode_validation_and_explicit_single_turn_fallback(mode, algorithm):
    assert DuelRLAlgoConfig().advantage_mode == "centered"
    with pytest.raises(ValidationError, match="advantage_mode"):
        DuelRLAlgoConfig(advantage_mode="std")
    for judge in ("qwen", "sol"):
        config = candidate(
            "/model",
            "/data",
            "/journal",
            "/out",
            qwen_url="http://judge/v1",
            settings=DuelRLSettings(adversary_turns=0, qwen_context=98304),
            advantage_mode=mode,
            reward_judge=judge,
            group_size=16,
        )
        orch = config["orchestrator"]
        assert orch["train"]["env"][0]["algo"]["type"] == algorithm
        assert orch["train"]["env"][0]["algo"]["require_resolved_reward"]
        assert orch["train"]["env"][0]["env"]["taskset"]["task"]["qwen_context"] == 98304
        assert orch["group_size"] == orch["train"]["env"][0]["env"]["taskset"]["task"]["group_size"] == 16


@pytest.mark.parametrize("size", [2, 5])
def test_learned_maxrl_preserves_score_gradient_at_every_peer_win_count(size):
    # At fixed peer outcomes, the binary policy gradient is proportional to
    # A(win) - A(loss). A faulty (R-V)/observed_mean changes this difference.
    for peer_wins in range(size):
        results = []
        for focal in (0, 1):
            rewards = [focal] + [1] * peer_wins + [0] * (size - 1 - peer_wins)
            group = [rollout(reward) for reward in rewards]
            for row in group:
                # Different causal-state predictions for the two proposer tokens
                # and the adversary token. Reverse the adversary's reward.
                row.value_advantages = [
                    [0, 0, row.reward - 0.25, row.reward - 0.8],
                    [0, 0, 0, (1 - row.reward) - 0.6],
                ]
            base = DuelRLAlgoConfig(advantage_mode="max_rl")
            asyncio.run(DuelRLAlgorithm(base, None).score_group(group))
            historical = group[0].advantages
            learned = DuelRLAlgoConfig(advantage_mode="max_rl", baseline={"type": "value"})
            asyncio.run(DuelRLAlgorithm(learned, None).score_group(group))
            actual = group[0].advantages
            scale = size / (1 + peer_wins) - int(peer_wins == 0)
            opposing_peers = size - 1 - peer_wins
            opposing_scale = size / (1 + opposing_peers) - int(opposing_peers == 0)
            assert actual == pytest.approx(
                [0, 0, scale * (focal - 0.25), scale * (focal - 0.8), 0, 0, 0, opposing_scale * (1 - focal - 0.6)]
            )
            results.append([a - b for a, b in zip(actual, historical, strict=True)])
        assert results[0] == pytest.approx(results[1])


def test_maxrl_rejects_unrepresentable_scaled_policy_advantage():
    group = [rollout(1)] + [rollout(0) for _ in range(3)]
    for row in group:
        row.value_advantages = [[0.0] * len(sample.mask) for sample in row.samples]
    group[0].value_advantages[0][2] = 2e38  # Finite FP32 before the focal win's factor of three.
    algorithm = DuelRLAlgorithm(DuelRLAlgoConfig(advantage_mode="max_rl", baseline={"type": "value"}), None)
    with pytest.raises(ValueError, match="proposer policy advantage exceeds finite FP32 range"):
        asyncio.run(algorithm.score_group(group))
