"""The default loss adds trainer-resident EMA KL only to eligible RL actions."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from prime_rl.configs.trainer import DefaultLossConfig, EMAKLConfig, ReinforceLossConfig, TrainerConfig
from prime_rl.trainer.checkpoint_owners import setup_resident_owners
from prime_rl.trainer.resources import trainer_resource_requirements
from prime_rl.trainer.rl.loss import LossInputs, compute_loss, setup_rl_loss_fn

BETA = 0.01
NAN = float("nan")


def floats(values):
    return torch.tensor(values, dtype=torch.float64)


@pytest.fixture
def packed_batch():
    # First record: prompt, zero credit, DPPO-blocked positive and negative actions, accepted action.
    # Second record: prompt and two distillation targets scored by an external teacher.
    return dict(
        trainer_logprobs=[
            floats([NAN, -0.7, -0.1, -6.0, -1.2]).requires_grad_(),
            floats([NAN, -0.5, -2.0]).requires_grad_(),
        ],
        inference_logprobs=[floats([NAN, -0.9, -5.0, -0.3, -1.1]), floats([NAN, -0.4, -1.8])],
        ref_logprobs=[floats([NAN] * 5), floats([NAN, -0.6, -1.5])],
        advantages=[floats([0, 0, 2, -1, 0.5]), floats([0, 0, 0])],
        loss_mask=[torch.tensor([False, True, True, True, True]), torch.tensor([False, True, True])],
        rl_weights=[floats([0, 0.5, 1.25, 2, 1]), floats([0, 0, 0])],
        ref_kl_weights=[floats([0] * 5), floats([0, 1, 1])],
        ce_weights=None,
        rl_scale=4,
        ce_scale=1,
        ref_kl_scale=2,
    )


def test_weighted_ema_loss_and_gradient_in_a_mixed_pack(packed_batch):
    def evaluate(loss, stream):
        return compute_loss(**packed_batch, rl_loss_fn=setup_rl_loss_fn(loss), ema_ref_logprobs=stream)

    ema = [floats([NAN, -1.4, -0.4, -2.0, -0.8]), floats([NAN] * 3)]
    policies = packed_batch["trainer_logprobs"]
    baseline, metrics = evaluate(DefaultLossConfig(), None)
    disabled, disabled_metrics = evaluate(
        DefaultLossConfig(ema_kl=EMAKLConfig()), [torch.full_like(v, NAN) for v in ema]
    )
    assert torch.equal(disabled, baseline)
    assert "ema_kl" not in disabled_metrics
    for actual, expected in zip(
        torch.autograd.grad(disabled, policies), torch.autograd.grad(baseline, policies, retain_graph=True)
    ):
        assert torch.equal(actual, expected)

    regularized, active_metrics = evaluate(DefaultLossConfig(ema_kl=EMAKLConfig(coefficient=BETA)), ema)
    p, q, e = policies[0][1:], packed_batch["inference_logprobs"][0][1:], ema[0][1:]
    tokens = (p - q).exp() * ((e - p).exp() - (e - p) - 1)
    expected_penalty = BETA * (tokens * packed_batch["rl_weights"][0][1:]).sum() / 4
    delta = regularized - baseline
    torch.testing.assert_close(delta, expected_penalty, rtol=1e-12, atol=1e-12)
    grad_rl, grad_teacher = torch.autograd.grad(delta, policies)
    torch.testing.assert_close(grad_rl, torch.autograd.grad(expected_penalty, policies[0])[0], rtol=1e-12, atol=1e-12)
    assert grad_rl[0] == 0 and (grad_rl[1:] != 0).all() and grad_teacher.count_nonzero() == 0
    assert metrics["is_masked_high"].item() > 0 and metrics["is_masked_low"].item() > 0
    torch.testing.assert_close(active_metrics["ema_kl"], tokens.detach())
    torch.testing.assert_close(active_metrics["ref_kl"], metrics["ref_kl"], rtol=0, atol=0)


def test_active_ema_rejects_an_incomplete_stream_and_handles_empty_rl(packed_batch):
    loss = setup_rl_loss_fn(DefaultLossConfig(ema_kl=EMAKLConfig(coefficient=BETA)))
    with pytest.raises(ValueError, match="zip"):
        compute_loss(**packed_batch, rl_loss_fn=loss, ema_ref_logprobs=[floats([-1] * 5)])

    policy = floats([NAN]).requires_grad_()
    empty = LossInputs(policy, policy.detach(), floats([0]), floats([0]), torch.tensor([False]))
    with pytest.raises(ValueError, match="ema_ref_logprobs"):
        loss(empty)
    empty.ema_ref_logprobs = floats([NAN])
    result = loss(empty)
    assert result.loss == 0 and torch.autograd.grad(result.loss, policy)[0].item() == 0


def test_reinforce_prefers_resident_scores_and_accepts_legacy_direct_inputs():
    loss = setup_rl_loss_fn(ReinforceLossConfig(ema_kl=EMAKLConfig(coefficient=BETA)))
    policy, sampler, ema = floats([-0.1]), floats([-1.0]), floats([-0.8])
    inputs = LossInputs(policy, sampler, ema, floats([0]), torch.tensor([True]))
    legacy = loss(inputs).loss
    inputs.ema_ref_logprobs = ema
    inputs.ref_logprobs = floats([NAN])
    assert legacy > 0 and torch.equal(loss(inputs).loss, legacy)


def test_default_serialization_and_resident_owner_follow_the_coefficient():
    assert "ema_kl" not in TrainerConfig().model_dump(mode="json")["loss"]
    assert ReinforceLossConfig().model_dump()["ema_kl"] is None
    for ema in (None, EMAKLConfig(), EMAKLConfig(coefficient=BETA)):
        config = TrainerConfig(loss=DefaultLossConfig(ema_kl=ema))
        assert TrainerConfig.model_validate_json(config.model_dump_json()) == config
        declared = trainer_resource_requirements(config)["resident_models"]
        factory = Mock(side_effect=lambda: nn.Linear(2, 2))
        owners = setup_resident_owners(config.loss, nn.Linear(2, 2), factory, declared=declared)
        if ema is not None and ema.coefficient:
            assert [model["owner"] for model in declared] == ["ema_reference"]
            assert declared[0]["requires_checkpoint_state"]
            assert owners["ema_reference"].decay == ema.decay
            factory.assert_called_once_with()
        else:
            assert declared == [] and owners == {}
            factory.assert_not_called()
