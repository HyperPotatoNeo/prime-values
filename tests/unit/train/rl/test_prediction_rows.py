"""Regression tests for computing only the consumed LM-head predictions in the RL trainer."""

import math
from contextlib import nullcontext

import pytest
import torch

from prime_rl.configs.trainer import CustomLossConfig, DefaultLossConfig
from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear, VanillaOutputLinear
from prime_rl.trainer.models.layers.lm_head_gemma import GemmaFusedOutputLinear
from prime_rl.trainer.rl.loss import (
    compute_loss,
    setup_rl_loss_fn,
    shift_tensor_left,
    shift_tensor_right,
    split_token_stream,
)
from prime_rl.trainer.rl.prediction_rows import (
    consumed_token_mask,
    dense_prediction_reason,
    policy_prediction_rows,
)


def _head(weight: torch.Tensor, chunk_size: int = 3, cls=FusedOutputLinear, **kwargs) -> FusedOutputLinear:
    v, h = weight.shape
    head = cls(h, v, chunk_size, **kwargs)
    head.weight = torch.nn.Parameter(weight.clone())
    return head


def _bool(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.bool).unsqueeze(0)


@pytest.mark.parametrize("softcap", [None, 2.5])
def test_selected_rows_match_dense_head_forward_and_backward(softcap):
    torch.manual_seed(0)
    b, s, h, v = 2, 7, 8, 37
    weight = torch.randn(v, h)
    hidden = torch.randn(b, s, h)
    labels = torch.randint(0, v, (b, s))
    temperature = torch.rand(b, s) + 0.5
    upstream = torch.randn(b, s)
    rows = torch.tensor([0, 3, 4, 9, 13])  # flattened [b * s], spans both batch rows
    selected = torch.zeros(b * s, dtype=torch.bool)
    selected[rows] = True
    selected = selected.view(b, s)

    def run(select: bool):
        head = _head(weight) if softcap is None else _head(weight, cls=GemmaFusedOutputLinear, softcap=softcap)
        x = hidden.clone().requires_grad_()
        with head.restrict_to_rows(rows) if select else nullcontext():
            out = head(x, labels, temperature)
        # Consumers only read selected rows.
        (torch.where(selected, out["logprobs"], 0.0) * upstream).sum().backward()
        return out, x.grad, head.weight.grad

    dense, dense_hidden_grad, dense_weight_grad = run(select=False)
    sparse, sparse_hidden_grad, sparse_weight_grad = run(select=True)

    assert sparse["logprobs"].shape == (b, s) and sparse["entropy"].shape == (b, s)
    torch.testing.assert_close(sparse["logprobs"][selected], dense["logprobs"][selected], rtol=0, atol=1e-6)
    torch.testing.assert_close(sparse["entropy"][selected], dense["entropy"][selected], rtol=0, atol=1e-6)
    assert torch.all(sparse["logprobs"][~selected] == -math.log(v))
    assert torch.all(sparse["entropy"][~selected] == math.log(v))
    torch.testing.assert_close(sparse_hidden_grad, dense_hidden_grad, rtol=0, atol=1e-5)
    torch.testing.assert_close(sparse_weight_grad, dense_weight_grad, rtol=0, atol=1e-5)
    assert torch.all(sparse_hidden_grad.view(b * s, h)[~selected.view(-1)] == 0)


def test_empty_selection_stays_finite_and_differentiably_connected():
    torch.manual_seed(1)
    h, v = 6, 11
    head = _head(torch.randn(v, h))
    hidden = torch.randn(1, 5, h, requires_grad=True)
    with head.restrict_to_rows(torch.empty(0, dtype=torch.long)):
        out = head(hidden, torch.randint(0, v, (1, 5)), torch.ones(1, 5))

    assert torch.isfinite(out["logprobs"]).all() and torch.isfinite(out["entropy"]).all()
    assert out["logprobs"].requires_grad
    # The same zero-element graph anchor compute_loss uses for empty micro batches.
    out["logprobs"][:, :0].sum().backward()
    assert hidden.grad is not None and torch.all(hidden.grad == 0)
    assert head.weight.grad is not None and torch.all(head.weight.grad == 0)


def test_rows_follow_shifted_labels_across_packed_sequences():
    # Two packed sequences (lengths 4 and 5) plus 3 padding tokens.
    loss_mask = _bool([0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0])
    ce_weights = torch.zeros(1, 12)
    ce_weights[0, 5] = 0.5  # ce members need not be in the loss mask
    ce_weights[0, 0] = 1.0  # token 0 has no prediction to compute
    ref_kl_weights = torch.zeros(1, 12)
    ref_kl_weights[0, 4] = 2.0  # first token of the second sequence -> last row of the first

    rows = policy_prediction_rows(loss_mask, ce_weights, ref_kl_weights)

    assert rows.tolist() == [1, 2, 3, 4, 6, 7]
    consumed = consumed_token_mask(loss_mask, ce_weights, ref_kl_weights)
    assert consumed[0].nonzero().flatten().tolist() == [0, 2, 3, 4, 5, 7, 8]


def test_all_selected_runs_dense_without_gather():
    # Every row except the never-read last one would be selected: skipping a single row
    # never pays for the gather and scatter, so the head stays dense.
    assert policy_prediction_rows(_bool([0, 1, 1, 1]), None, None) is None
    assert policy_prediction_rows(_bool([1, 1, 1, 1]), None, None) is None
    ce_fills_gap = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    assert policy_prediction_rows(_bool([0, 1, 0, 1]), ce_fills_gap, None) is None
    assert policy_prediction_rows(_bool([0, 0, 1, 1]), None, None).tolist() == [1, 2]
    almost_full = torch.ones(1, 64, dtype=torch.bool)
    almost_full[:, 32] = False
    assert policy_prediction_rows(almost_full, None, None) is None
    # CP shards other than the last can need their final row; all-needed is dense too.
    assert policy_prediction_rows(_bool([0, 1, 1, 1, 0, 0]), None, None, cp_rank=0, cp_size=2) is None


def test_non_cpu_streams_fall_back_instead_of_syncing():
    loss_mask = torch.zeros(1, 8, dtype=torch.bool, device="meta")
    assert policy_prediction_rows(loss_mask, None, None) is None


def test_cp_rows_are_rank_local_and_empty_ranks_get_empty_rows():
    loss_mask = _bool([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0])  # global rows 1, 2, 5, 6
    per_rank = [policy_prediction_rows(loss_mask, None, None, cp_rank=r, cp_size=3) for r in range(3)]
    assert per_rank[0].tolist() == [1, 2]
    assert per_rank[1].tolist() == [1, 2]  # global rows 5, 6 in the [4, 8) shard
    assert per_rank[2] is not None and per_rank[2].numel() == 0


def test_dense_fallback_reasons():
    fused = _head(torch.randn(5, 4))
    eligible = dict(lm_head=fused, loss_config=DefaultLossConfig(), token_export=False, stable_packing=False)
    assert dense_prediction_reason(**eligible) is None
    gemma = _head(torch.randn(5, 4), cls=GemmaFusedOutputLinear, softcap=3.0)
    assert dense_prediction_reason(**{**eligible, "lm_head": gemma}) is None
    assert "not the chunked fused head" in dense_prediction_reason(**{**eligible, "lm_head": VanillaOutputLinear(4, 5)})
    assert "token export" in dense_prediction_reason(**{**eligible, "token_export": True})
    assert "custom loss" in dense_prediction_reason(
        **{**eligible, "loss_config": CustomLossConfig(import_path="prime_rl.trainer.rl.loss.ce_loss_fn")}
    )
    assert "stable" in dense_prediction_reason(**{**eligible, "stable_packing": True})


def test_policy_loss_and_gradients_keep_prompt_ce_and_reference_kl():
    torch.manual_seed(85)
    ids = torch.randint(0, 19, (1, 12))
    hidden = torch.randn(1, 12, 8, requires_grad=True)
    head = _head(torch.randn(19, 8))
    rl = _bool([0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0])
    ce = _bool([0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]).float()
    kl = _bool([0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]).float()
    sampling = torch.full_like(ce, -3)
    rows = policy_prediction_rows(rl, ce, kl)
    assert rows is not None

    def packed(stream):
        return split_token_stream(stream, [5, 7])

    def score(scope):
        with scope:
            out = head(hidden, shift_tensor_left(ids), torch.ones_like(ce))
        loss, metrics = compute_loss(
            trainer_logprobs=packed(shift_tensor_right(out["logprobs"])),
            inference_logprobs=packed(sampling),
            ref_logprobs=packed(sampling - 0.2),
            advantages=packed(torch.ones_like(ce)),
            loss_mask=packed(rl),
            rl_weights=None,
            ce_weights=packed(ce),
            ref_kl_weights=packed(kl),
            rl_loss_fn=setup_rl_loss_fn(DefaultLossConfig()),
            rl_scale=3,
            ce_scale=2,
            ref_kl_scale=2,
        )
        return loss, torch.autograd.grad(loss, (hidden, head.weight)), metrics

    selected = score(head.restrict_to_rows(rows))
    dense = score(nullcontext())
    torch.testing.assert_close(selected, dense, rtol=2e-5, atol=2e-6, equal_nan=True)
