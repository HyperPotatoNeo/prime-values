import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from prime_rl.configs.trainer import ReinforceLossConfig, SamplerReplayLossConfig, ScoreCenteringConfig
from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear, VanillaOutputLinear, _patch_model_forward
from prime_rl.trainer.rl.loss import (
    LossInputs,
    complete_token_scores,
    compute_loss,
    setup_rl_loss_fn,
    shift_tensor_left,
    shift_tensor_right,
)
from prime_rl.trainer.rl.normalization import count_loss_tokens


@pytest.mark.parametrize("cap", [None, 0.35, 2.0])
def test_score_centering_equals_exact_clipped_sampler_score_for_proportional_tail(cap):
    # The sampler's two reported IDs are 0 and 2. Its unreported probabilities
    # are proportional to p there. Action 1 lies outside the head and hits the cap.
    p = torch.tensor([0.07, 0.57, 0.17, 0.19], dtype=torch.float64)
    q = torch.tensor([0.42, 0.15, 0.38, 0.05], dtype=p.dtype)
    head = [0, 2]
    z = p.log().requires_grad_()
    logp = z.log_softmax(0)
    advantage = torch.tensor([1.3, -2.1, 0.7, -0.3], dtype=p.dtype, requires_grad=True)
    sampler = q.log().requires_grad_()
    inputs = LossInputs(
        logp,
        sampler,
        None,
        advantage,
        torch.ones(4, dtype=torch.bool),
        loss_weights=q,
        trainer_topk_logprobs=logp[head].expand(4, -1),
        sampler_topk_logprobs=sampler[head].expand(4, -1),
    )
    config = ReinforceLossConfig(importance_cap=cap, score_centering=ScoreCenteringConfig(top_k=2))
    result = setup_rl_loss_fn(config)(inputs)
    result.loss.backward()

    # Enumerate the full vocabulary instead of using the head/tail reduction.
    weight = torch.ones_like(p) if cap is None else (p / q).clamp_max(cap)
    score = torch.eye(len(p), dtype=p.dtype) - p[None, :]
    weighted_scores = weight[:, None] * score
    expected = -(q[:, None] * advantage.detach()[:, None] * (weighted_scores - q @ weighted_scores)).sum(0)
    torch.testing.assert_close(z.grad, expected)
    assert sampler.grad is None and advantage.grad is None
    torch.testing.assert_close(result.metrics["reinforce/sampler_tail_mass"], q.new_full((4,), 0.2))
    torch.testing.assert_close(result.metrics["reinforce/trainer_tail_mass"], p.new_full((4,), 0.76))


def test_centering_and_ema_apply_to_the_same_rl_members_with_independent_coefficients():
    logits = torch.tensor(
        [[-1.0, -2.0, -3.0], [-2.0, -3.0, -1.0], [-3.0, -1.0, -2.0]], dtype=torch.float64, requires_grad=True
    )
    logp = logits.log_softmax(-1)
    cfg = ReinforceLossConfig(score_centering={"top_k": 1}, ema_kl={"coefficient": 0.01, "decay": 0.95})
    args = dict(
        trainer_logprobs=[logp[:, 2]],
        inference_logprobs=[logp.new_tensor([-0.4, -4.2, math.nan])],
        ref_logprobs=None,
        ema_ref_logprobs=[logp.new_tensor([-2.0, -3.5, math.nan])],
        advantages=[logp.new_tensor([0.0, -0.7, math.nan])],
        loss_mask=[torch.ones(3, dtype=torch.bool)],
        rl_weights=[logp.new_tensor([2.0, 0.5, 0.0])],
        ce_weights=None,
        ref_kl_weights=None,
        trainer_topk_logprobs=[logp[:, :1]],
        sampler_topk_logprobs=[logp.new_tensor([[-1.2], [-0.4], [math.nan]])],
        rl_scale=2,
        ce_scale=1,
        ref_kl_scale=1,
    )
    total, metrics = compute_loss(rl_loss_fn=setup_rl_loss_fn(cfg), **args)
    pg, _ = compute_loss(rl_loss_fn=setup_rl_loss_fn(cfg.model_copy(update={"ema_kl": None})), **args)
    ema_only = total - pg
    active = logp[:2, 2]
    reference, sampler = args["ema_ref_logprobs"][0][:2], args["inference_logprobs"][0][:2]
    beta_weights = cfg.ema_kl.coefficient * args["rl_weights"][0][:2] / args["rl_scale"]
    derivative = beta_weights * (active.detach() - sampler).exp() * (active.detach() - reference)
    expected_grad = torch.autograd.grad(active, logits, grad_outputs=derivative, retain_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(ema_only, logits)[0], expected_grad)
    assert len(metrics["ema_kl"]) == len(metrics["reinforce/centering"]) == 2


@pytest.mark.parametrize("chunked", [True, False])
def test_packed_candidate_projection_matches_full_vocab_gradient(chunked):
    # Exercise the injected model wrapper, selected rows, two vocab tiles and both
    # off-head and repeated sampled IDs. The candidate evidence is on the target axis.
    torch.manual_seed(6)
    vocab, hidden = 8201, 7

    class Decoder(nn.Module):
        def forward(self, inputs_embeds, **kwargs):
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    model = nn.Module()
    model.model = Decoder()
    model.lm_head = FusedOutputLinear(hidden, vocab, chunk_size=2) if chunked else VanillaOutputLinear(hidden, vocab)
    _patch_model_forward(model)
    states = torch.randn(1, 6, hidden, requires_grad=True)
    tokens = torch.tensor([[7, 20, 8194, 5, 10, 6]])
    candidates = torch.tensor([[[0, 1], [20, 8193], [8193, 8194], [6, 7], [10, 11], [8200, 0]]])
    labels = shift_tensor_left(tokens)
    ids = shift_tensor_left(candidates)
    temp = torch.tensor([[0.5, 0.85, 1.5, 0.72, 1.25, 1.0]])
    rows = torch.tensor([0, 1, 4])
    with model.lm_head.restrict_to_rows(rows) if chunked else nullcontext():
        out = model(inputs_embeds=states, labels=labels, candidate_ids=ids, temperature=temp)
    complete_token_scores(out, labels, temp, with_entropy=True, candidate_ids=ids)
    targets = torch.tensor([1, 2, 5])
    chosen = shift_tensor_right(out["logprobs"])[0, targets]
    head = shift_tensor_right(out["topk_logprobs"])[0, targets]
    expected = (states @ model.lm_head.weight.T / temp.unsqueeze(-1)).log_softmax(-1)[0, rows]
    all_ids = torch.cat((tokens[0, targets, None], candidates[0, targets]), dim=-1)
    selected = torch.cat((chosen[:, None], head), dim=-1)
    torch.testing.assert_close(selected, expected.gather(1, all_ids))
    coefficients = torch.tensor([[1.0, 0.3, -0.3], [0.6, -1.0, -0.5], [0.2, 0.7, 0.1]])
    params = (states, model.lm_head.weight)
    actual_grad = torch.autograd.grad((selected * coefficients).sum(), params)
    expected_grad = torch.autograd.grad((expected.gather(1, all_ids) * coefficients).sum(), params)
    for actual, reference in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)


def test_sampler_replay_weights_scale_only_actual_rl_members_before_global_normalization():
    # Different ranks/microbatches can have different counts. The third member
    # has zero trust and still counts. A zero RL weight excludes a token entirely.
    fn = setup_rl_loss_fn(SamplerReplayLossConfig())
    policies = [
        torch.tensor([-2.0, -3.0, -4.0, -5.0], requires_grad=True),
        torch.tensor([-math.inf], requires_grad=True),
    ]
    masks = [torch.tensor([False, True, True, True]), torch.tensor([True])]
    scales = [torch.tensor([1.0, 2.0, 0.0, -1.0]), None]
    trust = [torch.tensor([math.nan, 0.25, math.nan, 1.0], requires_grad=True), torch.zeros(1, requires_grad=True)]
    advantages = [torch.tensor([math.nan, 3.0, math.nan, -2.0], requires_grad=True), torch.ones(1, requires_grad=True)]
    batches = [dict(loss_mask=m, rl_weights=s, ce_weights=None, ref_kl_weights=None) for m, s in zip(masks, scales)]
    global_count = count_loss_tokens(batches)[0]
    assert global_count == 3
    metrics = []
    losses = []
    for i in range(2):
        loss, stat = compute_loss(
            trainer_logprobs=[policies[i]],
            inference_logprobs=[torch.full_like(policies[i], math.nan)],
            ref_logprobs=None,
            advantages=[advantages[i]],
            loss_mask=[masks[i]],
            rl_weights=None if scales[i] is None else [scales[i]],
            ce_weights=None,
            ref_kl_weights=None,
            rl_loss_fn=fn,
            rl_scale=global_count,
            ce_scale=1,
            ref_kl_scale=1,
            replay_weights=[trust[i]],
        )
        losses.append(loss)
        metrics.append(stat["replay/atw"])
    sum(losses).backward()
    torch.testing.assert_close(sum(losses), torch.tensor((4.5 + 10.0) / 3))
    torch.testing.assert_close(policies[0].grad, torch.tensor([0.0, -0.5, 0.0, -2 / 3]))
    torch.testing.assert_close(policies[1].grad, torch.zeros(1))
    torch.testing.assert_close(torch.cat(metrics), torch.tensor([0.25, 1.0, 0.0]))
    assert all(x.grad is None for x in trust + advantages)
