import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import torch
from beartype import beartype as typechecker
from jaxtyping import Bool, Float, Int, jaxtyped
from torch import Tensor

from prime_rl.configs.trainer import (
    CustomLossConfig,
    DefaultLossConfig,
    IPOLossConfig,
    LossConfig,
    ReinforceLossConfig,
    SamplerReplayLossConfig,
)
from prime_rl.utils.utils import import_object

if TYPE_CHECKING:
    from prime_rl.trainer.models.layers.lm_head import PrimeLmOutput


@dataclass
class LossInputs:
    """Inputs for computing loss on a single sample.

    ``loss_mask`` already selects the tokens that belong to the receiving
    component — the component loss functions never re-derive eligibility.
    ``loss_weights`` is the component's per-token weight stream (None means
    1.0 everywhere).

    ``ref_logprobs`` is the orchestrator-supplied reference stream (OPD / OPSD
    ``ref_kl``). ``ema_ref_logprobs`` is the separate stream from the trainer's
    resident EMA reference forward, read only by an enabled ``ema_kl``.
    """

    trainer_logprobs: Float[Tensor, " seq"]
    inference_logprobs: Float[Tensor, " seq"]
    ref_logprobs: Float[Tensor, " seq"] | None
    advantages: Float[Tensor, " seq"]
    loss_mask: Bool[Tensor, " seq"]
    loss_weights: Float[Tensor, " seq"] | None = field(default=None)
    ema_ref_logprobs: Float[Tensor, " seq"] | None = field(default=None)
    trainer_topk_logprobs: Tensor | None = None
    sampler_topk_logprobs: Tensor | None = None
    replay_weights: Tensor | None = None


@dataclass
class LossOutputs:
    """Outputs from computing loss on a single sample."""

    loss: Float[Tensor, ""]
    metrics: dict[str, Tensor]


LossFn = Callable[..., LossOutputs]
"""Type for a per-sample loss function.

Expected signature:
    def my_loss(inputs: LossInputs, **kwargs) -> LossOutputs:
        ...
"""


@jaxtyped(typechecker=typechecker)
@torch.compile(dynamic=True)
def selective_log_softmax(
    logits: Float[Tensor, "batch seq vocab"], index: Int[Tensor, "batch seq"]
) -> Float[Tensor, "batch seq"]:
    logprobs = logits.log_softmax(dim=-1)
    return torch.gather(logprobs, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)


@jaxtyped(typechecker=typechecker)
@torch.compile(dynamic=True)
def compute_entropy(shifted_logits: Float[Tensor, "batch seq vocab"]) -> Float[Tensor, "batch seq"]:
    with torch.no_grad():
        pd = torch.nn.functional.softmax(shifted_logits, dim=-1)
        entropy = torch.logsumexp(shifted_logits, dim=-1) - torch.sum(pd * shifted_logits, dim=-1)
    return entropy


def complete_token_scores(
    output: "PrimeLmOutput",
    labels: Tensor,
    temperatures: Tensor,
    *,
    with_entropy: bool,
    candidate_ids: Tensor | None = None,
) -> None:
    """Fill the same per-token scores for a dense head that a chunked head returns directly."""
    if output.get("logprobs") is not None:
        return
    logits = output.get("logits")
    if logits is None:
        raise ValueError("The language-model head must return token log probabilities or logits")
    scaled_logits = logits / temperatures.unsqueeze(-1)
    if candidate_ids is None:
        output["logprobs"] = selective_log_softmax(scaled_logits, labels)
    else:
        selected = torch.cat((labels.unsqueeze(-1), candidate_ids), dim=-1)
        logprobs = scaled_logits.log_softmax(dim=-1).gather(-1, selected)
        output["logprobs"], output["topk_logprobs"] = logprobs[..., 0], logprobs[..., 1:]
    if with_entropy:
        output["entropy"] = compute_entropy(scaled_logits)


def shift_tensor_left(t: Tensor, pad_value: float = 0) -> Tensor:
    """Shifts the tensor one token to the left.

    Used to create labels from input_ids: labels[i] = input_ids[i+1].
    The last position is padded with pad_value (default 0, a valid token index) since this value
    will be shifted off by shift_tensor_right and never used.
    """
    return torch.cat([t[:, 1:], t.new_full((t.size(0), 1, *t.shape[2:]), pad_value)], dim=1)


def shift_tensor_right(t: Tensor, pad_value: float | None = None) -> Tensor:
    """Shifts the tensor one token to the right, prepending a padding value.

    Used to realign logprobs/entropy after computing with shifted labels.
    After shift: result[i] = t[i-1], result[0] = pad_value.
    This converts from "predict next token" convention to "probability of current token" convention.

    Args:
        t: Tensor to shift right
        pad_value: Value to use for position 0. If None, uses 0.0 for backward compatibility.
                   For logprobs, should be log(1/vocab_size) to represent uniform distribution.
                   For entropy, should be log(vocab_size) to represent maximum entropy.
    """
    if pad_value is None:
        pad_value = 0.0
    return torch.cat([t.new_full((t.size(0), 1, *t.shape[2:]), pad_value), t[:, :-1]], dim=1)


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of values over a boolean mask; returns 0 when mask is empty."""
    denom = torch.clamp_min(mask.sum(), 1)
    return (values[mask] / denom).sum()


DIAGNOSTIC_RATIO_LIMIT = 1e30


def compute_mismatch_kl(log_ratio: Tensor) -> Tensor:
    # This bound is diagnostic only; it never caps the policy-gradient ratio.
    limit = log_ratio.new_tensor(DIAGNOSTIC_RATIO_LIMIT)
    log_limit = limit.log()
    mismatch_kl = torch.expm1(log_ratio.clamp(max=log_limit)) - log_ratio
    return torch.where(log_ratio > log_limit, limit, mismatch_kl.clamp(max=limit))


def compute_importance_ratio_and_mismatch_kl(
    trainer_logprobs: Tensor, inference_logprobs: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    log_importance_ratio = trainer_logprobs - inference_logprobs
    return log_importance_ratio, torch.exp(log_importance_ratio), compute_mismatch_kl(log_importance_ratio)


def _probability_difference(trainer: Tensor, inference: Tensor) -> Tensor:
    larger = torch.maximum(trainer, inference)
    smaller = torch.minimum(trainer, inference)
    magnitude = larger.exp() * -torch.expm1(smaller - larger)
    return torch.where(trainer >= inference, magnitude, -magnitude)


@torch.no_grad()
def _importance_ratio_metrics(log_ratio: Tensor, keep_mask: Tensor) -> dict[str, Tensor]:
    metrics = {}
    for population, values in (("all", log_ratio), ("accepted", log_ratio[keep_mask])):
        values = values.detach().float()
        log_limit = values.new_tensor(DIAGNOSTIC_RATIO_LIMIT).log()
        metrics[f"importance_ratio/{population}"] = values.clamp(max=log_limit).exp()
        metrics[f"log_importance_ratio/{population}"] = values
        metrics[f"importance_ratio/{population}/saturated"] = (values > log_limit).float()
        metrics[f"importance_ratio/{population}/nonfinite"] = (~torch.isfinite(values)).float()
        metrics[f"loss_mismatch_kl/{population}/saturated"] = (
            compute_mismatch_kl(values) >= DIAGNOSTIC_RATIO_LIMIT
        ).float()
        for threshold in (5, 10, 100, 10000):
            metrics[f"importance_ratio/{population}/above_{threshold}"] = (
                values > values.new_tensor(threshold).log()
            ).float()
    return metrics


def _weighted_sum(values: Tensor, weights: Tensor | None) -> Tensor:
    return (values if weights is None else values * weights).sum()


def default_loss_fn(inputs: LossInputs, loss_config: DefaultLossConfig) -> LossOutputs:
    """
    DPPO+KL loss for RL training, combining:
    - DPPO-Binary TV Loss (https://arxiv.org/pdf/2602.04879)
    - Kimi-K2.5 KL Loss (https://arxiv.org/pdf/2602.02276)

    The mask is conditioned on the advantage sign: for positive advantages,
    we mask tokens whose probability increased too much (trust region violation
    in the upweight direction); for negative advantages, we mask tokens whose
    probability decreased too much (trust region violation in the downweight
    direction).

    With ``loss_config.ema_kl`` enabled, ``beta * reverse_kl_under_sampler`` to
    the trainer-resident EMA reference is added after these terms on every RL
    token: same RL token weights, no advantage or pass-rate multiplier, no DPPO
    mask and no importance cap. ``compute_loss`` normalizes the sum once by the
    RL action count, as for the original terms.
    """
    ema_kl = loss_config.resident_reference()
    if ema_kl is not None and inputs.ema_ref_logprobs is None:
        raise ValueError("EMA KL requires the trainer's resident EMA reference forward (ema_ref_logprobs)")
    mask = inputs.loss_mask
    trainer_logprobs = inputs.trainer_logprobs[mask]
    if trainer_logprobs.numel() == 0:
        # An empty RL sequence (including packer padding) has no trust-region observation.
        return LossOutputs(loss=trainer_logprobs.sum(), metrics={})
    inference_logprobs = inputs.inference_logprobs[mask]
    advantages = inputs.advantages[mask]
    weights = inputs.loss_weights[mask] if inputs.loss_weights is not None else None
    log_importance_ratio = trainer_logprobs - inference_logprobs
    probs_diff = _probability_difference(trainer_logprobs, inference_logprobs)
    dppo_invalid_mask_high = probs_diff > loss_config.dppo_mask_high
    dppo_invalid_mask_low = probs_diff < -loss_config.dppo_mask_low
    positive_advantages = advantages > 0
    negative_advantages = advantages < 0
    is_masked = torch.where(positive_advantages, dppo_invalid_mask_high, dppo_invalid_mask_low)
    keep_mask = ~is_masked
    pg_mask = keep_mask & (advantages != 0) & (loss_config.adv_tau != 0)
    pg_loss = -loss_config.adv_tau * advantages[pg_mask] * log_importance_ratio[pg_mask].exp()
    loss = _weighted_sum(pg_loss, weights[pg_mask] if weights is not None else None)
    if loss_config.kl_tau:
        loss = loss + loss_config.kl_tau * _weighted_sum(log_importance_ratio.square(), weights)
    if ema_kl is not None:
        ema_kl_tokens = reverse_kl_under_sampler(trainer_logprobs, inputs.ema_ref_logprobs[mask], inference_logprobs)
        loss = loss + ema_kl.coefficient * _weighted_sum(ema_kl_tokens, weights)

    with torch.no_grad():
        mismatch_kl = compute_mismatch_kl(log_importance_ratio)
        eligible = torch.ones_like(keep_mask)
        metrics = {
            "masked_mismatch_kl": _safe_mean(mismatch_kl, is_masked),
            "unmasked_mismatch_kl": _safe_mean(mismatch_kl, keep_mask),
            "is_masked": _safe_mean(is_masked, eligible),
            "is_masked_low": _safe_mean(negative_advantages & dppo_invalid_mask_low, eligible),
            "is_masked_high": _safe_mean(positive_advantages & dppo_invalid_mask_high, eligible),
            "masked_advantage_positive": _safe_mean(positive_advantages, is_masked),
            "masked_advantage_negative": _safe_mean(negative_advantages, is_masked),
            **_importance_ratio_metrics(log_importance_ratio, keep_mask),
        }
        if ema_kl is not None:
            metrics["ema_kl"] = ema_kl_tokens.detach()
    return LossOutputs(loss=loss, metrics=metrics)


def ipo_loss_fn(inputs: LossInputs, loss_config: IPOLossConfig) -> LossOutputs:
    """IPO loss type: a symmetric trust region (mask tokens whose probability
    moved more than ``ipo_threshold`` in absolute terms), policy gradient via
    the importance ratio, and a squared-log-ratio KL regularizer."""
    mask = inputs.loss_mask
    trainer_logprobs = inputs.trainer_logprobs[mask]
    if trainer_logprobs.numel() == 0:
        # An empty RL sequence (including packer padding) has no trust-region observation.
        return LossOutputs(loss=trainer_logprobs.sum(), metrics={})
    inference_logprobs = inputs.inference_logprobs[mask]
    advantages = inputs.advantages[mask]
    weights = inputs.loss_weights[mask] if inputs.loss_weights is not None else None
    log_importance_ratio = trainer_logprobs - inference_logprobs
    is_masked = _probability_difference(trainer_logprobs, inference_logprobs).abs() > loss_config.ipo_threshold
    keep_mask = ~is_masked
    pg_mask = keep_mask & (advantages != 0) & (loss_config.adv_tau != 0)
    pg_loss = -loss_config.adv_tau * advantages[pg_mask] * log_importance_ratio[pg_mask].exp()
    loss = _weighted_sum(pg_loss, weights[pg_mask] if weights is not None else None)
    if loss_config.kl_tau:
        loss = loss + loss_config.kl_tau * _weighted_sum(log_importance_ratio.square(), weights)

    with torch.no_grad():
        mismatch_kl = compute_mismatch_kl(log_importance_ratio)
        metrics = {
            "masked_mismatch_kl": _safe_mean(mismatch_kl, is_masked),
            "unmasked_mismatch_kl": _safe_mean(mismatch_kl, keep_mask),
            "is_masked": _safe_mean(is_masked, torch.ones_like(keep_mask)),
            **_importance_ratio_metrics(log_importance_ratio, keep_mask),
        }
    return LossOutputs(loss=loss, metrics=metrics)


def ref_kl_loss_fn(inputs: LossInputs) -> LossOutputs:
    """
    Ref-KL loss type (on-policy distillation): the reverse KL to the reference
    model is the per-token policy-gradient signal, with the importance ratio
    correcting trainer/inference mismatch and staleness. A one-sided trust
    region drops tokens whose trainer probability fell more than 0.2 below the
    inference probability; a squared-log-ratio term regularizes drift. Scalar
    advantages are not read — ref_kl algorithms ship none.
    """
    if inputs.ref_logprobs is None:
        raise ValueError("ref_kl loss type requires ref_logprobs — use the 'opd' or 'opsd' algorithm.")
    mask = inputs.loss_mask
    trainer_logprobs = inputs.trainer_logprobs[mask]
    inference_logprobs = inputs.inference_logprobs[mask]
    ref_logprobs = inputs.ref_logprobs[mask]
    weights = inputs.loss_weights[mask] if inputs.loss_weights is not None else None
    log_importance_ratio = trainer_logprobs - inference_logprobs
    is_masked = _probability_difference(trainer_logprobs, inference_logprobs) < -0.2
    keep_mask = ~is_masked
    ref_kl = ref_logprobs - trainer_logprobs
    pg_mask = keep_mask & (ref_kl != 0)
    pg_loss = -ref_kl[pg_mask].detach() * log_importance_ratio[pg_mask].exp()
    loss = _weighted_sum(pg_loss, weights[pg_mask] if weights is not None else None)
    loss = loss + 1e-3 * _weighted_sum(log_importance_ratio.square(), weights)

    with torch.no_grad():
        mismatch_kl = compute_mismatch_kl(log_importance_ratio)
        eligible = torch.ones_like(keep_mask)
        metrics = {
            "ref_kl/masked_mismatch_kl": _safe_mean(mismatch_kl, is_masked),
            "ref_kl/unmasked_mismatch_kl": _safe_mean(mismatch_kl, keep_mask),
            "ref_kl/is_masked": _safe_mean(is_masked, eligible),
            "ref_kl": _safe_mean(ref_kl, eligible),
            **{
                f"ref_kl/{key}": value
                for key, value in _importance_ratio_metrics(log_importance_ratio, keep_mask).items()
            },
        }
    return LossOutputs(loss=loss, metrics=metrics)


def ce_loss_fn(inputs: LossInputs) -> LossOutputs:
    """Cross-entropy loss type: masked negative log-likelihood (SFT / ECHO
    observation prediction)."""
    trainer_logprobs = inputs.trainer_logprobs
    loss_mask = inputs.loss_mask

    nll = -trainer_logprobs[loss_mask]
    if inputs.loss_weights is not None:
        nll = nll * inputs.loss_weights[loss_mask]
    loss = nll.sum()
    metrics = {
        "nll": _safe_mean(-trainer_logprobs, loss_mask).detach(),
    }
    return LossOutputs(loss=loss, metrics=metrics)


# AOT Autograd traces the tensor-only forward and derivative together. Let it
# handle this primitive so Dynamo need not inline its forward-mode rule.
@torch.compiler.allow_in_graph
class _SampledReverseKL(torch.autograd.Function):
    """Evaluate the nonnegative k3 statistic and its analytic policy derivative."""

    generate_vmap_rule = True

    @staticmethod
    def forward(policy: Tensor, reference: Tensor, sampler: Tensor) -> Tensor:
        delta = reference - policy
        # Near equality expm1(d) - d starts at d²/2. Factor out d² before taking
        # logs, so a small difference can offset even an unrepresentable p/q.
        d = delta.clamp_max(1)
        radius = 0.001 if d.dtype == torch.float64 else 0.05
        small = d.clamp(-radius, radius)
        series = 0.5 + small * (1 / 6 + small * (1 / 24 + small / 120))
        log_k3 = torch.where(d.abs() < radius, 2 * d.abs().log() + series.log(), (d.expm1() - d).log())
        # For a much likelier reference action, factor out e/q instead of p/q:
        # (e/q) * (1 - (1 + d) exp(-d)). Neither branch exponentiates a raw ratio.
        far = delta.clamp_min(1)
        log_relative = torch.log1p(-(1 + far) * (-far).exp())
        return torch.where(delta > 1, (reference - sampler) + log_relative, (policy - sampler) + log_k3).exp()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def policy_derivative(policy, reference, sampler, tangent):
        # d k3 / d log p = (p/q) log(p/e). Combine the magnitudes before
        # exponentiating, including the incoming loss weight or batch reduction.
        gap = policy - reference
        gap_scale = torch.where(gap == 0, 1.0, gap.abs()).detach()
        weight_scale = torch.where(tangent == 0, 1.0, tangent.abs()).detach()
        exponent = policy - sampler + gap_scale.log() + weight_scale.log()
        zero = (gap == 0) | (tangent == 0)
        # A zero factor gives zero even when the unweighted ratio would overflow.
        exponent = torch.where(zero, exponent.clamp_max(math.log(torch.finfo(exponent.dtype).max) - 1), exponent)
        return (gap / gap_scale) * (tangent / weight_scale) * exponent.exp()

    @staticmethod
    def backward(ctx, grad_output):
        return _SampledReverseKL.policy_derivative(*ctx.saved_tensors, grad_output), None, None

    @staticmethod
    def jvp(ctx, policy_tangent, reference_tangent, sampler_tangent):
        return _SampledReverseKL.policy_derivative(*ctx.saved_tensors, policy_tangent)


def reverse_kl_under_sampler(policy_logp: Tensor, reference_logp: Tensor, sampler_logp: Tensor) -> Tensor:
    """Importance-corrected k3, unbiased for KL(p || e) under a full-support sampler q."""
    return _SampledReverseKL.apply(policy_logp, reference_logp.detach(), sampler_logp.detach())


def score_centering_term(policy_head: Tensor, sampler_head: Tensor, cap: float | None, epsilon: float):
    """Estimate the mean sampled score from the reported head and a proportional tail."""
    with torch.no_grad():
        p, q = policy_head.exp(), sampler_head.exp()
        p_tail = (1 - p.sum(-1)).clamp_min(epsilon)
        q_tail = (1 - q.sum(-1)).clamp_min(epsilon)
        # For capped REINFORCE q_i * min(p_i/q_i, cap) = min(p_i, cap*q_i).
        # Within the tail the modeled q/p ratio is constant, so its expected
        # score reduces to minus this multiplier times the policy's head score.
        if cap is None:  # Unit sample weight, also used by the sampled action.
            head_mass, tail_multiplier = q, q_tail / p_tail
        else:
            head_mass = torch.minimum(p, cap * q)
            tail_multiplier = (cap * q_tail / p_tail).clamp_max(1)
        coefficients = head_mass - tail_multiplier.unsqueeze(-1) * p
    return (coefficients * policy_head).sum(-1), q_tail, p_tail


def reinforce_loss_fn(inputs: LossInputs, config: ReinforceLossConfig) -> LossOutputs:
    mask = inputs.loss_mask
    policy_logp = inputs.trainer_logprobs[mask]
    sampler_logp = inputs.inference_logprobs[mask].detach()
    advantages = inputs.advantages[mask].detach()
    if config.importance_cap is None:
        importance = torch.ones_like(policy_logp)
    else:
        importance = torch.exp(torch.clamp_max(policy_logp.detach() - sampler_logp, math.log(config.importance_cap)))
    loss = -advantages * importance * policy_logp
    metrics = {"reinforce/importance_weight": importance.detach()}
    centering = config.score_centering
    if centering is not None and policy_logp.numel():
        if inputs.trainer_topk_logprobs is None or inputs.sampler_topk_logprobs is None:
            raise ValueError("Score centering requires trainer and sampler scores for the recorded sampler head")
        head, sampler_head = inputs.trainer_topk_logprobs[mask], inputs.sampler_topk_logprobs[mask]
        if head.shape != sampler_head.shape or head.ndim != 2 or head.shape[-1] != centering.top_k:
            raise ValueError("Score centering requires one sampler head of configured width per RL token")
        center, q_tail, p_tail = score_centering_term(head, sampler_head, config.importance_cap, centering.tail_epsilon)
        loss = loss + advantages * center
        metrics.update(
            {
                "reinforce/centering": center.detach(),
                "reinforce/sampler_tail_mass": q_tail,
                "reinforce/trainer_tail_mass": p_tail,
            }
        )
    ema_kl = config.resident_reference()
    if ema_kl is not None:
        # Legacy direct API: before the separate stream, the trainer passed the EMA forward as
        # ref_logprobs. Prefer the explicit EMA stream when both are supplied.
        reference = inputs.ema_ref_logprobs if inputs.ema_ref_logprobs is not None else inputs.ref_logprobs
        if reference is None:
            raise ValueError("EMA KL requires the trainer's EMA reference forward")
        kl = reverse_kl_under_sampler(policy_logp, reference[mask], sampler_logp)
        loss = loss + ema_kl.coefficient * kl
        metrics["ema_kl"] = kl.detach()
    if inputs.loss_weights is not None:
        loss = loss * inputs.loss_weights[mask]
    return LossOutputs(loss=loss.sum(), metrics=metrics)


def sampler_replay_loss_fn(inputs: LossInputs) -> LossOutputs:
    """REINFORCE on replayed states with stopped activation trust; no importance ratio."""
    mask = inputs.loss_mask
    if inputs.replay_weights is None:
        raise ValueError("Sampler replay requires trust weights from the recorded activation replay")
    trust = inputs.replay_weights[mask].detach()
    accepted = trust != 0
    loss = -inputs.advantages[mask][accepted].detach() * trust[accepted] * inputs.trainer_logprobs[mask][accepted]
    weights = inputs.loss_weights[mask][accepted] if inputs.loss_weights is not None else None
    return LossOutputs(
        loss=_weighted_sum(loss, weights),
        metrics={
            "replay/atw": trust,
            "replay/zero_weight": (trust == 0).float(),
        },
    )


def setup_rl_loss_fn(loss_config: LossConfig, *, state_registry=None) -> LossFn:
    """Build the loss fn for the rl component from ``trainer.loss``:
    ``default_loss_fn`` (``DefaultLossConfig``), ``ipo_loss_fn``
    (``IPOLossConfig``), ``reinforce_loss_fn`` (``ReinforceLossConfig``),
    or the imported function (``CustomLossConfig``).
    The ce / ref_kl loss types are fixed and unaffected by ``trainer.loss``."""
    if isinstance(loss_config, CustomLossConfig):
        custom_fn = import_object(loss_config.import_path)
        if state_registry is not None:
            state_registry.register_callable("loss", custom_fn)
        kwargs = loss_config.kwargs

        def rl_fn(inputs: LossInputs) -> LossOutputs:
            return custom_fn(inputs, **kwargs)
    elif isinstance(loss_config, SamplerReplayLossConfig):
        rl_fn = sampler_replay_loss_fn
    elif isinstance(loss_config, ReinforceLossConfig):

        def rl_fn(inputs: LossInputs) -> LossOutputs:
            return reinforce_loss_fn(inputs, loss_config)
    elif isinstance(loss_config, IPOLossConfig):

        def rl_fn(inputs: LossInputs) -> LossOutputs:
            return ipo_loss_fn(inputs, loss_config)
    else:

        def rl_fn(inputs: LossInputs) -> LossOutputs:
            return default_loss_fn(inputs, loss_config)

    return rl_fn


def split_token_stream(tokens: Tensor | None, sequence_lengths: list[int]) -> tuple[Tensor, ...] | None:
    """Split a [1, tokens] policy stream into 1D examples, including single-token examples."""
    if tokens is None:
        return None
    return tokens.squeeze(0).split(sequence_lengths)


def compute_loss(
    trainer_logprobs: list[Float[Tensor, " seq_i"]],
    inference_logprobs: list[Float[Tensor, " seq_i"]],
    ref_logprobs: list[Float[Tensor, " seq_i"]] | None,
    advantages: list[Float[Tensor, " seq_i"]],
    loss_mask: list[Bool[Tensor, " seq_i"]],
    rl_weights: list[Float[Tensor, " seq_i"]] | None,
    ce_weights: list[Float[Tensor, " seq_i"]] | None,
    ref_kl_weights: list[Float[Tensor, " seq_i"]] | None,
    rl_loss_fn: LossFn,
    rl_scale: int,
    ce_scale: int,
    ref_kl_scale: int,
    ema_ref_logprobs: list[Float[Tensor, " seq_i"]] | None = None,
    trainer_topk_logprobs: list[Tensor] | None = None,
    sampler_topk_logprobs: list[Tensor] | None = None,
    replay_weights: list[Tensor] | None = None,
    judge_loss_weights: list[float | None] | None = None,
    judge_scale: int = 0,
) -> tuple[Float[Tensor, ""], dict[str, Any]]:
    """
    Compute loss for packed sequences (batch size = 1, multiple sequences packed along sequence dimension).

    The loss is a sum of three components, each running over its own per-token
    weight stream and normalized by its own global token count:

    - rl → ``rl_loss_fn`` (built by ``setup_rl_loss_fn``) on
      ``loss_mask & (rl_weights != 0)``; an absent stream means weight 1.0 on
      the full loss mask (the hot path — no extra device syncs).
    - ce → ``ce_loss_fn`` (masked NLL) on ``ce_weights != 0``.
    - ref_kl → ``ref_kl_loss_fn`` on ``ref_kl_weights != 0``.

    A weight scales its component's per-token loss; 0.0 removes the token from
    the component's mask and denominator. Per-component normalization keeps the
    components from diluting each other: a token only enters the denominator of
    the components it belongs to.

    Args:
        trainer_logprobs: Log probabilities for each sequence
        inference_logprobs: Sampling-policy log probabilities for each sequence
        ref_logprobs: Reference-model log probabilities for each sequence, or None
        advantages: Advantages for each sequence
        loss_mask: Loss mask for each sequence
        rl_weights: Per-token rl weights for each sequence, or None (1.0 on the loss mask)
        ce_weights: Per-token ce weights for each sequence, or None (no ce component)
        ref_kl_weights: Per-token ref_kl weights for each sequence, or None (no ref_kl component)
        rl_loss_fn: Loss fn for the rl component from setup_rl_loss_fn()
        rl_scale: Global actor RL-token count, clamped to at least one.
        judge_scale: Global raw count of eligible judge tokens, including CP replicas.
        judge_loss_weights: One coefficient per sequence. None selects the actor stream.
        ce_scale: Global ce-token count normalizing the ce component
        ref_kl_scale: Global ref_kl-token count normalizing the ref_kl component
        ema_ref_logprobs: Log probabilities from the trainer's resident EMA reference forward for
            each sequence, or None. Separate from ``ref_logprobs``; read only by an enabled ``ema_kl``
            in the rl component. Each stream scales its own regularization and policy credit together.

    Returns:
        Tuple of (scaled_loss, aggregated_metrics)
    """
    all_metrics: dict[str, list[Tensor]] = {}

    n = len(trainer_logprobs)
    if ref_logprobs is None:
        ref_logprobs = [None] * n
    if rl_weights is None:
        rl_weights = [None] * n
    if ce_weights is None:
        ce_weights = [None] * n
    if ref_kl_weights is None:
        ref_kl_weights = [None] * n
    if ema_ref_logprobs is None:
        ema_ref_logprobs = [None] * n

    def run_loss_fn(loss_fn: LossFn, inputs: LossInputs) -> Tensor:
        result = loss_fn(inputs)
        for k, v in result.metrics.items():
            all_metrics.setdefault(k, []).append(v)
        return result.loss

    # Graph anchor: a micro batch whose components are all empty (e.g. a fully
    # truncated distillation sample, whose stamped streams survive as all-zero
    # prefixes) must still return a backward-able loss so every rank runs
    # backward and FSDP collectives stay in sync.
    rl_loss = sum(logprobs[:0].sum() for logprobs in trainer_logprobs)
    judge_loss = rl_loss.detach() if judge_scale else None
    judge_loss_raw = judge_loss
    if judge_loss_weights is not None and len(judge_loss_weights) != n:
        raise ValueError("judge_loss_weights must align with packed sequences")
    ce_loss = 0.0
    ref_kl_loss = 0.0
    for index, (t_logp, i_logp, ref_logp, adv, mask, rl_w, ce_w, ref_kl_w, ema_logp) in enumerate(
        zip(
            trainer_logprobs,
            inference_logprobs,
            ref_logprobs,
            advantages,
            loss_mask,
            rl_weights,
            ce_weights,
            ref_kl_weights,
            ema_ref_logprobs,
            strict=True,
        )
    ):

        def make_inputs(component_mask: Bool[Tensor, " seq"], weights: Float[Tensor, " seq"] | None) -> LossInputs:
            return LossInputs(
                trainer_logprobs=t_logp,
                inference_logprobs=i_logp,
                ref_logprobs=ref_logp,
                advantages=adv,
                loss_mask=component_mask,
                loss_weights=weights,
                ema_ref_logprobs=ema_logp,
                trainer_topk_logprobs=trainer_topk_logprobs[index] if trainer_topk_logprobs is not None else None,
                sampler_topk_logprobs=sampler_topk_logprobs[index] if sampler_topk_logprobs is not None else None,
                replay_weights=replay_weights[index] if replay_weights is not None else None,
            )

        rl_mask = mask if rl_w is None else mask & (rl_w != 0)
        if rl_w is None or bool(rl_mask.any()):
            sequence_loss = run_loss_fn(rl_loss_fn, make_inputs(rl_mask, rl_w))
            weight = judge_loss_weights[index] if judge_loss_weights is not None else None
            if weight is None:
                rl_loss = rl_loss + sequence_loss
            else:
                if judge_loss is None or judge_loss_raw is None:
                    raise ValueError("judge_loss_weights require a positive global judge token count")
                judge_loss = judge_loss + weight * sequence_loss
                judge_loss_raw = judge_loss_raw + sequence_loss.detach()
        if ce_w is not None:
            ce_mask = ce_w != 0
            if bool(ce_mask.any()):
                ce_loss = ce_loss + run_loss_fn(ce_loss_fn, make_inputs(ce_mask, ce_w))
        if ref_kl_w is not None:
            ref_kl_mask = ref_kl_w != 0
            if bool(ref_kl_mask.any()):
                ref_kl_loss = ref_kl_loss + run_loss_fn(ref_kl_loss_fn, make_inputs(ref_kl_mask, ref_kl_w))

    scaled_loss = rl_loss / rl_scale + ce_loss / ce_scale + ref_kl_loss / ref_kl_scale
    if judge_loss is not None:
        scaled_loss = scaled_loss + judge_loss / judge_scale

    aggregated: dict[str, Any] = {}
    for k, v in all_metrics.items():
        if v[0].dim() == 0:
            aggregated[k] = torch.stack(v)
        else:
            aggregated[k] = torch.cat(v)

    if judge_loss is not None:
        aggregated["actor_loss_raw"] = rl_loss.detach()
        aggregated["judge_loss_raw"] = judge_loss_raw
        aggregated["judge_loss_weighted"] = judge_loss.detach()

    return scaled_loss, aggregated
