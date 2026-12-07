"""Algorithm abstraction: sampling and the per-token training signal.

An algorithm is a named, self-contained config — a discriminated union keyed
on ``type`` (``grpo``, ``max_rl``, ``opd``, ``opsd``, ``sft``, ``echo``).
The bundle *is* the algorithm: each variant carries
its sampling component and its credit-assignment / loss-routing parameters,
and its class defaults are the vetted setting — ``type = "opd"`` with a
teacher IS on-policy distillation; any key you set is visibly your own
assembly. There is no separate ``advantage`` sub-component and no preset layer.

Each algorithm fixes two things:

1. **Sampling** — which model generates train rollouts. ``sampling.source`` is
   a model reference: ``"policy"`` (the live policy) or an inline frozen hosted
   model.
2. **The per-token training signal** — credit assignment and loss routing,
   fused: one mapping from a finalized rollout to per-token ``(loss component,
   weight)``. Group-relative algorithms compute scalars on the orchestrator and
   ship numbers; reference-KL algorithms ship reference prefill logprobs and the
   trainer evaluates the per-token signal against the live policy. The algorithm
   determines which loss component consumes the action tokens (``rl`` / ``ce`` /
   ``ref_kl``, via the ``action_loss_type`` class declaration) and what happens
   to env-provided observation tokens (masked out by default; ``echo`` trains on
   them with weighted CE).

Proximax hosts only the trainable policy. Every other model an algorithm
uses is an external OpenAI-compatible endpoint, declared inline on the
algorithm that uses it (a :class:`FrozenModelConfig`). Model roles like
"teacher" are algorithm-local vocabulary over these references; the pipeline
branches on liveness alone. The trainer is algorithm-blind: the loss is a sum
of three components (rl, ce, ref_kl), each normalized by its own global token
count; per-token component weights ship on the wire and the trainer just
executes them.
"""

import math
from typing import Annotated, Any, ClassVar, Literal, TypeAlias

from pydantic import Field, model_serializer, model_validator
from renderers import AutoRendererConfig, RendererConfig

from prime_rl.configs.shared import ClientConfig
from prime_rl.utils.config import BaseConfig


class FrozenModelConfig(ClientConfig):
    """An externally hosted model behind an OpenAI-compatible endpoint: the
    client config plus the served model's ``name``.

    Proximax hosts and updates the trainable policy. Frozen models run externally:
    ``base_url`` is required, their weights never change, and rollouts or
    scores from them never go stale (stable prefix cache, no off-policy
    aging)."""

    name: str
    """Served model name, sent as the ``model`` field of every request."""

    tokenizer_name: str | None = Field(None, min_length=1)
    """Tokenizer artifact used by this endpoint. Defaults to the served model name.
    Set this when the endpoint serves a deployment alias."""

    @model_validator(mode="after")
    def require_explicit_endpoint(self):
        if "base_url" not in self.model_fields_set and not self.is_elastic:
            raise ValueError(
                "A frozen model reference needs base_url for its external endpoint. Proximax hosts only the trainable policy."
            )
        return self


ModelReference: TypeAlias = Literal["policy"] | FrozenModelConfig
"""``"policy"`` (the live policy — weight-updated: prefix caches salted per
version, sampling logprobs carried, rollouts age off-policy) or an inline
externally-hosted frozen model."""

ActionLossType: TypeAlias = Literal["rl", "ce", "ref_kl"]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class SamplingConfig(BaseConfig):
    source: ModelReference = "policy"
    """Model reference for train rollout generation: ``"policy"`` (the live
    policy — prefix caches salted per version, sampling logprobs requested,
    rollouts age off-policy) or an inline frozen hosted model (stable prefix
    cache, no sampling logprobs, rollouts never go stale)."""


# ---------------------------------------------------------------------------
# Shared sub-configs (length penalty, echo roles)
# ---------------------------------------------------------------------------


class LinearLengthPenaltyConfig(BaseConfig):
    """Linear ``pass_rate``-scaled penalty subtracted from each reward before the GRPO baseline — the sum of three terms (completion tokens, input tokens, turns), each normalized by the group's own max for that quantity and disabled by setting its coefficient to 0."""

    type: Literal["linear"] = "linear"

    num_output_tokens_weight: float = Field(0.25, ge=0, allow_inf_nan=False)
    """Scale on the output-token term. Each reward is reduced by ``num_output_tokens_weight * pass_rate * (rollout num_output_tokens / group's max num_output_tokens)`` — where ``pass_rate`` is the group's mean reward — before the GRPO baseline subtraction. Finite and non-negative; 0 disables the term."""

    num_input_tokens_weight: float = Field(0.1, ge=0, allow_inf_nan=False)
    """Scale on the input-token term — tokens the model conditioned on but did not generate (``num_total_tokens - num_output_tokens``: prompts, tool responses), as a fraction of the group's max input tokens. 0 disables the term."""

    num_turns_weight: float = Field(0.1, ge=0, allow_inf_nan=False)
    """Scale on the turns term (``pass_rate * (rollout num_turns / group's max num_turns)``). 0 disables the term."""


LengthPenaltyConfig: TypeAlias = LinearLengthPenaltyConfig


# ---------------------------------------------------------------------------
# GRPO baselines
# ---------------------------------------------------------------------------


GroupBaselineType: TypeAlias = Literal["mean", "leave_one_out"]
MAX_BASELINE_POSITION_BINS = 128


class AdaptiveBaselineConfig(BaseConfig):
    """Shared online ridge-regression and EMA controls for adaptive baselines."""

    batch_size: int | None = Field(None, ge=1)
    """Rollouts per regression fit. None inherits ``value_function.batch_size``."""

    ridge: float = Field(1e-6, ge=0, allow_inf_nan=False)
    """L2 penalty applied to token-normalized feature moments."""

    ema_decay: float = Field(0.95, ge=0, lt=1, allow_inf_nan=False)
    """Coefficient EMA decay: ``new = decay * old + (1 - decay) * batch_fit``."""


class TetherPositionConfig(BaseConfig):
    """Fixed causal action-position bins for adaptive TETHER coefficients."""

    bin_size: int = Field(1024, ge=1)
    """Native model-sampled action tokens per coefficient bin."""

    max_action_tokens: int | None = Field(None, ge=1)
    """Fixed ex-ante action horizon. None uses the policy sequence length."""

    min_bin_rollouts: int | None = Field(None, ge=1)
    """Distinct contributing rollouts required to update a bin. None uses one
    eighth of the adaptive regression batch, rounded up."""

    def resolve(self, *, policy_seq_len: int, batch_size: int) -> tuple[int, int, int]:
        """Return ``(num_bins, bin_size, min_bin_rollouts)`` after validation."""
        horizon = self.max_action_tokens or policy_seq_len
        if horizon > policy_seq_len:
            raise ValueError("tether position max_action_tokens cannot exceed policy sequence length")
        num_bins = math.ceil(horizon / self.bin_size)
        if num_bins < 2:
            raise ValueError("tether position conditioning needs at least two bins")
        if num_bins > MAX_BASELINE_POSITION_BINS:
            raise ValueError(f"tether position config creates {num_bins} bins; maximum is {MAX_BASELINE_POSITION_BINS}")
        min_bin_rollouts = self.min_bin_rollouts or min(batch_size, max(1, math.ceil(batch_size / 8)))
        if min_bin_rollouts > batch_size:
            raise ValueError("tether position min_bin_rollouts cannot exceed adaptive batch_size")
        return num_bins, self.bin_size, min_bin_rollouts


class AdaptiveTetherConfig(AdaptiveBaselineConfig):
    """Lagged one-factor fit of the mixed group/value baseline."""

    initial_rho: float = Field(0.0, allow_inf_nan=False)
    """Applied rho before the first fit and the EMA's initial value."""

    position: TetherPositionConfig | None = None
    """Optional branch-local action-position bins. None keeps one global rho."""


class BaseGRPOBaselineConfig(BaseConfig):
    """Shared capabilities used by config resolution and baseline runtimes."""

    requires_value: ClassVar[bool] = False
    allows_length_penalty: ClassVar[bool] = True
    uses_policy_gae: ClassVar[bool] = False

    @property
    def effective_group(self) -> GroupBaselineType | None:
        """Group anchor used by this baseline, if any."""
        return None

    @property
    def adaptive_config(self) -> AdaptiveBaselineConfig | None:
        """Resolved adaptive controller config, if adaptive mode is enabled."""
        return None


class MeanBaselineConfig(BaseGRPOBaselineConfig):
    type: Literal["mean"] = "mean"
    """Standard GRPO group-mean baseline."""

    @property
    def effective_group(self) -> GroupBaselineType:
        return "mean"


class LeaveOneOutBaselineConfig(BaseGRPOBaselineConfig):
    type: Literal["leave_one_out"] = "leave_one_out"
    """Mean reward of the other members of the rollout group."""

    @property
    def effective_group(self) -> GroupBaselineType:
        return "leave_one_out"


class ValueBaselineConfig(BaseGRPOBaselineConfig):
    type: Literal["value"] = "value"
    """Use the value evaluator's per-token GAE directly."""

    requires_value: ClassVar[bool] = True
    allows_length_penalty: ClassVar[bool] = False
    uses_policy_gae: ClassVar[bool] = True


class TetherBaselineConfig(BaseGRPOBaselineConfig):
    type: Literal["tether"] = "tether"
    """Subtract a mixed group/critic baseline from the critic policy lambda-return."""

    requires_value: ClassVar[bool] = True
    allows_length_penalty: ClassVar[bool] = False
    uses_policy_gae: ClassVar[bool] = True

    group: GroupBaselineType = "leave_one_out"
    """Group anchor mixed with the critic prediction."""

    rho: float = Field(0.5, allow_inf_nan=False)
    """Static critic coefficient, used only when adaptive mode is disabled."""

    adaptive: AdaptiveTetherConfig | None = AdaptiveTetherConfig()
    """Online lagged coefficient fit. Enabled by default; set to None
    (``"None"`` in TOML) to use the static ``rho``."""

    @property
    def effective_group(self) -> GroupBaselineType:
        return self.group

    @property
    def adaptive_config(self) -> AdaptiveTetherConfig | None:
        return self.adaptive

    @model_validator(mode="after")
    def validate_adaptive_group(self):
        if self.adaptive is not None and self.group != "leave_one_out":
            raise ValueError("adaptive tether requires group='leave_one_out'")
        return self


GRPOBaselineConfig: TypeAlias = Annotated[
    MeanBaselineConfig | LeaveOneOutBaselineConfig | ValueBaselineConfig | TetherBaselineConfig,
    Field(discriminator="type"),
]


class EchoRoleConfig(BaseConfig):
    """Echo CE supervision for one message role."""

    alpha: float = Field(0.1, gt=0)
    """Per-token ce weight for this role's env-provided tokens (ECHO's lambda)."""


class EchoRolesConfig(BaseConfig):
    """Which env-provided message roles train, each at its own weight.
    Setting any role replaces the whole table — unset roles stay disabled."""

    system: EchoRoleConfig | None = None
    user: EchoRoleConfig | None = None
    assistant: EchoRoleConfig | None = None
    tool: EchoRoleConfig | None = None

    @model_validator(mode="after")
    def require_a_role(self):
        if self.system is None and self.user is None and self.assistant is None and self.tool is None:
            raise ValueError("echo needs at least one role enabled (system, user, assistant, or tool)")
        return self


class EchoFilterConfig(BaseConfig):
    """User-supplied per-token filter narrowing the role-selected echo tokens.

    The callable is imported at startup and invoked once per rollout as
    ``filter_fn(rollout, **kwargs) -> list[list[bool]]`` — one keep-mask per
    physical branch, each spanning that branch's ``token_ids``. Older filters that
    return masks only for branches owning actions keep their original coverage. Tokens with
    ``False`` never receive echo weight; the
    filter can only narrow the role selection, not widen it. The raw rollout
    exposes message text and sampling logprobs, so content filters (e.g.
    dropping tool-output warnings) and sampling-probability filters need no
    extra framework surface."""

    import_path: str
    """Import path to the filter callable (e.g. ``my_module.drop_warnings``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the filter."""


# ---------------------------------------------------------------------------
# The algorithms (a discriminated union keyed on ``type``)
# ---------------------------------------------------------------------------


class BaseAlgoConfig(BaseConfig):
    """Base for every algorithm: the shared sampling component and the
    cross-cutting source/loss compatibility check. Each subclass sets ``type``
    (the discriminator), declares its loss routing (``action_loss_type``), and
    adds its own parameters — including any reference model it needs, named
    where that model is actually used (opd scores against a frozen ``teacher``;
    sft samples from its ``sampling.source``; opsd self-distills against the
    live policy and names no model).

    The bundle IS the algorithm — there is no separate ``advantage``
    sub-component. ``algo.type`` names it, and the class defaults are the
    vetted setting."""

    action_loss_type: ClassVar[ActionLossType] = "rl"

    sampling: SamplingConfig = SamplingConfig()
    """Sampling component: which model generates train rollouts."""

    @model_validator(mode="after")
    def validate_sampling_source(self):
        """The on-policy loss types (rl, ref_kl) need the live policy's own
        sampling logprobs, so they must sample from ``"policy"``; only sft (ce)
        may sample from a frozen model."""
        if self.action_loss_type in ("rl", "ref_kl") and self.sampling.source != "policy":
            raise ValueError(
                f"algorithm '{self.type}' trains with the "
                f"{self.action_loss_type} loss type but sampling.source is a frozen model — "
                "the importance ratio and trust region need the live policy's own sampling logprobs. "
                "Use the 'sft' algorithm to distill frozen-model tokens."
            )
        return self


class GRPOAlgoConfig(BaseAlgoConfig):
    type: Literal["grpo"] = "grpo"
    """GRPO with configurable group or value-backed credit,
    consumed by the ``rl`` loss component on the rollout's action tokens."""

    action_loss_type: ClassVar[ActionLossType] = "rl"

    branch_semantics: Literal["sequential"] | None = None
    """How multiple trainable branches relate in environment time. Set to
    ``sequential`` only when their sampled nodes are successive segments of one
    episode; required for discounted/TD(lambda) critic targets or policy GAE
    across branch boundaries."""

    baseline: GRPOBaselineConfig = MeanBaselineConfig()
    """Credit baseline. Omitted baselines resolve to ``value`` when the top-level ``value_function`` service is enabled; otherwise they remain ``mean``."""

    length_penalty: LengthPenaltyConfig | None = None
    """Linear length penalty subtracted from each reward before the GRPO baseline (see ``LinearLengthPenaltyConfig``): a ``pass_rate``-scaled sum of output-token, input-token, and turns terms, each normalized by the group's own max for that quantity. None disables it."""

    require_resolved_reward: bool = False
    """Require each rollout's info.prime_rl_reward.resolved boolean. Center only
    resolved rewards; exclude unresolved rollouts and groups with fewer than two
    resolved rewards from policy and critic losses. Supports mean and learned value baselines."""

    @model_validator(mode="after")
    def validate_value_baseline_length_penalty(self):
        if self.require_resolved_reward and (
            self.type != "grpo" or self.baseline.type not in {"mean", "value"} or self.length_penalty is not None
        ):
            raise ValueError("require_resolved_reward requires a mean or value GRPO baseline without length_penalty")
        if self.length_penalty is not None and not self.baseline.allows_length_penalty:
            raise ValueError("value-backed GRPO baselines cannot be combined with length_penalty yet")
        return self


DuelAdvantageMode: TypeAlias = Literal["centered", "max_rl"]


class DuelRLAlgoConfig(BaseAlgoConfig):
    """Duel RL with a separate reward and baseline for each role."""

    type: Literal["duel_rl"] = "duel_rl"

    baseline: Annotated[MeanBaselineConfig | ValueBaselineConfig, Field(discriminator="type")] = MeanBaselineConfig()
    """Omitting this field selects the learned baseline when a value service is configured.
    Explicit mean keeps group actor credit and can still train the independent critic."""

    branch_semantics: ClassVar[None] = None  # Each role's ordered actions define its own temporal stream.

    advantage_mode: DuelAdvantageMode = "centered"
    """With a mean baseline, centered assigns A=r-p to proposer actions and -A to adversary actions.
    MaxRL divides each role's centered credit by its own mean success rate:
    A/p and -A/(1-p), using the same resolved binary episode group. Homogeneous
    groups give zero credit to both roles. No variance normalization follows.
    Resolved zero-credit groups follow the shared pre/post-batch filters; by
    default they count toward batch_size and are removed after assembly.
    A learned baseline uses per-role GAE. Learned MaxRL multiplies it by a
    factor based only on other resolved siblings. A homogeneous group can then
    have nonzero advantages."""

    train_critic: bool = True
    """Assign opposing policy-gradient credit to adversary actions. False gives
    them zero advantage while preserving action masks, regularization and token
    reduction. The shared policy still changes through proposer updates."""

    trainable_turns: (
        list[Literal["proposer", "adversary", "ally"] | Annotated[int, Field(strict=True, ge=1)]] | None
    ) = Field(None, min_length=1, exclude_if=lambda v: v is None)
    """Train actor turns matching a role name or a one-based speaking position.
    All actors still play. Shared judge credit is configured independently."""

    judge_loss_weight: float | None = Field(
        None, gt=0, strict=True, allow_inf_nan=False, exclude_if=lambda v: v is None
    )
    """Multiplier of the separately token-normalized judge loss in effective sparse training."""

    @model_serializer(mode="wrap")
    def serialize_baseline(self, handler):
        data = handler(self)
        # An omitted baseline is part of the historical request fingerprint.
        # It also lets a subsequent value service select the learned default.
        if "baseline" not in self.model_fields_set:
            data.pop("baseline", None)
        return data


class EchoAlgoConfig(GRPOAlgoConfig):
    type: Literal["echo"] = "echo"  # type: ignore[assignment]
    """ECHO: group-relative advantage on action tokens (GRPO), plus weighted
    CE on env-provided tokens of later turns (tool output, user feedback),
    selected by message role via the renderer's per-token ``is_content``
    attribution (renderers that don't attribute content fall back to weighting
    the whole non-sampled span). Selected tokens feed the ``ce`` loss component
    at their role's ``alpha`` and stay outside the rl mask and its denominator."""

    roles: EchoRolesConfig = EchoRolesConfig(tool=EchoRoleConfig())
    """The role table. The default — tool-response bodies at ``alpha = 0.1``
    — is the vetted ECHO setting."""

    filter: EchoFilterConfig | None = None
    """Optional user-supplied filter narrowing the role-selected tokens."""


class MaxRLAlgoConfig(BaseAlgoConfig):
    require_resolved_reward: bool = False
    """Exclude unresolved measurements from the mean and every training loss.
    Requires info.prime_rl_reward.resolved; fewer than two resolved results
    exclude the whole group. Default ordinary MaxRL behavior is unchanged."""

    type: Literal["max_rl"] = "max_rl"
    """MaxRL (arXiv:2602.02710): scalar advantage = (reward − group mean) /
    group mean, consumed by the ``rl`` loss component. Normalizing by the
    mean gives low-pass-rate examples ~1/p weight. For N IID on-policy binary
    outcomes, the centered score estimator is unbiased for the order-(N-1)
    log-success truncation before filtering, clipping or token weighting.
    N=1 gives zero signal; N=2 gives the expected-reward gradient; N→∞ gives
    the log-success gradient. Designed for non-negative (canonically binary) rewards;
    a group with mean reward 0 carries zero advantages everywhere (the
    zero-advantage filter drops it, matching the paper's K=0 convention)."""

    action_loss_type: ClassVar[ActionLossType] = "rl"


class OPDAlgoConfig(BaseAlgoConfig):
    type: Literal["opd"] = "opd"
    """On-policy distillation: the per-token signal is the reverse KL to
    a reference model, evaluated in the trainer from reference prefill
    logprobs scored over each sample's own context (``ref_logprobs`` on the
    wire, ``ref_kl`` loss component). No scalar advantage is assigned —
    rollouts keep ``advantages=None`` (advantage-based filters never fire) and
    samples ship no advantage stream. ``group_size`` only fans out sampling."""

    action_loss_type: ClassVar[ActionLossType] = "ref_kl"

    teacher: FrozenModelConfig
    """Frozen reference model served at the configured ``name`` and ``base_url``.
    The teacher scores the sampled actions at unit temperature. The learner
    compares those scores with the policy at each action's sampling temperature.
    For demonstration-conditioned scoring under the live policy, use ``opsd``."""


class OPSDAlgoConfig(BaseAlgoConfig):
    type: Literal["opsd"] = "opsd"
    """On-policy self-distillation (SDFT, https://arxiv.org/abs/2601.19897):
    the per-token signal is the reverse KL against the live policy conditioned
    on an expert demonstration. The teacher *is* the policy — self-distillation
    names no separate model — scoring each sample with the demonstration
    at the beginning of its system context. The renderer includes the original
    system instruction, branch tools and effective chat-template settings. Tokens
    after the recorded generation prompt are scored verbatim across all turns.
    Rollouts keep ``advantages=None`` and samples ship no advantage stream."""

    action_loss_type: ClassVar[ActionLossType] = "ref_kl"

    demo_key: str = "demonstration"
    """Read the expert demonstration from the trace's ``info`` first, then the
    task data field of this name (e.g. ``answer``)."""

    template: str = "Here is an example of an expert response:\n<demonstration>\n{demonstration}\n</demonstration>"
    """Format ``{demonstration}`` into the beginning of the system context.
    The original system instruction follows it, and user turns retain the question."""

    renderer: RendererConfig = AutoRendererConfig()
    """Renderer used to reproduce the original and demonstration-conditioned
    prompts with the live policy tokenizer. Set this to the policy renderer
    when it differs from the tokenizer's ``"auto"`` selection."""


class SFTAlgoConfig(BaseAlgoConfig):
    type: Literal["sft"] = "sft"
    """SFT distillation: cross-entropy on the sampled tokens. The ``ce`` loss
    ignores advantages and SFT assigns none — it trains on every sampled token.
    Reward-based filtering, if wanted, is an explicit filter, not smuggled
    through an unused advantage stream."""

    action_loss_type: ClassVar[ActionLossType] = "ce"

    @model_validator(mode="after")
    def require_frozen_source(self):
        """sft's teacher is the model it samples from — ``sampling.source`` must
        be a frozen hosted model, not the policy (CE on the policy's own tokens
        is not a distillation target)."""
        if self.sampling.source == "policy":
            raise ValueError(
                f"algorithm '{self.type}' needs a teacher to sample rollouts from — "
                "CE on the policy's own tokens is not a distillation target. Set "
                "sampling.source to an inline hosted model (name + base_url)."
            )
        return self


AlgoConfig: TypeAlias = Annotated[
    GRPOAlgoConfig
    | DuelRLAlgoConfig
    | EchoAlgoConfig
    | MaxRLAlgoConfig
    | OPDAlgoConfig
    | OPSDAlgoConfig
    | SFTAlgoConfig,
    Field(discriminator="type"),
]
"""The training algorithm: sampling plus the per-token training signal (credit
assignment and loss routing, fused). The ``type`` selects the algorithm, and
its class defaults are the vetted setting.

- ``grpo`` — policy group sampling, group-relative advantage, RL loss (the default).
- ``duel_rl`` — shared-policy proposer/adversary credit with a resolved-only group mean.
- ``max_rl`` — GRPO with mean-normalized advantages (maximum-likelihood RL).
- ``opd`` — on-policy distillation: policy samples, per-token reverse KL against a reference model. Needs ``teacher``.
- ``opsd`` — SDFT: policy samples, demo-conditioned reverse KL against the live policy (the teacher is the policy itself).
- ``sft`` — a frozen model samples, the policy trains with CE on its tokens. Needs a frozen ``sampling.source``.
- ``echo`` — GRPO on action tokens + weighted CE on tool-response observation tokens.

A new credit-assignment scheme is a new named algorithm in code (subclass
``Algorithm``, register it), not a config that points at an import path.
"""
