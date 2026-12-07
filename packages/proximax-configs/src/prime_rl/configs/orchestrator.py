import math
import warnings
from collections.abc import Collection
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias
from urllib.parse import urlsplit

import verifiers.v1 as vf
from pydantic import AliasChoices, Field, SerializeAsAny, model_validator
from renderers import AutoRendererConfig, RendererConfig

from prime_rl.configs.algorithm import (
    AlgoConfig,
    GRPOAlgoConfig,
)
from prime_rl.configs.inference_backend import serving_addresses, serving_hosts, wildcard_families
from prime_rl.configs.shared import (
    BaseModelConfig,
    ClientConfig,
    EnvVars,
    FileSystemTransportConfig,
    HeartbeatConfig,
    LogConfig,
    PrimeMonitorConfig,
    TransportConfig,
    WandbWithExtrasConfig,
)
from prime_rl.configs.trainer import TokenizerConfig
from prime_rl.configs.value import ValueFunctionConfig
from prime_rl.utils.config import BaseConfig


class OptimizerConfig(BaseConfig):
    lr: float = Field(1e-4, ge=0)
    """Learning rate for this run (per-run override for multi-run training)."""


class LoRAConfig(BaseConfig):
    name: str | None = None
    """LoRA adapter name. If None, auto-generated from rank and alpha."""

    rank: int | None = Field(None, ge=1)
    """LoRA rank for this run. Must be ≤ trainer's max rank. If None, uses the trainer's rank."""

    alpha: float | None = Field(None, ge=0)
    """LoRA alpha for this run. If None, uses the trainer's alpha."""


class ModelConfig(BaseModelConfig):
    lora: LoRAConfig | None = None
    """Per-run LoRA configuration. If None, LoRA is disabled."""

    client: ClientConfig = ClientConfig()
    """Client of the live deployment (``[orchestrator.model.client]``)."""


class TrainSamplingConfig(BaseConfig):
    temperature: float = Field(1.0, ge=0, le=2.0)
    """Sampling temperature."""

    max_completion_tokens: int | None = Field(
        None, validation_alias=AliasChoices("max_completion_tokens", "max_tokens")
    )
    """Maximum output tokens per turn. If None, generates until max context length or EOS."""

    # Strictly speaking, extra_body is not a sampling parameter, but it is the
    # easiest way to pass arbitrary extra parameters to the server via verifiers
    extra_body: dict[str, Any] = {}
    """Extra body forwarded with each request to the inference server."""

    def to_sampling_args(self) -> dict[str, Any]:
        """Convert to OAI-compatible sampling args dict, omitting None values."""
        args: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": 1.0,
            "logprobs": True,
        }
        if self.max_completion_tokens is not None:
            args["max_completion_tokens"] = self.max_completion_tokens

        if self.extra_body:
            args["extra_body"] = dict(self.extra_body)

        return args

    @model_validator(mode="before")
    @classmethod
    def _deprecate_max_tokens(cls, data: Any) -> Any:
        if isinstance(data, dict) and "max_tokens" in data and "max_completion_tokens" not in data:
            warnings.warn(
                "'max_tokens' is deprecated, use 'max_completion_tokens' instead. "
                "Auto-translating for now, but this will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )
        return data


class EvalSamplingConfig(BaseConfig):
    temperature: float | None = Field(None, ge=0, le=2.0)
    """Sampling temperature. None defers to the inference server default."""

    top_p: float | None = None
    """Nucleus sampling threshold. None defers to the inference server default."""

    top_k: int | None = None
    """Top-k sampling. None defers to the inference server default."""

    min_p: float | None = Field(None, ge=0)
    """Min-p sampling threshold. None defers to the inference server default."""

    max_completion_tokens: int | None = Field(
        None, validation_alias=AliasChoices("max_completion_tokens", "max_tokens")
    )
    """Maximum output tokens per turn. None defers to the inference server default."""

    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None
    """Reasoning effort constraint for reasoning models."""

    extra_body: dict[str, Any] = {}
    """Extra body parameters forwarded to the inference server."""

    def to_sampling_args(self) -> dict[str, Any]:
        """Convert to OAI-compatible sampling args dict. Only includes non-None fields."""
        args: dict[str, Any] = {}
        if self.temperature is not None:
            args["temperature"] = self.temperature
        if self.top_p is not None:
            args["top_p"] = self.top_p
        if self.max_completion_tokens is not None:
            args["max_completion_tokens"] = self.max_completion_tokens
        if self.reasoning_effort is not None:
            args["reasoning_effort"] = self.reasoning_effort

        extra_body = dict(self.extra_body)
        if self.top_k is not None:
            extra_body["top_k"] = self.top_k
        if self.min_p is not None:
            extra_body["min_p"] = self.min_p
        if extra_body:
            args["extra_body"] = extra_body

        return args

    @model_validator(mode="before")
    @classmethod
    def _deprecate_max_tokens(cls, data: Any) -> Any:
        if isinstance(data, dict) and "max_tokens" in data and "max_completion_tokens" not in data:
            warnings.warn(
                "'max_tokens' is deprecated, use 'max_completion_tokens' instead. "
                "Auto-translating for now, but this will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )
        return data


class EnvConfig(vf.ServeConfig):
    """Proximax sampling/admission settings around the canonical native env and serving config."""

    env: SerializeAsAny[vf.EnvConfig] = Field(default_factory=vf.SingleAgentEnvConfig)

    @model_validator(mode="before")
    @classmethod
    def resolve_native_env(cls, data):
        from verifiers.v1.configs.cli.env import resolve_env_field

        if isinstance(data, dict):
            if any(key in data for key in ("id", "args", "extra_env_kwargs")):
                raise ValueError(
                    "Legacy environment configuration requires the frozen current-stack branch/lock. "
                    "This experimental native producer accepts env.taskset; legacy IDs are not native aliases."
                )
            data = dict(data)
        resolved = resolve_env_field(data)
        if isinstance(resolved, dict) and isinstance(resolved.get("env"), vf.EnvConfig):
            from verifiers.v1.runtimes import SubprocessConfig

            # PrimeRL previously ran harnesses locally unless explicitly configured.
            # The new verifier default is remote Prime provisioning; preserve ours.
            for name, agent in resolved["env"]:
                if isinstance(agent, vf.AgentConfig) and "runtime" not in agent.model_fields_set:
                    setattr(resolved["env"], name, agent.model_copy(update={"runtime": SubprocessConfig()}))
        return resolved

    @property
    def env_id(self) -> str:
        return self.env.env_id

    name: str | None = None
    """Display name for this environment in logs, metrics, and buffer keys. Defaults to the taskset id. Must be unique across all envs in the same group."""

    address: str | None = None
    """ZMQ address of an external env server (e.g. ``tcp://host:5000``). When set, the orchestrator connects to this server instead of spawning one; when None, a subprocess env server is spawned automatically. The ``pool`` sizes the spawned server."""

    ratio: float = Field(1.0, gt=0)
    """Sampling weight for this environment in the buffer. Relative weights are normalized to probabilities across envs (e.g. [1, 1] and [0.5, 0.5] are equivalent). Defaults to 1, i.e. equal weight per env."""

    @model_validator(mode="before")
    @classmethod
    def _migrate_num_workers(cls, data):
        """Back-compat: the removed ``num_workers`` maps onto ``pool`` — an int becomes a
        fixed ``static`` pool, ``"auto"`` falls through to the default ``elastic`` pool. An
        explicit ``pool`` always wins."""
        if isinstance(data, dict) and "num_workers" in data:
            data = dict(data)
            num_workers = data.pop("num_workers")
            if "pool" not in data and num_workers != "auto":
                data["pool"] = {"type": "static", "num_workers": num_workers}
        return data

    @model_validator(mode="before")
    @classmethod
    def _migrate_agent_config(cls, data):
        """Translate flat single-agent inputs into the canonical verifier env schema."""
        agent_fields = (
            "harness",
            "runtime",
            "timeout",
            "retries",
            "max_turns",
            "max_input_tokens",
            "max_output_tokens",
            "max_total_tokens",
        )
        if not isinstance(data, dict):
            return data
        env_data = data.get("env")
        if isinstance(env_data, dict):
            env_data = dict(env_data)
            agent = env_data.get("agent")
            if isinstance(agent, dict) and isinstance(agent.get("harness"), dict) and "runtime" in agent["harness"]:
                agent = dict(agent)
                harness = dict(agent["harness"])
                runtime = harness.pop("runtime")
                if "runtime" in agent:
                    raise ValueError("Do not set runtime in both agent and agent.harness")
                agent.update(harness=harness, runtime=runtime)
                env_data["agent"] = agent
                data = {**data, "env": env_data}
        if isinstance(env_data, dict) and "taskset" in env_data and env_data["taskset"] is None:
            data = {**data, "env": {**env_data, "taskset": {}}}
        if not any(key in data for key in ("taskset", "multiplex", *agent_fields)):
            return data
        data = dict(data)
        if "env" in data:
            raise ValueError("Do not mix flat taskset/agent options with env; put all options under env and env.agent")
        warnings.warn(
            "Flat environment options are deprecated; use env.taskset, env.agent and env.interception instead",
            FutureWarning,
            stacklevel=2,
        )
        env: dict = {}
        if "taskset" in data:
            taskset = data.pop("taskset")
            if isinstance(taskset, dict):
                taskset = dict(taskset)
                judges = taskset.pop("judges", None)
                if judges:
                    task = dict(taskset.get("task", {}))
                    if "judges" in task:
                        raise ValueError("Do not set both taskset.judges and taskset.task.judges")
                    task["judges"] = judges
                    taskset["task"] = task
                if not taskset.get("id") and set(taskset) <= {"id"}:
                    taskset = {}
            env["taskset"] = {} if taskset is None else taskset
        agent = {key: data.pop(key) for key in agent_fields if key in data}
        retries = agent.get("retries")
        if isinstance(retries, dict) and "rollout" in retries:
            if set(retries) != {"rollout"}:
                raise ValueError("Do not mix retries.rollout with agent retry fields")
            agent["retries"] = retries["rollout"]
        harness = agent.get("harness")
        if isinstance(harness, dict) and "runtime" in harness:
            harness = dict(harness)
            runtime = harness.pop("runtime")
            if "runtime" in agent:
                raise ValueError("Do not set runtime in both agent and agent.harness")
            agent.update(harness=harness, runtime=runtime)
        if isinstance(harness, dict) and harness.get("id", "default") == "default":
            agent["harness"] = {**harness, "id": "bash"}
        elif harness is None and "taskset" in env:
            agent["harness"] = {"id": "bash"}
        if agent:
            env["agent"] = agent
        if "multiplex" in data:
            env["interception"] = {
                "type": "elastic",
                "multiplex": data.pop("multiplex"),
            }
        data["env"] = env
        return data

    @property
    def resolved_name(self) -> str:
        return self.name or self.env_id

    @model_validator(mode="after")
    def validate_env(self):
        if not self.env_id:
            raise ValueError('no env configured — set env.taskset = { id = "<native-id>" }')
        if self.resolved_name == "agg":
            raise ValueError(
                'Environment name "agg" is reserved for cross-env metric aggregation. Use a different name or id.'
            )
        return self


class SingleTurnTrainingProjectionConfig(BaseConfig):
    type: Literal["single_turn"] = "single_turn"
    max_seq_len: int | None = Field(None, gt=0, strict=True)
    """Retained training-token prefix. None resolves to the actor sequence length."""


class TrainEnvConfig(EnvConfig):
    training_projection: SingleTurnTrainingProjectionConfig | None = None
    """Optional post-generation projection of a native single-turn text trace.
    Scoring text and provider usage remain complete; policy and value training
    consume the retained token prefix. None preserves the producer's geometry.
    """

    sampling: TrainSamplingConfig = TrainSamplingConfig()
    """Per-env sampling overrides. Unset fields inherit from the group-level train sampling config."""

    group_size: int = Field(1, ge=1, validation_alias=AliasChoices("group_size", "rollouts_per_example"))
    """Rollouts generated per example for GRPO group-relative advantages.
    Inherits from ``orchestrator.group_size`` when unset."""

    algo: AlgoConfig | None = None
    """Training algorithm for this env. Inherits from the top-level
    ``orchestrator.algo`` when unset; set ``type`` (and its params) to give
    this env its own algorithm."""

    @model_validator(mode="after")
    def validate_metric_name(self):
        if self.resolved_name == "all":
            raise ValueError('Training environment name "all" is reserved for aggregate trainer metrics')
        return self


class EvalEnvConfig(EnvConfig):
    use_train_client: bool = False
    """Use the policy renderer/token client during evaluation. Required for tasks
    whose scoring reads physical token IDs or sampling masks; default chat evaluation
    is preserved for existing tasks. This does not enable training on eval traces."""

    sampling: EvalSamplingConfig = EvalSamplingConfig()
    """Per-env sampling overrides. Unset fields inherit from the group-level eval sampling config."""

    num_examples: int = -1
    """Eval examples to sample from the dataset. ``-1`` uses all available examples."""

    group_size: int = Field(1, ge=1, validation_alias=AliasChoices("group_size", "rollouts_per_example"))
    """Rollouts generated per example. Used for pass@k estimation (e.g. ``group_size=8`` enables pass@1 through pass@8)."""

    interval: int = Field(100, ge=1)
    """Per-env eval interval. If unset, inherits from the group-level eval interval."""


class TrainConfig(BaseConfig):
    env: list[TrainEnvConfig] = Field(default_factory=list)
    """Training environments."""

    sampling: TrainSamplingConfig = TrainSamplingConfig()
    """Shared training sampling configuration."""

    @model_validator(mode="after")
    def resolve_env_defaults(self):
        """Resolve per-env overrides: inherit group-level sampling (the worker ``pool``
        is configured per env, defaulting to elastic)."""
        group_sampling = self.sampling.model_dump()
        for env in self.env:
            if "sampling" not in env.model_fields_set:
                env.sampling = TrainSamplingConfig(**group_sampling)
            else:
                merged = group_sampling | env.sampling.model_dump(exclude_unset=True)
                env.sampling = TrainSamplingConfig(**merged)
        return self

    @model_validator(mode="after")
    def validate_unique_env_names(self):
        env_names = [env.resolved_name for env in self.env]
        duplicates = [n for n in env_names if env_names.count(n) > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate training environment names: {set(duplicates)}. Each env must have a unique name."
            )
        return self


class EvalConfig(BaseConfig):
    env: list[EvalEnvConfig] = Field(default_factory=list)
    """Evaluation environments."""

    sampling: EvalSamplingConfig = Field(default_factory=EvalSamplingConfig)
    """Shared eval sampling configuration; can differ from training sampling."""

    num_examples: int = -1
    """Default eval examples per environment. ``-1`` uses all. Can be overridden per env."""

    group_size: int = Field(1, ge=1, validation_alias=AliasChoices("group_size", "rollouts_per_example"))
    """Default rollouts per example. Can be overridden per env."""

    interval: int = Field(100, ge=1)
    """Step interval at which to evaluate the model."""

    skip_first_step: bool = False
    """If True, skip the startup eval that otherwise runs before any
    train rollouts."""

    @model_validator(mode="after")
    def resolve_env_defaults(self):
        """Resolve per-env overrides: inherit group-level sampling, num_examples,
        group_size, and interval (the worker ``pool`` is configured per env, default elastic)."""
        group_sampling = self.sampling.model_dump()
        for env in self.env:
            if "sampling" not in env.model_fields_set:
                env.sampling = EvalSamplingConfig(**group_sampling)
            else:
                merged = group_sampling | env.sampling.model_dump(exclude_unset=True)
                env.sampling = EvalSamplingConfig(**merged)
            if "num_examples" not in env.model_fields_set:
                env.num_examples = self.num_examples
            if "group_size" not in env.model_fields_set:
                env.group_size = self.group_size
            if "interval" not in env.model_fields_set:
                env.interval = self.interval
        return self

    @model_validator(mode="after")
    def validate_non_empty_envs(self):
        if not self.env:
            raise ValueError(
                "EvalConfig must define at least one env. Either drop the "
                "[orchestrator.eval] block entirely (to disable eval) or "
                "add a [[orchestrator.eval.env]] block."
            )
        return self

    @model_validator(mode="after")
    def validate_unique_env_names(self):
        env_names = [env.resolved_name for env in self.env]
        duplicates = [n for n in env_names if env_names.count(n) > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate evaluation environment names: {set(duplicates)}. Each env must have a unique name."
            )
        return self


class CheckpointConfig(BaseConfig):
    attempt_id: str | None = Field(None, exclude=True, pattern=r"^[0-9a-f]{32}$")
    """Runtime identity in the orchestrator's discovery file. Each new orchestrator replaces it."""

    shared_adapter: bool | None = Field(None, exclude_if=lambda flag: flag is None)
    """Use the shared trainer's adapter checkpoint protocol. The combined launcher sets this from trainer topology."""

    interval: int | None = Field(None, ge=1)
    """Step interval at which to save the orchestrator checkpoint."""

    resume_step: int | None = Field(None, ge=-1)
    """Step to resume the orchestrator from. None starts from scratch; ``-1`` resumes from the latest checkpoint available."""

    wait_for_weights_timeout: int | None = Field(None, ge=1)
    """When resuming, wait up to this many seconds for the weight directory to appear. Useful when the orchestrator restarts while the trainer is still saving weights. If None, fail immediately when weights are not found."""

    keep_last: int | None = Field(None, ge=1)
    """Keep at most this many recent step checkpoints on disk. If None, never clean old checkpoints based on recency."""

    keep_interval: int | None = Field(None, ge=1)
    """Keep checkpoints at every N steps permanently (e.g. ``keep_interval=100`` keeps step 100, 200, ...). If None, no interval-based keeping."""

    skip_progress: bool = False
    """Skip loading the progress from checkpoint."""


# Flags rare tokens generated at high entropy (Section 5.2, https://arxiv.org/abs/2510.02387).
class GibberishFilterConfig(BaseConfig):
    type: Literal["gibberish"] = "gibberish"

    enforce: bool = False
    """When True, skip detected rollouts entirely so they are not sent to the trainer. When False, only track detection metrics."""

    token_id_threshold: int = 100_000
    """Token IDs above this are candidates for gibberish. BPE tokens are sorted by merge order."""

    logprob_offset: float = 2.0
    """Offset from uniform-distribution logprob. Threshold = ``-log(vocab_size) - logprob_offset``."""


# Flags rollouts stuck in a repetition loop: emits high-confidence tokens for an extended stretch.
# Flagged when `window` consecutive tokens are each sampled with probability above `prob_threshold`.
# (Section 3.2, https://arxiv.org/abs/2506.13585)
class RepetitionFilterConfig(BaseConfig):
    type: Literal["repetition"] = "repetition"

    enforce: bool = False
    """When True, skip detected rollouts entirely so they are not sent to the trainer. When False, only track detection metrics."""

    window: int = Field(3_000, ge=1)
    """Consecutive high-probability steps required to flag the rollout."""

    prob_threshold: float = Field(0.99, gt=0, le=1)
    """Tokens sampled with probability above this are considered repetitive. Consecutive such tokens count toward the window."""


# Flags rollouts with zero advantage.
class ZeroAdvantageFilterConfig(BaseConfig):
    type: Literal["zero_advantage"] = "zero_advantage"

    enforce: bool = True
    """When True, skip detected rollouts entirely so they are not sent to the trainer. When False, only track detection metrics."""


FilterConfig: TypeAlias = Annotated[
    GibberishFilterConfig | RepetitionFilterConfig | ZeroAdvantageFilterConfig,
    Field(discriminator="type"),
]


class FileSystemWeightBroadcastConfig(BaseConfig):
    type: Literal["filesystem"] = "filesystem"


class NCCLWeightBroadcastConfig(BaseConfig):
    type: Literal["nccl"] = "nccl"

    host: str = "localhost"
    """Host for the NCCL broadcast rendezvous."""

    port: int = 29501
    """Port for the NCCL broadcast rendezvous."""

    timeout: int = 1200
    """Timeout in seconds for the NCCL broadcast."""

    quantize_in_weight_transfer: bool = False
    """Use kernel-format FP8 quantized NCCL transfer for weight updates."""

    inference_world_size: int = Field(1, ge=1)
    """Total inference GPUs across all servers. Used by ``init_nccl_broadcast`` to compute per-server rank offsets."""

    endpoint_tp: int | None = Field(None, ge=1)
    """Expected ranks per independent TP endpoint when the launcher supplies a fixed topology."""


WeightBroadcastConfig: TypeAlias = Annotated[
    FileSystemWeightBroadcastConfig | NCCLWeightBroadcastConfig,
    Field(discriminator="type"),
]


class OrchestratorConfig(BaseConfig):
    sampler_replay_directory: Path | None = Field(None, exclude_if=lambda value: value is None)
    """Run-owned activation store used to retire requests dropped during group selection."""

    local_policy_wildcard_families: dict[int, tuple[int, ...]] = Field(default_factory=dict, exclude=True)
    """Wildcard TCP port to receiving IP families on the orchestrator's node."""

    local_policy_sockets: list[tuple[str, int]] = Field(default_factory=list, exclude=True)
    """Actual fixed worker sockets, including mounts that require an explicit client URL."""

    @property
    def local_policy_ipv4_wildcard_ports(self) -> list[int]:
        return sorted(port for port, families in self.local_policy_wildcard_families.items() if 4 in families)

    fixed_policy_node: str | None = Field(None, exclude=True)
    """Node running the orchestrator in a fixed Slurm allocation."""

    fixed_worker_binds: dict[int, list[tuple[str, int | None]]] = Field(default_factory=dict, exclude=True)
    """Stock Slurm TCP listeners in admin URL order, including any llm-d sidecar. Unix sockets have no TCP entry."""

    native_policy_urls: list[str] = Field(default_factory=list, exclude=True)
    """Direct HTTP policy listeners known to use the native sampler. The local launcher supplies its own."""

    fixed_sglang: bool = Field(False, exclude=True)
    """The fixed launcher assigned SGLang workers to the resolved policy endpoints."""

    rollout_credit_audit: bool = Field(False, exclude_if=lambda enabled: not enabled)
    """Record Duel policy credit for offline reconciliation."""

    rollout_credit_audit_seq_len: int | None = Field(None, gt=0, exclude_if=lambda length: length is None)
    """Actual policy packer limit for this audit. The combined RL launcher supplies it."""

    algo: AlgoConfig = GRPOAlgoConfig()
    """Training algorithm: sampling plus the per-token training signal (credit
    assignment and loss routing, fused — its ``type`` names the algorithm).
    Defaults to ``grpo``. Override per env via ``[[orchestrator.train.env]]``'s
    ``algo``."""

    model: ModelConfig = ModelConfig()
    """The model being trained: its model fields plus the client of the live
    vLLM deployment (``[orchestrator.model] name = ...`` with
    ``[orchestrator.model.client]``). Algorithm components reference it as
    ``"policy"``."""

    value_function: ValueFunctionConfig | None = None
    """Independent value-plane client and trajectory publisher configuration."""

    train: TrainConfig = TrainConfig()

    tokenizer: TokenizerConfig = TokenizerConfig()

    learner_tokenizer_name: str | None = None
    """For separate trainer and sampling tokenizer artifacts.
    The RL launcher supplies the learner's tokenizer when it differs."""

    renderer: RendererConfig = AutoRendererConfig()
    """Typed renderer config (``renderers.RendererConfig`` discriminated union), required —
    training is renderer-only. Defaults to ``"auto"``, which resolves from
    ``tokenizer.name_or_path`` via ``MODEL_RENDERER_MAP``. RL/OPD roll out through the renderer
    client; SFT uses it to backfill tokens for its chat-completions teacher."""

    pool_size: int | None = Field(None, ge=1)
    """Number of renderer slots shared across concurrent rollouts. Bump
    for long multi-turn prompts where client-side jinja tokenization
    serializes."""

    optim: OptimizerConfig = OptimizerConfig()
    """Per-run optimizer configuration for multi-run training."""

    eval: EvalConfig | None = None
    """Evaluation configuration."""

    pre_batch_filters: list[FilterConfig] = [
        GibberishFilterConfig(enforce=False),
        RepetitionFilterConfig(enforce=False),
        ZeroAdvantageFilterConfig(enforce=False),
    ]
    """Filters applied *before* a rollout enters the training batch buffer.
    All three filter types are registered in monitor mode by default; flip ``enforce=true`` per type
    to drop matching rollouts before they consume a slot in the batch (e.g. a zero-advantage group
    never makes it into a training batch)."""

    post_batch_filters: list[FilterConfig] = [
        GibberishFilterConfig(),
        RepetitionFilterConfig(),
        ZeroAdvantageFilterConfig(),
    ]
    """Filters applied *after* a batch has been assembled. Each filter annotates each rollout;
    rollouts flagged by an enforcing filter are still recorded but not shipped to the trainer."""

    log: LogConfig = LogConfig()

    env_vars: EnvVars = {}
    """Extra environment variables for the orchestrator process(es). Merged on top of the launcher defaults."""

    wandb: WandbWithExtrasConfig | None = None

    prime_monitor: PrimeMonitorConfig | None = None

    collect_inference_metrics: bool = True
    """Collect inference-server metrics (requires wandb)."""

    inference_metrics_roles: list[Literal["prefill", "decode"]] | None = None
    """Role for each policy admin client when collecting P/D inference metrics."""

    ckpt: CheckpointConfig | None = None
    """Checkpoint configuration."""

    weight_broadcast: WeightBroadcastConfig = FileSystemWeightBroadcastConfig()
    """Transport used to receive updated weights from the trainer."""

    rollout_transport: TransportConfig = FileSystemTransportConfig()
    """Transport used to ship rollouts from orchestrator to trainer."""

    output_dir: Path = Path("outputs/run_default")
    """Directory to write outputs to — checkpoints, weights, rollouts, and logs are written as subdirectories. Should be a persistent directory with enough disk space and unique per experiment running on a single node."""

    tasks_per_minute: int | None = Field(None, ge=1)
    """Rate limit per environment worker, in tasks per minute. Recommended for sandbox-backed environments to prevent sandbox-not-ready errors during autoscaling. With multiple workers, the effective total rate is ``workers × this value``. None disables rate limiting."""

    batch_size: int | None = Field(None, ge=1)
    """Samples to train on per step (rollout-based batching). Set this OR ``token_batch_size``."""

    token_batch_size: int | None = Field(None, ge=1)
    """Tokens to train on per step (token-based batching). Set this OR ``batch_size``."""

    oversampling_factor: float | None = Field(None, gt=0)
    """Rollout-mode batching only. Multiplier used to derive ``max_inflight_rollouts`` from ``batch_size`` when ``max_inflight_rollouts`` is unset. Values below 1.0 intentionally cap in-flight rollout capacity below ``batch_size``."""

    max_inflight_rollouts: int | None = Field(None, ge=1)
    """Maximum number of rollouts kept in-flight. Required for token-based batching. With ``batch_size`` set, defaults to ``batch_size * oversampling_factor`` (or ``batch_size`` when ``oversampling_factor`` is unset)."""

    group_size: int = Field(1, ge=1, validation_alias=AliasChoices("group_size", "rollouts_per_example"))
    """Output sequences returned per example during training."""

    seq_len: int = 2048
    """Training sequence length. Shorter samples are padded; longer samples are truncated."""

    # TODO(Mika): This should be automatic from the number of ZMQ connections
    num_train_workers: int = Field(1, ge=1)
    """Training workers to use."""

    max_steps: int | None = Field(None, ge=1)
    """Maximum training steps. If None, runs indefinitely."""

    max_off_policy_steps: int = Field(8, ge=0)
    """Maximum policies allowed to generate a single rollout. Rollouts generated more than ``max_off_policy_steps`` ahead of training are discarded. Higher values yield better throughput at the cost of off-policy noise."""

    bench: bool = False
    """Benchmark mode. Sets ``max_steps`` to 5 and disables W&B."""

    heartbeat: HeartbeatConfig | None = None
    """BetterStack heartbeat configuration for monitoring training progress."""

    @model_validator(mode="before")
    @classmethod
    def _env_to_train(cls, data: Any) -> Any:
        """Allow [[env]] and [sampling] as shorthand for [train] with [[train.env]] and [train.sampling]."""
        if not isinstance(data, dict):
            return data
        if "env" in data or "sampling" in data:
            train = data.setdefault("train", {})
            if isinstance(train, dict):
                if "env" in data:
                    warnings.warn(
                        "'[[orchestrator.env]]' is deprecated, use '[[orchestrator.train.env]]' instead. "
                        "Auto-translating for now, but this will be removed in a future release.",
                        FutureWarning,
                        stacklevel=2,
                    )
                    train.setdefault("env", data.pop("env"))
                if "sampling" in data:
                    warnings.warn(
                        "'[orchestrator.sampling]' is deprecated, use '[orchestrator.train.sampling]' instead. "
                        "Auto-translating for now, but this will be removed in a future release.",
                        FutureWarning,
                        stacklevel=2,
                    )
                    train.setdefault("sampling", data.pop("sampling"))
        return data

    @model_validator(mode="after")
    def auto_setup_tokenizer(self):
        if self.tokenizer.name is None:
            self.tokenizer.name = self.model.name
        if self.tokenizer.trust_remote_code is None:
            self.tokenizer.trust_remote_code = self.model.trust_remote_code
        return self

    @model_validator(mode="after")
    def auto_setup_session_headers(self):
        """Ensure X-Session-ID header is always set for sticky DP-aware routing at the inference router."""
        self.model.client.extra_headers_from_state.setdefault("X-Session-ID", "trajectory_id")
        return self

    @model_validator(mode="after")
    def auto_setup_prime_monitor_run_name(self):
        """Default ``prime_monitor.run_name`` to the W&B run name when monitoring
        is enabled and the user hasn't named the prime-monitor run explicitly."""
        if self.prime_monitor is None or self.prime_monitor.run_name is not None:
            return self
        if self.wandb is not None and self.wandb.name:
            self.prime_monitor.run_name = self.wandb.name
        return self

    @model_validator(mode="after")
    def validate_unique_filter_types(self):
        for slot_name in ("pre_batch_filters", "post_batch_filters"):
            types = [f.type for f in getattr(self, slot_name)]
            if len(types) != len(set(types)):
                raise ValueError(
                    f"Duplicate filter types in {slot_name}: {types}. Each filter type may only appear once per slot."
                )
        return self

    @model_validator(mode="after")
    def inherit_env_algorithms(self):
        """Envs without their own algorithm inherit the top-level one.
        Declared before any validator that reads ``algo``."""
        for env_cfg in self.train.env:
            if env_cfg.algo is None:
                env_cfg.algo = self.algo.model_copy(deep=True)
        return self

    @model_validator(mode="after")
    def validate_training_sampling(self):
        from verifiers.v1.configs.agent import agent_config_fields

        for env in self.train.env:
            assert env.algo is not None
            if type(env.env) is vf.SingleAgentEnvConfig:
                seat = env.env.agent
                source = env.algo.sampling.source
                model = self.model.name if source == "policy" else source.name
                if seat.model is not None and seat.model != model and (source != "policy" or self.model.lora is None):
                    raise ValueError(f"{env.resolved_name}: trainable agent model conflicts with the sampling source")
            # Custom envs can choose which seat trains at runtime, so an invalid
            # default on a frozen sibling cannot disqualify a valid trainable seat.
            temperatures = [
                seat.sampling.temperature
                if seat.sampling is not None and "temperature" in seat.sampling.model_fields_set
                else env.sampling.temperature
                for seat in agent_config_fields(env.env).values()
            ] or [env.sampling.temperature]
            if env.algo.action_loss_type == "ce":
                eligible = any(t is None or (math.isfinite(t) and t >= 0) for t in temperatures)
            else:
                eligible = any(t is not None and math.isfinite(t) and t > 0 for t in temperatures)
            if not eligible:
                raise ValueError(f"{env.resolved_name}: invalid sampling temperature for {env.algo.type}")
        return self

    @property
    def any_policy_sourced(self) -> bool:
        """True when at least one train env samples rollouts from the live policy."""
        return any(env.algo is not None and env.algo.sampling.source == "policy" for env in self.train.env)

    @model_validator(mode="after")
    def validate_pool_size(self):
        """``pool_size`` sizes the renderer-client pool for policy-sourced
        sampling. Reject it when that path never runs — no train env samples
        from the policy — so callers don't silently pass it and wonder why
        it's ignored."""
        if self.pool_size is None:
            return self
        raise ValueError(
            "pool_size is obsolete in this native producer profile: renderer pools are elastic and multiplexed; "
            "fixed pool size has no equivalent mapping. Remove pool_size."
        )

    @model_validator(mode="after")
    def validate_renderer_auto_resolves(self):
        """Reject the silent DefaultRenderer fallback at config time.

        When ``renderer.name='auto'`` and the model isn't in
        ``MODEL_RENDERER_MAP``, ``create_renderer`` would fall back to
        ``DefaultRenderer``. That fallback doesn't fix the
        position-dependent chat-template bug the renderer client exists
        to solve, and rejects envs that pass tools (the rollout dies
        with "RendererPool does not support tools") unless
        ``DefaultRendererConfig.tool_parser`` is configured. Surface at
        config time so ``--dry-run`` reports the error.
        """
        if self.renderer.name != "auto":
            return self
        from renderers.base import MODEL_RENDERER_MAP

        model_id = self.tokenizer.name or self.model.name
        if model_id in MODEL_RENDERER_MAP:
            return self
        raise ValueError(
            f"orchestrator.renderer.name='auto' but "
            f"{model_id!r} is not in renderers.base.MODEL_RENDERER_MAP, so it "
            f"would silently fall back to DefaultRenderer. Pick one: "
            f"(a) [orchestrator.renderer] name='default' — for fine-tunes / "
            f"vendored mirrors with custom chat templates (DefaultRenderer "
            f"calls apply_chat_template); set tool_parser=<name> if the env "
            f"uses tools. "
            f"(b) [orchestrator.renderer] name=<model-specific renderer> — "
            f"if {model_id!r} is template-identical to a mapped family "
            f"(and ideally also add it upstream to "
            f"renderers.base.MODEL_RENDERER_MAP)."
        )

    @model_validator(mode="after")
    def resolve_batching(self):
        has_rollout_batch = self.batch_size is not None
        has_token_batch = self.token_batch_size is not None

        if has_rollout_batch and has_token_batch:
            raise ValueError("Set exactly one of batch_size or token_batch_size")

        if not has_rollout_batch and not has_token_batch:
            self.batch_size = 128
            # Keep the inferred rollout count distinguishable from an explicit request.
            self.model_fields_set.discard("batch_size")

        if has_token_batch:
            if self.oversampling_factor is not None:
                raise ValueError("oversampling_factor can only be set when batch_size is set")
            if self.max_inflight_rollouts is None:
                raise ValueError("max_inflight_rollouts must be set when token_batch_size is set")
        else:
            assert self.batch_size is not None
            if self.batch_size % self.group_size != 0:
                raise ValueError("Batch size must be divisible by the number of samples per problem")
            oversampling_factor = self.oversampling_factor if self.oversampling_factor is not None else 1.0
            resolved_max_inflight_rollouts = max(
                self.group_size,
                int(self.batch_size * oversampling_factor),
            )
            if self.max_inflight_rollouts is not None and self.oversampling_factor is not None:
                expected_max_inflight_rollouts = resolved_max_inflight_rollouts
                if self.max_inflight_rollouts != expected_max_inflight_rollouts:
                    raise ValueError("max_inflight_rollouts conflicts with oversampling_factor * batch_size")
            if self.max_inflight_rollouts is None:
                self.max_inflight_rollouts = resolved_max_inflight_rollouts

        if self.max_inflight_rollouts is not None and self.max_inflight_rollouts < self.group_size:
            raise ValueError("max_inflight_rollouts must be at least the number of rollouts per example")

        # Propagate the top-level ``group_size`` into each train env that didn't set its own.
        for env_cfg in self.train.env:
            if "group_size" not in env_cfg.model_fields_set:
                env_cfg.group_size = self.group_size

        return self

    @model_validator(mode="after")
    def validate_task_rollout_context(self):
        """Tasks can check their resolved group size and live policy routes before serving."""
        client = self.model.client
        policy_urls = [*client.base_url, *(client.admin_base_url or [])]
        if client.router_url:
            policy_urls.append(client.router_url)
        if client.elastic:
            policy_urls.append(f"http://{client.elastic.hostname}:{client.elastic.port}/v1")
        for env in [*self.train.env, *(self.eval.env if self.eval else [])]:
            task = getattr(env.env.taskset, "task", None)
            validate = getattr(task, "validate_rollout_context", None)
            if validate is not None:
                validate(group_size=env.group_size, policy_urls=policy_urls)
        self.validate_environment_algorithms()
        return self

    def validate_environment_algorithms(self, *, value_function=False) -> None:
        """Let a concrete training environment check its effective learning rule."""
        for env in self.train.env:
            validate = getattr(env.env, "validate_training_algorithm", None)
            if validate is not None:
                validate(env.algo or self.algo, value_function=value_function or self.value_function is not None)

    def validate_policy_routes(
        self, urls: list[str], *, sglang: bool, managed_policy: bool, ipv4_wildcard_ports: Collection[int] = ()
    ) -> None:
        from verifiers.v1.configs.agent import agent_config_fields

        endpoints = {address for url in urls for address in serving_addresses(url, ipv4_wildcard_ports)}
        for bind, port in self.local_policy_sockets:
            endpoints.update((host, port) for host in serving_hosts(bind, ipv4_wildcard=port in ipv4_wildcard_ports))

        def uses_endpoint(url: str) -> bool:
            return bool(endpoints & serving_addresses(url, ipv4_wildcard_ports))

        algorithms = [env.algo or self.algo for env in self.train.env] or [self.algo]
        mutable_name = (self.model.lora.name if self.model.lora else None) or self.model.name
        for algo in algorithms:
            reference = algo.teacher if algo.type == "opd" else algo.sampling.source
            if reference == "policy" or reference.is_elastic:
                continue
            if any(uses_endpoint(url) for url in reference.base_url):
                if sglang and algo.type == "opd":
                    raise ValueError("OPD requires an independent teacher endpoint. This URL serves the live policy.")
                if reference.name == mutable_name:
                    raise ValueError(f"frozen model {reference.name!r} shares a mutable live policy endpoint")
        if not sglang:
            return
        # A seat's own client overrides its source. Inspect those endpoints
        # even when siblings inherit an external teacher or DNS-discovered pool.
        env_routes = []
        for env in self.train.env:
            source = (env.algo or self.algo).sampling.source
            inherits_sglang = (
                managed_policy
                if source == "policy"
                else not source.is_elastic and any(map(uses_endpoint, source.base_url))
            )
            env_routes.append((env, inherits_sglang))
        for env in self.eval.env if self.eval and not self.bench else ():
            if managed_policy:
                if "use_train_client" in env.model_fields_set and not env.use_train_client:
                    raise ValueError(f"{env.resolved_name}: SGLang evaluation requires the renderer token client")
                env.use_train_client = True
            env_routes.append((env, managed_policy))
        for env, inherits_sglang in env_routes:
            default_seed = env.sampling.extra_body.get("seed")
            seats = agent_config_fields(env.env)
            seeds = [default_seed] if inherits_sglang else []
            if seats:
                seeds = [
                    getattr(seat.sampling, "seed", default_seed)
                    for seat in seats.values()
                    if (inherits_sglang if seat.client is None else uses_endpoint(seat.client.base_url))
                ]
            if any(seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**64) for seed in seeds):
                raise ValueError(
                    f"{env.resolved_name}: SGLang per-request seeds must be signed or unsigned 64-bit integers"
                )

    def allocated_policy_listeners(self) -> tuple[dict[str, int | None], dict[int, tuple[int, ...]]]:
        """HTTP listeners on the stock Slurm allocation, from the orchestrator's network namespace."""
        client = self.model.client
        urls = dict.fromkeys(client.base_url, 4)  # wildcard IPv4 routers, or direct SGLang workers
        local = self.fixed_policy_node.lower().removesuffix(".")
        local_binds = {port: (4,) for url in urls for host, port in serving_addresses(url) if host == local}
        for index, url in enumerate(client.admin_base_url or []):
            address = urlsplit(url)
            node = (address.hostname or "").removesuffix(".")
            for bind, override_port in self.fixed_worker_binds.get(index, [("0.0.0.0", None)]):
                port = address.port if override_port is None else override_port
                families = wildcard_families(bind, sglang=self.fixed_sglang, local=node == local)
                if families:
                    version = families[0] if len(families) == 1 else None
                    if node == local:
                        local_binds[port] = tuple(sorted(set(local_binds.get(port, ())) | set(families)))
                    bind = node
                else:
                    if node != local and {"127.0.0.1", "::1"}.intersection(serving_hosts(bind, ipv4_wildcard=True)):
                        continue  # A different node's loopback is not reachable here.
                    # vLLM pre-binds AF_INET unless its bind host is an IPv6 literal.
                    version = 6 if ":" in bind else 4
                host = f"[{bind}]" if ":" in bind else bind
                urls[f"http://{host}:{port}/v1"] = version
        for port, families in local_binds.items():
            if 4 in families:
                urls[f"http://127.0.0.1:{port}/v1"] = 4
            if 6 in families:
                urls[f"http://[::1]:{port}/v1"] = 6
        return urls, local_binds

    @model_validator(mode="after")
    def validate_allocated_policy_endpoints(self):
        if self.fixed_policy_node is not None:
            urls, self.local_policy_wildcard_families = self.allocated_policy_listeners()
            if self.fixed_sglang:
                self.validate_policy_routes(
                    list(urls),
                    sglang=True,
                    managed_policy=not self.model.client.is_elastic,
                    ipv4_wildcard_ports=self.local_policy_ipv4_wildcard_ports,
                )
        return self

    @model_validator(mode="after")
    def auto_setup_bench(self):
        if self.bench:
            self.max_steps = 4  # Run for 1 warmup step + 3 evaluation steps

            # Disable evaluation
            self.eval = None
            if self.wandb:
                self.wandb.log_extras = None
            if self.prime_monitor:
                self.prime_monitor.log_extras = None

        return self

    @model_validator(mode="after")
    def resolve_env_config(self):
        """Resolve training projection and policy sampling defaults from top-level fields."""
        for env in self.train.env:
            if env.training_projection is not None and env.training_projection.max_seq_len is None:
                env.training_projection.max_seq_len = self.seq_len
            # Policy-sourced rollouts hit our vLLM server; frozen-sourced
            # rollouts may hit external OAI endpoints that reject these knobs.
            assert env.algo is not None
            if env.algo.type == "duel_rl":
                if env.training_projection is not None:
                    raise ValueError("duel_rl cannot truncate/project training sequences")
                task = getattr(env.env.taskset, "task", None)
                settings = getattr(task, "duel_rl", None)
                if settings is not None:
                    if settings.adversary_turns == 0 and not getattr(task, "shared_policy_judge", False):
                        raise ValueError("1-0 must resolve to standard GRPO via the Duel RL preset")
                    if settings.trainer_context != self.seq_len:
                        raise ValueError("duel_rl trainer_context must match orchestrator seq_len")
                    if getattr(settings, "max_turn_budget", settings.turn_budget) != env.sampling.max_completion_tokens:
                        raise ValueError("duel_rl maximum turn_budget must match sampling max_completion_tokens")
            if env.algo.sampling.source == "policy":
                env.sampling.extra_body.setdefault("top_k", -1)
                env.sampling.extra_body.setdefault("min_p", 0.0)
                env.sampling.extra_body.setdefault("return_token_ids", True)
        return self
