import math
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeAlias
from urllib.parse import urlparse

from pydantic import Field, model_validator

from prime_rl.configs.shared import EnvVars, TrainerLogConfig, WandbConfig
from prime_rl.configs.trainer import (
    AdamWConfig,
    ConstantSchedulerConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
)
from prime_rl.utils.config import BaseConfig

if TYPE_CHECKING:
    from transformers import PreTrainedConfig


class MSEValueLossConfig(BaseConfig):
    type: Literal["mse"] = "mse"
    """Regress scalar lambda-return targets with mean-squared error."""


class ClassificationValueLossConfig(BaseConfig):
    type: Literal["classification"] = "classification"
    """Predict a categorical return distribution and use its expectation as value."""

    reward_range: tuple[float, float] = (0.0, 1.0)
    """Closed range represented by the categorical support."""

    num_bins: int = Field(2, ge=2)
    """Number of uniformly spaced support points, including both range endpoints."""

    @model_validator(mode="after")
    def validate_reward_range(self):
        low, high = self.reward_range
        if not math.isfinite(low) or not math.isfinite(high) or high <= low:
            raise ValueError("value_function.loss.reward_range must be increasing")
        return self

    @property
    def tolerated_target_range(self) -> tuple[float, float]:
        low, high = self.reward_range
        tolerance = 1e-5 * max(high - low, 1.0)
        return low - tolerance, high + tolerance


ValueLossConfig: TypeAlias = Annotated[
    MSEValueLossConfig | ClassificationValueLossConfig,
    Field(discriminator="type"),
]


class ZMQValueTransportConfig(BaseConfig):
    type: Literal["zmq"] = "zmq"

    host: str = "127.0.0.1"
    """Value-trainer host as reached by the orchestrator."""

    bind_host: str = "0.0.0.0"
    """Interface on which the value trainer binds."""

    port: int = Field(29610, ge=1, le=65535)
    """Dedicated value-training rollout port."""

    poll_timeout_ms: int = Field(1000, ge=1)
    """Receiver poll interval, allowing graceful policy-run shutdown checks."""

    max_pending_rollouts: int = Field(2048, ge=1)
    """Bounded nonblocking producer queue. Trainer pulls remove rollouts; new arrivals replace the oldest when full."""

    @model_validator(mode="before")
    @classmethod
    def migrate_latest_type(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get("type") != "zmq_latest":
            return data
        data = dict(data)
        data["type"] = "zmq"
        warnings.warn(
            "value_function.transport.type='zmq_latest' is deprecated; use 'zmq'. "
            "Auto-translating for now, but this will be removed in a future release.",
            FutureWarning,
            stacklevel=2,
        )
        return data


class ValueReplayConfig(BaseConfig):
    max_updates_per_rollout: int = Field(1, ge=1)
    """Maximum optimizer selections for one rollout before retirement."""

    capacity: int | None = Field(None, ge=1)
    """Rollout capacity. None resolves to ``max_updates_per_rollout * batch_size``."""

    refill_size: int | None = Field(None, ge=1)
    """Rollouts required to leave the filling state. None resolves to ``capacity``."""

    seed: int = 0
    """Seed for uniform replay sampling."""

    @property
    def resolved_capacity(self) -> int:
        if self.capacity is None:
            raise ValueError("value_function.replay.capacity has not been resolved")
        return self.capacity

    @property
    def resolved_refill_size(self) -> int:
        if self.refill_size is None:
            raise ValueError("value_function.replay.refill_size has not been resolved")
        return self.refill_size

    def resolve(self, *, batch_size: int) -> None:
        if self.capacity is None:
            self.capacity = self.max_updates_per_rollout * batch_size
        if self.refill_size is None:
            self.refill_size = self.capacity
        if self.capacity < batch_size:
            raise ValueError("value_function.replay.capacity must be at least value_function.batch_size")
        if self.refill_size < batch_size:
            raise ValueError("value_function.replay.refill_size must be at least value_function.batch_size")
        if self.refill_size > self.capacity:
            raise ValueError("value_function.replay.refill_size cannot exceed value_function.replay.capacity")


class NCCLValueWeightBroadcastConfig(BaseConfig):
    type: Literal["nccl"] = "nccl"

    host: str = "127.0.0.1"
    """Value-trainer rendezvous host as reached by evaluator replicas."""

    port: int = Field(29611, ge=1, le=65535)

    control_port: int = Field(29613, ge=1, le=65535)
    """CPU-side notification channel; prevents idle NCCL receives from occupying evaluator GPUs."""

    timeout: int = Field(1200, ge=1)

    evaluator_world_size: int = Field(1, ge=1)
    """Number of dedicated evaluator replicas receiving each update; trainer placement requires one endpoint."""


class ValueEvaluatorConfig(BaseConfig):
    placement: Literal["dedicated", "trainer"] = "dedicated"
    """Run a dedicated serving copy or serve between updates on the value trainer."""

    base_url: list[str] = ["http://127.0.0.1:29612"]
    """Evaluator HTTP endpoints used round-robin by the orchestrator."""

    host: str = "0.0.0.0"
    """HTTP bind interface for a locally launched evaluator."""

    port: int = Field(29612, ge=1, le=65535)

    max_batch_tokens: int = Field(32768, ge=1)
    """FIFO coalescing ceiling. A larger single request is served alone."""

    batch_wait_ms: float = Field(2.0, ge=0)
    """Small collection window used to merge concurrent rollout requests."""

    max_concurrency: int = Field(64, ge=1)
    """Maximum in-flight HTTP requests issued by the orchestrator."""

    max_pending_requests: int = Field(64, ge=1)
    """Maximum queued plus running requests accepted by one evaluator endpoint."""

    max_pending_tokens: int = Field(1_048_576, ge=1)
    """Maximum unpadded tokens across queued plus running requests."""

    request_timeout: float = Field(600.0, gt=0)

    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    """Dedicated weight storage dtype. Native non-FP8 grouped experts multiply in BF16. Trainer placement uses the live model."""

    double_buffer_weights: bool = True
    """Dedicated placement only: load updates into an inactive model and atomically swap."""


class ValueCheckpointConfig(BaseConfig):
    interval: int | None = Field(None, ge=1)
    """Save full value training state every N value updates."""

    resume_step: int | None = Field(None, ge=-1)
    """Value update to resume; -1 selects the latest value checkpoint."""

    keep_last: int | None = Field(2, ge=1)


def validate_value_model_capabilities(model: ModelConfig, optim: OptimizerConfig) -> None:
    if model.qwen3_5_stable_packing:
        raise ValueError("qwen3_5_stable_packing is only supported on the policy trainer")
    if model.lora is not None:
        raise ValueError("value functions do not support LoRA yet")
    if model.vlm is not None:
        raise ValueError("value functions do not support VLM training yet")
    if model.cp != 1:
        raise ValueError("value functions do not support context parallelism yet")
    if model.impl == "hf" and isinstance(model.ep, int) and model.ep > 1:
        raise ValueError("Value expert parallelism requires a custom expert implementation")
    if optim.type == "muon" and model.fsdp_cpu_offload:
        raise ValueError("Value Muon optimizer does not support FSDP CPU offload")


def validate_trainer_placed_value_architecture(metadata: "dict | PreTrainedConfig") -> None:
    """Trainer-placed evaluation is qualified for dense FSDP text backbones."""
    if isinstance(metadata, dict):
        # Elastic admission reads the local snapshot without executing its custom code.
        from transformers import CONFIG_MAPPING

        model_type = metadata.get("model_type")
        if model_type in CONFIG_MAPPING:
            metadata = CONFIG_MAPPING[model_type].from_dict(metadata)
    fields = ("num_experts", "n_routed_experts", "num_local_experts", "num_experts_per_tok")
    if isinstance(metadata, dict):
        routed = any(metadata.get(field) for field in fields)
        text = metadata.get("text_config")
    else:
        routed = any(getattr(metadata, field, None) for field in fields)
        text = metadata.get_text_config()
    if routed:
        raise ValueError("trainer-placed value evaluation does not support MoE models")
    if text is not None and text is not metadata:
        validate_trainer_placed_value_architecture(text)


class ValueFunctionConfig(BaseConfig):
    model: ModelConfig | None = None
    """Value backbone. None copies the policy trainer model configuration."""

    tokenizer_name: str | None = None
    """Tokenizer vocabulary expected by the value backbone. Defaults to ``model.name`` and must match the policy tokenizer."""

    privileged_context: Literal["task", "group_leave_one_out"] = "task"
    """Critic-only context source: an optional task prompt, or the other completed rollouts in the training group."""

    loss: ValueLossConfig = ClassificationValueLossConfig()
    """Value-head objective. Defaults to two-bin classification over ``[0, 1]``."""

    optim: OptimizerConfig = AdamWConfig(lr=1e-5)

    scheduler: SchedulerConfig = ConstantSchedulerConfig()

    gamma: float = Field(1.0, ge=0, le=1)

    gae_lambda: float = Field(1.0, ge=0, le=1)
    """Lambda used for the policy's generalized advantage estimate."""

    value_target_lambda: float = Field(1.0, ge=0, le=1)
    """Independent lambda used for the critic's TD(lambda) return target."""

    batch_size: int | None = Field(None, ge=1)
    """Rollouts per critic optimizer batch. None inherits the orchestrator rollout batch size."""

    replay: ValueReplayConfig = ValueReplayConfig()

    warmup_updates: int = Field(0, ge=0)
    """Minimum evaluator version allowed in a policy batch.

    When omitted from an RL config, this resolves to one update if any effective
    GRPO or Duel baseline uses the value function. Explicit values, including zero, are
    preserved.
    """

    transport: ZMQValueTransportConfig = ZMQValueTransportConfig()

    weight_broadcast: NCCLValueWeightBroadcastConfig = NCCLValueWeightBroadcastConfig()

    evaluator: ValueEvaluatorConfig = ValueEvaluatorConfig()

    ckpt: ValueCheckpointConfig | None = ValueCheckpointConfig()

    output_dir: Path = Path("outputs/value")

    max_steps: int | None = Field(None, ge=1)
    """Optional independent cap on value optimizer updates."""

    matmul_precision: Literal["highest", "high", "medium"] = "high"

    dist_timeout_seconds: int = Field(3600, ge=1)

    log: TrainerLogConfig = TrainerLogConfig()

    wandb: WandbConfig | None = None

    env_vars: EnvVars = {}

    @model_validator(mode="before")
    @classmethod
    def migrate_updates_per_batch(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "updates_per_batch" not in data:
            return data
        data = dict(data)
        legacy_updates = ValueReplayConfig(
            max_updates_per_rollout=data.pop("updates_per_batch")
        ).max_updates_per_rollout
        replay = data.get("replay", {})
        if isinstance(replay, ValueReplayConfig):
            replay = replay.model_dump(exclude_unset=True)
        if not isinstance(replay, dict):
            raise ValueError("value_function.replay must be a table when using updates_per_batch")
        replay = dict(replay)
        if "max_updates_per_rollout" in replay:
            configured_updates = ValueReplayConfig(
                max_updates_per_rollout=replay["max_updates_per_rollout"]
            ).max_updates_per_rollout
            if configured_updates != legacy_updates:
                raise ValueError(
                    "value_function.updates_per_batch conflicts with value_function.replay.max_updates_per_rollout"
                )
        replay["max_updates_per_rollout"] = legacy_updates
        data["replay"] = replay
        warnings.warn(
            "value_function.updates_per_batch is deprecated; use "
            "value_function.replay.max_updates_per_rollout. The new setting caps "
            "per-rollout selections instead of repeating one fixed batch.",
            FutureWarning,
            stacklevel=2,
        )
        return data

    @model_validator(mode="after")
    def validate_initial_scope(self):
        if self.batch_size is not None:
            self.replay.resolve(batch_size=self.batch_size)
        if self.max_steps is not None and self.warmup_updates > self.max_steps:
            raise ValueError("value_function.warmup_updates cannot exceed value_function.max_steps")
        dedicated = self.evaluator.placement == "dedicated"
        ports = [self.transport.port, self.evaluator.port]
        if dedicated:
            ports.extend([self.weight_broadcast.port, self.weight_broadcast.control_port])
        if len(set(ports)) != len(ports):
            if dedicated:
                raise ValueError("value transport, weight, weight-control, and evaluator ports must be distinct")
            raise ValueError("value transport and evaluator ports must be distinct")
        endpoint_keys: set[tuple[str, int]] = set()
        reserved_local_ports = {self.transport.port}
        if dedicated:
            reserved_local_ports.update([self.weight_broadcast.port, self.weight_broadcast.control_port])
        local_hosts = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
        for endpoint in self.evaluator.base_url:
            parsed = urlparse(endpoint)
            if parsed.hostname is None or parsed.port is None:
                raise ValueError(f"value evaluator base_url must include a host and explicit port: {endpoint}")
            key = (parsed.hostname, parsed.port)
            if key in endpoint_keys:
                raise ValueError(f"duplicate value evaluator endpoint: {endpoint}")
            endpoint_keys.add(key)
            if parsed.hostname in local_hosts and parsed.port in reserved_local_ports:
                reserved_by = "value transport or weight broadcast" if dedicated else "value transport"
                raise ValueError(f"local value evaluator port {parsed.port} conflicts with {reserved_by}")
        if dedicated:
            if len(self.evaluator.base_url) != self.weight_broadcast.evaluator_world_size:
                raise ValueError(
                    "value_function.evaluator.base_url count must equal "
                    "value_function.weight_broadcast.evaluator_world_size"
                )
        else:
            if len(self.evaluator.base_url) != 1:
                raise ValueError("trainer-placed value evaluation requires exactly one evaluator base_url")
            endpoint_port = urlparse(self.evaluator.base_url[0]).port
            if endpoint_port != self.evaluator.port:
                raise ValueError("trainer-placed evaluator base_url port must equal value_function.evaluator.port")
            if self.weight_broadcast.evaluator_world_size != 1:
                raise ValueError("trainer-placed value evaluation supports exactly one evaluator endpoint")
        if self.model is None:
            return self
        validate_value_model_capabilities(self.model, self.optim)
        return self
