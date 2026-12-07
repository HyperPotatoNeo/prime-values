import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias
from urllib.parse import urlparse

from pydantic import Field, ValidationInfo, field_validator, model_serializer, model_validator

from prime_rl.configs.algorithm import (
    AlgoConfig,
    DuelRLAlgoConfig,
    GRPOAlgoConfig,
    TetherBaselineConfig,
    ValueBaselineConfig,
)
from prime_rl.configs.allocation import AllocationPolicyConfig
from prime_rl.configs.head_resume import omitted_on_resume
from prime_rl.configs.inference import BaseInferenceDeploymentConfig, InferenceConfig
from prime_rl.configs.inference import WeightBroadcastConfig as InferenceWeightBroadcastConfig
from prime_rl.configs.inference_backend import SGLANG_MAX_INFERENCE_RANKS, wildcard_families
from prime_rl.configs.orchestrator import (
    FileSystemWeightBroadcastConfig as OrchestratorFileSystemWeightBroadcastConfig,
)
from prime_rl.configs.orchestrator import (
    NCCLWeightBroadcastConfig as OrchestratorNCCLWeightBroadcastConfig,
)
from prime_rl.configs.orchestrator import (
    OrchestratorConfig,
)
from prime_rl.configs.shared import (
    EnvVars,
    SlurmConfig,
    VLMConfig,
)
from prime_rl.configs.trainer import (
    BenchConfig,
    EMAParallelConfig,
    FakeDataLoaderConfig,
    ReinforceLossConfig,
    SamplerReplayLossConfig,
    TokenizerConfig,
    TrainerConfig,
)
from prime_rl.configs.trainer import (
    FileSystemWeightBroadcastConfig as TrainerFileSystemWeightBroadcastConfig,
)
from prime_rl.configs.trainer import (
    NCCLWeightBroadcastConfig as TrainerNCCLWeightBroadcastConfig,
)
from prime_rl.configs.value import ValueFunctionConfig, validate_value_model_capabilities
from prime_rl.utils.config import BaseConfig, find_package_resource
from prime_rl.utils.validation import (
    propagate_shared_fields,
    validate_shared_ckpt_config,
    validate_shared_max_steps,
    validate_shared_model_name,
    validate_shared_output_dir,
    validate_shared_seq_len,
    validate_shared_tokenizer,
    validate_shared_wandb_config,
    validate_shared_weight_broadcast,
)

VALUE_TRAIN_RDZV_PORT = 29510
BUILTIN_RL_TEMPLATES = {"single_node": "single_node_rl.sbatch.j2", "multi_node": "multi_node_rl.sbatch.j2"}

# vLLM overrides can change which workers join the NCCL group or what they load.
# These scheduling, kernel and input limits preserve the worker geometry and the
# checkpoint loader. Any other entry keeps the filesystem transport unless explicitly configured.
_VLLM_EXTRA_NCCL_DEFAULT_KEYS = frozenset(
    {"max_num_seqs", "max_num_batched_tokens", "gdn_prefill_backend", "limit_mm_per_prompt"}
)


def _vllm_extra_allows_default_nccl(key: str) -> bool:
    return key.lstrip("-").replace("-", "_") in _VLLM_EXTRA_NCCL_DEFAULT_KEYS


class SharedLogConfig(BaseConfig):
    level: str | None = None
    """Log level for trainer, orchestrator, and inference. When unset, each sub-config's own log level applies (defaults to ``$PRIME_LOG_LEVEL`` if set, else ``info``)."""

    json_logging: bool = False
    """Emit newline-delimited JSON logs for aggregation (Loki, Grafana, etc.). Propagated to trainer, orchestrator, and inference."""


class SharedWandbConfig(BaseConfig):
    project: str | None = "prime-rl"
    """W&B project."""

    entity: str | None = None
    """W&B entity."""

    name: str | None = None
    """W&B run name."""

    group: str | None = None
    """W&B group."""

    tags: list[str] | None = None
    """W&B tags attached to the run."""

    offline: bool | None = False
    """Run W&B in offline mode. Incompatible with shared mode, which is always on for the ``rl`` entrypoint."""

    @model_validator(mode="after")
    def validate_not_offline(self):
        if self.offline:
            raise ValueError(
                "W&B shared mode is always on for the rl entrypoint and requires server "
                "connectivity; wandb.offline = true is not supported. Use offline mode "
                "via the sub-config wandb blocks (trainer.wandb.offline, "
                "orchestrator.wandb.offline) if you really need it per-process."
            )
        return self


class SharedCheckpointConfig(BaseConfig):
    output_dir: Path | None = None
    """Override directory for checkpoints and weights. When set, checkpoints and weight snapshots are written here instead of under the trainer ``output_dir``."""

    interval: int | None = None
    """Interval at which to save checkpoints."""

    resume_step: int | None = None
    """Step to resume from. If None, does not resume from a checkpoint."""

    keep_last: int | None = Field(None, ge=1)
    """Keep at most this many recent step checkpoints on disk. If None, never clean old checkpoints based on recency."""

    keep_interval: int | None = Field(None, ge=1)
    """Keep checkpoints at every N steps permanently (e.g. ``keep_interval=100`` keeps step 100, 200, ...). If None, no interval-based keeping."""


class SharedModelConfig(BaseConfig):
    name: str = "Qwen/Qwen3-0.6B"
    """HF model name or local path."""

    vlm: "VLMConfig | None" = None
    """VLM configuration. Set this to enable vision-language model support."""


class SharedWeightBroadcastConfig(BaseConfig):
    type: Literal["nccl", "filesystem"] = "filesystem"
    """Weight broadcast transport."""

    port: int = 29501
    """Port for NCCL weight broadcast."""

    timeout: int = 1200
    """Timeout in seconds for NCCL weight broadcast."""

    quantize_in_weight_transfer: bool = False
    """Use kernel-format FP8 quantized NCCL transfer for weight updates. When disabled, uses default HF checkpoint-format transfer."""


class BaseDeploymentConfig(BaseConfig):
    gpus_per_node: int = Field(8, ge=1)
    """GPUs per node."""


class SingleNodeDeploymentConfig(BaseDeploymentConfig):
    type: Literal["single_node"] = "single_node"

    num_train_gpus: int = 1
    """GPUs allocated to the trainer."""

    num_infer_gpus: int = 1
    """GPUs allocated to inference."""

    num_value_train_gpus: int = Field(0, ge=0)
    """GPUs allocated to the independent value trainer."""

    num_value_eval_gpus: int = Field(0, ge=0)
    """GPUs allocated to value evaluator replicas."""

    num_ema_gpus: int = Field(0, ge=0, exclude_if=lambda value: value == 0)
    """GPUs allocated to an independent EMA scorer. Zero keeps the reference on the trainer."""

    @model_validator(mode="after")
    def validate_gpu_count(self):
        total = (
            self.num_train_gpus
            + self.num_infer_gpus
            + self.num_value_train_gpus
            + self.num_value_eval_gpus
            + self.num_ema_gpus
        )
        if total > self.gpus_per_node:
            raise ValueError(
                f"Total GPU count ({total} = {self.num_train_gpus} policy train + "
                f"{self.num_infer_gpus} policy infer + {self.num_value_train_gpus} value train + "
                f"{self.num_value_eval_gpus} value eval + {self.num_ema_gpus} EMA)"
                f" exceeds gpus_per_node ({self.gpus_per_node})."
            )
        return self


class MultiNodeDeploymentConfig(BaseDeploymentConfig):
    type: Literal["multi_node"] = "multi_node"

    num_train_nodes: int
    """Training nodes."""

    num_infer_nodes: int | None = Field(None, ge=0)
    """Inference nodes per replica. If unset, inferred from ``inference.deployment``. Set to 0 to skip inference and orchestrator (requires fake data)."""

    num_infer_replicas: int = Field(1, ge=1)
    """Independent inference replicas. Total inference nodes = ``num_infer_nodes * num_infer_replicas``."""

    nodes_per_fsdp_group: int | None = None
    """Training nodes per FSDP island. Auto-sets ``trainer.dp_replicate = num_train_nodes / nodes_per_fsdp_group``."""

    orchestrator_on_inference: bool = False
    """Run the orchestrator on the last inference node instead of trainer rank 0 (frees host RAM on the trainer node)."""

    num_value_train_nodes: int = Field(0, ge=0)
    """Dedicated value-trainer nodes."""

    num_value_eval_nodes: int = Field(0, ge=0)
    """Dedicated value-evaluator nodes; the launcher starts one GPU replica per node."""

    num_ema_nodes: int = Field(0, ge=0, exclude_if=lambda value: value == 0)
    """Nodes allocated to an independent EMA scorer. Zero keeps the reference on the trainer."""

    @property
    def fsdp_replica_count(self) -> int | None:
        if self.nodes_per_fsdp_group is None:
            return None
        if self.nodes_per_fsdp_group < 1 or self.num_train_nodes % self.nodes_per_fsdp_group:
            raise ValueError(
                f"deployment.num_train_nodes ({self.num_train_nodes}) must be divisible by a positive "
                f"deployment.nodes_per_fsdp_group ({self.nodes_per_fsdp_group})"
            )
        return self.num_train_nodes // self.nodes_per_fsdp_group

    @property
    def infer_nodes_per_replica(self) -> int:
        return self.num_infer_nodes or 0

    @property
    def total_infer_nodes(self) -> int:
        return self.infer_nodes_per_replica * self.num_infer_replicas


DeploymentConfig: TypeAlias = Annotated[
    SingleNodeDeploymentConfig | MultiNodeDeploymentConfig, Field(discriminator="type")
]


class RLConfig(BaseConfig):
    rollout_credit_audit: bool = Field(False, exclude_if=lambda enabled: not enabled)
    """Record the Duel orchestrator's intended policy credit and the trainer's committed updates."""

    elastic_execution: bool = False
    """Use the installed elastic allocation backend; disabled by default."""

    elastic_inference_seed_by_slot: bool = False
    """Seed each elastic policy engine independently from ``inference.seed``, its slot and first device. Requires ``elastic_execution``."""

    elastic_allocation: AllocationPolicyConfig | None = Field(default=None, exclude=True)
    """Owner-only allocation intent. Omitted resumes inherit the selected checkpoint’s policy."""

    execution_time_limit_seconds: int | None = Field(None, gt=0)
    """Elastic attempt resource budget, including queue time; None uses site policy."""

    trainer: TrainerConfig

    orchestrator: OrchestratorConfig

    inference: InferenceConfig | None = None
    """Inference server configuration. If None, the rl entrypoint will not start an inference server (useful for elastic inference pools or manually started servers)."""

    value_function: ValueFunctionConfig | None = None
    """Independent value trainer and evaluator. The policy trainer remains value-agnostic."""

    env_vars: EnvVars = {}
    """Extra environment variables for every launched RL component. Component-specific env_vars override these."""

    output_dir: Path = Path("outputs")
    """Output directory. Should be unique per experiment."""

    clean_output_dir: bool = False
    """Delete the output directory before starting training. Required to overwrite an output directory that contains checkpoints from a previous run when not resuming."""

    ### Shared configurations

    log: SharedLogConfig = SharedLogConfig()
    """Shared log config. Propagated to trainer and orchestrator."""

    ckpt: SharedCheckpointConfig | None = None
    """Shared checkpoint config. If None, falls back to the sub-config checkpoint settings."""

    wandb: SharedWandbConfig | None = None
    """Shared W&B config. If None, falls back to the sub-config W&B settings."""

    model: SharedModelConfig | None = None
    """Shared model config. If None, falls back to the sub-config model settings."""

    tokenizer: TokenizerConfig | None = None
    """Shared tokenizer config. Propagated to trainer, orchestrator, and inference. If None, each component uses its own tokenizer config (defaulting to model name)."""

    max_steps: int | None = None
    """Shared maximum training steps. If None, falls back to the sub-config ``max_steps``."""

    seq_len: int | None = None
    """Shared sequence length. Propagates to ``trainer.model.seq_len`` and ``orchestrator.seq_len`` only when those values were not explicitly set; explicit per-component values always win."""

    weight_broadcast: SharedWeightBroadcastConfig | None = None

    bench: bool = False
    """Benchmark mode. Sets trainer and orchestrator to benchmark mode and, when set, suffixes the W&B project with ``-bench``."""

    deployment: DeploymentConfig = SingleNodeDeploymentConfig()

    slurm: SlurmConfig | None = None
    """SLURM configuration. If None, runs locally."""

    dry_run: bool = False
    """Only validate and dump resolved configs, then exit early."""

    ### Validate configs (e.g. raise for unsupported (combinations of) configs)

    @field_validator("execution_time_limit_seconds", mode="before")
    @classmethod
    def parse_execution_budget(cls, value):
        # Native CLI option values arrive as strings. Reject bools/fractions
        # without rejecting the normal '--execution-time-limit-seconds 600'.
        if value is None or value == "None":
            return None
        if type(value) is int:
            return value
        if isinstance(value, str) and value.isascii() and value.isdecimal():
            return int(value)
        raise ValueError("execution_time_limit_seconds must be a positive integer or None")

    @model_serializer(mode="wrap")
    def serialize_execution_options(self, handler):
        result = handler(self)
        # Preserve the historical serialized request on the ordinary path.
        if not self.elastic_execution:
            result.pop("elastic_execution", None)
        if not self.elastic_inference_seed_by_slot:
            result.pop("elastic_inference_seed_by_slot", None)
        if self.execution_time_limit_seconds is None:
            result.pop("execution_time_limit_seconds", None)
        return result

    @model_validator(mode="after")
    def validate_execution_backend(self):
        if self.elastic_execution:
            if self.slurm is not None:
                raise ValueError("elastic_execution requires a deployment request without a slurm table")
            if self.clean_output_dir:
                raise ValueError("elastic_execution cannot clean an existing output namespace")
            if self.inference is not None:
                deployment = self.inference.deployment
                defaults = BaseInferenceDeploymentConfig()
                if deployment.router != defaults.router or deployment.backend_port != defaults.backend_port:
                    raise ValueError(
                        "Elastic uses direct inference endpoints. Use inference.server.port for their base port, "
                        "or a fixed routed deployment for custom inference.deployment.router or backend_port."
                    )
        elif self.elastic_allocation is not None:
            raise ValueError("elastic_allocation requires elastic_execution")
        elif self.execution_time_limit_seconds is not None:
            raise ValueError("execution_time_limit_seconds requires elastic_execution")
        elif self.elastic_inference_seed_by_slot:
            raise ValueError("elastic_inference_seed_by_slot requires elastic_execution")
        # to_vllm(extra) would let vllm_extra.seed replace every engine's derived per-slot seed.
        if self.elastic_inference_seed_by_slot and "seed" in ((self.inference and self.inference.vllm_extra) or {}):
            raise ValueError(
                "elastic_inference_seed_by_slot derives each engine's seed from inference.seed; "
                "remove inference.vllm_extra.seed and set inference.seed instead"
            )
        return self

    @model_validator(mode="after")
    def resolve_judge_prefix_sharing(self, info: ValidationInfo):
        # Reopening a resolved ordinary source must preserve the historical omission.
        if (info.context or {}).get("resolved_checkpoint_request"):
            return self
        if self.trainer.data.judge_prefix_sharing is None and any(
            getattr(env.env, "trains_judge_groups", False) for env in self.orchestrator.train.env
        ):
            self.trainer.data.judge_prefix_sharing = "auto"
        return self

    @model_validator(mode="after")
    def resolve_value_function(self):
        value_backed_baselines: list[tuple[str, str]] = []
        effective_algorithms = [
            (env.resolved_name, env.algo or self.orchestrator.algo) for env in self.orchestrator.train.env
        ] or [("orchestrator.algo", self.orchestrator.algo)]
        if self.value_function is not None:
            algorithms = [self.orchestrator.algo]
            algorithms.extend(algo for _, algo in effective_algorithms if algo is not self.orchestrator.algo)
            for algo in algorithms:
                if isinstance(algo, (GRPOAlgoConfig, DuelRLAlgoConfig)) and "baseline" not in algo.model_fields_set:
                    algo.baseline = ValueBaselineConfig()
                if (
                    isinstance(algo, GRPOAlgoConfig)
                    and algo.length_penalty is not None
                    and not algo.baseline.allows_length_penalty
                ):
                    raise ValueError("value-backed GRPO baselines cannot be combined with length_penalty yet")
            self.orchestrator.validate_environment_algorithms(value_function=True)
        for env_name, algo in effective_algorithms:
            if isinstance(algo, (GRPOAlgoConfig, DuelRLAlgoConfig)) and algo.baseline.requires_value:
                value_backed_baselines.append((env_name, algo.baseline.type))

        for env_name, algo in effective_algorithms:
            if not isinstance(algo, GRPOAlgoConfig):
                continue
            baseline = algo.baseline
            if baseline.effective_group != "leave_one_out":
                continue
            env = next((item for item in self.orchestrator.train.env if item.resolved_name == env_name), None)
            group_size = env.group_size if env is not None else self.orchestrator.group_size
            if group_size < 2:
                raise ValueError(f"{env_name}: leave_one_out baseline requires group_size >= 2")

        if self.value_function is None:
            if value_backed_baselines:
                configured = ", ".join(f"{env}={kind}" for env, kind in value_backed_baselines)
                raise ValueError(f"value-backed baselines require [value_function]; configured: {configured}")
            if self.deployment.type == "single_node" and (
                self.deployment.num_value_train_gpus or self.deployment.num_value_eval_gpus
            ):
                raise ValueError("value deployment GPUs require [value_function]")
            if self.deployment.type == "multi_node" and (
                self.deployment.num_value_train_nodes or self.deployment.num_value_eval_nodes
            ):
                raise ValueError("value deployment nodes require [value_function]")
            return self

        value = self.value_function
        loo_group_size = 1
        if value.privileged_context == "group_leave_one_out":
            group_sizes: list[int] = []
            for env_name, algo in effective_algorithms:
                if not isinstance(algo, (GRPOAlgoConfig, DuelRLAlgoConfig)):
                    continue
                env = next((item for item in self.orchestrator.train.env if item.resolved_name == env_name), None)
                group_size = env.group_size if env is not None else self.orchestrator.group_size
                if group_size < 2:
                    raise ValueError(f"{env_name}: group_leave_one_out value context requires group_size >= 2")
                group_sizes.append(group_size)
            if not group_sizes:
                raise ValueError("group_leave_one_out value context requires a value-capable training environment")
            loo_group_size = max(group_sizes)
        if value_backed_baselines and "warmup_updates" not in value.model_fields_set:
            value.warmup_updates = 1
        self._resolve_value_algorithm_config(value, effective_algorithms)
        inherit_policy_model = value.model is None
        trainer_placed_evaluator = self._resolve_value_model_config(value, loo_group_size=loo_group_size)
        self._resolve_value_deployment(value, trainer_placed_evaluator, inherit_policy_model=inherit_policy_model)
        self.orchestrator.value_function = value.model_copy(deep=True)
        return self

    def _resolve_value_algorithm_config(
        self,
        value: ValueFunctionConfig,
        effective_algorithms: list[tuple[str, AlgoConfig]],
    ) -> None:
        if not any(isinstance(algo, (GRPOAlgoConfig, DuelRLAlgoConfig)) for _, algo in effective_algorithms):
            raise ValueError("[value_function] needs at least one GRPO-family or Duel training environment")
        if value.batch_size is None:
            if self.orchestrator.batch_size is None:
                raise ValueError("value_function.batch_size must be set when the policy uses token_batch_size")
            value.batch_size = self.orchestrator.batch_size
        assert value.batch_size is not None
        algorithms = [self.orchestrator.algo, *(algo for _, algo in effective_algorithms)]
        seen: set[int] = set()
        for algo in algorithms:
            if id(algo) in seen:
                continue
            seen.add(id(algo))
            if not isinstance(algo, GRPOAlgoConfig):
                continue
            adaptive = algo.baseline.adaptive_config
            if adaptive is not None and adaptive.batch_size is None:
                adaptive.batch_size = value.batch_size
            if isinstance(algo.baseline, TetherBaselineConfig) and algo.baseline.adaptive is not None:
                assert algo.baseline.adaptive.batch_size is not None
                if algo.baseline.adaptive.position is not None:
                    algo.baseline.adaptive.position.resolve(
                        policy_seq_len=self.orchestrator.seq_len,
                        batch_size=algo.baseline.adaptive.batch_size,
                    )
        value.replay.resolve(batch_size=value.batch_size)
        if self.trainer.max_concurrent_runs != 1:
            raise ValueError("value functions currently require trainer.max_concurrent_runs=1")

    def _resolve_value_model_config(self, value: ValueFunctionConfig, *, loo_group_size: int) -> bool:
        explicit_seq_len = value.model is not None and "seq_len" in value.model.model_fields_set
        if value.model is None:
            if self.trainer.model.lora is not None:
                raise ValueError(
                    "A LoRA policy needs an explicit full-parameter critic. Set [value_function.model] "
                    "and allocate resources for the full critic, or disable the value function."
                )
            value.model = self.trainer.model.model_copy(deep=True)
            # Only the policy partitions its token sequence across context-parallel ranks.
            if value.model.cp != 1:
                value.model.cp = 1
            # This projection path is specific to policy RL. The critic uses its own value head.
            if value.model.qwen3_5_stable_packing:
                value.model.qwen3_5_stable_packing = False
        # A critic-specific topology or precision override still uses the policy's backbone and
        # context by default. Preconstructed trainer configs may not have seen shared-field propagation.
        if "name" not in value.model.model_fields_set:
            value.model.name = (
                self.model.name
                if self.model is not None and "name" not in self.trainer.model.model_fields_set
                else self.trainer.model.name
            )
        if not explicit_seq_len:
            value.model.seq_len = (
                self.seq_len
                if self.seq_len is not None and "seq_len" not in self.trainer.model.model_fields_set
                else self.trainer.model.seq_len
            )
        if value.privileged_context == "group_leave_one_out" and not explicit_seq_len:
            value.model.seq_len = max(value.model.seq_len, loo_group_size * self.orchestrator.seq_len)
        validate_value_model_capabilities(value.model, value.optim)
        if value.model.seq_len < self.orchestrator.seq_len:
            raise ValueError("value_function.model.seq_len must be at least orchestrator.seq_len")
        trainer_placed_evaluator = value.evaluator.placement == "trainer"
        if trainer_placed_evaluator and value.model.fsdp_cpu_offload:
            raise ValueError("trainer-placed value evaluation does not support FSDP CPU offload")
        if trainer_placed_evaluator and value.model.fp8:
            raise ValueError("trainer-placed value evaluation does not support FP8")
        if trainer_placed_evaluator and isinstance(value.model.ep, int) and value.model.ep != 1:
            raise ValueError("trainer-placed value evaluation does not support expert parallelism")
        if trainer_placed_evaluator and value.model.ep_comm_backend != "torch":
            raise ValueError("trainer-placed value evaluation does not support DeepEP")
        if "output_dir" not in value.model_fields_set:
            value.output_dir = self.output_dir / "value"
        if (
            value.privileged_context == "group_leave_one_out"
            and "max_pending_tokens" not in value.evaluator.model_fields_set
        ):
            value.evaluator.max_pending_tokens = max(
                value.evaluator.max_pending_tokens,
                loo_group_size * value.model.seq_len,
            )
        return trainer_placed_evaluator

    def _resolve_value_deployment(
        self,
        value: ValueFunctionConfig,
        trainer_placed_evaluator: bool,
        *,
        inherit_policy_model: bool,
    ) -> None:
        if self.deployment.type == "single_node":
            if "num_value_train_gpus" not in self.deployment.model_fields_set:
                self.deployment.num_value_train_gpus = 1
            if "num_value_eval_gpus" not in self.deployment.model_fields_set:
                self.deployment.num_value_eval_gpus = (
                    0 if trainer_placed_evaluator else value.weight_broadcast.evaluator_world_size
                )
            if trainer_placed_evaluator:
                if self.deployment.num_value_train_gpus < 1:
                    raise ValueError("trainer-placed value evaluation needs at least one value-trainer GPU")
                if self.deployment.num_value_eval_gpus != 0:
                    raise ValueError("trainer-placed value evaluation requires deployment.num_value_eval_gpus=0")
            else:
                if self.deployment.num_value_train_gpus < 1 or self.deployment.num_value_eval_gpus < 1:
                    raise ValueError("value functions need at least one value-trainer and one value-evaluator GPU")
                if self.deployment.num_value_eval_gpus != value.weight_broadcast.evaluator_world_size:
                    raise ValueError(
                        "deployment.num_value_eval_gpus must equal value_function.weight_broadcast.evaluator_world_size"
                    )
            value_gpus = self.deployment.num_value_train_gpus
            policy_gpus = self.deployment.num_train_gpus
            if not trainer_placed_evaluator:
                endpoint_ports = [urlparse(endpoint).port for endpoint in value.evaluator.base_url]
                if len(endpoint_ports) != len(set(endpoint_ports)):
                    raise ValueError("single-node value evaluator replicas must use distinct ports")
                reserved_ports = {
                    value.transport.port,
                    value.weight_broadcast.port,
                    value.weight_broadcast.control_port,
                }
                if any(port in reserved_ports for port in endpoint_ports):
                    raise ValueError("single-node value evaluator port conflicts with value transport or weights")
            self.deployment.validate_gpu_count()
        else:
            if "num_value_train_nodes" not in self.deployment.model_fields_set:
                self.deployment.num_value_train_nodes = 1
            if "num_value_eval_nodes" not in self.deployment.model_fields_set:
                self.deployment.num_value_eval_nodes = 0 if trainer_placed_evaluator else 1
            if trainer_placed_evaluator:
                if self.deployment.num_value_train_nodes < 1:
                    raise ValueError("trainer-placed value evaluation needs at least one value-trainer node")
                if self.deployment.num_value_eval_nodes != 0:
                    raise ValueError("trainer-placed value evaluation requires deployment.num_value_eval_nodes=0")
            else:
                if self.deployment.num_value_train_nodes < 1 or self.deployment.num_value_eval_nodes < 1:
                    raise ValueError("value functions need at least one value-trainer and one value-evaluator node")
                # Evaluator nodes host one replica by default; value training may
                # still use every GPU on its dedicated nodes.
                expected_evaluators = self.deployment.num_value_eval_nodes
                if expected_evaluators != value.weight_broadcast.evaluator_world_size:
                    raise ValueError(
                        "multi-node value evaluator GPUs must equal value_function.weight_broadcast.evaluator_world_size"
                    )
            value_trainer_ports = [("value_function.transport.port", value.transport.port)]
            if trainer_placed_evaluator:
                value_trainer_ports.append(("value_function.evaluator.port", value.evaluator.port))
            else:
                value_trainer_ports.extend(
                    [
                        ("value_function.weight_broadcast.port", value.weight_broadcast.port),
                        ("value_function.weight_broadcast.control_port", value.weight_broadcast.control_port),
                    ]
                )
            for field, port in value_trainer_ports:
                if port == VALUE_TRAIN_RDZV_PORT:
                    raise ValueError(
                        f"{field} conflicts with reserved multi-node value-trainer rendezvous port "
                        f"{VALUE_TRAIN_RDZV_PORT}"
                    )
            value_gpus = self.deployment.num_value_train_nodes * self.deployment.gpus_per_node
            policy_gpus = self.deployment.num_train_nodes * self.deployment.gpus_per_node

        assert value.model is not None
        if inherit_policy_model:
            value.model.dp_replicate = (
                1 if trainer_placed_evaluator else self._inherited_value_replicas(policy_gpus, value_gpus)
            )
        if trainer_placed_evaluator and value.model.dp_replicate != 1:
            raise ValueError("trainer-placed value evaluation requires value_function.model.dp_replicate=1")
        if value.model.dp_replicate < 1 or value_gpus < 1 or value_gpus % value.model.dp_replicate:
            raise ValueError("value trainer world size must be divisible by value_function.model.dp_replicate")
        if isinstance(value.model.ep, int):
            value_island = value_gpus // value.model.dp_replicate
            if value.model.ep < 1 or value_island % value.model.ep:
                raise ValueError("value_function.model.ep must divide the value trainer FSDP island")

    def _inherited_value_replicas(self, policy_gpus: int, value_gpus: int) -> int:
        """Preserve an authored policy FSDP group width within the critic's fixed allocation."""
        policy_replicas = self.deployment.fsdp_replica_count if self.deployment.type == "multi_node" else None
        if policy_replicas is None:
            if "dp_replicate" not in self.trainer.model.model_fields_set:
                return 1
            policy_replicas = self.trainer.model.dp_replicate
        if policy_replicas < 1 or policy_gpus < 1 or policy_gpus % policy_replicas:
            raise ValueError(f"policy trainer world of {policy_gpus} GPUs cannot form {policy_replicas} FSDP groups")
        group_gpus = policy_gpus // policy_replicas
        if value_gpus <= group_gpus:
            return 1
        if value_gpus % group_gpus:
            raise ValueError(
                f"value trainer world of {value_gpus} GPUs cannot tile inherited policy FSDP groups of "
                f"{group_gpus} GPUs; choose a compatible allocation or supply a value_function.model "
                "with its own dp_replicate"
            )
        return value_gpus // group_gpus

    @model_validator(mode="after")
    def auto_setup_infer_nodes(self):
        if self.deployment.type != "multi_node":
            return self

        if self.inference is None:
            inferred_nodes = 0
        elif self.inference.deployment.type == "multi_node":
            inferred_nodes = self.inference.deployment.num_nodes
        elif self.inference.deployment.type == "disaggregated":
            inferred_nodes = self.inference.deployment.num_nodes
        else:
            inferred_nodes = 1

        if self.deployment.num_infer_nodes is None:
            self.deployment.num_infer_nodes = inferred_nodes
        elif (
            self.inference is not None
            and self.inference.deployment.type == "multi_node"
            and self.deployment.num_infer_nodes != inferred_nodes
        ):
            raise ValueError(
                f"deployment.num_infer_nodes ({self.deployment.num_infer_nodes}) must equal "
                f"inference.deployment.num_nodes ({inferred_nodes}) for multi-node inference."
            )
        return self

    @model_validator(mode="after")
    def validate_deployment(self):
        if self.deployment.type == "single_node":
            ema_width = self.deployment.num_ema_gpus
            policy_width = self.deployment.num_train_gpus
        else:
            ema_width = self.deployment.num_ema_nodes
            policy_width = self.deployment.num_train_nodes
        if ema_width:
            if ema_width != policy_width:
                # A different-sized group starts with a single FSDP island and resolves
                # EP against its own rank count. An explicit scorer layout wins.
                requested = self.trainer.ema_parallel or EMAParallelConfig()
                self.trainer.ema_parallel = EMAParallelConfig.model_validate(
                    {"dp_replicate": 1, "cp": 1, "ep": "auto", "ep_comm_backend": "torch"}
                    | requested.model_dump(exclude_none=True)
                )
            self.trainer.dedicated_ema = True
            self.trainer.validate_ema_kl()
        elif self.trainer.dedicated_ema or self.trainer.ema_parallel is not None:
            raise ValueError("Dedicated EMA settings require a positive deployment EMA allocation")

        if self.deployment.type == "multi_node":
            if self.slurm is None and not self.elastic_execution:
                raise ValueError("Must use SLURM for multi-node deployment.")
            num_infer_nodes = self.deployment.infer_nodes_per_replica
            if num_infer_nodes > 0 and not self.inference:
                raise ValueError("Must configure inference when using multi-node deployment with inference nodes.")
            if num_infer_nodes == 0 and self.inference:
                raise ValueError(
                    "Cannot configure inference with num_infer_nodes = 0. "
                    "Either set num_infer_nodes > 0 or remove the inference config."
                )
            if num_infer_nodes == 0 and not self.trainer.data.fake and not self.bench:
                raise ValueError(
                    "Must use fake data (trainer.data.fake or bench = true) when num_infer_nodes = 0, "
                    "since no orchestrator or inference server will be running."
                )
        return self

    @model_validator(mode="after")
    def validate_enough_devices_for_nccl(self):
        if self.deployment.type == "single_node":
            if self.trainer.weight_broadcast.type == "nccl":
                if self.deployment.num_train_gpus + self.deployment.num_infer_gpus < 2:
                    raise ValueError(
                        "NCCL weight broadcast requires at least 2 GPUs to build the broadcast process group."
                    )
        return self

    @model_validator(mode="after")
    def validate_quantize_in_weight_transfer(self):
        if self.weight_broadcast is None or not self.weight_broadcast.quantize_in_weight_transfer:
            return self

        if self.weight_broadcast.type != "nccl":
            raise ValueError("weight_broadcast.quantize_in_weight_transfer requires weight_broadcast.type = 'nccl'.")

        if self.inference is None:
            raise ValueError("weight_broadcast.quantize_in_weight_transfer requires an inference config.")

        if self.trainer.model.impl != "custom":
            raise ValueError("weight_broadcast.quantize_in_weight_transfer requires trainer.model.impl = 'custom'.")

        return self

    ### Auto-setup shared configs (before sub-config construction)

    @model_validator(mode="before")
    @classmethod
    def auto_setup_shared_configs(cls, data: Any) -> Any:
        """Propagate shared top-level fields into sub-config dicts before sub-configs
        are constructed. See ``validation.propagate_shared_fields`` for the full
        propagation table, transforms, and the mutex rule.
        """
        return propagate_shared_fields(data)

    ### Validate shared configs (after sub-config construction)

    @model_validator(mode="after")
    def validate_shared_configs(self):
        """Validate consistency of shared configs across trainer, orchestrator, and inference."""
        checkpoints = (self.ckpt, self.trainer.ckpt, self.orchestrator.ckpt)
        if any(ckpt is not None and ckpt.resume_step is not None for ckpt in checkpoints):
            omitted_on_resume(self.trainer.model)
            for value in (self.value_function, self.orchestrator.value_function):
                if value is not None:
                    omitted_on_resume(value.model)
        validate_shared_output_dir(self.trainer, self.orchestrator)
        validate_shared_model_name(self.trainer, self.orchestrator, self.inference)
        validate_shared_tokenizer(self.trainer, self.orchestrator, self.inference)
        learner_name = self.trainer.tokenizer.name or self.trainer.model.name
        if self.orchestrator.learner_tokenizer_name not in (None, learner_name):
            raise ValueError("orchestrator.learner_tokenizer_name must match the trainer tokenizer")
        if learner_name != self.orchestrator.tokenizer.name:
            self.orchestrator.learner_tokenizer_name = learner_name
        validate_shared_max_steps(self.trainer, self.orchestrator)
        validate_shared_seq_len(self.trainer, self.orchestrator)
        validate_shared_ckpt_config(self.trainer, self.orchestrator)
        validate_shared_wandb_config(self.trainer, self.orchestrator)
        for env in self.orchestrator.train.env:
            if env.algo.type == "duel_rl" and self.inference is not None:
                task = getattr(env.env.taskset, "task", None)
                settings = getattr(task, "duel_rl", None)
                if settings is not None and self.inference.model.max_model_len != settings.inference_context:
                    raise ValueError("duel_rl inference_context must match inference max_model_len")
        return self

    @model_validator(mode="after")
    def configure_rollout_credit_audit(self):
        scopes = (self, self.orchestrator, self.trainer)
        if not any(scope.rollout_credit_audit for scope in scopes):
            return self
        if any("rollout_credit_audit" in scope.model_fields_set and not scope.rollout_credit_audit for scope in scopes):
            raise ValueError("Conflicting rollout_credit_audit settings between RL components")
        if (
            self.bench
            or self.trainer.max_concurrent_runs != 1
            or self.trainer.data.fake is not None
            or self.trainer.bench
        ):
            raise ValueError("rollout_credit_audit requires one policy run with real rollout transport")
        envs = self.orchestrator.train.env
        if not envs or any(env.algo.type != "duel_rl" for env in envs):
            raise ValueError("rollout_credit_audit requires Duel RL training environments")
        seq_len = self.trainer.model.seq_len
        if self.orchestrator.rollout_credit_audit_seq_len not in (None, seq_len):
            raise ValueError("rollout_credit_audit_seq_len must match trainer.model.seq_len")
        for scope in scopes:
            scope.rollout_credit_audit = True
        self.orchestrator.rollout_credit_audit_seq_len = seq_len
        return self

    def _default_policy_nccl_port_in_use(self) -> bool:
        """Whether a service on the same host already owns the default policy NCCL port."""
        assert self.inference is not None
        listener = self.inference.local_listener
        used: set[int | None] = {listener.port} if listener is not None else set()
        value = self.value_function
        if value is not None:
            # The critic keeps its own transport and weight link; only its ports matter here.
            used.add(value.transport.port)
            if value.evaluator.placement == "trainer":
                used.add(value.evaluator.port)
            else:
                used.update((value.weight_broadcast.port, value.weight_broadcast.control_port))
                used.update(urlparse(endpoint).port for endpoint in value.evaluator.base_url)
        return SharedWeightBroadcastConfig().port in used

    def _defaults_to_nccl(self) -> bool:
        """Whether an unset policy transport resolves to NCCL; the rule is documented in docs/overview.md."""
        inference = self.inference
        # Elastic selection is decided separately. Without a launched server the receivers are not ours to wire.
        if self.elastic_execution or inference is None:
            return False
        # An authored transport on the parent or any role is final, including an empty table or explicit null.
        roles = (self, self.trainer, self.orchestrator, inference)
        if any("weight_broadcast" in role.model_fields_set for role in roles):
            return False
        # No receiver would join: benchmark and fake-data trainers run without a relaying orchestrator.
        if (
            self.bench
            or self.orchestrator.bench
            or self.trainer.bench is not None
            or self.trainer.data.fake is not None
        ):
            return False
        # The launched server only receives weights when some training environment samples the live policy.
        if not self.orchestrator.any_policy_sourced:
            return False
        # Authored client routes mean manually or externally managed inference.
        client = self.orchestrator.model.client
        if "base_url" in client.model_fields_set or client.admin_base_url:
            return False
        if client.router_url is not None or client.elastic is not None:
            return False
        # The checkpoint-format stream carries the entire policy, including composite model weights.
        model = self.trainer.model
        if self.trainer.max_concurrent_runs != 1:
            return False
        if model.fp8 or model.lora is not None or model.debug.num_layers is not None:
            return False
        if self.orchestrator.model.lora is not None or inference.enable_lora:
            return False
        # Expert-parallel ranks and vllm_extra entries outside the scheduler allowlist need an explicit choice.
        if inference.enable_expert_parallel:
            return False
        if not all(_vllm_extra_allows_default_nccl(key) for key in inference.vllm_extra or {}):
            return False
        tp = inference.parallel.tp
        if self.deployment.type == "single_node":
            if inference.deployment.type != "single_node":
                return False
            if min(self.deployment.num_train_gpus, self.deployment.num_infer_gpus) < 1:
                return False
            if self.deployment.num_infer_gpus % tp != 0:
                return False
            if self._default_policy_nccl_port_in_use():
                return False
            ranks_per_host = self.deployment.num_infer_gpus // tp
        else:
            # The managed Slurm launcher starts gpus_per_node / tp servers on every inference node.
            if inference.deployment.type == "disaggregated":
                return False
            if self.deployment.num_train_nodes < 1 or self.deployment.infer_nodes_per_replica < 1:
                return False
            if self.deployment.gpus_per_node % tp != 0:
                return False
            ranks_per_host = self.deployment.gpus_per_node // tp
        # A different local DP count leaves allocated GPUs outside the group the trainer waits for.
        dp_local = inference.data_parallel_size_local
        return dp_local is None or dp_local == ranks_per_host

    @model_validator(mode="after")
    def match_policy_lm_head_precision(self):
        model = self.trainer.model
        if self.inference is not None and "lm_head_fp32_logits" not in model.model_fields_set:
            args = self.inference.to_vllm(self.inference.vllm_extra)
            worker_config = getattr(args, "additional_config", None) or {}
            model.lm_head_fp32_logits = bool(worker_config.get("fp32_lm_head", False))
        return self

    @model_validator(mode="after")
    def configure_sampler_evidence(self):
        loss = self.trainer.loss
        centering = loss.score_centering if isinstance(loss, ReinforceLossConfig) else None
        replay = isinstance(loss, SamplerReplayLossConfig)
        if centering is None and not replay:
            return self

        from prime_rl.configs.sampler_objectives import configure_centering, configure_replay, configure_requests

        if replay:
            configure_replay(self, loss)
            configure_requests(self.orchestrator.train.env, {"sampler_replay": True})
        else:
            configure_centering(self.inference, centering.top_k)
            configure_requests(self.orchestrator.train.env, {"score_centering_top_k": centering.top_k})
        return self

    @model_validator(mode="after")
    def auto_setup_weight_broadcast(self):
        """Auto-setup shared weight broadcast config for trainer, orchestrator, and inference."""
        if self._defaults_to_nccl():
            # Record the resolved transport so the saved rl.json reloads to the same configuration.
            self.weight_broadcast = SharedWeightBroadcastConfig(type="nccl")
        shared = self.weight_broadcast
        if shared is not None:
            if shared.type == "nccl":
                if self.inference is None:
                    inference_world_size = 1
                elif self.deployment.type == "single_node":
                    # auto_setup_deployment fills DP so that dp * tp == num_infer_gpus (or fails validation).
                    inference_world_size = self.deployment.num_infer_gpus
                else:
                    inference_world_size = self.inference.parallel.dp * self.inference.parallel.tp
                self.trainer.weight_broadcast = TrainerNCCLWeightBroadcastConfig(
                    type=shared.type,
                    inference_world_size=inference_world_size,
                    port=shared.port,
                    timeout=shared.timeout,
                    quantize_in_weight_transfer=shared.quantize_in_weight_transfer,
                )
                self.orchestrator.weight_broadcast = OrchestratorNCCLWeightBroadcastConfig(
                    type=shared.type,
                    port=shared.port,
                    timeout=shared.timeout,
                    inference_world_size=inference_world_size,
                    quantize_in_weight_transfer=shared.quantize_in_weight_transfer,
                )
            elif shared.type == "filesystem":
                self.trainer.weight_broadcast = TrainerFileSystemWeightBroadcastConfig()
                self.orchestrator.weight_broadcast = OrchestratorFileSystemWeightBroadcastConfig()
            # The shared transport replaces the one validated when the trainer was parsed.
            self.trainer.validate_ema_kl()
            if self.inference is not None:
                self.inference.weight_broadcast = InferenceWeightBroadcastConfig(type=shared.type)

        if self.inference is not None and self.trainer.weight_broadcast.type == "nccl":
            self.trainer.weight_broadcast.receiver_backend = self.inference.backend
        validate_shared_weight_broadcast(self.trainer, self.orchestrator, self.inference)

        return self

    @model_validator(mode="after")
    def validate_eplb_requires_quantized_weight_transfer(self):
        if self.inference is None or not self.inference.enable_eplb:
            return self

        # TODO(matej): check if weight reloading works itself before supporting EPLB without quantized transfer.
        trainer_weight_broadcast = self.trainer.weight_broadcast
        if trainer_weight_broadcast.type != "nccl" or not trainer_weight_broadcast.quantize_in_weight_transfer:
            raise ValueError(
                "inference.enable_eplb requires weight_broadcast.type = 'nccl' and "
                "weight_broadcast.quantize_in_weight_transfer = true."
            )

        return self

    @model_validator(mode="after")
    def auto_setup_bench(self):
        if self.bench:
            self.trainer.bench = BenchConfig()
            self.orchestrator.bench = True
            if self.trainer.data.fake is None:
                self.trainer.data.fake = FakeDataLoaderConfig()
            if self.deployment.type == "single_node":
                trainer_ranks = self.deployment.num_train_gpus
            else:
                trainer_ranks = self.deployment.num_train_nodes * self.deployment.gpus_per_node
            cp = self.trainer.model.cp
            if trainer_ranks < 1 or trainer_ranks % cp:
                raise ValueError(f"Benchmark trainer ranks ({trainer_ranks}) must form whole CP groups of {cp}")
            data_ranks = trainer_ranks // cp
            fake = self.trainer.data.fake
            if fake.batch_size is None:
                size = self.orchestrator.batch_size or 32
                if self.orchestrator.batch_size is None or "batch_size" not in self.orchestrator.model_fields_set:
                    # The rollout benchmark runs independently. Preserve the historical full rows per trainer rank.
                    size = max(1, size // data_ranks) * data_ranks
                fake.batch_size = size
            if fake.batch_size % data_ranks:
                raise ValueError(
                    f"Fake global batch size {fake.batch_size} must be divisible by data-parallel size {data_ranks}"
                )

        trainer_bench_enabled = self.trainer.bench is not None
        if trainer_bench_enabled != self.orchestrator.bench:
            raise ValueError(
                f"Trainer benchmark mode ({self.trainer.bench}) and orchestrator benchmark mode "
                f"({self.orchestrator.bench}) must match. Use the top-level bench = true to set both."
            )

        return self

    @model_validator(mode="after")
    def auto_setup_lora(self):
        if self.trainer.model.lora is not None:
            if self.trainer.weight_broadcast.type == "nccl":
                raise ValueError("NCCL weight broadcast does not support LoRA yet.")

            if self.orchestrator.model.lora is None:
                from prime_rl.configs.orchestrator import LoRAConfig

                self.orchestrator.model.lora = LoRAConfig()

            if (
                self.orchestrator.model.lora.rank is not None
                and self.orchestrator.model.lora.rank != self.trainer.model.lora.rank
            ):
                raise ValueError(
                    f"orchestrator.model.lora.rank ({self.orchestrator.model.lora.rank}) conflicts with "
                    f"trainer.model.lora.rank ({self.trainer.model.lora.rank}). "
                    f"Remove orchestrator.model.lora.rank to inherit from trainer, or update trainer.model.lora.rank to match."
                )

            if (
                self.orchestrator.model.lora.alpha is not None
                and self.orchestrator.model.lora.alpha != self.trainer.model.lora.alpha
            ):
                raise ValueError(
                    f"orchestrator.model.lora.alpha ({self.orchestrator.model.lora.alpha}) conflicts with "
                    f"trainer.model.lora.alpha ({self.trainer.model.lora.alpha}). "
                    f"Remove orchestrator.model.lora.alpha to inherit from trainer, or update trainer.model.lora.alpha to match."
                )

            if self.orchestrator.model.lora.rank is None:
                self.orchestrator.model.lora.rank = self.trainer.model.lora.rank

            if self.orchestrator.model.lora.alpha is None:
                self.orchestrator.model.lora.alpha = self.trainer.model.lora.alpha

            if self.orchestrator.model.lora.name is None:
                self.orchestrator.model.lora.name = (
                    f"r{self.orchestrator.model.lora.rank}-a{self.orchestrator.model.lora.alpha}"
                )

            if self.inference is not None:
                self.inference.enable_lora = True
                self.inference.max_lora_rank = self.trainer.model.lora.rank
            else:
                warnings.warn(
                    "LoRA is enabled, but inference is not configured. When manually starting the inference server, "
                    "make sure to set --enable_lora and --max-lora-rank.",
                    stacklevel=2,
                )

        return self

    @model_validator(mode="after")
    def auto_setup_router_replay(self):
        if self.trainer.enable_router_replay:
            if self.inference is not None:
                if self.inference.enable_return_routed_experts is False:
                    warnings.warn(
                        "Router replay is enabled, but inference.enable_return_routed_experts is False. Setting to True.",
                        stacklevel=2,
                    )
                self.inference.enable_return_routed_experts = True
            else:
                warnings.warn(
                    "Router replay is enabled, but inference is not configured. When manually starting the inference server, make sure to pass `--enable-return-routed-experts` to the vLLM server.",
                    stacklevel=2,
                )
        return self

    @model_validator(mode="after")
    def validate_llmd_no_routed_experts(self):
        """Reject routed-expert return with the llm-d router (breaks P/D, unverified for multi-node).

        Runs after ``auto_setup_router_replay`` so it also catches the
        ``trainer.enable_router_replay`` path, which sets the inference flag here
        (after InferenceConfig's own validators, which therefore miss it).
        """
        if self.inference is not None and self.inference.enable_return_routed_experts:
            router = getattr(self.inference.deployment, "router", None)
            if router is not None and router.type == "llm-d":
                raise ValueError(
                    "The llm-d router backend does not support routed-expert return "
                    "(inference.enable_return_routed_experts / trainer.enable_router_replay): it "
                    "breaks P/D and is unverified for multi-node. Use router type 'vllm-router' "
                    "for router-replay runs."
                )
        return self

    @model_validator(mode="after")
    def validate_router_replay_without_kv_offload(self):
        if (
            self.trainer.enable_router_replay
            and self.inference is not None
            and self.inference.kv_cache_offload is not None
        ):
            raise ValueError(
                "Router replay with inference.kv_cache_offload is not supported. "
                "External KV cache hits do not carry routed-expert decisions."
            )
        return self

    @model_validator(mode="after")
    def validate_mooncake_offload_requires_slurm(self):
        if (
            self.slurm is None
            and self.inference is not None
            and self.inference.kv_cache_offload is not None
            and self.inference.kv_cache_offload.type == "mooncake"
        ):
            raise ValueError(
                "Mooncake KV offload requires SLURM — the per-node store is launched by the sbatch "
                "template. Use inference.kv_cache_offload.type='native' for local runs."
            )
        return self

    @model_validator(mode="after")
    def auto_setup_deployment(self):
        if self.deployment.type == "single_node":  # single-node
            # set num_train_workers to the number of data replicas
            non_data_parallel_size = self.trainer.model.cp
            if self.deployment.num_train_gpus > 1:
                self.orchestrator.num_train_workers = self.deployment.num_train_gpus // non_data_parallel_size

            # fill up inference capacity with dp ranks
            if self.inference is not None:
                num_infer_gpus = self.deployment.num_infer_gpus
                if num_infer_gpus != self.inference.parallel.dp * self.inference.parallel.tp:
                    assert num_infer_gpus % self.inference.parallel.tp == 0, (
                        "Number of inference GPUs must be divisible by the tensor parallel size"
                    )
                    self.inference.parallel.dp = num_infer_gpus // self.inference.parallel.tp
                # Ensure api_server_count matches DP so all workers are created.
                # Without this, the NCCL broadcast group expects dp*tp workers
                # but only api_server_count*tp exist, causing a deadlock.
                dp = self.inference.parallel.dp
                if self.inference.api_server_count < dp and not self.inference.enable_lora:
                    self.inference.api_server_count = dp

        elif self.deployment.type == "multi_node":  # multi-node
            self.orchestrator.num_train_workers = self.deployment.num_train_nodes * self.deployment.gpus_per_node

            if (
                self.inference is not None
                and self.inference.parallel.tp > self.deployment.gpus_per_node
                and self._uses_builtin_slurm_template()
            ):
                raise ValueError("inference.parallel.tp exceeds deployment.gpus_per_node for the Slurm launcher")

            if (replicas := self.deployment.fsdp_replica_count) is not None:
                self.trainer.model.dp_replicate = replicas

            if (
                self.inference is not None
                and self.inference.enable_expert_parallel
                and self.inference.deployment.type != "disaggregated"
            ):
                inference_tp = self.inference.parallel.tp
                if self.deployment.gpus_per_node % inference_tp != 0:
                    raise ValueError(
                        "deployment.gpus_per_node must be divisible by inference.parallel.tp "
                        "when inference.enable_expert_parallel is enabled in multi-node deployment."
                    )

                inferred_dp_local = self.deployment.gpus_per_node // inference_tp
                total_infer_gpus = self.deployment.infer_nodes_per_replica * self.deployment.gpus_per_node
                expected_global_world_size = self.inference.parallel.dp * inference_tp
                if expected_global_world_size != total_infer_gpus:
                    raise ValueError(
                        "For multi-node expert parallel inference, inference.parallel.dp * inference.parallel.tp "
                        f"must match total inference GPUs ({total_infer_gpus}), got {expected_global_world_size}."
                    )

                if self.inference.data_parallel_size_local is None:
                    self.inference.data_parallel_size_local = inferred_dp_local
                elif self.inference.data_parallel_size_local != inferred_dp_local:
                    raise ValueError(
                        "inference.data_parallel_size_local must equal deployment.gpus_per_node / inference.parallel.tp "
                        f"({inferred_dp_local}) when inference.enable_expert_parallel is enabled in multi-node deployment."
                    )

                if not self.inference.enable_lora and self.inference.api_server_count == self.inference.parallel.dp:
                    self.inference.api_server_count = inferred_dp_local

            # Auto-infer DP and api_server_count for standard multi-node inference.
            # Without EP, vLLM only creates api_server_count * tp workers per node,
            # not gpus_per_node workers. If DP isn't set, the broadcast group expects
            # more workers than exist, deadlocking NCCL init.
            if (
                self.inference is not None
                and self.inference.backend == "vllm"
                and not self.inference.enable_expert_parallel
                and self.inference.deployment.type != "disaggregated"
            ):
                dp_per_node = self.deployment.gpus_per_node // self.inference.parallel.tp
                if self.inference.parallel.dp == 1 and dp_per_node > 1:
                    self.inference.parallel.dp = dp_per_node
                if self.inference.data_parallel_size_local is None and dp_per_node > 1:
                    self.inference.data_parallel_size_local = dp_per_node
                if self.inference.api_server_count == 1 and dp_per_node > 1:
                    self.inference.api_server_count = dp_per_node

            if self.weight_broadcast is not None and self.weight_broadcast.type == "nccl":
                workers_per_node = self.deployment.gpus_per_node
                if self.inference is not None and self._uses_builtin_slurm_template():
                    # The template starts only complete TP groups in both regular and P/D serving.
                    tp = self.inference.parallel.tp
                    workers_per_node = (workers_per_node // tp) * tp
                total_infer_workers = self.deployment.total_infer_nodes * workers_per_node
                assert self.trainer.weight_broadcast.type == "nccl"
                self.trainer.weight_broadcast.host = "0.0.0.0"
                self.trainer.weight_broadcast.inference_world_size = total_infer_workers
                assert self.orchestrator.weight_broadcast.type == "nccl"
                self.orchestrator.weight_broadcast.inference_world_size = total_infer_workers

        if self.trainer.dedicated_ema:
            if self.deployment.type == "single_node":
                widths = self.deployment.num_train_gpus, self.deployment.num_ema_gpus
            else:
                widths = (
                    self.deployment.num_train_nodes * self.deployment.gpus_per_node,
                    self.deployment.num_ema_nodes * self.deployment.gpus_per_node,
                )
            for role, model, width in zip(
                ("Policy", "Dedicated EMA"), (self.trainer.model, self.trainer.ema_model_config()), widths, strict=True
            ):
                if width % (model.dp_replicate * model.cp):
                    raise ValueError(f"{role} width must fit complete replica and CP groups")
                if (
                    isinstance(model.ep, int)
                    and model.ep > 1
                    and (model.ep % model.cp or (width // model.dp_replicate) % model.ep)
                ):
                    raise ValueError(f"{role} EP must divide its FSDP island and contain a full CP group")

        return self

    def _uses_builtin_slurm_template(self) -> bool:
        if self.elastic_execution or self.slurm is None:
            return False
        if self.slurm.template_path is None:
            return True
        templates_dir = find_package_resource("templates")
        name = BUILTIN_RL_TEMPLATES[self.deployment.type]
        return templates_dir is not None and self.slurm.template_path.resolve() == (templates_dir / name).resolve()

    @model_validator(mode="after")
    def auto_setup_disaggregated_inference(self):
        """Auto-setup for disaggregated P/D inference within a multi-node deployment."""
        if self.inference is None or self.inference.deployment.type != "disaggregated":
            return self
        if self.deployment.type != "multi_node":
            return self

        infer_deploy = self.inference.deployment
        expected_infer_nodes = infer_deploy.num_nodes
        if self.deployment.infer_nodes_per_replica != expected_infer_nodes:
            raise ValueError(
                f"deployment.num_infer_nodes ({self.deployment.num_infer_nodes}) must equal the derived "
                f"disaggregated inference nodes per replica ({expected_infer_nodes})."
            )

        if "inference_metrics_roles" not in self.orchestrator.model_fields_set:
            # External-LB: one admin client per DP rank, so roles expand per rank
            # (stride = dp_local = gpus_per_node / tp). ADMIN_URLS lists all prefill
            # ranks, then all decode ranks, per replica — match that order.
            stride = self.deployment.gpus_per_node // self.inference.parallel.tp
            role_order = ["prefill"] * (infer_deploy.num_prefill_nodes * stride) + ["decode"] * (
                infer_deploy.num_decode_nodes * stride
            )
            self.orchestrator.inference_metrics_roles = role_order * self.deployment.num_infer_replicas
        return self

    @model_validator(mode="after")
    def auto_setup_inference_client(self):
        """Auto-configure the orchestrator policy client from the inference server config.

        Direct single-node runs expose all local DP ranks behind one base URL,
        so pin logical clients with ``X-data-parallel-rank``. Multi-node SLURM
        runs expose a vllm-router URL instead; the router balances across
        per-rank backend URLs and forwards request headers, so the orchestrator
        must not inject a DP-rank header there. Local fixed runs derive the
        default client route from the listener that the launcher actually starts.
        """
        if self.inference is None:
            return self
        client = self.orchestrator.model.client
        sglang = self.inference.backend == "sglang"
        if "dp_rank_count" not in client.model_fields_set:
            if self.deployment.type == "multi_node" or sglang:
                client.dp_rank_count = 1
            else:
                client.dp_rank_count = self.inference.data_parallel_size_local or self.inference.parallel.dp
        local = self.deployment.type == "single_node" and not self.elastic_execution
        listener = self.inference.local_listener if local else None
        if local and not client.is_elastic and listener is not None and listener.scheme:
            # vLLM places all DP ranks behind one listener; SGLang starts a listener per TP group.
            replicas = self.inference.parallel.dp if sglang else 1
            urls = [listener.local_client_url(k) for k in range(replicas)]
            # Older resolved SGLang configs wrote the bind host verbatim, including
            # wildcard and unbracketed IPv6 addresses. Recognize that exact list.
            server = self.inference.server
            legacy_urls = [f"http://{server.host or 'localhost'}:{server.port + k}/v1" for k in range(replicas)]
            if sglang and listener.host.lower().rstrip(".") == "localhost":
                # Earlier resolved requests chose IPv4 for this explicit Uvicorn bind.
                ipv4_urls = [f"http://127.0.0.1:{listener.port + k}/v1" for k in range(replicas)]
                if client.base_url == ipv4_urls:
                    urls = ipv4_urls
            if "base_url" not in client.model_fields_set or (sglang and client.base_url == legacy_urls):
                client.base_url = urls
                self.orchestrator.validate_task_rollout_context()
            elif sglang and client.base_url != urls:
                raise ValueError(f"SGLang serves {urls}; match or unset orchestrator.model.client.base_url")
        elif local and not client.is_elastic and "base_url" not in client.model_fields_set:
            raise ValueError(
                "Cannot derive a direct policy API URL. Set orchestrator.model.client.base_url explicitly."
            )
        elif not local and not self.orchestrator.any_policy_sourced and "base_url" not in client.model_fields_set:
            client.base_url = [self.inference.server.local_client_url()]
            self.orchestrator.validate_task_rollout_context()
        if listener is not None:
            self.orchestrator.fixed_sglang = sglang
            stock_submission = self._uses_builtin_slurm_template()
            families = wildcard_families(listener.host, sglang=sglang, local=not stock_submission)
            if stock_submission and families == (4, 6):
                # The stock script reloads RLConfig on the compute node, whose vLLM socket may be IPv6-only.
                families = (6,)
            ports = list(range(listener.port, listener.port + (self.inference.parallel.dp if sglang else 1)))
            self.orchestrator.local_policy_sockets = [(listener.host, port) for port in ports]
            if families:
                self.orchestrator.local_policy_wildcard_families = dict.fromkeys(ports, families)
            if not sglang:
                self.orchestrator.validate_policy_routes(
                    [
                        f"http://{loopback}:{listener.port}/v1"
                        for family, loopback in ((4, "127.0.0.1"), (6, "[::1]"))
                        if family in families
                    ],
                    sglang=False,
                    managed_policy=True,
                    ipv4_wildcard_ports=ports if 4 in families else (),
                )
        return self

    @model_validator(mode="after")
    def validate_sglang_inference(self):
        """Check the worker capabilities and the topology owned by this launcher."""
        inference = self.inference
        if inference is None or inference.backend != "sglang":
            return self
        if self.trainer.model.lora is not None or self.orchestrator.model.lora is not None:
            raise ValueError("SGLang rollout workers do not support runtime LoRA adapters")
        inference.check_sglang_profile(elastic=self.elastic_execution)
        client = self.orchestrator.model.client
        if client.dp_rank_count != 1:
            raise ValueError("SGLang endpoints are independent; orchestrator.model.client.dp_rank_count must be 1")
        if self.elastic_execution:
            # The owner discovers the policy endpoints after placement. Static config URLs can be placeholders.
            self.orchestrator.validate_policy_routes([], sglang=True, managed_policy=True)
            return self
        stock_multi = self.deployment.type == "multi_node" and self._uses_builtin_slurm_template()
        local = self.deployment.type == "single_node"
        # Stock Slurm learns its serving hostnames at allocation time, then checks
        # the child with those actual URLs. Inherited policy seats are known now.
        urls = [] if stock_multi else [*client.base_url, *(client.admin_base_url or [])]
        if client.is_elastic:
            # DNS supplies the inherited client. The fixed listeners can still
            # be named explicitly by an independent seat or teacher.
            urls = [inference.server.local_client_url(k) for k in range(inference.parallel.dp)] if local else []
        self.orchestrator.validate_policy_routes(
            urls,
            sglang=True,
            managed_policy=not client.is_elastic and (local or stock_multi),
            ipv4_wildcard_ports=self.orchestrator.local_policy_ipv4_wildcard_ports if local else (),
        )
        if self.orchestrator.weight_broadcast.type != "nccl":
            raise ValueError("SGLang requires an orchestrator NCCL publisher")
        self.orchestrator.weight_broadcast.endpoint_tp = inference.parallel.tp
        broadcast = self.trainer.weight_broadcast
        if broadcast.type != "nccl" or broadcast.quantize_in_weight_transfer:
            raise ValueError("SGLang requires checkpoint-format NCCL weight broadcast")
        if broadcast.inference_world_size > SGLANG_MAX_INFERENCE_RANKS:
            raise ValueError(f"SGLang publication supports at most {SGLANG_MAX_INFERENCE_RANKS} inference ranks")
        if self.deployment.type == "multi_node":
            if self.deployment.gpus_per_node % inference.parallel.tp:
                raise ValueError("deployment.gpus_per_node must be divisible by inference.parallel.tp for SGLang")
            if inference.deployment.backend_port + self.deployment.gpus_per_node // inference.parallel.tp - 1 > 65535:
                raise ValueError("SGLang endpoint ports must be within the TCP port range")
        elif broadcast.port - inference.server.port in range(inference.parallel.dp):
            raise ValueError("weight_broadcast.port collides with an SGLang endpoint port")
        return self

    @model_validator(mode="after")
    def auto_setup_slurm_template(self):
        """Auto-setup the default single-node/multi-node SLURM template if no custom template is provided."""
        if self.slurm is not None and self.slurm.template_path is None:
            templates_dir = find_package_resource("templates")
            if templates_dir is not None:
                self.slurm.template_path = templates_dir / BUILTIN_RL_TEMPLATES[self.deployment.type]
        return self

    ### Warnings
