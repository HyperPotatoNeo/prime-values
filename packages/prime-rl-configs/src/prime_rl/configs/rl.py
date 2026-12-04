import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias
from urllib.parse import urlparse

from pydantic import Field, model_validator

from prime_rl.configs.algorithm import AlgoConfig, GRPOAlgoConfig, TetherBaselineConfig, ValueBaselineConfig
from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.inference import WeightBroadcastConfig as InferenceWeightBroadcastConfig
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
    FakeDataLoaderConfig,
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
    gpus_per_node: int = 8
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
    """Dedicated EMA scorer GPUs. Zero keeps EMA on the policy trainer GPUs."""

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
    """Dedicated EMA scorer nodes. Zero keeps EMA on the policy trainer nodes."""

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
                if isinstance(algo, GRPOAlgoConfig) and "baseline" not in algo.model_fields_set:
                    algo.baseline = ValueBaselineConfig()
                if (
                    isinstance(algo, GRPOAlgoConfig)
                    and algo.length_penalty is not None
                    and not algo.baseline.allows_length_penalty
                ):
                    raise ValueError("value-backed GRPO baselines cannot be combined with length_penalty yet")
        for env_name, algo in effective_algorithms:
            if isinstance(algo, GRPOAlgoConfig) and algo.baseline.requires_value:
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
                if not isinstance(algo, GRPOAlgoConfig):
                    continue
                env = next((item for item in self.orchestrator.train.env if item.resolved_name == env_name), None)
                group_size = env.group_size if env is not None else self.orchestrator.group_size
                if group_size < 2:
                    raise ValueError(f"{env_name}: group_leave_one_out value context requires group_size >= 2")
                group_sizes.append(group_size)
            if not group_sizes:
                raise ValueError("group_leave_one_out value context requires a GRPO training environment")
            loo_group_size = max(group_sizes)
        if value_backed_baselines and "warmup_updates" not in value.model_fields_set:
            value.warmup_updates = 1
        self._resolve_value_algorithm_config(value, effective_algorithms)
        trainer_placed_evaluator = self._resolve_value_model_config(value, loo_group_size=loo_group_size)
        self._resolve_value_deployment(value, trainer_placed_evaluator)
        return self

    def _resolve_value_algorithm_config(
        self,
        value: ValueFunctionConfig,
        effective_algorithms: list[tuple[str, AlgoConfig]],
    ) -> None:
        if not any(isinstance(algo, GRPOAlgoConfig) for _, algo in effective_algorithms):
            raise ValueError("[value_function] needs at least one GRPO-family training environment")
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
            value.model = self.trainer.model.model_copy(deep=True)
            # Shared-field propagation descends into dict inputs only, so
            # already-built subconfigs still need these top-level overrides.
            if self.model is not None and "name" not in self.trainer.model.model_fields_set:
                value.model.name = self.model.name
            if self.seq_len is not None and "seq_len" not in self.trainer.model.model_fields_set:
                value.model.seq_len = self.seq_len
        if value.privileged_context == "group_leave_one_out" and not explicit_seq_len:
            value.model.seq_len = max(value.model.seq_len, loo_group_size * self.orchestrator.seq_len)
        validate_value_model_capabilities(value.model)
        if value.model.seq_len < self.orchestrator.seq_len:
            raise ValueError("value_function.model.seq_len must be at least orchestrator.seq_len")
        trainer_placed_evaluator = value.evaluator.placement == "trainer"
        if trainer_placed_evaluator and value.model.dp_replicate != 1:
            raise ValueError("trainer-placed value evaluation requires value_function.model.dp_replicate=1")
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
        self.orchestrator.value_function = value.model_copy(deep=True)
        return trainer_placed_evaluator

    def _resolve_value_deployment(
        self,
        value: ValueFunctionConfig,
        trainer_placed_evaluator: bool,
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
            if value.model.dp_replicate < 1 or self.deployment.num_value_train_gpus % value.model.dp_replicate != 0:
                raise ValueError(
                    "deployment.num_value_train_gpus must be divisible by value_function.model.dp_replicate"
                )
            if isinstance(value.model.ep, int):
                value_island_size = self.deployment.num_value_train_gpus // value.model.dp_replicate
                if value.model.ep < 1 or value.model.ep > value_island_size or value_island_size % value.model.ep != 0:
                    raise ValueError("value_function.model.ep must divide the value trainer FSDP island")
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
            value_world_size = self.deployment.num_value_train_nodes * self.deployment.gpus_per_node
            if value.model.dp_replicate < 1 or value_world_size % value.model.dp_replicate != 0:
                raise ValueError("value trainer world size must be divisible by value_function.model.dp_replicate")
            if isinstance(value.model.ep, int):
                value_island_size = value_world_size // value.model.dp_replicate
                if value.model.ep < 1 or value.model.ep > value_island_size or value_island_size % value.model.ep != 0:
                    raise ValueError("value_function.model.ep must divide the value trainer FSDP island")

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
            trainer_width = self.deployment.num_train_gpus
        else:
            ema_width = self.deployment.num_ema_nodes
            trainer_width = self.deployment.num_train_nodes
        if ema_width:
            if ema_width != trainer_width:
                raise ValueError("Dedicated EMA requires the same GPU or node count as the policy trainer")
            self.trainer.dedicated_ema = True
            self.trainer.validate_ema_kl()
        elif self.trainer.dedicated_ema:
            raise ValueError("trainer.dedicated_ema requires a positive deployment EMA allocation")

        if self.deployment.type == "multi_node":
            if self.slurm is None:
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
        validate_shared_output_dir(self.trainer, self.orchestrator)
        validate_shared_model_name(self.trainer, self.orchestrator, self.inference)
        validate_shared_tokenizer(self.trainer, self.orchestrator, self.inference)
        validate_shared_max_steps(self.trainer, self.orchestrator)
        validate_shared_seq_len(self.trainer, self.orchestrator)
        validate_shared_ckpt_config(self.trainer, self.orchestrator)
        validate_shared_wandb_config(self.trainer, self.orchestrator)
        return self

    @model_validator(mode="after")
    def auto_setup_weight_broadcast(self):
        """Auto-setup shared weight broadcast config for trainer, orchestrator, and inference."""
        if self.weight_broadcast is not None:
            if self.weight_broadcast.type == "nccl":
                inference_world_size = self.inference.parallel.dp * self.inference.parallel.tp if self.inference else 1
                self.trainer.weight_broadcast = TrainerNCCLWeightBroadcastConfig(
                    type=self.weight_broadcast.type,
                    inference_world_size=inference_world_size,
                    port=self.weight_broadcast.port,
                    timeout=self.weight_broadcast.timeout,
                    quantize_in_weight_transfer=self.weight_broadcast.quantize_in_weight_transfer,
                )
                self.orchestrator.weight_broadcast = OrchestratorNCCLWeightBroadcastConfig(
                    type=self.weight_broadcast.type,
                    port=self.weight_broadcast.port,
                    timeout=self.weight_broadcast.timeout,
                    inference_world_size=inference_world_size,
                    quantize_in_weight_transfer=self.weight_broadcast.quantize_in_weight_transfer,
                )
            elif self.weight_broadcast.type == "filesystem":
                self.trainer.weight_broadcast = TrainerFileSystemWeightBroadcastConfig()
                self.orchestrator.weight_broadcast = OrchestratorFileSystemWeightBroadcastConfig()
            self.trainer.validate_ema_kl()
            if self.inference is not None:
                self.inference.weight_broadcast = InferenceWeightBroadcastConfig(type=self.weight_broadcast.type)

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
            self.trainer.data.fake = FakeDataLoaderConfig(
                batch_size=self.orchestrator.batch_size or 32,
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

            if self.deployment.nodes_per_fsdp_group is not None:
                if self.deployment.num_train_nodes % self.deployment.nodes_per_fsdp_group != 0:
                    raise ValueError(
                        f"deployment.num_train_nodes ({self.deployment.num_train_nodes}) must be divisible by "
                        f"deployment.nodes_per_fsdp_group ({self.deployment.nodes_per_fsdp_group})"
                    )
                self.trainer.model.dp_replicate = (
                    self.deployment.num_train_nodes // self.deployment.nodes_per_fsdp_group
                )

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
                # Every allocated inference GPU is a NCCL rank in the weight broadcast.
                # The external-LB launcher starts dp_per_node (= gpus_per_node / tp)
                # TP-sharded servers per node, i.e. gpus_per_node workers per node, so use
                # the GPU count directly. Deriving it from api_server_count double-counts:
                # api_server_count can resolve to the *global* DP size, making the node
                # factor count twice and NCCL wait for ranks that never connect. Matches
                # the disaggregated path below.
                total_infer_workers = self.deployment.total_infer_nodes * self.deployment.gpus_per_node
                assert self.trainer.weight_broadcast.type == "nccl"
                self.trainer.weight_broadcast.host = "0.0.0.0"
                self.trainer.weight_broadcast.inference_world_size = total_infer_workers
                assert self.orchestrator.weight_broadcast.type == "nccl"
                self.orchestrator.weight_broadcast.inference_world_size = total_infer_workers

        return self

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

        total_infer_gpus = self.deployment.total_infer_nodes * self.deployment.gpus_per_node
        if "inference_metrics_roles" not in self.orchestrator.model_fields_set:
            # External-LB: one admin client per DP rank, so roles expand per rank
            # (stride = dp_local = gpus_per_node / tp). ADMIN_URLS lists all prefill
            # ranks, then all decode ranks, per replica — match that order.
            stride = self.deployment.gpus_per_node // self.inference.parallel.tp
            role_order = ["prefill"] * (infer_deploy.num_prefill_nodes * stride) + ["decode"] * (
                infer_deploy.num_decode_nodes * stride
            )
            self.orchestrator.inference_metrics_roles = role_order * self.deployment.num_infer_replicas
        if self.weight_broadcast is not None and self.weight_broadcast.type == "nccl":
            assert self.trainer.weight_broadcast.type == "nccl"
            self.trainer.weight_broadcast.inference_world_size = total_infer_gpus
            assert self.orchestrator.weight_broadcast.type == "nccl"
            self.orchestrator.weight_broadcast.inference_world_size = total_infer_gpus

        return self

    @model_validator(mode="after")
    def auto_setup_inference_client(self):
        """Auto-configure the orchestrator policy client from the inference server config.

        Direct single-node runs expose all local DP ranks behind one base URL,
        so pin logical clients with ``X-data-parallel-rank``. Multi-node SLURM
        runs expose a vllm-router URL instead; the router balances across
        per-rank backend URLs and forwards request headers, so the orchestrator
        must not inject a DP-rank header there. For a local listener, generate
        an unambiguous address when the user did not specify a base URL.
        """
        if self.inference is None:
            return self
        client = self.orchestrator.model.client
        if "dp_rank_count" not in client.model_fields_set:
            if self.deployment.type == "multi_node":
                client.dp_rank_count = 1
            else:
                client.dp_rank_count = self.inference.data_parallel_size_local or self.inference.parallel.dp
        if "base_url" not in client.model_fields_set and not client.is_elastic:
            listener = self.inference.vllm_tcp_listener
            if self.deployment.type == "single_node" and listener is not None:
                scheme, host, port = listener
                if host in ("0.0.0.0", "localhost"):
                    host = "127.0.0.1"
                elif host == "::":
                    host = "::1"
                if ":" in host and not host.startswith("["):
                    host = f"[{host}]"
                client.base_url = [f"{scheme}://{host}:{port}/v1"]
            elif not self.orchestrator.any_policy_sourced:
                host = self.inference.server.host or "localhost"
                port = self.inference.server.port
                client.base_url = [f"http://{host}:{port}/v1"]
        return self

    @model_validator(mode="after")
    def auto_setup_slurm_template(self):
        """Auto-setup the default single-node/multi-node SLURM template if no custom template is provided."""
        if self.slurm is not None and self.slurm.template_path is None:
            templates_dir = find_package_resource("templates")
            if templates_dir is not None:
                if self.deployment.type == "single_node":
                    self.slurm.template_path = templates_dir / "single_node_rl.sbatch.j2"
                else:
                    self.slurm.template_path = templates_dir / "multi_node_rl.sbatch.j2"
        return self

    ### Warnings
