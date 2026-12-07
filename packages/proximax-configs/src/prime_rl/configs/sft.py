import math
import warnings
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from pydantic import Field, model_validator
from renderers import RendererConfig

from prime_rl.configs.shared import (
    EnvVars,
    HeartbeatConfig,
    SlurmConfig,
    TrainerLogConfig,
    WandbConfig,
)
from prime_rl.configs.trainer import (
    AdamWConfig,
    BenchConfig,
    CheckpointConfig,
    ConstantSchedulerConfig,
    GCConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
    TokenizerConfig,
)
from prime_rl.utils.config import BaseConfig, find_package_resource


class SFTCheckpointConfig(CheckpointConfig):
    resume_from: Path | None = Field(None, exclude_if=lambda value: value is None)
    """Source run root containing checkpoints/step_N/trainer. A distinct source forks into an empty checkpoint destination."""

    @model_validator(mode="before")
    @classmethod
    def accept_shared_checkpoint_config(cls, value):
        if type(value) is CheckpointConfig:
            return value.model_dump()
        return value

    @model_validator(mode="after")
    def require_source_selector(self):
        if self.resume_from is not None and self.resume_step is None:
            raise ValueError("ckpt.resume_from requires ckpt.resume_step (use -1 for latest)")
        return self


class BaseDataConfig(BaseConfig):
    batch_size: int = Field(128, ge=1)
    """Global batch size."""

    seq_len: int = Field(128, ge=1)
    """Sequence length."""

    pack_function: Literal["cat", "stack"] = "cat"
    """Use concatenation on boundary-aware attention or separate padded rows. Stacked buckets require seq_len divisible by 256."""

    micro_batch_size: int = Field(1, ge=1)
    """Per-step micro batch size. ``batch_size`` must be divisible by this."""

    @model_validator(mode="after")
    def validate_batch_size(self):
        if self.batch_size % self.micro_batch_size != 0:
            raise ValueError("Batch size must be divisible by micro batch size")
        if self.batch_size < self.micro_batch_size:
            raise ValueError("Batch size must be greater than or equal to micro batch size")
        return self


class FakeDataConfig(BaseDataConfig):
    type: Literal["fake"] = "fake"

    length: Literal["fixed", "variable"] = "fixed"
    """Use fixed-length samples or variable-length samples."""

    input_ids: Literal["increasing", "random"] = "increasing"
    """Token id generator: ``increasing`` for deterministic sequences, ``random`` for random ids."""


class LossMaskConfig(BaseConfig):
    system: bool = False
    """System messages contribute to the loss."""

    user: bool = False
    """User messages contribute to the loss."""

    assistant: bool = True
    """Assistant messages contribute to the loss."""

    tool: bool = False
    """Tool messages contribute to the loss."""

    @model_validator(mode="after")
    def require_supervised_role(self):
        if not any((self.system, self.user, self.assistant, self.tool)):
            raise ValueError("SFT needs at least one supervised message role")
        return self


class SFTDataConfig(BaseDataConfig):
    type: Literal["sft"] = "sft"

    name: str = "PrimeIntellect/Reverse-Text-SFT"
    """HF dataset name or path."""

    subsets: list[str] | None = None
    """Subsets to load from the HF dataset."""

    splits: list[str] | None = None
    """Splits to load from the HF dataset."""

    probabilities: list[float] | None = None
    """Sampling probabilities for each subset/split."""

    stopping_strategy: Literal["first_exhausted", "all_exhausted"] = "all_exhausted"
    """Stopping strategy when interleaving multiple subsets/splits."""

    shuffle: bool = True
    """Shuffle the dataset at the start of each epoch."""

    seed: int = 0
    """Seed for weighted interleaving and epoch shuffling. Each epoch adds its index to the shuffle seed."""

    interleave_seed: int | None = Field(None, ge=0, exclude_if=lambda seed: seed is None)
    """Override only the weighted interleave seed. Use the original mix seed for an unversioned cat cursor."""

    # Configuring
    loss_mask: LossMaskConfig = LossMaskConfig()
    """Which message types contribute to the loss."""

    @property
    def is_weighted_mix(self) -> bool:
        return self.probabilities is not None and len(self.subsets or self.splits or ()) > 1

    @model_validator(mode="after")
    def validate_subsets_and_splits(self):
        if self.subsets == [] or self.splits == []:
            raise ValueError("At least one SFT subset or split is required when specifying sources")
        if self.subsets is not None and self.splits is not None and len(self.subsets) != len(self.splits):
            raise ValueError("Number of subsets must be equal to number of splits")
        if self.probabilities is not None:
            source_count = len(self.subsets or self.splits or ["train"])
            if len(self.probabilities) != source_count:
                raise ValueError("Specify one probability for each SFT source")
            # Match the float64 tolerance of NumPy's Generator.choice used by datasets.
            if any(not 0 <= p <= 1 for p in self.probabilities) or not math.isclose(
                math.fsum(self.probabilities), 1.0, rel_tol=0.0, abs_tol=math.sqrt(math.ulp(1.0))
            ):
                raise ValueError("SFT probabilities must be finite, nonnegative and sum to 1")
        return self


class SFTValConfig(BaseConfig):
    interval: int = Field(50, ge=1)
    """Run validation every N training steps."""

    eval_on_start: bool = False
    """Run validation before the first training step."""

    data: SFTDataConfig


DataConfig: TypeAlias = Annotated[FakeDataConfig | SFTDataConfig, Field(discriminator="type")]


class BaseDeploymentConfig(BaseConfig):
    gpus_per_node: int = 8
    """GPUs per node."""


class SingleNodeDeploymentConfig(BaseDeploymentConfig):
    type: Literal["single_node"] = "single_node"

    num_gpus: int = 1
    """GPUs to use."""

    @model_validator(mode="after")
    def validate_gpu_count(self):
        if self.num_gpus > self.gpus_per_node:
            raise ValueError(f"num_gpus ({self.num_gpus}) exceeds gpus_per_node ({self.gpus_per_node}).")
        return self


class MultiNodeDeploymentConfig(BaseDeploymentConfig):
    type: Literal["multi_node"] = "multi_node"

    num_nodes: int = 2
    """Training nodes."""

    nodes_per_fsdp_group: int | None = None
    """Nodes per FSDP island. Auto-sets ``model.dp_replicate = num_nodes / nodes_per_fsdp_group``."""


SFTDeploymentConfig: TypeAlias = Annotated[
    SingleNodeDeploymentConfig | MultiNodeDeploymentConfig, Field(discriminator="type")
]


class SFTConfig(BaseConfig):
    model: ModelConfig = ModelConfig()

    env_vars: EnvVars = {}
    """Extra environment variables for the SFT trainer process(es). Merged on top of the launcher defaults."""

    tokenizer: TokenizerConfig = TokenizerConfig()

    renderer: RendererConfig | None = None
    """Typed renderer config (``renderers.RendererConfig`` discriminated
    union). When set, SFT tokenizes samples through the ``renderers``
    library (single ``render()`` + ``message_indices`` mask) instead of
    the default ``build_incremental_token_mask`` path. Required for chat
    templates that render position-dependently (e.g. Qwen3, Qwen3.5).
    ``None`` (default) uses the legacy tokenization path."""

    data: DataConfig = SFTDataConfig()

    val: SFTValConfig | None = None
    """Validation configuration. If None, no validation runs."""

    optim: OptimizerConfig = AdamWConfig()

    scheduler: SchedulerConfig = ConstantSchedulerConfig()

    ckpt: SFTCheckpointConfig | None = None

    log: TrainerLogConfig = TrainerLogConfig()

    wandb: WandbConfig | None = None

    output_dir: Path = Path("outputs")
    """Directory to write outputs to — checkpoints and logs are written as subdirectories. Should be a persistent directory with enough disk space and unique per experiment running on a single node."""

    clean_output_dir: bool = False
    """Delete the output directory before starting training. Required to overwrite an output directory that contains checkpoints from a previous run when not resuming."""

    matmul_precision: Literal["highest", "high", "medium"] = "high"
    """Precision for float32 matrix multiplications. ``highest`` is full FP32 (required on ROCm/AMD GPUs to avoid catastrophic precision loss in softmax over large vocabularies). ``high`` enables TF32 on NVIDIA GPUs for a speedup with minor precision tradeoff. See ``torch.set_float32_matmul_precision``."""

    max_steps: int | None = None
    """Maximum training steps. If None, runs indefinitely."""

    memory_profiler_path: Path | None = None
    """Path to write the memory profile to."""

    bench: BenchConfig | None = None
    """Benchmark-mode configuration. Runs four steps. Defaults to synthetic data and preserves an explicitly selected SFT dataset."""

    gc: GCConfig | None = GCConfig()
    """Garbage collection config. Disables automatic GC and runs deterministic collections every N steps to avoid stragglers. Set to null to use Python's default GC behavior."""

    trace_path: Path | None = None
    """Path to write the PyTorch profiler trace to."""

    dist_timeout_seconds: int = 3600
    """Timeout in seconds for torch distributed ops."""

    loss_impl: Literal["liger", "torch", "liger_fused", "quack_fused"] = "torch"
    """Cross-entropy loss implementation. ``liger_fused`` fuses the lm_head projection with the CE loss to avoid materializing full logits. ``quack_fused`` uses quack-kernels for chunked linear + CE with CuTe DSL CUDA kernels."""

    heartbeat: HeartbeatConfig | None = None
    """BetterStack heartbeat configuration for monitoring training progress."""

    deployment: SFTDeploymentConfig = SingleNodeDeploymentConfig()

    slurm: SlurmConfig | None = None
    """SLURM configuration. When set, the run is submitted as a SLURM job instead of running locally."""

    dry_run: bool = False
    """Only validate and dump resolved configs, then exit early."""

    ### Pre-validation normalization

    @model_validator(mode="before")
    @classmethod
    def normalize_deployment(cls, data):
        if not isinstance(data, dict):
            return data
        deployment = data.get("deployment")
        if isinstance(deployment, dict) and deployment.get("type") == "multi_node":
            for key in ("num_gpus",):
                deployment.pop(key, None)
        return data

    ### Validate configs (e.g. raise for unsupported (combinations of) configs)

    @model_validator(mode="after")
    def validate_deployment(self):
        if self.deployment.type == "multi_node" and self.slurm is None:
            raise ValueError("Must use SLURM for multi-node deployment.")
        return self

    @model_validator(mode="after")
    def validate_pack_function(self):
        if self.model.cp > 1:
            if self.data.pack_function != "cat":
                raise ValueError("Packing function must be 'cat' when CP is enabled")
            if self.val is not None and self.val.data.pack_function != "cat":
                raise ValueError("Validation packing function must be 'cat' when CP is enabled")
        return self

    @model_validator(mode="after")
    def validate_cp_seq_len(self):
        if self.model.cp > 1:
            if self.data.seq_len % self.model.cp != 0:
                raise ValueError("Sequence length must be divisible by CP degree")
            if self.val is not None and self.val.data.seq_len % self.model.cp != 0:
                raise ValueError("Validation sequence length must be divisible by CP degree")
        return self

    @model_validator(mode="after")
    def validate_cp_micro_batch_size(self):
        if self.model.cp > 1:
            if self.data.micro_batch_size != 1:
                raise ValueError("Micro batch size must be 1 when CP is enabled")
            if self.val is not None and self.val.data.micro_batch_size != 1:
                raise ValueError("Validation micro batch size must be 1 when CP is enabled")
        return self

    @model_validator(mode="after")
    def validate_seq_len(self):
        if self.data.pack_function == "stack" and self.data.seq_len % 256 != 0:
            raise ValueError("The sequence length must be divisible by 256 when using pack function stack")
        if self.val is not None and self.val.data.pack_function == "stack" and self.val.data.seq_len % 256 != 0:
            raise ValueError("The validation sequence length must be divisible by 256 when using pack function stack")
        return self

    @model_validator(mode="after")
    def validate_trace_duration(self):
        if self.trace_path:
            if self.max_steps is None:
                raise ValueError("Must specify max_steps when tracing")
            if self.max_steps > 10:
                warnings.warn(
                    "The profiler retains the full trace until max_steps. Long traces can use substantial memory.",
                    stacklevel=2,
                )
        return self

    @model_validator(mode="after")
    def validate_renderer_vs_vlm(self):
        if self.renderer is not None and self.model.vlm is not None:
            raise ValueError(
                "renderer is not supported for VLMs in SFT. The renderer tokenizes "
                "text-only message dicts client-side and cannot handle image inputs."
            )
        return self

    @model_validator(mode="after")
    def validate_lora_adapter_saving(self):
        if self.ckpt and self.ckpt.weights and self.ckpt.weights.save_adapter_separately:
            lora_enabled = self.model and self.model.lora
            if not lora_enabled:
                raise ValueError(
                    "save_adapter_separately=True requires LoRA to be enabled. "
                    "Set model.lora or disable save_adapter_separately."
                )
        return self

    @model_validator(mode="after")
    def validate_opt_and_fsdp_offload(self):
        if self.optim.type == "muon" and self.model.fsdp_cpu_offload:
            raise ValueError("Muon optimizer does not support FSDP CPU offload")
        return self

    @model_validator(mode="after")
    def validate_and_disable_chunked_loss(self):
        if self.model.qwen3_5_stable_packing:
            raise ValueError("qwen3_5_stable_packing is validated for policy RL, not SFT")
        self.model.fused_lm_head_token_chunk_size = "disabled"
        return self

    @model_validator(mode="after")
    def ep_only_with_custom_impl(self):
        if self.model.ep != 1 and self.model.ep != "auto" and self.model.impl not in ("custom", "auto"):
            raise ValueError("EP is only supported with the custom implementation or auto mode")

        return self

    ### Auto-setup and validate shared configs

    @model_validator(mode="before")
    @classmethod
    def select_benchmark_data(cls, values):
        if isinstance(values, dict) and values.get("bench") is not None:
            data = values.get("data", {})
            if isinstance(data, dict) and data.keys() <= BaseDataConfig.model_fields.keys():
                return {**values, "data": {**data, "type": "fake"}}
        return values

    @model_validator(mode="after")
    def auto_setup_bench(self):
        if self.bench is not None:
            self.max_steps = 4  # 1 Warmup + 3 Benchmark
            if self.ckpt:  # Do not checkpoint
                self.ckpt = None
        return self

    @model_validator(mode="after")
    def auto_setup_tokenizer(self):
        if self.tokenizer.name is None:
            self.tokenizer.name = self.model.name
        if self.tokenizer.trust_remote_code is None:
            self.tokenizer.trust_remote_code = self.model.trust_remote_code
        return self

    @model_validator(mode="after")
    def auto_setup_deployment(self):
        if self.deployment.type == "multi_node":
            if self.deployment.nodes_per_fsdp_group is not None:
                if self.deployment.num_nodes % self.deployment.nodes_per_fsdp_group != 0:
                    raise ValueError(
                        f"deployment.num_nodes ({self.deployment.num_nodes}) must be divisible by "
                        f"deployment.nodes_per_fsdp_group ({self.deployment.nodes_per_fsdp_group})"
                    )
                self.model.dp_replicate = self.deployment.num_nodes // self.deployment.nodes_per_fsdp_group
        return self

    @model_validator(mode="after")
    def auto_setup_slurm_template(self):
        if self.slurm is not None and self.slurm.template_path is None:
            templates_dir = find_package_resource("templates")
            if templates_dir is not None:
                if self.deployment.type == "single_node":
                    self.slurm.template_path = templates_dir / "single_node_sft.sbatch.j2"
                else:
                    self.slurm.template_path = templates_dir / "multi_node_sft.sbatch.j2"
        return self
