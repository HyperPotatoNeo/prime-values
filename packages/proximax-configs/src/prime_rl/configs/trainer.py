import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field, ValidationInfo, field_validator, model_validator

from prime_rl.configs.head_resume import HEAD_BACKEND_FIELD, omitted_on_resume
from prime_rl.configs.shared import (
    BaseModelConfig,
    EnvVars,
    FileSystemTransportConfig,
    HeartbeatConfig,
    MetricsServerConfig,
    TrainerLogConfig,
    TransportConfig,
    WandbConfig,
)
from prime_rl.utils.config import BaseConfig

# -- Shared trainer configs (used by both SFT and RL trainers) --

AttnImplementation: TypeAlias = Literal[
    "auto", "eager", "sdpa", "flash_attention_2", "flash_attention_3", "flash_attention_4", "fa4"
]
EPCommBackend: TypeAlias = Literal["torch", "deepep"]
# Common rank widths in DeepEP 1.2.1's Buffer.get_dispatch_config and get_combine_config.
DEEPEP_RANKS = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 144, 160)

# Dense-head token chunk qualified for ``qwen3_5_stable_packing``.
STABLE_PACKING_LM_HEAD_TOKEN_CHUNK_SIZE = 1024


class GCConfig(BaseConfig):
    interval: int = Field(50, ge=1)
    """Run garbage collection every N training steps. Disables Python's automatic GC so every rank collects together and one slow rank can't stall the others."""


class ActivationCheckpointConfig(BaseConfig):
    mode: Literal["full", "selective"] = "full"
    """``full`` checkpoints whole transformer blocks; ``selective`` checkpoints only the subcomponents listed in ``targets`` inside supported custom decoder layers."""

    freq: int = Field(1, ge=1)
    """Apply activation checkpointing to every N layers."""

    targets: list[str] = ["norm"]
    """Selective checkpoint targets. ``norm`` checkpoints every norm module inside selected layers. ``attn_proj`` checkpoints projection-side attention work outside the kernel (input/output projections, attention-local norms, RoPE, gating, model-specific MLA projection helpers). ``mlp`` checkpoints the entire dense MLP forward (not for MoE). ``mla_up_proj`` checkpoints MLA Q/KV up-projection where supported. ``routed_experts`` checkpoints routed expert compute in MoE layers (including LatentMoE). ``linear_attn`` checkpoints non-softmax token mixers (NemotronH Mamba, Qwen3.5-MoE GatedDeltaNet, AFMoE sliding-window attention)."""

    @model_validator(mode="after")
    def validate_selective_targets(self):
        self.targets = list(dict.fromkeys(self.targets))
        if self.mode == "selective" and not self.targets:
            raise ValueError("Selective activation checkpointing requires at least one target.")
        return self


class ActivationOffloadingConfig(BaseConfig):
    pin_memory: bool = True
    """Pin offloaded activations to CPU memory."""

    max_inflight_activations: int = Field(5, ge=1)
    """Max activations kept in flight while offloading. More activations smooth overlap at the cost of GPU memory."""


class CompileConfig(BaseConfig):
    fullgraph: bool = False
    """Compile transformer blocks with ``fullgraph=True``."""


class BenchConfig(BaseConfig):
    output_json: Path | None = None
    """Path to write benchmark results as JSON. If unset, results are only printed to the console."""


class IndexCacheConfig(BaseConfig):
    topk_freq: int = Field(1, ge=1)
    """Recompute DSA top-k indices every N layers; intervening layers reuse the cached indices. ``1`` recomputes every layer (effectively no reuse). Mirrors vLLM's ``index_topk_freq`` HF override."""

    topk_pattern: str | None = None
    """Optional per-layer schedule that overrides ``topk_freq``. ``'F'`` computes fresh indices for that layer; ``'S'`` reuses the previously cached indices. Length should match the number of decoder layers."""


class LoRAConfig(BaseConfig):
    rank: int = Field(16, ge=1)
    """Rank of the low-rank decomposition matrices."""

    alpha: float = Field(32.0, ge=0)
    """LoRA scaling parameter."""

    dropout: float = Field(0.0, ge=0, le=1)
    """LoRA dropout rate."""

    target_modules: list[str] = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "experts",
        "fc1_latent_proj",
        "fc2_latent_proj",
    ]
    """Module names or regex patterns to apply LoRA to. Simple names (e.g. ``q_proj``) match any component in the module path; regex patterns match anywhere in the name. Names unknown to the current model are silently ignored, so defaults cover multiple architectures. NemotronH note: ``experts`` matches NonGatedGroupedExperts inside LatentMoE; ``fc1_latent_proj``/``fc2_latent_proj`` adapt the latent up/down projections. Add ``in_proj``/``out_proj`` to also LoRA Mamba."""

    modules_to_save: list[str] = []
    """Module names or regex patterns to keep fully trainable (not freeze). Same matching rules as ``target_modules``."""


class DebugModelConfig(BaseConfig):
    num_layers: int | None = None
    """Override the number of transformer layers (truncates the model)."""

    random_init: bool = False
    """Randomly initialize the model instead of loading weights."""

    force_balanced_routing: bool = False
    """Replace MoE token-choice routing with a round-robin assignment so every expert sees an equal share. Intended for fake-data smoke tests where untrained routing would otherwise OOM under severe imbalance. Gating scores are still gathered from the override indices so the forward pass stays consistent."""


class ModelConfig(BaseModelConfig):
    seq_len: int = 2048
    """Sequence length the model is trained on."""

    attn: AttnImplementation = "auto"
    """Attention implementation. On SM90, HF dense Qwen3.5 text uses FA3 at CP1 or deterministic FA4 with stable packing at CP1 or Ulysses CP. Other automatic selections use FA2. Explicit kernels follow their model and hardware constraints."""

    compile: CompileConfig | None = CompileConfig()
    """Compile the model with ``torch.compile``."""

    ac: ActivationCheckpointConfig | None = ActivationCheckpointConfig()
    """Activation checkpointing configuration. If None, activation checkpointing is disabled."""

    ac_offloading: ActivationOffloadingConfig | None = ActivationOffloadingConfig()
    """Activation offloading configuration. If None, activation offloading is disabled."""

    fsdp_cpu_offload: bool = False
    """Enable FSDP CPU offloading for parameters, gradients, and optimizer states. Uses pinned memory for efficient CPU↔GPU transfers."""

    optim_cpu_offload: bool = True
    """Offload only optimizer states (momentum, variance) to CPU, keeping weights on GPU. Avoids the H2D all-gather overhead of FSDP CPU offload while still saving GPU memory."""

    reshard_after_forward: bool = True
    """Reshard the model after each forward pass."""

    dp_replicate: int = Field(1, ge=1)
    """Data parallel dim where model weights are replicated."""

    ep: Annotated[int, Field(ge=1)] | Literal["auto"] = "auto"
    """Expert parallelism degree for native routed experts. Auto uses the largest degree up to eight
    that divides the FSDP island and the routed expert count and includes a full CP group.
    A degree of one disables EP."""

    ep_comm_backend: EPCommBackend = "torch"
    """Communication backend for expert parallelism. ``torch`` uses TorchTitan all-to-all collectives; ``deepep`` uses DeepEP custom kernels."""

    deepep_num_sms: int = Field(20, ge=1)
    """SMs allocated for DeepEP intranode dispatch/combine kernels. Also determines internode RDMA channel count (``num_channels = num_sms / 2``). Lower values leave more SMs for compute; higher values speed up dispatch/combine. The optimal value depends on EP degree and hardware. Only used when ``ep_comm_backend='deepep'``."""

    deepep_token_chunk_size: int | None = Field(None, ge=1)
    """Token chunk size for DeepEP MoE pipelining. When set, DeepEP dispatch for chunk i+1 is launched while experts compute chunk i. Only used when ``ep_comm_backend='deepep'``."""

    cp: int = Field(1, ge=1)
    """Context parallelism degree. 1 disables CP."""

    cp_style: Literal["ring", "ulysses"] = "ring"
    """Use ring attention, or select ``ulysses`` for head-parallel full attention and packed Qwen3.5 DeltaNet state passing."""

    impl: Literal["hf", "custom", "auto"] = "auto"
    """Model implementation. ``auto`` selects ``custom`` if supported by the model, otherwise ``hf``."""

    optimization_dtype: Literal["bfloat16", "float32"] = "float32"
    """dtype for model optimization."""

    reduce_dtype: Literal["bfloat16", "float32"] = "float32"
    """dtype for gradient/parameter reductions."""

    moe_router_dtype: Literal["bfloat16", "float32"] = "float32"
    """Compute dtype for MoE router gates. ``float32`` (default) keeps router gate weights in fp32 through forward and backward (exempt from FSDP bf16 parameter casting) and computes the gate GEMM and routing logits in fp32, matching models trained with fp32 routing (e.g. GLM-5.x via Megatron's ``--moe-router-dtype fp32``). ``bfloat16`` computes the gate GEMM in the model compute dtype. Router score functions (sigmoid/softmax) run in fp32 regardless. Only affects the custom MoE implementation; a no-op for non-MoE and HF-impl models."""

    moe_use_grouped_mm: bool = True
    """Use grouped mm for MoE layers. Requires compute capability ≥ 9.0."""

    fp8: bool = False
    """FP8 training via DeepGEMM. Replaces ``nn.Linear`` with FP8 blockwise linear and uses FP8 grouped GEMM for MoE experts. Requires SM90 (Hopper) GPUs and ``model.impl='custom'``."""

    index_cache: IndexCacheConfig | None = None
    """DSA IndexCache sub-configuration. If set, sparse-attention top-k indices are reused across decoder layers per the configured schedule (mirrors vLLM's IndexCache HF overrides). If None, every layer recomputes its own indices."""

    freeze_moe_router: bool = False
    """Freeze MoE router parameters during training."""

    lora: LoRAConfig | None = None
    """LoRA configuration. If None, LoRA is disabled."""

    debug: DebugModelConfig = DebugModelConfig()
    """Debugging knobs for the model and distributed training."""

    fused_lm_head_token_chunk_size: Annotated[int, Field(ge=1)] | Literal["disabled"] = 4096
    """Flattened token chunk size for the fused LM head. ``int >= 1`` sets the tokens per LM-head chunk explicitly; ``disabled`` uses the vanilla LM head. Defaults to 4096, or to the qualified 1024 when ``qwen3_5_stable_packing`` is set and this field is omitted. SFT training silently disables this (not supported yet)."""

    lm_head_stats_backend: Literal["auto", "torch"] | None = Field("auto", exclude_if=lambda value: value is None)
    """Logit-gradient backend for the chunked RL vocabulary head. Forward uses PyTorch. Auto uses Triton on each H200
    for full BF16 tiles of 1024 or 4096 tokens by 8192 vocabulary entries. PyTorch handles
    partial tiles. Set to ``torch`` for the PyTorch logit gradient throughout. Omit this field
    on resume to inherit the saved choice. Checkpoints predating the field used PyTorch.
    Dynamic adapter services (max_concurrent_runs > 1) share one PyTorch head across all runs."""

    lm_head_fp32_logits: bool = True
    """Write CUDA BF16/FP16 chunked RL head projections directly to FP32, including backward recomputation.
    Match this to the rollout server's output projection precision."""

    lm_head_fp32_grad_accumulation: bool = True
    """Accumulate chunked CUDA BF16/FP16 RL head gradient products in FP32 before casting to each input's dtype."""

    qwen3_5_stable_packing: bool = False
    """Opt-in dense Qwen3.5 HF training numerics: fixed token-row projections and explicit variable-length attention with deterministic backward, including singleton sequences. Uses FA2 or HF FA4 (``auto`` selects FA4 on the qualified SM90 path). Standard training defaults are unchanged."""

    @field_validator("lm_head_stats_backend", mode="before")
    @classmethod
    def require_named_head_backend(cls, value):
        if value is None:
            raise ValueError("Omit lm_head_stats_backend to inherit a checkpoint's backend")
        return value

    @model_validator(mode="after")
    def read_saved_head_backend(self, info: ValidationInfo):
        if info.context and info.context.get("resolved_checkpoint_request"):
            omitted_on_resume(self)
        return self

    @model_validator(mode="after")
    def reject_legacy_fa4(self):
        # Runs first so saved ``fa4`` configs get this message rather than a CP/impl one.
        # This profile never shipped a working custom FA4 path.
        if self.attn == "fa4":
            raise ValueError(
                "attn='fa4' (legacy custom-model FA4) is not supported; "
                "use attn='flash_attention_4' or 'auto' on the HF dense Qwen3.5 path"
            )
        return self

    @model_validator(mode="after")
    def validate_stable_qwen_packing(self):
        # Stable packing is qualified with the 1024-token head; an omitted head size
        # follows it. Explicit values (including reloaded dumps) are kept and checked.
        if self.qwen3_5_stable_packing and "fused_lm_head_token_chunk_size" not in self.model_fields_set:
            self.fused_lm_head_token_chunk_size = STABLE_PACKING_LM_HEAD_TOKEN_CHUNK_SIZE
        if self.qwen3_5_stable_packing and (
            self.impl != "hf"
            or self.attn not in ("auto", "flash_attention_2", "flash_attention_4")
            or self.compile is not None
            or (self.cp > 1 and self.cp_style != "ulysses")
            or self.ep not in (1, "auto")
            or self.fp8
            or self.lora is not None
            or self.vlm is not None
            or self.fused_lm_head_token_chunk_size != STABLE_PACKING_LM_HEAD_TOKEN_CHUNK_SIZE
        ):
            raise ValueError(
                "qwen3_5_stable_packing requires HF with auto/FA2/FA4 attention, Ulysses when CP is enabled, no compile/EP/FP8/LoRA/VLM, "
                "and a 1024-token LM head"
            )
        return self

    @model_validator(mode="after")
    def trust_remote_code_only_with_hf(self):
        """Trust remote code only if the model is from HF."""
        if self.trust_remote_code:
            if self.impl not in ("hf", "auto"):
                raise ValueError("Trust remote code is only supported with the HF implementation or auto mode.")
        return self

    @model_validator(mode="after")
    def cp_only_with_flash_attn(self):
        if self.cp > 1 and self.attn not in ["auto", "flash_attention_2", "flash_attention_3", "flash_attention_4"]:
            raise ValueError("CP requires auto or a supported FlashAttention kernel")
        if self.cp > 1 and self.attn == "flash_attention_3" and self.impl != "custom":
            # Both ring and ulysses route FA3 through our custom FlashAttention class:
            # ring patches `_compute_attention` with the ring kernel, ulysses patches it with
            # the all-to-all wrapper around the FA3 kernel. The HF path patches
            # `_flash_attention_forward` which only wraps FA2.
            raise ValueError(
                "CP with flash_attention_3 requires model.impl='custom' "
                "(FA3 is only implemented for the custom model attention class)"
            )
        return self

    @model_validator(mode="after")
    def ac_offloading_requires_ac(self):
        """Automatically enable activation checkpointing when activation offloading is enabled."""
        if self.ac_offloading is not None and self.ac is None:
            self.ac = ActivationCheckpointConfig()
        return self

    @model_validator(mode="after")
    def selective_ac_only_with_custom_impl(self):
        if self.ac is not None and self.ac.mode == "selective" and self.impl not in ("custom", "auto"):
            raise ValueError("Selective activation checkpointing requires model.impl='custom' or 'auto'")
        return self

    @model_validator(mode="after")
    def cpu_offload_mutual_exclusion(self):
        if self.fsdp_cpu_offload and self.optim_cpu_offload:
            raise ValueError("Cannot enable both fsdp_cpu_offload and optim_cpu_offload. Use one or the other.")
        return self

    @model_validator(mode="after")
    def flash_attention_4_only_with_hf_impl(self):
        if self.attn == "flash_attention_4" and (
            self.impl != "hf" or (self.cp > 1 and self.cp_style != "ulysses") or self.vlm is not None
        ):
            # The model type, head_dim and SM90 are checked at model load.
            raise ValueError("attn='flash_attention_4' requires model.impl='hf', text-only training and Ulysses for CP")
        return self

    @model_validator(mode="after")
    def fp8_only_with_custom_impl(self):
        if self.fp8 and self.impl not in ("custom", "auto"):
            raise ValueError("FP8 training is only supported with model.impl='custom' or 'auto'.")
        return self

    @model_validator(mode="after")
    def validate_ep_comm_backend(self):
        if self.ep_comm_backend == "torch":
            return self

        if isinstance(self.ep, int) and self.ep not in DEEPEP_RANKS:
            raise ValueError(
                f"DeepEP requires model.ep > 1 and a supported rank count in {DEEPEP_RANKS}, got {self.ep}"
            )

        return self


class TokenizerConfig(BaseConfig):
    name: str | None = None
    """Tokenizer name or path. If None, the model's default tokenizer is used."""

    trust_remote_code: bool | None = None
    """Trust remote code when initializing the tokenizer. If None, inherits the model's ``trust_remote_code`` setting."""

    chat_template: str | None = None
    """Chat template for the tokenizer. Either a Jinja2 template string or a path to a template file. If None, the tokenizer's default chat template is used."""


class ConstantSchedulerConfig(BaseConfig):
    type: Literal["constant"] = "constant"


class LinearSchedulerConfig(BaseConfig):
    type: Literal["linear"] = "linear"

    warmup_steps: int = Field(10, ge=0)
    """Warmup steps for the learning rate scheduler."""

    decay_steps: int = Field(10, ge=0)
    """Steps to decay the learning rate during the final portion of training."""

    min_lr: float = Field(0.0, ge=0)
    """Minimum learning rate to converge to."""


class CosineSchedulerConfig(BaseConfig):
    type: Literal["cosine"] = "cosine"

    warmup_steps: int = Field(10, ge=0)
    """Warmup steps for the learning rate scheduler."""

    min_lr: float = Field(0.0, ge=0)
    """Minimum learning rate to converge to."""


SchedulerConfig: TypeAlias = Annotated[
    ConstantSchedulerConfig | LinearSchedulerConfig | CosineSchedulerConfig, Field(discriminator="type")
]


class BaseOptimizerConfig(BaseConfig):
    lr: float = Field(1e-6, ge=0)
    """Peak learning rate."""

    weight_decay: float = Field(0.01, ge=0)
    """L2 weight-decay coefficient."""

    max_norm: float | None = Field(1.0, ge=0)
    """Maximum gradient norm to clip to. If None, gradient clipping is disabled."""


class SGDConfig(BaseOptimizerConfig):
    type: Literal["sgd"] = "sgd"

    nesterov: bool = True
    """Use Nesterov momentum."""

    momentum: float = 0.9
    """SGD momentum factor."""


class AdamWConfig(BaseOptimizerConfig):
    type: Literal["adamw"] = "adamw"

    betas1: float = Field(0.9, ge=0)
    """Adam first-moment (β1) decay."""

    betas2: float = Field(0.999, ge=0)
    """Adam second-moment (β2) decay."""


class MuonConfig(BaseOptimizerConfig):
    type: Literal["muon"] = "muon"

    mu: float = Field(0.95, ge=0)
    """Momentum factor for the Muon algorithm."""

    betas1: float = Field(0.9, ge=0)
    """β1 for the AdamW/Lion sub-optimizer used on non-Muon params."""

    betas2: float = Field(0.95, ge=0)
    """β2 for the AdamW/Lion sub-optimizer used on non-Muon params."""


class SignSGDConfig(BaseOptimizerConfig):
    type: Literal["sign_sgd"] = "sign_sgd"


OptimizerConfig: TypeAlias = Annotated[
    SGDConfig | AdamWConfig | MuonConfig | SignSGDConfig, Field(discriminator="type")
]


class WeightCheckpointConfig(BaseConfig):
    save_sharded: bool = True
    """Save the weight checkpoint in sharded format."""

    save_format: Literal["safetensors", "torch"] = "safetensors"
    """Weight checkpoint serialization format."""

    save_adapter_separately: bool = False
    """Save LoRA adapters separately before merging into full model weights."""


class CheckpointConfig(BaseConfig):
    output_dir: Path | None = None
    """Override directory for checkpoints and weights. If set, checkpoints and weight snapshots are written here instead of under the trainer ``output_dir`` — useful for writing large checkpoints to a separate storage volume."""

    interval: int | None = Field(None, ge=1)
    """Interval at which to save the training checkpoint. If None, only checkpoints at the end of training."""

    weights: WeightCheckpointConfig | None = WeightCheckpointConfig()
    """Weight-checkpoint sub-configuration. If None, no HF-compatible weight checkpoints are written."""

    skip_gather_master_weights: bool = False
    """Skip gathering and saving HF-compatible weight checkpoints. Useful for large models where the gather is expensive and only DCP checkpoints are needed."""

    weights_only: bool = False
    """Save only weight checkpoints (no optimizer/scheduler state). Much faster and smaller than full checkpoints, but cannot resume training."""

    resume_step: int | None = Field(None, ge=-1)
    """Step to resume training from. None starts from scratch; ``-1`` restarts from the latest checkpoint available."""

    keep_last: int | None = Field(None, ge=1)
    """Keep at most this many recent step checkpoints on disk. If None, never clean old checkpoints based on recency."""

    keep_interval: int | None = Field(None, ge=1)
    """Keep checkpoints at every N steps permanently (e.g. ``keep_interval=100`` keeps step 100, 200, ...). If None, no interval-based keeping."""

    skip_progress: bool = False
    """Skip loading the progress from checkpoint."""

    skip_scheduler: bool = False
    """Skip loading the scheduler from checkpoint."""

    skip_dataloader: bool = False
    """Skip loading the dataloader from checkpoint."""

    skip_optimizer: bool = False
    """Skip loading the optimizer state from checkpoint."""


class EMAParallelConfig(BaseConfig):
    """Parallel layout overrides for a dedicated EMA scorer."""

    dp_replicate: int | None = Field(None, ge=1)
    cp: int | None = Field(None, ge=1)
    cp_style: Literal["ring", "ulysses"] | None = None
    ep: Annotated[int, Field(ge=1)] | Literal["auto"] | None = None
    ep_comm_backend: EPCommBackend | None = None
    deepep_num_sms: int | None = Field(None, ge=1)
    deepep_token_chunk_size: int | None = Field(None, ge=1)


class EMAKLConfig(BaseConfig):
    """Reverse-KL regularization against an EMA of published policy weights."""

    coefficient: float = Field(0.0, ge=0, allow_inf_nan=False)
    """KL coefficient. Zero disables both the regularizer and the reference model."""

    decay: float = Field(0.95, ge=0, lt=1, allow_inf_nan=False)
    """EMA update: ``reference = decay * reference + (1 - decay) * published_policy``."""


class ResidentEMAKLOwner:
    """Shared owner decision and resource declaration for losses with an ``ema_kl`` field.

    Construction (``setup_resident_owners``), resource admission and config validation
    all read ``resident_reference()``, so they cannot disagree about whether the
    resident EMA model exists. Each loss declares its own ``ema_kl`` field so that its
    feature-off serialization stays what it was before the mixin existed.
    """

    def resident_reference(self) -> EMAKLConfig | None:
        """The same owner decision drives construction and resource admission."""
        return self.ema_kl if self.ema_kl is not None and self.ema_kl.coefficient else None

    @property
    def resource_requirements(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "resident_models": [
                {
                    "owner": "ema_reference",
                    "shape": "policy",
                    "copies": 1,
                    "optimizer": False,
                    "requires_checkpoint_state": True,
                }
            ]
            if self.resident_reference() is not None
            else [],
        }


class DefaultLossConfig(BaseConfig, ResidentEMAKLOwner):
    type: Literal["default"] = "default"

    dppo_mask_low: float = Field(0.2, ge=0)
    """Lower DPPO masking threshold."""

    dppo_mask_high: float = Field(0.2, ge=0)
    """Upper DPPO masking threshold."""

    adv_tau: float = Field(1.0, ge=0)
    """Temperature for the advantage term."""

    kl_tau: float = Field(1e-3, ge=0)
    """Temperature for the KL term."""

    ema_kl: EMAKLConfig | None = Field(None, exclude_if=lambda value: value is None)
    """Optional reverse KL to a trainer-resident EMA reference, added once per RL token after the
    DPPO terms with the RL token weights and no advantage, DPPO mask or importance cap. None
    (omitted from serialization) or a zero coefficient disables it and its reference model."""


class IPOLossConfig(BaseConfig):
    type: Literal["ipo"] = "ipo"
    ipo_threshold: float = Field(0.1, ge=0)
    """Upper DPPO masking threshold."""

    adv_tau: float = Field(1.0, ge=0)
    """Temperature for the advantage term."""

    kl_tau: float = Field(1e-3, ge=0)
    """Temperature for the KL term."""

    @property
    def resource_requirements(self) -> dict[str, Any]:
        return {"schema_version": 1, "resident_models": []}


class ScoreCenteringConfig(BaseConfig):
    """Center the capped REINFORCE score using the behavior policy's measured top-K head."""

    top_k: int = Field(128, ge=1, strict=True)
    tail_epsilon: float = Field(1e-6, gt=0, lt=1, allow_inf_nan=False)


class ReinforceLossConfig(BaseConfig, ResidentEMAKLOwner):
    """REINFORCE with detached, optionally truncated importance weights."""

    type: Literal["reinforce"] = "reinforce"

    importance_cap: float | None = Field(2.0, gt=0, allow_inf_nan=False)
    """Upper token importance-ratio cap. None disables importance weighting entirely."""

    ema_kl: EMAKLConfig | None = None
    """Optional EMA KL regularizer on RL tokens; None disables it."""

    score_centering: ScoreCenteringConfig | None = Field(None, exclude_if=lambda value: value is None)
    """Request the sampler's head for each action and apply the head-and-tail score correction."""

    @property
    def resource_requirements(self) -> dict[str, Any]:
        requirements = super().resource_requirements
        if self.score_centering is not None:
            requirements["workspace"] = {"type": "score_centering", "top_k": self.score_centering.top_k}
        return requirements


class SamplerReplayLossConfig(BaseConfig):
    """Policy gradient through replayed sampler activations, with detached activation trust weights."""

    type: Literal["sampler_replay"] = "sampler_replay"
    atw_threshold: float = Field(0.001, gt=0, allow_inf_nan=False)
    directory: Path | None = None
    """Per-run directory shared by inference, the orchestrator and the trainer."""

    retention: Literal["auto", "retained", "consumed"] = "auto"
    """Auto releases trained records on managed fixed runs, and preserves them wherever batches may be replayed."""

    @property
    def resource_requirements(self) -> dict[str, Any]:
        return {"schema_version": 1, "resident_models": [], "workspace": {"type": "sampler_replay"}}


class CustomLossConfig(BaseConfig):
    type: Literal["custom"] = "custom"

    import_path: str
    """Import path to the loss function (e.g. ``my_module.my_loss``)."""

    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Kwargs forwarded to the loss function."""


LossConfig: TypeAlias = Annotated[
    DefaultLossConfig | IPOLossConfig | ReinforceLossConfig | SamplerReplayLossConfig | CustomLossConfig,
    Field(discriminator="type"),
]


class FakeDataLoaderConfig(BaseConfig):
    batch_size: int | None = Field(None, ge=1)
    """Global synthetic rows per update. By default use two rows or one per data rank, whichever is larger."""

    generate_samples: bool = False
    """Generate separate samples and pack them into a single micro-batch instead of using random tensors."""


def resolve_pack_max_tokens(seq_len: int, pad_to_multiple_of: int, pack_max_tokens: int | None) -> int:
    """Return the unpadded bin limit that fits the configured physical ceiling."""
    if pack_max_tokens is None:
        return seq_len
    if pad_to_multiple_of < 1:
        raise ValueError("Packing requires a positive padding multiple")
    aligned_cap = pack_max_tokens - pack_max_tokens % pad_to_multiple_of
    if aligned_cap < seq_len:
        raise ValueError(
            f"pack_max_tokens={pack_max_tokens} must fit seq_len={seq_len} after padding to {pad_to_multiple_of}"
        )
    return aligned_cap


class BinaryPrefixConfig(BaseConfig):
    max_logical_tokens: int = Field(ge=1)
    """Maximum supervised occurrences across two original, individually capped input records."""
    max_head_workspace_mib: int = Field(3072, ge=1)
    """Allowance for logical FP32 hidden gradients, their cast and reduction to compact input rows."""


class DataLoaderConfig(BaseConfig):
    judge_prefix_sharing: bool | Literal["auto"] | None = Field(None, exclude_if=lambda enabled: enabled is None)
    """Sparse judge runs default to "auto". Fresh runs enable qualified sharing. Resumes inherit the checkpoint."""

    binary_prefix: BinaryPrefixConfig | Literal["auto", "off"] | None = Field(
        None, exclude_if=lambda value: value is None
    )
    """Fresh RL runs use ordinary packing. Set to "auto" to calibrate eligible stable Qwen3.5-4B H200
    trainers on an ordinary update and consider aligned binary packing when all ranks have enough memory.
    Omission on resume inherits the checkpoint policy. Set to "off" to force ordinary packing.
    An explicit budget selects the experimental binary path and its configured limits."""

    fake: FakeDataLoaderConfig | None = None
    """Use a fake data loader sampling random micro-batches (for debugging)."""

    pack_max_tokens: int | None = Field(None, ge=1)
    """Maximum physical tokens per real policy microbatch, including CP padding. Must fit one padded
    model.seq_len sample. Unset uses model.seq_len before padding. Larger caps may require more memory."""


class BaseWeightBroadcastConfig(BaseConfig):
    pass


class FileSystemWeightBroadcastConfig(BaseWeightBroadcastConfig):
    type: Literal["filesystem"] = "filesystem"

    save_sharded: bool = True
    """Save the weight checkpoint in sharded format."""

    save_format: Literal["safetensors", "torch"] = "safetensors"
    """Weight checkpoint serialization format."""


class NCCLWeightBroadcastConfig(BaseWeightBroadcastConfig):
    type: Literal["nccl"] = "nccl"
    receiver_backend: Literal["vllm", "sglang"] = Field("vllm", exclude_if=lambda backend: backend == "vllm")
    """Fixed policy receiver. The RL launcher derives it from the managed inference backend."""

    host: str = "localhost"
    """Host for the NCCL broadcast rendezvous."""

    port: int = 29501
    """Port for the NCCL broadcast rendezvous."""

    timeout: int = 1200
    """Timeout in seconds for the NCCL broadcast."""

    # TODO: Should not be configurable, but auto-inferred
    inference_world_size: int = 1
    """Number of GPUs used for inference."""

    quantize_in_weight_transfer: bool = False
    """Use kernel-format FP8 quantized NCCL transfer for weight updates. When disabled, uses default HF checkpoint-format transfer."""


WeightBroadcastConfig: TypeAlias = Annotated[
    FileSystemWeightBroadcastConfig | NCCLWeightBroadcastConfig, Field(discriminator="type")
]


class TrainerConfig(BaseConfig):
    rollout_credit_audit: bool = Field(False, exclude_if=lambda enabled: not enabled)
    """Record Duel policy credit for offline reconciliation."""

    model: ModelConfig = ModelConfig()

    tokenizer: TokenizerConfig = TokenizerConfig()

    data: DataLoaderConfig = DataLoaderConfig()

    loss: LossConfig = DefaultLossConfig()
    """Loss config for the rl loss component (see ``setup_rl_loss_fn``). The ce / ref_kl components are fixed and do not read this."""

    @model_validator(mode="after")
    def validate_sampler_objective(self):
        replay = isinstance(self.loss, SamplerReplayLossConfig)
        centering = isinstance(self.loss, ReinforceLossConfig) and self.loss.score_centering is not None
        if (replay or centering) and (self.data.fake or self.bench):
            raise ValueError("Sampler objectives require evidence from real generation")
        if replay:
            if self.model.cp != 1 or self.data.binary_prefix not in (None, "auto", "off"):
                raise ValueError("Sampler Replay requires ordinary packing and context parallelism 1")
            if self.model.compile is not None and self.model.compile.fullgraph:
                raise ValueError("Sampler Replay activation substitution requires compile.fullgraph=false")
            if self.model.fused_lm_head_token_chunk_size == "disabled" or not self.model.lm_head_fp32_logits:
                raise ValueError("Sampler Replay requires the chunked FP32-output policy head")
            if (
                self.model.fp8
                or self.model.vlm
                or self.model.impl == "hf"
                or self.model.lora
                or self.max_concurrent_runs != 1
            ):
                raise ValueError("Sampler Replay requires one full-parameter native BF16 dense Qwen3 policy")
        return self

    dedicated_ema: bool = Field(False, exclude_if=lambda value: not value)
    """Score and update the EMA on a dedicated group. Resolved from the parent deployment allocation."""

    ema_parallel: EMAParallelConfig | None = Field(None, exclude_if=lambda value: value is None)
    """Override the dedicated scorer's parallel layout. Its remaining model settings follow the policy."""

    def ema_model_config(self) -> ModelConfig:
        if self.ema_parallel is None:
            return self.model.model_copy(deep=True)
        model = self.model.model_dump()
        model.update(self.ema_parallel.model_dump(exclude_none=True))
        return ModelConfig.model_validate(model)

    optim: OptimizerConfig = AdamWConfig()

    scheduler: SchedulerConfig = ConstantSchedulerConfig()

    ckpt: CheckpointConfig | None = None
    """Full training-state checkpoint configuration (model + optimizer + scheduler). If None, no resume-capable checkpoints are written."""

    weight_broadcast: WeightBroadcastConfig = FileSystemWeightBroadcastConfig()
    """Transport used to broadcast updated weights from trainer to inference."""

    rollout_transport: TransportConfig = FileSystemTransportConfig()
    """Transport used to ship rollouts from orchestrator to trainer."""

    log: TrainerLogConfig = TrainerLogConfig()

    wandb: WandbConfig | None = None

    output_dir: Path = Path("outputs")
    """Directory to write outputs to — checkpoints, weights, rollouts, and logs are written as subdirectories. Should be a persistent directory with enough disk space and unique per experiment running on a single node."""

    matmul_precision: Literal["highest", "high", "medium"] = "high"
    """Precision for float32 matrix multiplications. ``highest`` is full FP32 (required on ROCm/AMD GPUs to avoid catastrophic precision loss in softmax over large vocabularies). ``high`` enables TF32 on NVIDIA GPUs for a speedup with minor precision tradeoff. See ``torch.set_float32_matmul_precision``."""

    max_steps: int | None = Field(default=None, ge=1)
    """Maximum number of training steps. If None, runs indefinitely."""

    enable_router_replay: bool = False
    """Return routed experts in the batch so the trainer can replay routing. Requires ``enable_return_routed_experts=true`` on the vLLM server (or ``--enable-return-routed-experts``) and is only supported for custom models."""

    memory_profiler_path: Path | None = None
    """Path to write the memory profile to."""

    bench: BenchConfig | None = None
    """Benchmark-mode configuration. When set, ``max_steps`` is forced to 4 and fake data is used."""

    gc: GCConfig | None = GCConfig()
    """Garbage collection config. Disables automatic GC and runs deterministic collections every N steps to avoid stragglers. Set to null to use Python's default GC behavior."""

    trace_path: Path | None = None
    """Path to write the PyTorch profiler trace to."""

    dist_timeout_seconds: int = 3600
    """Timeout in seconds for torch distributed ops."""

    heartbeat: HeartbeatConfig | None = None
    """BetterStack heartbeat configuration for monitoring training progress."""

    metrics_server: MetricsServerConfig | None = None
    """Prometheus metrics server configuration. If set, exposes a ``/metrics`` endpoint for scraping."""

    max_concurrent_runs: int = Field(1, ge=1)
    """Maximum number of concurrent runs to allow. If 1, only one run may run at a time."""

    enable_token_export: bool = False
    """Opt-in per-token JSONL export for rollout debugging. When enabled, writes token ids and aligned trainer metrics after each forward pass."""

    env_vars: EnvVars = {}
    """Extra environment variables for the trainer process(es). Merged on top of the launcher defaults."""

    @model_validator(mode="after")
    def validate_rl_checkpoint_options(self, info: ValidationInfo):
        if self.ckpt is None or (info.context or {}).get("resolved_checkpoint_request"):
            return self
        unsupported = [
            name for name in ("skip_scheduler", "skip_progress", "skip_dataloader") if getattr(self.ckpt, name)
        ]
        if unsupported:
            raise ValueError(
                f"RL trainer checkpoints retain the scheduler and update cursor and have no SFT dataloader. These reset flags are SFT-only: {', '.join(unsupported)}"
            )
        # RLConfig copies the shared run's schedule into both configurations.
        # Per-tenant orchestration consumes these four mirrored settings.
        if self.max_concurrent_runs > 1:
            per_run = {"interval", "keep_last", "keep_interval", "resume_step"}
            overrides = self.ckpt.model_dump(exclude=per_run, exclude_defaults=True)
            if overrides:
                fields = ", ".join(f"ckpt.{name}" for name in overrides)
                raise ValueError(
                    f"Multi-run RL writes checkpoints under each run's output_dir and reads its orchestrator.ckpt. "
                    f"Remove these overrides from the shared or trainer config: {fields}"
                )
        return self

    @model_validator(mode="after")
    def inherit_checkpoint_head_backend(self):
        if self.ckpt is not None and self.ckpt.resume_step is not None:
            omitted_on_resume(self.model)
        if self.max_concurrent_runs > 1 and self.model.lm_head_stats_backend == "auto":
            if HEAD_BACKEND_FIELD in self.model.model_fields_set:
                raise ValueError(
                    "Dynamic adapters share a vocabulary head across incoming checkpoints. "
                    "Use lm_head_stats_backend='torch' or omit the field when max_concurrent_runs > 1."
                )
            self.model.lm_head_stats_backend = "torch"
        return self

    @model_validator(mode="after")
    def validate_ema_kl(self):
        # Capability restrictions only; the model family and implementation are not restricted.
        if not isinstance(self.loss, ResidentEMAKLOwner) or self.loss.resident_reference() is None:
            if self.dedicated_ema or self.ema_parallel is not None:
                raise ValueError("dedicated EMA requires an active trainer.loss.ema_kl coefficient")
            return self
        if self.max_concurrent_runs != 1 or self.model.lora is not None:
            raise ValueError("EMA KL requires one full-parameter run")
        if self.model.vlm is not None:
            raise ValueError("EMA KL supports text-only models")
        if self.enable_router_replay:
            raise ValueError("EMA KL does not support router replay")
        if self.model.fp8 or (
            self.weight_broadcast.type == "nccl" and self.weight_broadcast.quantize_in_weight_transfer
        ):
            raise ValueError("EMA KL requires unquantized BF16 weight publication")
        return self

    @model_validator(mode="after")
    def validate_pack_max_tokens(self):
        resolve_pack_max_tokens(self.model.seq_len, self.model.cp, self.data.pack_max_tokens)
        return self

    @model_validator(mode="after")
    def vlms_require_bfloat16(self):
        if self.model.vlm is not None and (
            self.model.optimization_dtype != "bfloat16" or self.model.reduce_dtype != "bfloat16"
        ):
            raise ValueError(
                "VLM models must use optimization_dtype='bfloat16' and reduce_dtype='bfloat16' to match vLLM inference."
            )
        return self

    @model_validator(mode="after")
    def vlm_freeze_incompatible_with_lora(self):
        if self.model.vlm is not None and not self.model.vlm.freeze_vision_encoder and self.model.lora is not None:
            raise ValueError(
                "freeze_vision_encoder=false is incompatible with LoRA. "
                "LoRA freezes all non-adapter parameters including the vision encoder."
            )
        return self

    @model_validator(mode="after")
    def auto_setup_bench(self):
        if self.bench is not None:
            self.max_steps = 4  # 1 Warmup + 3 Benchmark
            if not self.data.fake:
                self.data.fake = FakeDataLoaderConfig()
            if self.ckpt:  # Do not checkpoint
                self.ckpt = None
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
    def validate_optim_cpu_offload_single_run(self):
        if self.model.optim_cpu_offload and self.max_concurrent_runs > 1:
            raise ValueError("Optimizer CPU offload is not supported with max_concurrent_runs > 1")
        return self

    @model_validator(mode="after")
    def validate_lora_broadcast(self):
        if self.model.lora is not None and self.weight_broadcast.type == "nccl":
            # TODO: Support this
            raise ValueError("NCCL weight broadcast does not support LoRA yet.")
        return self

    @model_validator(mode="after")
    def auto_setup_tokenizer(self):
        if self.tokenizer.name is None:
            self.tokenizer.name = self.model.name
        if self.tokenizer.trust_remote_code is None:
            self.tokenizer.trust_remote_code = self.model.trust_remote_code
        return self

    @model_validator(mode="after")
    def ep_only_with_custom_impl(self):
        if self.model.ep != 1 and self.model.ep != "auto" and self.model.impl not in ("custom", "auto"):
            raise ValueError("EP is only supported with the custom implementation or auto mode")

        return self

    @model_validator(mode="after")
    def router_replay_only_with_custom_impl(self):
        if self.enable_router_replay and self.model.impl not in ("custom", "auto"):
            raise ValueError("Router replay is only supported with the custom implementation or auto mode")

        return self
