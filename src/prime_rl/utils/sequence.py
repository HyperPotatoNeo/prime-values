from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext
    from torch.distributed import ProcessGroup


def validate_olmicro_context_parallelism(model_type: str | None, *, cp: int) -> None:
    if model_type == "olmicro" and cp > 1:
        raise ValueError("Olmicro training requires cp=1 for its gated delta layers")


def qwen35_delta_requires_single_sequence(
    model_config: dict, *, impl: str, cp: int, cp_style: str = "ring", vlm: bool = False
) -> bool:
    """Account for the convolution and recurrent state of Qwen3.5 linear-attention layers."""
    text = model_config.get("text_config") or model_config
    family = text.get("model_type", model_config.get("model_type"))
    if family not in {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"}:
        return False
    if cp > 1 and vlm:
        raise ValueError("Qwen3.5 context parallelism is supported for text-only training")
    layers = text.get("layer_types")
    # Both native Qwen3.5 configs default to full attention every fourth layer.
    hybrid = "linear_attention" in layers if layers is not None else text.get("full_attention_interval", 4) != 1
    if not hybrid:
        return False
    moe = family in {"qwen3_5_moe", "qwen3_5_moe_text"}
    if cp > 1:
        if cp_style != "ulysses":
            raise ValueError("Packed Qwen3.5 DeltaNet with CP requires trainer.model.cp_style='ulysses'")
        if moe and impl == "hf":
            raise ValueError("Packed Qwen3.5 MoE with CP requires model.impl='custom' or 'auto'")
        return False
    # The native dense HF patch and custom MoE consume reset positions. The
    # separate HF MoE recurrence expects boundaries the policy forward does not pass.
    return moe and impl == "hf"


# Attention implementations that consume reset positions as varlen boundaries.
# ``fa4`` is the legacy custom-model kernel; ``flash_attention_4`` is the HF one.
VARLEN_ATTENTION = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4", "fa4"})

# The only FlashAttention 4 build validated for HF dense Qwen3.5 training.
VALIDATED_FA4_VERSION = "4.0.0b40"


def qwen35_dense_fa4_qualified(
    model_config: dict, *, impl: str, cp: int, vlm: bool, capability: tuple[int, int] | None, cp_style: str = "ring"
) -> bool:
    """HF dense Qwen3.5 text training on SM90, with local or Ulysses full attention."""
    text = model_config.get("text_config") or model_config
    return (
        model_config.get("model_type") in {"qwen3_5", "qwen3_5_text"}
        and text.get("model_type", model_config.get("model_type")) in {"qwen3_5", "qwen3_5_text"}
        and text.get("head_dim") == 256
        and impl != "custom"
        and (cp == 1 or cp_style == "ulysses")
        and not vlm
        and capability == (9, 0)
    )


def select_attn_implementation(
    *, qualified: bool, stable_packing: bool, fa3_available: bool, fa4_version: str | None
) -> str:
    """Resolve ``attn='auto'``. Everything outside the qualified path keeps the old FA2 default.

    On the qualified path, ordinary training uses FA3. Stable packing needs a
    deterministic backward, which FA3 does not provide at head_dim 256, so it
    uses the validated HF FA4 build. A missing package falls back to FA2.
    """
    if not qualified:
        return "flash_attention_2"
    if stable_packing:
        return "flash_attention_4" if fa4_version == VALIDATED_FA4_VERSION else "flash_attention_2"
    return "flash_attention_3" if fa3_available else "flash_attention_2"


def model_supports_sequence_packing(model: torch.nn.Module) -> bool:
    """Pack independent examples only on attention paths that use their reset positions."""
    return getattr(model.config, "_attn_implementation", None) in VARLEN_ATTENTION and not getattr(
        model, "requires_single_sequence", False
    )


@dataclass(frozen=True, eq=False)
class PackedSequenceMetadata:
    lengths: tuple[int, ...]
    offsets: tuple[int, ...]
    max_seqlen: int
    cu_seqlens: torch.Tensor
    _checked_version: int | None = field(default=None, init=False, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.offsets[-1]

    def validate_shape(self, batch_size: int, sequence_length: int, device: torch.device) -> None:
        if not self.offsets:
            raise ValueError("Packing metadata requires cumulative offsets")
        if batch_size != 1 or sequence_length != self.total_tokens:
            raise ValueError(
                f"Packing metadata requires shape (1, {self.total_tokens}), got ({batch_size}, {sequence_length})"
            )
        if self.cu_seqlens.device != device:
            raise ValueError(f"Packing metadata device {self.cu_seqlens.device} does not match inputs {device}")
        cu = self.cu_seqlens
        version = None if cu.is_inference() else cu._version
        if version is not None and self._checked_version == version:
            return
        # Direct construction or an in-place change bypasses the CPU lengths factory.
        if (
            not isinstance(self.lengths, tuple)
            or not isinstance(self.offsets, tuple)
            or not self.lengths
            or any(type(length) is not int or length <= 0 for length in self.lengths)
            or self.offsets != tuple(accumulate(self.lengths, initial=0))
            or self.max_seqlen != max(self.lengths)
            or cu.dtype != torch.int32
            or cu.ndim != 1
            or not cu.is_contiguous()
            or tuple(cu.tolist()) != self.offsets
        ):
            raise ValueError("Packing lengths, maximum length and cumulative offsets must agree")
        object.__setattr__(self, "_checked_version", version)

    def for_cp(self, cp_rank: int, cp_world_size: int) -> PackedSequenceMetadata:
        if type(cp_world_size) is not int or cp_world_size < 1:
            raise ValueError("Context parallel world size must be a positive integer")
        if type(cp_rank) is not int or not 0 <= cp_rank < cp_world_size:
            raise ValueError("Context parallel rank is outside the world size")
        if self.total_tokens % cp_world_size:
            raise ValueError("Packed token count must be divisible by context parallel world size")
        if cp_world_size == 1:
            return self
        chunk = self.total_tokens // cp_world_size
        start, end = cp_rank * chunk, (cp_rank + 1) * chunk
        lengths = [min(right, end) - max(left, start) for left, right in zip(self.offsets, self.offsets[1:])]
        return prepare_packed_sequence_metadata(
            [length for length in lengths if length > 0], total_tokens=chunk, device=self.cu_seqlens.device
        )


@dataclass(frozen=True, eq=False)
class PackedContextParallel:
    """Global row boundaries and per-rank kernel state, owned by one forward and its backward."""

    global_metadata: PackedSequenceMetadata
    group: ProcessGroup
    fla_context: FLACPContext | None = None


def packed_metadata_from_positions(position_ids: torch.Tensor, device: torch.device) -> PackedSequenceMetadata:
    """Read reset boundaries before transferring an SFT row from the dataloader to its device."""
    if position_ids.device.type != "cpu" or position_ids.ndim != 2 or position_ids.shape[0] != 1:
        raise ValueError("Packed CP requires a single CPU position row")
    total = position_ids.shape[1]
    starts = (position_ids[0, 1:] == 0).nonzero().flatten().add(1).tolist()
    boundaries = [0, *starts, total]
    lengths = [end - start for start, end in zip(boundaries, boundaries[1:])]
    return prepare_packed_sequence_metadata(lengths, total_tokens=total, device=device)


def prepare_packed_sequence_metadata(
    lengths: Sequence[int], *, total_tokens: int, device: torch.device | str
) -> PackedSequenceMetadata:
    """Prepare varlen boundaries from CPU packing lengths without reading device tensors."""
    if isinstance(lengths, torch.Tensor):
        raise TypeError("Packing lengths must be CPU integer metadata, not a tensor")
    lengths = tuple(lengths)
    if not lengths or any(type(length) is not int or length <= 0 for length in lengths):
        raise ValueError("Packing lengths must be nonempty positive integers")
    if type(total_tokens) is not int or total_tokens <= 0 or sum(lengths) != total_tokens:
        raise ValueError("Packing lengths must sum to the positive input token count")
    if total_tokens > torch.iinfo(torch.int32).max:
        raise ValueError("Packed token count exceeds int32 cumulative-offset capacity")
    offsets = tuple(accumulate(lengths, initial=0))
    # Versioned storage lets the model boundary detect an in-place edit even
    # during inference. The normal factory path needs no device-to-host read.
    with torch.inference_mode(False):
        cu = torch.tensor(offsets, dtype=torch.int32, device="cpu").to(device, non_blocking=True)
    metadata = PackedSequenceMetadata(lengths=lengths, offsets=offsets, max_seqlen=max(lengths), cu_seqlens=cu)
    object.__setattr__(metadata, "_checked_version", cu._version)
    return metadata


class _ModelBatchOffsets(NamedTuple):
    """Private offsets derived from this forward's positions, shared by its decoder blocks."""

    tensor: torch.Tensor
    batch_size: int
    sequence_length: int
    max_seqlen: int


def validate_batched_offsets(cu_seqlens: torch.Tensor, batch_size: int) -> tuple[int, int]:
    """Check a raw cumulative vector once before it is used by a native decoder."""
    if cu_seqlens is None or cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
        raise ValueError("Batched varlen attention requires contiguous 1D int32 cumulative offsets")
    offsets = cu_seqlens.tolist()
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] < batch_size or offsets[-1] % batch_size:
        raise ValueError("Cumulative offsets do not describe nonempty equal-sized batch rows")
    sequence_length = offsets[-1] // batch_size
    lengths = [right - left for left, right in zip(offsets, offsets[1:])]
    if min(lengths) <= 0 or not set(range(0, offsets[-1], sequence_length)).issubset(offsets):
        raise ValueError("Invalid cumulative offsets or missing boundary between batch rows")
    return sequence_length, max(lengths)


def prepare_decoder_varlen_offsets(cu_seqlens: torch.Tensor, batch_size: int) -> torch.Tensor | _ModelBatchOffsets:
    if batch_size == 1:
        torch._dynamo.mark_dynamic(cu_seqlens, 0)
        return cu_seqlens
    # Model forwards own these offsets across all compiled blocks. Copying the
    # small vector also isolates it from changes to a caller's original tensor.
    offsets = cu_seqlens.clone()
    sequence_length, max_seqlen = validate_batched_offsets(offsets, batch_size)
    torch._dynamo.mark_dynamic(offsets, 0)
    return _ModelBatchOffsets(offsets, batch_size, sequence_length, max_seqlen)


def validate_batched_varlen_mask(attention_mask, inputs: torch.Tensor | None, implementation: str) -> None:
    """Native varlen kernels take sequence offsets, with no representation for padding or arbitrary masks."""
    if attention_mask is None or inputs is None or inputs.shape[0] == 1 or implementation not in VARLEN_ATTENTION:
        return
    if (
        not isinstance(attention_mask, torch.Tensor)
        or attention_mask.shape != inputs.shape[:2]
        or not (attention_mask == 1).all().item()
    ):
        raise ValueError("Native batched varlen attention requires padding-free rows and causal attention")


def get_cu_seqlens_from_position_ids(
    position_ids: torch.Tensor, input_shape: tuple[int, int] | None = None
) -> tuple[torch.Tensor, int]:
    """Build local-relative cumulative sequence lengths from packed position ids.

    ``position_ids`` may be a full packed sequence or a context-parallel local shard.
    In the shard case, the first local token can be a continuation with a non-zero
    position id, so cumulative offsets must be anchored to the local tensor rather
    than to the absolute position id value.
    """
    if input_shape is not None:
        batch_size, sequence_length = input_shape
        if (
            position_ids.ndim != 2
            or position_ids.shape[0] not in (1, batch_size)
            or position_ids.shape[1] != sequence_length
        ):
            raise ValueError(f"Position rows {tuple(position_ids.shape)} do not match input shape {tuple(input_shape)}")
        position_ids = position_ids.expand(batch_size, sequence_length)
    total_tokens = position_ids.numel()
    assert total_tokens > 0, "Cannot build cu_seqlens for an empty position_ids tensor"

    starts_mask = position_ids == 0
    if position_ids.ndim == 2 and position_ids.shape[0] > 1:
        starts_mask[:, 0] = True
    zero_starts = starts_mask.reshape(-1).nonzero(as_tuple=True)[0]
    starts = torch.cat(
        [torch.zeros(1, dtype=zero_starts.dtype, device=zero_starts.device), zero_starts]
    ).unique_consecutive()

    ends = torch.cat(
        [
            starts[1:],
            torch.tensor([total_tokens], dtype=starts.dtype, device=starts.device),
        ]
    )
    seqlens = ends - starts

    cu_seqlens = torch.empty(seqlens.numel() + 1, dtype=torch.int32, device=position_ids.device)
    cu_seqlens[0] = 0
    cu_seqlens[1:] = seqlens.cumsum(dim=0, dtype=torch.int32)
    max_seqlen = seqlens.max().item()
    return cu_seqlens, max_seqlen


def get_cu_seqlens_from_seq_lens(seq_lens: torch.Tensor, total_tokens: int | None = None) -> tuple[torch.Tensor, int]:
    if seq_lens.ndim != 1:
        raise ValueError(f"seq_lens must be 1D, got shape={tuple(seq_lens.shape)}")
    if seq_lens.numel() == 0:
        raise ValueError("seq_lens must not be empty")
    if bool((seq_lens <= 0).any().item()):
        raise ValueError(f"seq_lens must be positive, got {seq_lens.tolist()}")
    if total_tokens is not None and int(seq_lens.sum().item()) != total_tokens:
        raise ValueError(f"seq_lens sum must equal sequence length: {seq_lens.tolist()} vs {total_tokens}")

    seq_lens = seq_lens.to(dtype=torch.int32)
    cu_seqlens = torch.empty(seq_lens.numel() + 1, dtype=torch.int32, device=seq_lens.device)
    cu_seqlens[0] = 0
    cu_seqlens[1:] = seq_lens.cumsum(dim=0, dtype=torch.int32)
    return cu_seqlens, int(seq_lens.max().item())
