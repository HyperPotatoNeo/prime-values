"""Compact coordinates for one shared prefix and complete policy trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from prime_rl.trainer.prefix_attention import BinaryPrefixAttention
from prime_rl.trainer.prefix_packing import worthwhile_prefix
from prime_rl.trainer.rl.normalization import count_loss_tokens

# Conservative allowance for explicit initial/final FP32 state tensors across GDN layers.
# Kernel workspaces and other activations are outside this bound.
# Match FLA's chunk_gated_delta_rule training recurrence in both independent and forked calls.
QWEN35_GDN_CHUNK_SIZE = 64

_MAX_FORK_STATE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class PrefixModelGeometry:
    conv_width: int
    # Charge a state slot at every linear-attention layer, even under activation checkpointing.
    state_bytes_across_layers: int

    fork_alignment: int = 1

    def fits_state_slots(self, count: int) -> bool:
        return count * self.state_bytes_across_layers <= _MAX_FORK_STATE_BYTES

    @classmethod
    def from_text_config(cls, text) -> PrefixModelGeometry | None:
        dims = [
            getattr(text, name, None)
            for name in (
                "linear_num_value_heads",
                "linear_key_head_dim",
                "linear_value_head_dim",
                "linear_conv_kernel_dim",
            )
        ]
        if any(type(x) is not int or x <= 0 for x in dims):
            return None
        heads, key_dim, value_dim, conv_width = dims
        layers = text.layer_types.count("linear_attention")
        return cls(conv_width, 4 * heads * key_dim * value_dim * layers, QWEN35_GDN_CHUNK_SIZE if layers else 1)


@dataclass(frozen=True, eq=False)
class PrefixLevel:
    # Contiguous nodes at one depth share one variable-length DeltaNet launch.
    tokens: slice
    lengths: tuple[int, ...]
    offsets: Tensor
    parents: Tensor | None


@dataclass(frozen=True, eq=False)
class PackedPrefix:
    representatives: Tensor
    occurrences: Tensor
    conv_tape: Tensor
    conv_outputs: Tensor
    conv_offsets: Tensor
    levels: tuple[PrefixLevel, ...]
    binary: BinaryPrefixAttention
    binary_offsets: tuple[Tensor, ...]
    ordered_judge_gradients: bool = False


def policy_prefix_layout(
    batch, *, model_geometry: PrefixModelGeometry, device: torch.device | str
) -> PackedPrefix | None:
    """Construct metadata from the CPU loader, never from GPU token values or environment identity."""
    binary = batch.get("binary_prefix")
    if (
        binary is None
        or len(batch["sequence_lengths"]) != 2
        or batch.get("mm_kwargs") is not None
        or batch.get("mm_token_type_ids") is not None
        or batch.get("routed_experts") is not None
        or not any(count_loss_tokens([batch]))
    ):
        return None
    if binary.shared % model_geometry.fork_alignment:
        raise ValueError("Binary prefix disagrees with the model's recurrent chunk boundary")
    return _binary_layout(binary, model_geometry.conv_width, device)


@dataclass(frozen=True)
class JudgePrefixBudget:
    geometry: PrefixModelGeometry
    hidden_size: int
    allow_extra_row: bool = False

    @property
    def max_leaves(self) -> int:
        # Eight bounded FA4 launches per layer at most. Include the root recurrent state.
        return min(8, _MAX_FORK_STATE_BYTES // max(1, self.geometry.state_bytes_across_layers) - 1)

    def accepts(self, lengths: tuple[int, ...], shared: int) -> bool:
        logical = sum(lengths)
        unique = logical - (len(lengths) - 1) * shared
        return (
            2 <= len(lengths) <= self.max_leaves
            and min(lengths) > shared
            and worthwhile_prefix(shared, logical)
            and unique + (len(lengths) + 1) * (self.geometry.conv_width - 1) <= logical
            and self.hidden_size * max(6 * logical, 4 * (logical + unique)) <= 3072 * 1024**2
        )


def judge_prefix_layout(batch, budget: JudgePrefixBudget, device) -> PackedPrefix | None:
    """Prove the exact masked prompt from the logical CPU record before compacting backbone rows."""
    planned = batch.get("judge_shared_prefix")
    if not planned:
        return None
    weights = batch.get("judge_loss_weights")
    lengths = tuple(batch["sequence_lengths"])
    if (
        weights is None
        or len(weights) != len(lengths)
        or any(batch[name].device.type != "cpu" for name in ("input_ids", "position_ids", "loss_mask"))
        or any(w is None for w in weights)
        or not 2 <= len(lengths) <= budget.max_leaves
        or any(batch.get(k) is not None for k in ("mm_kwargs", "mm_token_type_ids", "routed_experts"))
    ):
        return None
    prompts = []
    for mask in batch["loss_mask"][0].split(lengths):
        targets = mask.nonzero()
        if not len(targets):
            return None
        prompts.append(int(targets[0, 0]))
    if len(set(prompts)) != 1:
        return None
    prompt = prompts[0]
    shared = prompt - prompt % budget.geometry.fork_alignment
    if shared != planned or not budget.accepts(lengths, shared):
        return None
    ids = batch["input_ids"][0].split(lengths)
    positions = batch["position_ids"][0].split(lengths)
    if any(not torch.equal(ids[0][:prompt], track[:prompt]) for track in ids[1:]) or any(
        not torch.equal(track, torch.arange(len(track))) for track in positions
    ):
        return None
    a, b, *rest = (length - shared for length in lengths)
    plan = BinaryPrefixAttention(shared, a, b, tuple(rest))
    return _binary_layout(plan, budget.geometry.conv_width, device, ordered_judge_gradients=True)


def _binary_layout(plan, conv_width, device, *, ordered_judge_gradients=False):
    """Build the packed prefix layout for a shared root and N active suffixes."""
    p = plan.shared
    suffixes = tuple(plan.suffixes)
    k = len(suffixes)
    suffix_lengths = np.asarray(suffixes, dtype=np.int64)
    suffix_offsets = np.empty(k + 1, dtype=np.int64)
    suffix_offsets[0] = 0
    np.cumsum(suffix_lengths, out=suffix_offsets[1:])

    unique = int(p + suffix_offsets[-1])
    w = conv_width - 1
    all_tokens = np.arange(unique, dtype=np.int64)
    root = all_tokens[:p]
    zeros = np.full(w, unique, dtype=np.int64)
    tail = np.concatenate((zeros[: max(0, w - p)], root[max(0, p - w) :]))

    leaf_idx = np.repeat(np.arange(k, dtype=np.int64), suffix_lengths)

    representatives = all_tokens.copy()
    representatives[p:] += leaf_idx * p

    track_starts = np.arange(k, dtype=np.int64) * p + suffix_offsets[:-1]
    occurrences = np.empty(k * p + int(suffix_offsets[-1]), dtype=np.int64)
    occurrences[(track_starts[:, None] + root).ravel()] = np.tile(root, k)
    occurrences[representatives[p:]] = all_tokens[p:]

    conv_offsets = np.empty(k + 2, dtype=np.int64)
    conv_offsets[0] = 0
    conv_offsets[1:] = p + suffix_offsets + np.arange(1, k + 2, dtype=np.int64) * w

    conv_outputs = all_tokens + w
    conv_outputs[p:] += (leaf_idx + 1) * w

    conv_tape = np.empty(int(conv_offsets[-1]), dtype=np.int64)
    conv_tape[:w] = zeros
    conv_tape[(conv_offsets[1:-1, None] + np.arange(w, dtype=np.int64)).ravel()] = np.tile(tail, k)
    conv_tape[conv_outputs] = all_tokens

    def tensor(values, dtype=torch.long):
        return torch.as_tensor(values, dtype=dtype, device="cpu").to(device, non_blocking=True)

    def offsets(values):
        return tensor(values, torch.int32)

    return PackedPrefix(
        representatives=tensor(representatives),
        occurrences=tensor(occurrences),
        conv_tape=tensor(conv_tape),
        conv_outputs=tensor(conv_outputs),
        conv_offsets=offsets(conv_offsets),
        levels=(
            PrefixLevel(slice(0, p), (p,), offsets([0, p]), None),
            PrefixLevel(slice(p, unique), suffixes, offsets(suffix_offsets), tensor(np.zeros(k, dtype=np.int64))),
        ),
        binary=plan,
        binary_offsets=plan.offsets(device),
        ordered_judge_gradients=ordered_judge_gradients,
    )
