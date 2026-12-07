"""Synchronous fusion of two complete, physically bounded policy rank-file records."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from prime_rl.trainer.prefix_attention import BinaryPrefixAttention
from prime_rl.trainer.prefix_packing import worthwhile_prefix
from prime_rl.trainer.rl.loss import shift_tensor_left
from prime_rl.transport.types import CreditSpan


@dataclass(frozen=True)
class BinaryPrefixBudget:
    physical: int
    logical: int
    hidden_size: int
    conv_width: int
    head_workspace_bytes: int
    fork_alignment: int = 1
    require_fewer_mixed_calls: bool = False

    def shared_tokens(self, n: int, m: int, p: int) -> int:
        # An exact duplicate or proper prefix has no two original nonempty suffixes.
        if p <= 0 or p >= min(n, m):
            return 0
        p -= p % self.fork_alignment
        total, unique = n + m, n + m - p
        # FP32 accumulator + BF16 cast, followed by logical + compact scatter tensors.
        # FP32 inputs skip the conversion but overlap a logical and compact FP32 buffer.
        head_bytes = self.hidden_size * max(6 * total, 4 * (total + unique))
        if (
            worthwhile_prefix(p, total)
            and max(n, m) <= self.physical
            and total <= self.logical
            and unique + 3 * (self.conv_width - 1) <= self.physical
            and head_bytes <= self.head_workspace_bytes
        ):
            return p
        return 0


def _candidate(left, right, budget):
    for row in (left, right):
        if (
            len(row["sequence_lengths"]) != 1
            or row["sequence_lengths"][0] != row["input_ids"].numel()
            or not row["input_ids"].numel()
            or any(
                row.get(k) is not None
                for k in (
                    "mm_kwargs",
                    "mm_token_type_ids",
                    "routed_experts",
                    "ce_weights",
                    "ref_kl_weights",
                    "ref_logprobs",
                )
            )
        ):
            return None
    if (left.get("run_id"), left.get("run_step")) != (right.get("run_id"), right.get("run_step")):
        return None
    for key in ("sampler_topk_ids", "sampler_topk_logprobs"):
        if (left.get(key) is None) != (right.get(key) is None):
            return None
    a, b = left["input_ids"][0], right["input_ids"][0]
    n, m = a.numel(), b.numel()
    if n + m > budget.logical or min(n, m) <= 512 or not torch.equal(a[:512], b[:512]):
        return None
    for row in (left, right):
        mask = row["loss_mask"]
        weights = row.get("rl_weights")
        if mask[0, 0] or not (mask if weights is None else mask & (weights != 0)).any():
            return None
    if any(not torch.equal(row["position_ids"][0], torch.arange(row["input_ids"].numel())) for row in (left, right)):
        return None
    diff = (a[: min(n, m)] != b[: min(n, m)]).nonzero()
    p = int(diff[0, 0]) if len(diff) else min(n, m)
    p = budget.shared_tokens(n, m, p)
    if not p:
        return None
    return BinaryPrefixAttention(p, n - p, m - p)


@dataclass(frozen=True)
class BinaryStep:
    left: dict
    right: dict
    plan: BinaryPrefixAttention

    def materialize(self):
        return _merge(self.left, self.right, self.plan)


def _merge(left, right, plan):
    # These are logical operands. The model compacts input IDs before either embedding wrapper.
    out = dict(left)
    for name in (
        "input_ids",
        "position_ids",
        "advantages",
        "loss_mask",
        "inference_logprobs",
        "temperatures",
        "token_policy_versions",
        "rl_weights",
    ):
        a, b = left[name], right[name]
        if a is None and b is None:
            continue
        if a is None or b is None:
            fill = -1 if name == "token_policy_versions" else 1
            if a is None:
                a = b.new_full(left["input_ids"].shape, fill)
            if b is None:
                b = a.new_full(right["input_ids"].shape, fill)
        out[name] = torch.cat((a, b), dim=1)
    for name in ("sampler_topk_ids", "sampler_topk_logprobs"):
        if left.get(name) is not None:
            out[name] = torch.cat((left[name], right[name]), dim=1)
    if left.get("audit_identity") != right.get("audit_identity"):
        raise ValueError("Cannot merge records from different rollout audit shipments")
    if right.get("credit_truncated"):
        truncated = dict(left.get("credit_truncated") or {})
        for owner, count in right["credit_truncated"].items():
            truncated[owner] = truncated.get(owner, 0) + count
        out["credit_truncated"] = truncated
    if left.get("credit_spans") is not None or right.get("credit_spans") is not None:
        offset = left["input_ids"].numel()
        out["credit_spans"] = list(left.get("credit_spans") or []) + [
            CreditSpan(s.start + offset, s.end + offset, s.id) for s in right.get("credit_spans") or []
        ]
    if left.get("judge_loss_weights") is not None or right.get("judge_loss_weights") is not None:
        # _candidate permits exactly one logical sequence on either side.
        out["judge_loss_weights"] = (left.get("judge_loss_weights") or [None]) + (
            right.get("judge_loss_weights") or [None]
        )
    out["env_names"] = left["env_names"] + right["env_names"]
    out["sequence_lengths"] = left["sequence_lengths"] + right["sequence_lengths"]
    out["lora_num_tokens"] = left["lora_num_tokens"] + right["lora_num_tokens"]
    out["binary_prefix"] = plan
    return out


def fuse_rank_records(rows, budget, *, device, group=None, local_fusion_allowed: bool = True):
    """Plan on CPU, then agree on the same disjoint pairs on all data ranks before any model hooks."""
    if len(rows) < 2:
        return rows
    # Memory can become unavailable during an elastic producer wait. A rank may veto all joins
    # using the existing collective; every original record remains independently executable.
    plans = (
        [_candidate(a, b, budget) for a, b in zip(rows, rows[1:])] if local_fusion_allowed else [None] * (len(rows) - 1)
    )
    flags = torch.tensor([p is not None for p in plans], dtype=torch.int32, device=device)
    if dist.is_initialized():
        dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group)
    flags = flags.tolist()
    selected = []
    i = 0
    while i < len(rows):
        if i < len(flags) and flags[i]:
            selected.append(BinaryStep(rows[i], rows[i + 1], plans[i]))
            i += 2
        else:
            selected.append(rows[i])
            i += 1
    return selected


def preserve_record_shift(shift, tensor, binary, **kwargs):
    if binary is None:
        return shift(tensor, **kwargs)
    first = binary.shared + binary.first
    return torch.cat([shift(t, **kwargs) for t in (tensor[:, :first], tensor[:, first:])], dim=1)


def policy_prediction_targets(input_ids, target_temperatures, binary):
    """Align each record's sampled target and temperature with its predicting hidden state."""
    labels = preserve_record_shift(shift_tensor_left, input_ids, binary)
    temperatures = preserve_record_shift(shift_tensor_left, target_temperatures, binary, pad_value=1.0)
    return labels, temperatures


def record_operands(operands, binary):
    if binary is None:
        return (operands,)
    return tuple(
        {key: None if value is None else value[i : i + 1] for key, value in operands.items()} for i in range(2)
    )
