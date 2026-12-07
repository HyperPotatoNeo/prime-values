"""Multi-sibling prefix attention over compact projected Q/K/V. Isolated engineering operator."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class BinaryPrefixAttention:
    shared: int
    first: int
    second: int
    extra: tuple[int, ...] = ()

    def __post_init__(self):
        if self.shared < 0 or self.first <= 0 or self.second <= 0 or any(s <= 0 for s in self.extra):
            raise ValueError("Binary prefix attention requires non-negative shared length and positive suffix lengths")

    @property
    def suffixes(self) -> tuple[int, ...]:
        return (self.first, self.second, *self.extra)

    def offsets(self, device):
        p = self.shared
        lengths = [p + self.first]
        for s in (self.second, *self.extra):
            lengths.extend((s, p + s))
        table = torch.tensor([[0, n] for n in lengths], device=device, dtype=torch.int32)
        return tuple(table.unbind(0))

    def apply(self, q: Tensor, k: Tensor, v: Tensor, *, attention: Callable, scale: float, offsets=None) -> Tensor:
        """Call a layer-bound HF attention interface with token-major compact [sequence, heads, dim] tensors."""
        first_end = self.shared + self.first
        tail = (self.second, *self.extra)
        total = first_end + sum(tail)
        # The pinned FA4 ABI accepts aligned token-major *views*, including head-major
        # Q/K returned by Qwen's partial RoPE. Aligned token strides also keep suffix slices aligned.
        for tensor in (q, k, v):
            alignment = 16 // tensor.element_size()
            if (
                tensor.ndim != 3
                or tensor.size(0) != total
                or tensor.stride(-1) != 1
                or tensor.data_ptr() % 16
                or any(s % alignment for s in tensor.stride()[:-1])
                or tensor.size(-1) % alignment
            ):
                raise ValueError("Binary prefix attention requires FA4-aligned compact projection views")

        cu = self.offsets(q.device) if offsets is None else offsets
        if len(cu) != 1 + 2 * len(tail):
            raise ValueError("Binary prefix attention offset count does not match suffix count")

        def call(query, key, value, cu_q, cu_k):
            nq, nk = query.size(0), key.size(0)
            # HF transposes [1,H,S,D] back to [1,S,H,D] before calling the native kernel.
            query, key, value = (x.transpose(0, 1).unsqueeze(0) for x in (query, key, value))
            output, _ = attention(
                query,
                key,
                value,
                attention_mask=None,
                dropout=0.0,
                scaling=scale,
                is_causal=True,
                deterministic=True,
                cu_seq_lens_q=cu_q,
                cu_seq_lens_k=cu_k,
                max_length_q=nq,
                max_length_k=nk,
            )
            return output.squeeze(0)

        # The primary path includes the prefix queries once. All three operands are views.
        primary = call(q[:first_end], k[:first_end], v[:first_end], cu[0], cu[0])
        # For each subsequent suffix, bottom-right causal masking aligns its first query with key P.
        outputs = [primary]
        root_k, root_v = k[: self.shared], v[: self.shared]
        pos = first_end
        for idx, length in enumerate(tail):
            end = pos + length
            outputs.append(
                call(
                    q[pos:end],
                    torch.cat((root_k, k[pos:end])),
                    torch.cat((root_v, v[pos:end])),
                    cu[1 + 2 * idx],
                    cu[2 + 2 * idx],
                )
            )
            pos = end
        return torch.cat(outputs)
