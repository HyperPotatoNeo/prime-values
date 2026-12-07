from __future__ import annotations

import math
import types
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from importlib import import_module
from typing import Literal, TypedDict

import torch
import torch.nn as nn
from torch import Tensor

from prime_rl.utils.logger import get_logger
from prime_rl.utils.vlm import get_final_logit_softcapping

FUSED_CE_IGNORE_INDEX = -100


class PrimeLmOutput(TypedDict, total=False):
    """Output from LM head - a TypedDict so pytree can find tensors for FSDP2 hooks."""

    logits: Tensor | None
    logprobs: Tensor | None
    entropy: Tensor | None
    loss: Tensor | None
    topk_logprobs: Tensor | None


def cast_float_and_contiguous(output: PrimeLmOutput) -> PrimeLmOutput:
    """Convert tensors in PrimeLmOutput to float and make contiguous."""

    def _float_and_contiguous(tensor: Tensor | None) -> Tensor | None:
        return tensor.float().contiguous() if tensor is not None else None

    result = PrimeLmOutput(
        logits=_float_and_contiguous(output.get("logits")),
        logprobs=_float_and_contiguous(output.get("logprobs")),
        entropy=_float_and_contiguous(output.get("entropy")),
        loss=output.get("loss"),
    )
    if output.get("topk_logprobs") is not None:
        result["topk_logprobs"] = _float_and_contiguous(output["topk_logprobs"])
    return result


def _triton_grad_device(
    backend: Literal["auto", "torch"], vocab_size: int, chunk_size: int, fp32: bool
) -> tuple[int | None, str]:
    """Select a device once at injection. The arithmetic kernel itself is independent of model identity."""
    if backend == "torch":
        return None, "torch (configured)"
    # Qualify full tiles at the stable-packing and ordinary RL chunk sizes.
    if chunk_size not in (1024, 4096) or vocab_size < 8192 or not fp32:
        return None, "torch (unsupported tile size or precision)"
    if torch.version.cuda is None or not torch.cuda.is_available():
        return None, "torch (requires CUDA)"
    device = torch.cuda.current_device()
    if torch.cuda.get_device_capability(device) != (9, 0) or torch.cuda.get_device_name(device) != "NVIDIA H200":
        return None, "torch (requires H200)"
    try:
        import_module("prime_rl.trainer.models.layers.rl_head_triton")
    except (ImportError, OSError):
        return None, "torch (Triton unavailable)"
    return device, f"triton backward for full BF16 {chunk_size}x8192 tiles, torch otherwise"


class FusedOutputLinear(torch.nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        chunk_size: int,
        *,
        fp32_logits: bool = True,
        fp32_grad_accumulation: bool = True,
    ):
        super().__init__(in_features, out_features, bias=False)
        self.chunk_size = chunk_size
        self.fp32_logits = fp32_logits
        self.fp32_grad_accumulation = fp32_grad_accumulation
        self.triton_grad_device: int | None = None
        self.softcap: float | None = None
        # Set only inside ``restrict_to_rows``; see that method.
        self._selected_rows: Tensor | None = None

    @contextmanager
    def restrict_to_rows(self, rows: Tensor) -> Iterator[None]:
        """Scope an eager forward to sorted, unique indices in the flattened local hidden states."""
        if self._selected_rows is not None:
            raise RuntimeError("FusedOutputLinear row selection scopes cannot be nested")
        if rows.dim() != 1 or rows.dtype != torch.long:
            raise ValueError(f"Selected rows must be a 1-D int64 tensor, got {rows.dtype} {tuple(rows.shape)}")
        self._selected_rows = rows
        try:
            yield
        finally:
            self._selected_rows = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: Tensor | None = None,
        *,
        occurrence_rows: Tensor | None = None,
        candidate_ids: Tensor | None = None,
    ) -> PrimeLmOutput:
        assert labels is not None, "FusedOutputLinear requires labels for chunked logprob computation"
        assert temperature is not None, "FusedOutputLinear requires per-token temperatures"

        b, s, h = hidden_states.shape
        hidden_states = hidden_states.reshape(b * s, h).contiguous()
        if occurrence_rows is not None:
            if torch.compiler.is_compiling():
                raise ValueError("Mapped output rows require an eager dense head")
            if (
                b != 1
                or labels.ndim != 2
                or labels.size(0) != 1
                or labels.shape != temperature.shape
                or occurrence_rows.shape != (labels.numel(),)
                or occurrence_rows.dtype != torch.long
                or occurrence_rows.device != hidden_states.device
            ):
                raise ValueError("Expected one packed row and one local int64 hidden index per logical label")
            s = labels.size(1)
        n = b * s
        labels = labels.reshape(n).contiguous()
        if candidate_ids is not None:
            if candidate_ids.shape[:2] != (b, s) or candidate_ids.ndim != 3:
                raise ValueError("Sampler candidate IDs must match the logical prediction rows")
            labels = torch.cat((labels[:, None], candidate_ids.flatten(0, 1)), dim=1)
        inv_t = 1.0 / temperature.reshape(n).contiguous()  # [N]

        rows = self._selected_rows
        if rows is not None and torch.compiler.is_compiling():
            rows = None  # A traced head would bake the selection into the graph.
        if rows is not None:
            if rows.numel() > n or rows.device != hidden_states.device:
                raise ValueError(
                    f"Selected rows ({rows.numel()} on {rows.device}) do not fit {n} hidden rows on "
                    f"{hidden_states.device}"
                )
            # index_select keeps the backbone in the graph even for an empty selection,
            # so an empty rank still produces (zero) gradients and runs FSDP collectives.
            if occurrence_rows is None:
                hidden_states = hidden_states.index_select(0, rows)
            else:
                occurrence_rows = occurrence_rows.index_select(0, rows)
            labels = labels.index_select(0, rows)
            inv_t = inv_t.index_select(0, rows)

        logprobs, entropy = _SequenceChunkedLogProbEntropyFn.apply(
            hidden_states,
            self.weight,
            labels,
            inv_t,
            occurrence_rows,
            self.chunk_size,
            self.softcap,
            self.fp32_logits,
            self.fp32_grad_accumulation,
            torch.get_autocast_dtype("cuda") if hidden_states.is_cuda and torch.is_autocast_enabled("cuda") else None,
            self.triton_grad_device,
        )

        if rows is not None:
            log_vocab = math.log(self.out_features)
            logprobs = logprobs.new_full((n, *logprobs.shape[1:]), -log_vocab).index_copy(0, rows, logprobs)
            entropy = entropy.new_full((n,), log_vocab).index_copy(0, rows, entropy)

        if candidate_ids is not None:
            selected = logprobs.reshape(b, s, labels.size(1))
            return PrimeLmOutput(
                logprobs=selected[..., 0], entropy=entropy.reshape(b, s), topk_logprobs=selected[..., 1:]
            )
        logprobs = logprobs.reshape(b, s)
        entropy = entropy.reshape(b, s)
        return PrimeLmOutput(logprobs=logprobs, entropy=entropy)


def restrict_lm_head_rows(model: nn.Module, rows: Tensor | None) -> AbstractContextManager[None]:
    head = getattr(model, "lm_head", None)
    if rows is None or not isinstance(head, FusedOutputLinear):
        return nullcontext()
    return head.restrict_to_rows(rows)


class VanillaOutputLinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, labels: torch.Tensor | None = None, temperature: Tensor | None = None
    ) -> PrimeLmOutput:
        # VanillaOutputLinear just returns logits - temperature scaling is done externally in train.py
        return PrimeLmOutput(logits=super().forward(hidden_states))


class FusedCrossEntropyOutputLinear(torch.nn.Linear):
    """Fused lm_head + cross-entropy loss using Liger kernel.

    Avoids materializing the full [N, V] logits tensor by fusing the linear
    projection with the cross-entropy loss computation.
    """

    IGNORE_INDEX = FUSED_CE_IGNORE_INDEX

    def __init__(self, in_features: int, out_features: int, softcap: float | None = None):
        super().__init__(in_features, out_features, bias=False)
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

        self.fused_ce = LigerFusedLinearCrossEntropyLoss(
            ignore_index=self.IGNORE_INDEX, reduction="mean", softcap=softcap
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: Tensor | None = None,
    ) -> PrimeLmOutput:
        if labels is None:
            return PrimeLmOutput(logits=super().forward(hidden_states))

        b, s, h = hidden_states.shape
        hidden_flat = hidden_states.reshape(b * s, h).contiguous()
        labels_flat = labels.reshape(b * s).contiguous()
        loss = self.fused_ce(self.weight, hidden_flat, labels_flat)
        return PrimeLmOutput(loss=loss)


def _quack_has_square_dx_chunk(rows: int, hidden_size: int, chunk_size: int) -> bool:
    # Quack f62009f rounds its final scaled-exp chunk to 128 rows. Its dX
    # epilogue cannot infer the scale vector's axis for a square [rows, hidden].
    if rows == 0:
        return False
    tail_rows = (rows - 1) % chunk_size + 1
    padded_tail = (tail_rows + 127) // 128 * 128
    return (rows >= chunk_size and chunk_size == hidden_size) or padded_tail == hidden_size


class QuackFusedCrossEntropyOutputLinear(torch.nn.Linear):
    """Fused lm_head + cross-entropy loss using quack-kernels.

    Chunks the linear projection and cross-entropy computation to avoid
    materializing the full [N, V] logits tensor, using quack's optimized
    CuTe DSL kernels for CE and GEMM.
    """

    IGNORE_INDEX = FUSED_CE_IGNORE_INDEX

    def __init__(self, in_features: int, out_features: int, chunk_size: int = 4096):
        super().__init__(in_features, out_features, bias=False)
        self.chunk_size = chunk_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: Tensor | None = None,
    ) -> PrimeLmOutput:
        if labels is None:
            return PrimeLmOutput(logits=super().forward(hidden_states))

        from quack.linear_cross_entropy import chunked_linear_cross_entropy, scaled_exp_lce_supported

        b, s, h = hidden_states.shape
        hidden_flat = hidden_states.reshape(b * s, h).contiguous()
        labels_flat = labels.reshape(b * s).contiguous()
        need_dx = torch.is_grad_enabled() and hidden_flat.requires_grad
        use_scaled_exp = scaled_exp_lce_supported(hidden_flat, self.weight, self.chunk_size, "mean") and not (
            need_dx and _quack_has_square_dx_chunk(b * s, h, self.chunk_size)
        )
        # Quack's base kernel requires eight-token alignment, including on
        # devices without scaled-exp. Ignore padding in both loss and gradients.
        pad = -(b * s) % 8
        if not use_scaled_exp and pad:
            hidden_flat = nn.functional.pad(hidden_flat, (0, 0, 0, pad))
            labels_flat = nn.functional.pad(labels_flat, (0, pad), value=self.IGNORE_INDEX)
        loss = chunked_linear_cross_entropy(
            hidden_flat,
            self.weight,
            labels_flat,
            chunk_size=self.chunk_size,
            ignore_index=self.IGNORE_INDEX,
            reduction="mean",
            use_scaled_exp=use_scaled_exp,
        )
        return PrimeLmOutput(loss=loss)


def _update_softmax_stats(
    m: Tensor, tail: Tensor, entropy_mass: Tensor, logits: Tensor, outside: Tensor | None, idx: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Keep one maximum's unit mass implicit so tiny competitors survive FP32 summation."""
    chunk_m, winner = logits.max(dim=-1)
    m_new = torch.maximum(m, chunk_m)
    # An initial tile of -inf logits has zero mass and no finite maximum yet.
    origin = m_new.clamp_min(torch.finfo(m_new.dtype).min)
    scale = (m - origin).exp()
    tile_exp = (logits - origin.unsqueeze(-1)).exp()
    # entr(0) = 0 even when a competitor underflows.
    entropy_mass = entropy_mass * scale + (1 + tail) * torch.special.entr(scale) + torch.special.entr(tile_exp).sum(-1)
    tile_exp.scatter_(1, winner.unsqueeze(1), 0.0)
    # Each side omitted its maximum. Only the smaller of those two must be added back.
    tail = tail * scale + tile_exp.sum(dim=-1) + (torch.minimum(m, chunk_m) - origin).exp()
    if outside is not None:
        # The tile winner is already zero. Invalid slots can write there safely.
        winner = winner[:, None]
        tile_exp.scatter_(1, torch.where(mask, idx, winner), 0.0)
        winner_selected = ((idx == winner) & mask).any(-1)
        winner_mass = torch.where(winner_selected, 0.0, (chunk_m - origin).exp())
        outside = outside * scale + tile_exp.sum(-1) + winner_mass
    return m_new, tail, entropy_mass, outside


def _project_logits(hidden: Tensor, weight: Tensor, fp32_logits: bool) -> Tensor:
    if fp32_logits:
        return torch.mm(hidden, weight.t(), out_dtype=torch.float32)
    return (hidden @ weight.t()).float()


def _target_in_tile(labels: Tensor, start: int, end: int) -> tuple[Tensor, Tensor]:
    # A valid gather/scatter index for every row keeps the tile loop on the GPU.
    index = (labels - start).clamp(0, end - start - 1).long()
    return index, (labels >= start) & (labels < end)


def _other_groups(values: Tensor, group: Tensor) -> Tensor:
    # total - own can erase tiny rival contributions. Sum each side independently.
    left = torch.nn.functional.pad(values[:, :-1].cumsum(-1), (1, 0))
    right = torch.nn.functional.pad(values[:, 1:].flip([-1]).cumsum(-1).flip([-1]), (0, 1))
    return (left + right).gather(1, group)


def _candidate_gradients(labels: Tensor, credits: Tensor, delta: Tensor, outside: Tensor, chunk_size: int):
    """Compute each selected logit's VJP once, grouping repeated IDs in bounded token chunks."""
    total_credit = torch.empty_like(outside)
    credit_scale = torch.empty_like(outside)
    corrected_grad = torch.empty_like(delta)
    for start in range(0, labels.size(0), chunk_size):
        rows = slice(start, start + chunk_size)
        ids, order = labels[rows].sort(-1)
        # Map the original sampled and candidate slots to equal-ID groups.
        changes = torch.nn.functional.pad(ids[:, 1:] != ids[:, :-1], (1, 0), value=False)
        group = torch.empty_like(order).scatter_(1, order, changes.cumsum(-1))
        grouped = torch.zeros_like(credits[rows], dtype=torch.float64).scatter_add_(1, group, credits[rows].double())
        total = grouped.sum(-1)
        # Finite FP32 cotangents can sum outside FP32. Split off a power of two
        # only for those rows, so their non-target products can stay representable.
        scale = torch.where(
            total.abs() > torch.finfo(total_credit.dtype).max, 2.0 ** (ids.size(1) - 1).bit_length(), 1.0
        )
        total_credit[rows] = total / scale
        credit_scale[rows] = scale
        mass = delta[rows].double().exp()
        group_mass = torch.zeros_like(grouped).scatter_(1, group, mass)
        own = grouped.gather(1, group)
        # Cross terms among selected IDs may cancel exactly. Add the unselected
        # mass afterward to retain its contribution, even below one ULP of a tie.
        residual = own * _other_groups(group_mass, group) - mass * _other_groups(grouped, group)
        remainder = outside[rows, None].double()
        corrected_grad[rows] = (residual + own * remainder) / (group_mass.sum(-1, keepdim=True) + remainder)
    return total_credit, credit_scale, corrected_grad


def _add_gradient(acc: Tensor, left: Tensor, right: Tensor, fp32_accumulation: bool) -> None:
    if fp32_accumulation:
        torch.addmm(acc, left, right, out_dtype=torch.float32, out=acc)
    else:
        acc.add_(left @ right)


class _SequenceChunkedLogProbEntropyFn(torch.autograd.Function):
    @staticmethod
    @torch.autocast("cuda", enabled=False)
    def forward(  # type: ignore[override]
        ctx,
        hidden: torch.Tensor,  # [N, H]
        weight: torch.Tensor,  # [V, H]
        labels: torch.Tensor,  # [N]
        inv_temperature: torch.Tensor,  # [N]
        occurrence_rows: Tensor | None,  # [N] into compact hidden, optionally repeated
        chunk_size: int,
        softcap: float | None,
        fp32_logits: bool,
        fp32_grad_accumulation: bool,
        autocast_dtype: torch.dtype | None,
        triton_grad_device: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns per-token logprobs and entropy by chunking over flattened sequence tokens.
        """
        assert hidden.dim() == 2, f"expected hidden [N,H], got {tuple(hidden.shape)}"
        assert weight.dim() == 2, f"expected weight [V,H], got {tuple(weight.shape)}"
        assert labels.dim() in (1, 2), f"expected sampled labels or a candidate matrix, got {tuple(labels.shape)}"
        assert inv_temperature.dim() == 1, f"expected inv_temperature [N], got {tuple(inv_temperature.shape)}"
        assert (hidden if occurrence_rows is None else occurrence_rows).shape[0] == labels.shape[0]
        assert hidden.shape[1] == weight.shape[1], "hidden/weight H mismatch"
        assert labels.shape[:1] == inv_temperature.shape
        assert chunk_size > 0

        ctx.hidden_dtype, ctx.weight_dtype = hidden.dtype, weight.dtype
        # AMP chooses the projection operands. Save those same operands for recomputation
        # and return each gradient in the dtype of the tensor passed to autograd.
        if autocast_dtype is not None and torch.float64 not in (hidden.dtype, weight.dtype):
            hidden, weight = hidden.to(autocast_dtype), weight.to(autocast_dtype)
        low_precision_cuda = (
            hidden.is_cuda and hidden.dtype == weight.dtype and hidden.dtype in (torch.bfloat16, torch.float16)
        )
        ctx.fp32_logits = fp32_logits and low_precision_cuda
        ctx.fp32_grad_accumulation = fp32_grad_accumulation and low_precision_cuda
        n = labels.size(0)
        vocab = weight.shape[0]
        vocab_chunk_size = min(vocab, 8192)
        # The gradient kernel uses signed 32-bit row offsets and launches on the current CUDA stream.
        ctx.fused_grad = (
            triton_grad_device is not None
            and labels.dim() == 1
            and not torch.compiler.is_compiling()
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.jit.is_tracing()
            and not torch.jit.is_scripting()
            and low_precision_cuda
            and hidden.dtype == torch.bfloat16
            and hidden.device.index == triton_grad_device
            and n >= chunk_size
            and ctx.fp32_logits
            and ctx.fp32_grad_accumulation
            and softcap is None
            and inv_temperature.dtype in (torch.float32, torch.bfloat16)
            and inv_temperature.is_contiguous()
            and labels.is_contiguous()
            and labels.dtype in (torch.int32, torch.int64)
            and hidden.device == weight.device == labels.device == inv_temperature.device
            and hidden.device.index == torch.cuda.current_device()
            and not torch.cuda.is_current_stream_capturing()
            and min(n, chunk_size) * vocab_chunk_size <= 2**31
        )
        ctx.softcap = softcap
        device = hidden.device
        logprobs = torch.empty(labels.shape, device=device, dtype=torch.float32)
        entropy = torch.empty((n,), device=device, dtype=torch.float32)
        stats_dtype = torch.promote_types(torch.float32, inv_temperature.dtype)
        row_max = torch.empty_like(entropy, dtype=stats_dtype)
        log_mass = torch.empty_like(row_max)
        # For a single label, save 1-p directly. For candidate labels, keep the
        # max-relative logits and unselected mass private for their joint backward pass.
        target_state = torch.empty_like(logprobs, dtype=stats_dtype)
        unselected_mass = torch.empty_like(row_max) if labels.ndim == 2 else None

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            hidden_chunk = (
                hidden[start:end] if occurrence_rows is None else hidden.index_select(0, occurrence_rows[start:end])
            )
            labels_chunk = labels[start:end]
            inv_t_chunk = inv_temperature[start:end].unsqueeze(-1)
            token_count = end - start

            m = torch.full((token_count,), float("-inf"), device=device, dtype=torch.float32)
            tail = torch.zeros_like(m)
            entropy_mass = torch.zeros_like(m)
            outside = torch.zeros_like(m) if unselected_mass is not None else None
            target_logits = torch.zeros(labels_chunk.shape, device=device, dtype=torch.float32)

            for vocab_start in range(0, vocab, vocab_chunk_size):
                vocab_end = min(vocab_start + vocab_chunk_size, vocab)
                weight_chunk = weight[vocab_start:vocab_end]
                logits = _project_logits(hidden_chunk, weight_chunk, ctx.fp32_logits)
                if softcap is not None:
                    logits = softcap * torch.tanh(logits / softcap)
                scaled_logits = logits * inv_t_chunk

                idx, mask = _target_in_tile(labels_chunk, vocab_start, vocab_end)
                m, tail, entropy_mass, outside = _update_softmax_stats(
                    m, tail, entropy_mass, scaled_logits, outside, idx, mask
                )
                gathered = scaled_logits.gather(1, idx.reshape(token_count, -1)).view_as(target_logits)
                target_logits = torch.where(mask, gathered, target_logits)

            log_total = torch.log1p(tail)
            total = 1 + tail
            row_max[start:end] = m
            log_mass[start:end] = log_total
            entropy[start:end] = torch.where(m == -torch.inf, torch.nan, log_total + entropy_mass / total)
            if unselected_mass is None:
                delta = target_logits - m
                logprobs[start:end] = delta - log_total
                # 1 - p_target, retaining the tail when the sampled action wins.
                target_state[start:end] = (tail - torch.expm1(delta)) / total
            else:
                delta = target_logits - m[:, None]
                logprobs[start:end] = delta - log_total[:, None]
                # Out-of-vocabulary slots keep their legacy score but have no direct mass.
                target_state[start:end] = torch.where((labels_chunk >= 0) & (labels_chunk < vocab), delta, -torch.inf)
                unselected_mass[start:end] = outside

        ctx.save_for_backward(
            hidden, weight, labels, inv_temperature, row_max, log_mass, target_state, unselected_mass, occurrence_rows
        )
        ctx.chunk_size = chunk_size

        return logprobs, entropy

    @staticmethod
    @torch.autocast("cuda", enabled=False)
    def backward(ctx, grad_logprobs: torch.Tensor, grad_entropy: torch.Tensor | None):
        assert grad_entropy is None or torch.all(grad_entropy == 0.0), (
            "Backward through entropy is not implemented in FusedOutputLinear"
        )

        hidden, weight, labels, inv_temperature, row_max, log_mass, target_state, unselected_mass, occurrence_rows = (
            ctx.saved_tensors
        )
        credits = grad_logprobs.float()
        chunk_size: int = ctx.chunk_size
        if unselected_mass is None:
            total_credit = credits
            corrected_grad = credits * target_state
        else:
            total_credit, credit_scale, corrected_grad = _candidate_gradients(
                labels, credits, target_state, unselected_mass, chunk_size
            )

        n = labels.size(0)
        vocab = weight.shape[0]
        vocab_chunk_size = min(vocab, 8192)

        fp32_acc = ctx.fp32_grad_accumulation
        # Backward may run under a different current device, capture or compiler context.
        fused_grad = (
            ctx.fused_grad
            and not torch.compiler.is_compiling()
            and not torch.are_deterministic_algorithms_enabled()
            and hidden.device.index == torch.cuda.current_device()
            and not torch.cuda.is_current_stream_capturing()
        )
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        grad_hidden = (
            hidden.new_zeros((n, hidden.size(1)), dtype=torch.float32 if fp32_acc else ctx.hidden_dtype)
            if need_hidden
            else None
        )
        grad_weight = torch.empty_like(weight, dtype=ctx.weight_dtype) if need_weight else None

        # Finish each vocabulary tile before casting its weight gradient. This bounds
        # the FP32 weight workspace even when the vocabulary is much larger than N.
        for vocab_start in range(0, vocab, vocab_chunk_size):
            vocab_end = min(vocab_start + vocab_chunk_size, vocab)
            weight_chunk = weight[vocab_start:vocab_end]
            if need_weight:
                weight_acc = torch.zeros_like(weight_chunk, dtype=torch.float32 if fp32_acc else ctx.weight_dtype)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                hidden_chunk = (
                    hidden[start:end] if occurrence_rows is None else hidden.index_select(0, occurrence_rows[start:end])
                )
                inv_t_chunk = inv_temperature[start:end].unsqueeze(-1)
                logits = _project_logits(hidden_chunk, weight_chunk, ctx.fp32_logits)
                if fused_grad and end - start == chunk_size and vocab_end - vocab_start == 8192:
                    from prime_rl.trainer.models.layers.rl_head_triton import logit_grad

                    grad_logits = logit_grad(
                        logits,
                        inv_t_chunk,
                        labels[start:end],
                        vocab_start,
                        row_max[start:end],
                        log_mass[start:end],
                        total_credit[start:end].contiguous(),
                        corrected_grad[start:end],
                    )
                else:
                    if ctx.softcap is not None:
                        tanh_val = torch.tanh(logits / ctx.softcap)
                        logits = ctx.softcap * tanh_val
                    probs = logits * inv_t_chunk
                    probs.sub_(row_max[start:end, None]).sub_(log_mass[start:end, None]).exp_()
                    idx, mask = _target_in_tile(labels[start:end], vocab_start, vocab_end)
                    if unselected_mass is None:
                        grad_logits = (-total_credit[start:end, None]) * probs
                        idx = idx[:, None]
                        values = torch.where(mask[:, None], corrected_grad[start:end, None], grad_logits.gather(1, idx))
                        grad_logits.scatter_(1, idx, values)
                    else:
                        # One unused element receives all out-of-tile writes, so clamping
                        # cannot overwrite a real candidate at either vocabulary boundary.
                        storage = torch.nn.functional.pad(probs.reshape(-1), (0, 1))
                        grad_logits = storage[:-1].view_as(probs)
                        grad_logits.mul_(credit_scale[start:end, None]).mul_(-total_credit[start:end, None])
                        offsets = torch.arange(end - start, device=idx.device)[:, None] * probs.size(1)
                        dest = torch.where(mask, offsets + idx, probs.numel())
                        storage.scatter_(0, dest.flatten(), corrected_grad[start:end].reshape(-1))
                    grad_logits *= inv_t_chunk
                    if ctx.softcap is not None:
                        grad_logits *= 1 - tanh_val.square()

                    if hidden.dtype == weight.dtype:
                        grad_logits = grad_logits.to(hidden.dtype)
                if need_hidden:
                    _add_gradient(grad_hidden[start:end], grad_logits.to(hidden.dtype), weight_chunk, fp32_acc)
                if need_weight:
                    _add_gradient(weight_acc, grad_logits.to(weight.dtype).t(), hidden_chunk, fp32_acc)
            if need_weight:
                grad_weight[vocab_start:vocab_end].copy_(weight_acc)

        if need_hidden:
            grad_hidden = grad_hidden.to(ctx.hidden_dtype)
            if occurrence_rows is not None:
                # Cast each finished logical dH exactly where the ordinary expanded head does,
                # before summing signed sibling gradients. Near-cancelling credits depend on it.
                grad_hidden = torch.ops.aten.index_select_backward(grad_hidden, hidden.shape, 0, occurrence_rows)
        # Only hidden states and weights have derivatives. Match the actual autograd input arity.
        return (grad_hidden, grad_weight) + (None,) * (len(ctx.needs_input_grad) - 2)


def inject_prime_lm_head(
    model: nn.Module,
    chunk_size: int | None = None,
    fused_cross_entropy: bool | str = False,
    *,
    stats_backend: Literal["auto", "torch"] = "auto",
    fp32_logits: bool = True,
    fp32_grad_accumulation: bool = True,
) -> None:
    """
    Inject a PrimeRL LM head into a model.

    This replaces the model's lm_head and overrides the forward method to use labels
    and temperature for chunked loss computation.

    Args:
        model: The model to wrap.
        chunk_size: When set to an int, uses FusedOutputLinear with sequence-token chunked
            logprob/entropy computation (for RL).
        fused_cross_entropy: Controls fused lm_head + CE loss. Accepts:
            - False: no fusion
            - True or "liger": Liger kernel fusion
            - "quack": quack-kernels fusion (chunked linear + CE with CuTe DSL kernels)
    """
    # Guards so we have nicer error messages when a non-standard model is used
    assert hasattr(model, "model"), f"model doesnt have backbone in model.model:\n{model}"
    assert isinstance(model.model, nn.Module), f"model.model is not a nn.Module: {type(model.model)}\n{model}"
    assert hasattr(model, "lm_head"), f"model doesnt have lm_head in model.lm_head:\n{model}"
    assert isinstance(model.lm_head, nn.Linear), f"model.lm_head is not a nn.Linear: {type(model.lm_head)}\n{model}"
    assert not hasattr(model.lm_head, "bias") or model.lm_head.bias is None, (
        f"model.lm_head.bias is not supported: {model.lm_head}\n{model}"
    )

    logger = get_logger()

    # Check for Gemma-style softcapping - dispatch to specialized implementation.
    final_logit_softcapping = get_final_logit_softcapping(model.config)
    if final_logit_softcapping:
        if fused_cross_entropy == "quack":
            raise ValueError(
                "quack_fused does not support Gemma logit softcapping. "
                "Use loss_impl='liger_fused' or loss_impl='torch' instead."
            )
        if not fused_cross_entropy:
            from prime_rl.trainer.models.layers.lm_head_gemma import inject_gemma_lm_head

            inject_gemma_lm_head(
                model,
                chunk_size,
                final_logit_softcapping,
                fp32_logits=fp32_logits,
                fp32_grad_accumulation=fp32_grad_accumulation,
            )
            return

    # Replace the lm_head with the appropriate wrapper
    old_lm_head = model.lm_head
    if fused_cross_entropy == "quack":
        logger.info("Injecting fused cross-entropy LM head (quack-kernels)")
        model.lm_head = QuackFusedCrossEntropyOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
        )
    elif fused_cross_entropy:
        logger.info("Injecting fused cross-entropy LM head (Liger kernel)")
        model.lm_head = FusedCrossEntropyOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
            softcap=final_logit_softcapping,
        )
    elif isinstance(chunk_size, int):
        device, stats = _triton_grad_device(
            stats_backend,
            old_lm_head.out_features,
            chunk_size,
            fp32_logits and fp32_grad_accumulation,
        )
        logger.info(
            f"Injecting chunked LM head with {chunk_size=}, {fp32_logits=}, {fp32_grad_accumulation=}, logit gradient={stats}"
        )
        model.lm_head = FusedOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
            chunk_size=chunk_size,
            fp32_logits=fp32_logits,
            fp32_grad_accumulation=fp32_grad_accumulation,
        )
        model.lm_head.triton_grad_device = device
    else:
        logger.info("Injecting vanilla LM head")
        model.lm_head = VanillaOutputLinear(in_features=old_lm_head.in_features, out_features=old_lm_head.out_features)
    model.lm_head.weight = old_lm_head.weight
    del old_lm_head

    _patch_model_forward(model)


def _patch_model_forward(model: nn.Module) -> None:
    # Patch the forward method to use the new lm_head with labels and temperature
    def new_forward(
        self: nn.Module,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        logits_to_keep: int = 0,
        temperature: torch.Tensor | None = None,
        candidate_ids: Tensor | None = None,
        **kwargs: object,
    ) -> PrimeLmOutput:
        # For VLM with images, don't create position_ids - let model compute MRoPE internally
        is_multimodal = kwargs.get("pixel_values") is not None
        if position_ids is None and not is_multimodal:
            reference_tensor = input_ids if input_ids is not None else inputs_embeds
            position_ids = torch.arange(1, reference_tensor.shape[1] + 1, device=reference_tensor.device).unsqueeze(0)
        prefix = kwargs.get("prefix_layout")
        if prefix is not None:
            # Compact scalar IDs before both text-only and conditional-generation embedding wrappers.
            input_ids = input_ids.index_select(1, prefix.representatives)
            position_ids = position_ids.index_select(1, prefix.representatives)
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        if prefix is not None:
            return self.lm_head(
                hidden_states,
                labels,
                temperature=temperature,
                occurrence_rows=prefix.occurrences,
                **({"candidate_ids": candidate_ids} if candidate_ids is not None else {}),
            )

        # Slice hidden states for logits_to_keep
        slice_indices = (
            slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else slice(None)
        )

        # Pass through the wrapped lm_head
        return self.lm_head(
            hidden_states[:, slice_indices, :],
            labels[:, slice_indices] if labels is not None else None,
            temperature=temperature[:, slice_indices] if temperature is not None else None,
            **(
                {"candidate_ids": candidate_ids[:, slice_indices]}
                if candidate_ids is not None and isinstance(self.lm_head, FusedOutputLinear)
                else {}
            ),
        )

    # Bind the new forward to the model
    model.forward = types.MethodType(new_forward, model)
