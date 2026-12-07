"""Pointwise linear projections with a fixed token-row GEMM shape.

Padding exists only inside a projection and is removed before returning. It
never enters attention, recurrent state, position IDs, or the training loss.
"""

import types

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

STABLE_QWEN3_5_TOKEN_TILE_ROWS = 4096


def _project(x, weight, bias, rows):
    output = x.new_empty((len(x), weight.shape[0]))
    for start in range(0, len(x), rows):
        part = x[start : start + rows]
        padded = F.pad(part, (0, 0, 0, rows - len(part)))
        output[start : start + len(part)] = F.linear(padded, weight, bias)[: len(part)]
    return output


class _TokenTiledLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, rows):
        ctx.save_for_backward(x, weight)
        ctx.rows = rows
        ctx.has_bias = bias is not None
        flat = x.reshape(-1, x.shape[-1])
        return _project(flat, weight, bias, rows).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        grad = grad_output.reshape(-1, weight.shape[0])
        flat = x.reshape(-1, x.shape[-1])
        grad_x = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_x = _project(grad, weight.t(), None, ctx.rows).reshape_as(x)
        if ctx.needs_input_grad[1]:
            # One reduction over all tokens, not repeated BF16 additions of
            # per-tile parameter gradients. Preserve the existing FSDP cast and
            # reduction policy after returning this gradient.
            if grad.is_cuda and grad.dtype in (torch.bfloat16, torch.float16):
                grad_weight = torch.mm(grad.t(), flat, out_dtype=torch.float32).to(weight.dtype)
            else:
                dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
                grad_weight = (grad.to(dtype).t() @ flat.to(dtype)).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            dtype = torch.float64 if grad.dtype == torch.float64 else torch.float32
            grad_bias = grad.sum(dim=0, dtype=dtype).to(grad.dtype)
        return grad_x, grad_weight, grad_bias, None


def _forward(self, x):
    return _TokenTiledLinear.apply(x, self.weight, self.bias, self._prime_token_tile_rows)


def apply_token_tiled_linears(model: torch.nn.Module, rows: int = STABLE_QWEN3_5_TOKEN_TILE_ROWS) -> None:
    """Keep parameter identity/state keys; wrap only ordinary dense projections.

    Call before activation checkpointing and FSDP. Specialized heads, adapters,
    and fused projections are deliberately not replaced.
    """
    if rows <= 0:
        raise ValueError("Token tile rows must be positive")
    for module in model.modules():
        if type(module) is torch.nn.Linear:
            module._prime_token_tile_rows = rows
            module.forward = types.MethodType(_forward, module)
