"""The elementwise BF16 logit gradient for a projected vocabulary tile on CUDA."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _logit_grad(X, TEMP, LABEL, MAX, LOG_MASS, G, TARGET_GRAD, OUT, N: tl.constexpr, START, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * N + col
    logits = tl.load(X + offset, col < N, other=0.0)
    # FSDP may have already rounded the reciprocal in BF16.
    inv = tl.load(TEMP + row).to(tl.float32)
    cotangent = tl.load(G + row)
    label = tl.load(LABEL + row) - START
    centered = logits * inv - tl.load(MAX + row)
    probability = libdevice.exp(centered - tl.load(LOG_MASS + row))
    # Triton lowers unary minus to 0 - x. Multiplication flips the sign bit even for +0.
    other_grad = (cotangent * -1.0) * probability
    value = tl.where(col == label, tl.load(TARGET_GRAD + row), other_grad) * inv
    tl.store(OUT + offset, value.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=col < N)


def logit_grad(logits, inv_temperature, labels, start, row_max, log_mass, grad, target_grad):
    rows, n = logits.shape
    out = torch.empty_like(logits, dtype=torch.bfloat16)
    _logit_grad[(rows, triton.cdiv(n, 512))](
        logits,
        inv_temperature,
        labels,
        row_max,
        log_mass,
        grad,
        target_grad,
        out,
        n,
        start,
        BLOCK=512,
        enable_fp_fusion=False,
        enable_reflect_ftz=False,
    )
    return out
