import torch
import torch.nn.functional as F
from torch import Tensor, nn


def packed_causal_conv1d(mixed_qkv: Tensor, conv1d: nn.Conv1d, cu_seqlens: Tensor, *, use_fla: bool = True) -> Tensor:
    """Apply a depthwise causal convolution and SiLU within each packed sequence ([B, C, T])."""
    # Keep short packs on the same convolution as their individual sequences.
    # On H200 the segmented kernel also costs more on short singletons.
    segments = cu_seqlens.numel() - 1
    tokens = mixed_qkv.shape[-1]
    if segments == 1 and tokens < 2048:
        return F.silu(conv1d(mixed_qkv)[:, :, :tokens])
    if (
        use_fla
        and tokens >= 2048
        and mixed_qkv.is_cuda
        and mixed_qkv.shape[0] == 1
        and mixed_qkv.dtype == conv1d.weight.dtype == torch.bfloat16
    ):
        from fla.modules.conv import causal_conv1d

        out, _ = causal_conv1d(
            x=mixed_qkv.transpose(1, 2),
            weight=conv1d.weight.squeeze(1),
            bias=conv1d.bias,
            activation=None,
            cu_seqlens=cu_seqlens,
        )
        # Round the convolution to the model dtype before SiLU, as in the per-sequence trainer.
        return F.silu(out).transpose(1, 2)

    cu = cu_seqlens.tolist()
    outputs = [conv1d(mixed_qkv[:, :, s:e])[:, :, : e - s] for s, e in zip(cu, cu[1:]) if e > s]
    return F.silu(torch.cat(outputs, dim=-1))
