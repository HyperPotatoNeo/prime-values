import types

import pytest
import torch

from prime_rl.trainer.models.afmoe.modeling_afmoe import AfmoeFlashAttention
from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention
from prime_rl.trainer.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedFlashAttention

ATTN_CASES = [
    pytest.param(FlashAttention, False, id="flash_attention"),
    pytest.param(Qwen3_5MoeGatedFlashAttention, True, id="qwen3_5_moe"),
    pytest.param(AfmoeFlashAttention, True, id="afmoe"),
]


def _varlen_causal_attn(q, k, v, cu_seqlens, max_seqlen):
    assert q.ndim == 3 and k.ndim == 3 and v.ndim == 3
    t, h, d = q.shape
    assert k.shape[0] == t and v.shape[0] == t and k.shape == v.shape
    assert cu_seqlens.ndim == 1 and cu_seqlens.numel() >= 2
    offsets = cu_seqlens.tolist()
    assert offsets[0] == 0 and offsets[-1] == t
    lens = [end - start for start, end in zip(offsets[:-1], offsets[1:])]
    assert all(length > 0 for length in lens) and int(max_seqlen) == max(lens)
    assert h % k.shape[1] == 0

    rep = h // k.shape[1]
    k_exp = k.repeat_interleave(rep, dim=1)
    v_exp = v.repeat_interleave(rep, dim=1)
    scale = d**-0.5
    chunks = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        seq_len = end - start
        qs = q[start:end].transpose(0, 1)
        ks = k_exp[start:end].transpose(0, 1)
        vs = v_exp[start:end].transpose(0, 1)
        scores = torch.matmul(qs, ks.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device), diagonal=1)
        probs = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        chunks.append(torch.matmul(probs, vs).transpose(0, 1))
    return torch.cat(chunks, dim=0)


def _make_batch(device, dtype, h=4, hkv=2, d=16):
    gen = torch.Generator(device="cpu").manual_seed(2025)
    b, s = 2, 6
    q = torch.randn((b, s, h, d), generator=gen, dtype=torch.float32)
    k = torch.randn((b, s, hkv, d), generator=gen, dtype=torch.float32)
    v = torch.randn((b, s, hkv, d), generator=gen, dtype=torch.float32)
    q[1], k[1], v[1] = q[1] * 1.7 + 0.5, k[1] * 0.6 - 0.8, v[1] * 1.3 + 0.4
    cu_r0 = torch.tensor([0, 2, 6], dtype=torch.int32, device=device)
    cu_r1 = torch.tensor([0, 3, 5, 6], dtype=torch.int32, device=device)
    cu_b2 = torch.tensor([0, 2, 6, 9, 11, 12], dtype=torch.int32, device=device)
    return (
        q.to(device=device, dtype=dtype),
        k.to(device=device, dtype=dtype),
        v.to(device=device, dtype=dtype),
        (cu_b2, 4),
        (cu_r0, 4),
        (cu_r1, 3),
    )


def _assert_b2_matches_rows(run_core, q, k, v, b2_meta, r0_meta, r1_meta, is_flat, fwd_tol, bwd_tol):
    b, s, h, d = q.shape
    q2, k2, v2 = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    q0, k0, v0 = (t[0:1].detach().clone().requires_grad_(True) for t in (q, k, v))
    q1, k1, v1 = (t[1:2].detach().clone().requires_grad_(True) for t in (q, k, v))

    out_b2 = run_core(q2, k2, v2, *b2_meta)
    out_r0 = run_core(q0, k0, v0, *r0_meta)
    out_r1 = run_core(q1, k1, v1, *r1_meta)

    exp_b2 = (b * s, h, d) if is_flat else (b, s, h * d)
    exp_b1 = (s, h, d) if is_flat else (1, s, h * d)
    assert out_b2.shape == exp_b2 and out_r0.shape == exp_b1 and out_r1.shape == exp_b1

    ref_out = torch.cat([out_r0, out_r1], dim=0)
    assert out_b2.shape == ref_out.shape
    torch.testing.assert_close(out_b2, ref_out, atol=fwd_tol, rtol=fwd_tol)

    gen = torch.Generator(device="cpu").manual_seed(99)
    grad_out = torch.randn(out_b2.shape, generator=gen, dtype=torch.float32).to(out_b2.device, out_b2.dtype)
    out_b2.backward(grad_out)
    out_r0.backward(grad_out[:s] if is_flat else grad_out[0:1])
    out_r1.backward(grad_out[s:] if is_flat else grad_out[1:2])

    for tb2, tr0, tr1 in ((q2, q0, q1), (k2, k0, k1), (v2, v0, v1)):
        ref_grad = torch.cat([tr0.grad, tr1.grad], dim=0)
        assert tb2.grad is not None and tb2.grad.shape == tb2.shape == ref_grad.shape
        torch.testing.assert_close(tb2.grad, ref_grad, atol=bwd_tol, rtol=bwd_tol)


@pytest.mark.parametrize("attn_cls,is_flat", ATTN_CASES)
@pytest.mark.parametrize("hkv", [4, 2])
def test_b2_attention_core_matches_per_row_cpu(attn_cls, is_flat, hkv):
    q, k, v, b2_meta, r0_meta, r1_meta = _make_batch("cpu", torch.float32, h=4, hkv=hkv, d=16)
    calls = []

    def stub_compute(qf, kf, vf, cu_seqlens, max_seqlen):
        calls.append((tuple(qf.shape), tuple(kf.shape), tuple(vf.shape), cu_seqlens.tolist(), int(max_seqlen)))
        return _varlen_causal_attn(qf, kf, vf, cu_seqlens, max_seqlen)

    stub = types.SimpleNamespace(_compute_attention=stub_compute)
    run_core = lambda qq, kk, vv, cu, ms: attn_cls._attention_core(stub, qq, kk, vv, cu, ms)
    _assert_b2_matches_rows(run_core, q, k, v, b2_meta, r0_meta, r1_meta, is_flat, fwd_tol=1e-5, bwd_tol=1e-5)
    assert calls[0] == ((12, 4, 16), (12, hkv, 16), (12, hkv, 16), [0, 2, 6, 9, 11, 12], 4)


@pytest.mark.parametrize("attn_cls,_is_flat", ATTN_CASES)
@pytest.mark.parametrize("bad_offsets", [[0, 2, 6], [0, 6, 14]], ids=["truncated_to_row0", "exceeds_total"])
def test_b2_malformed_offsets_rejected_pre_kernel(attn_cls, _is_flat, bad_offsets):
    q, k, v, _, _, _ = _make_batch("cpu", torch.float32, h=4, hkv=2, d=16)
    called = 0

    def forbid_compute(*_args, **_kwargs):
        nonlocal called
        called += 1
        raise RuntimeError("kernel should not be invoked for malformed offsets")

    stub = types.SimpleNamespace(_compute_attention=forbid_compute)
    bad_cu = torch.tensor(bad_offsets, dtype=torch.int32)
    with pytest.raises((ValueError, AssertionError)):
        attn_cls._attention_core(stub, q, k, v, bad_cu, max_seqlen=6)
    assert called == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flash_attention_fa2_cuda_b2_matches_per_row():
    pytest.importorskip("flash_attn")
    h, hkv, d = 4, 2, 32
    cfg = AttentionConfig(
        hidden_size=h * d,
        head_dim=d,
        num_attention_heads=h,
        num_key_value_heads=hkv,
        is_causal=True,
        attention_bias=False,
        use_qk_norm=False,
        rms_norm_eps=1e-6,
    )
    attn = FlashAttention(cfg, flash_attn_version=2).to(device="cuda", dtype=torch.float16)
    q, k, v, b2_meta, r0_meta, r1_meta = _make_batch("cuda", torch.float16, h=h, hkv=hkv, d=d)
    _assert_b2_matches_rows(attn._attention_core, q, k, v, b2_meta, r0_meta, r1_meta, False, fwd_tol=5e-3, bwd_tol=1e-2)
