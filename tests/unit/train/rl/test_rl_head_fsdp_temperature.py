"""Check the rounded reciprocal at the actual FSDP2 mixed-precision forward boundary."""

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from prime_rl.trainer.models.layers import lm_head


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_root_cast_preserves_nonunit_temperature_reciprocal(device, tmp_path, monkeypatch):
    if device == "cuda" and (not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name()):
        pytest.skip("requires H200 for qualified CUDA branch")
    if dist.is_initialized():
        pytest.skip("requires an isolated single-rank process group")
    backend = "nccl" if device == "cuda" else "gloo"
    dist.init_process_group(backend, init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        torch.manual_seed(427)
        n, vocab, chunk = (1024, 8192, 1024) if device == "cuda" else (18, 37, 9)
        model = lm_head.FusedOutputLinear(16, vocab, chunk_size=chunk).to(device)
        mesh = init_device_mesh(device, (1,))
        fully_shard(
            model, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        )
        temperature = torch.tensor([0.73, 1.17, 0.87], device=device).repeat((n + 2) // 3)[:n].reshape(1, n)
        expected_inverse = (1.0 / temperature.bfloat16()).float().reshape(-1)
        assert not torch.equal(expected_inverse, temperature.bfloat16().float().reciprocal().reshape(-1))
        logits = torch.randn(n, 5, device=device)
        low = expected_inverse.bfloat16().unsqueeze(1)
        torch.testing.assert_close(logits * low, logits * low.float(), atol=0, rtol=0)
        hidden = torch.randn(1, n, 16, device=device, requires_grad=True)
        labels = torch.arange(n, device=device).reshape(1, n) % vocab
        upstream = torch.linspace(-1, 1, n, device=device).reshape(1, n)
        results = []
        for automatic in (False, True):
            model.triton_grad_device, _ = lm_head._triton_grad_device(
                "auto" if automatic else "torch", vocab, chunk, True
            )
            model.zero_grad(set_to_none=True)
            hidden.grad = None
            out = model(hidden, labels=labels, temperature=temperature)
            ctx = out["logprobs"].grad_fn.next_functions[0][0]
            assert ctx.fused_grad == (automatic and device == "cuda")
            inverse = ctx.saved_tensors[3]
            assert inverse.dtype == torch.bfloat16
            torch.testing.assert_close(inverse.float(), expected_inverse, atol=0, rtol=0)
            out["logprobs"].backward(upstream)
            results.append(
                (
                    out["logprobs"].detach(),
                    out["entropy"].detach(),
                    hidden.grad.detach().clone(),
                    model.weight.grad.to_local().detach().clone(),
                )
            )
        for a, b in zip(*results, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
def test_default_native_backward_and_partial_tiles(monkeypatch):
    from unittest.mock import Mock

    from transformers import LlamaConfig

    from prime_rl.configs.trainer import ModelConfig

    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA H200":
        pytest.skip("requires the qualified H200 path")
    from prime_rl.trainer.models.layers import rl_head_triton

    check_cuda_gradient_precision(rl_head_triton.logit_grad)
    torch.manual_seed(424)
    cfg = ModelConfig()
    chunk = cfg.fused_lm_head_token_chunk_size
    assert chunk == 4096
    n, vocab = chunk + 3, 8192 + 11
    model = torch.nn.Module()
    model.model = torch.nn.Identity()
    model.config = LlamaConfig()
    model.lm_head = torch.nn.Linear(16, vocab, bias=False, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(1, n, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([-100, 0, 8191, 8192, vocab - 1, vocab], device="cuda").repeat((n + 5) // 6)[:n][None]
    temp = torch.linspace(0.73, 1.47, n, device="cuda").reshape(1, n)
    upstream = torch.linspace(-1, 1, 2 * n, device="cuda")[::2].reshape(1, n)
    upstream[:, ::7] = 0
    launch = Mock(wraps=rl_head_triton.logit_grad)
    monkeypatch.setattr(rl_head_triton, "logit_grad", launch)
    values = []
    for backend in ("torch", cfg.lm_head_stats_backend):
        lm_head.inject_prime_lm_head(model, chunk_size=chunk, stats_backend=backend)
        out = model.lm_head(hidden, labels, temp)
        assert launch.call_count == 0
        # Entropy is a metric in this head. Nonzero entropy cotangents must raise.
        with pytest.raises(AssertionError, match="Backward through entropy"):
            torch.autograd.grad(out["entropy"].sum(), hidden, retain_graph=True)
        grads = torch.autograd.grad(
            (out["logprobs"], out["entropy"]), (hidden, model.lm_head.weight), (upstream, torch.zeros_like(upstream))
        )
        assert launch.call_count == int(backend == "auto")
        if launch.called:
            assert launch.call_args.args[0].shape == (4096, 8192)
        values.append((out["logprobs"], out["entropy"], *grads))
    for eager, automatic in zip(*values, strict=True):
        torch.testing.assert_close(eager, automatic, rtol=0, atol=0)


def check_cuda_gradient_precision(kernel):
    """Check the tile kernel on signed zeros, amplified subnormals and out-of-tile labels."""
    n, vocab = 12, 8192
    g = torch.tensor([1e-38, -1e-38, -0.0, 0.0, 1.0, -1.0, 1e-37, -1e-37, 1e-38, -1e-38, 0.3, -0.3], device="cuda")
    labels = torch.tensor([0, 3, 3, 0, 7, 1, -100, vocab, 0, 1, vocab - 1, 0], device="cuda")
    inv = torch.tensor([1e6, 1e6, 1, 1, 1, 1, 1e30, 1e30, 1e38, 1e38, 0.75, 1.25], device="cuda")
    logits = torch.zeros(n, vocab, device="cuda")
    row_max = torch.zeros_like(g)
    log_mass = torch.full_like(g, float(vocab)).log()
    target_grad = g * -torch.expm1(-log_mass)
    is_target = torch.arange(vocab, device="cuda")[None] == labels[:, None]
    expected = torch.where(is_target, target_grad[:, None], (-g * torch.exp(-log_mass))[:, None])
    expected = (expected * inv[:, None]).bfloat16()
    assert torch.isfinite(expected).all() and expected[0, 0] != 0
    actual = kernel(logits, inv, labels, 0, row_max, log_mass, g, target_grad)
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
