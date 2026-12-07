import pytest
import torch
from transformers.models.llama.configuration_llama import LlamaConfig

from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head


@pytest.mark.parametrize(
    "backend,device_name,nodes,has_triton,vocab,chunk,expected_device",
    [
        ("auto", "NVIDIA H200", 1, True, 248320, 1024, 2),
        ("auto", "NVIDIA H200", 1, True, 248320, None, 2),
        ("torch", "NVIDIA H200", 1, True, 248320, None, None),
        ("auto", "NVIDIA H100", 1, True, 248320, 1024, None),
        ("auto", "NVIDIA H200", 2, True, 151552, None, 2),
        ("auto", "NVIDIA H200", 2, True, 151552, 1024, 2),
        ("auto", "NVIDIA H200", 1, False, 248320, 1024, None),
        ("auto", "NVIDIA H200", 1, True, 128, 1024, None),
        ("auto", "NVIDIA H200", 1, True, 248320, 256, None),
    ],
)
def test_configured_rl_head_stats_dispatch(
    monkeypatch, backend, device_name, nodes, has_triton, vocab, chunk, expected_device
):
    from prime_rl.configs.trainer import ModelConfig
    from prime_rl.trainer.models.layers import lm_head

    # Fresh requests use automatic dispatch when the backend is omitted.
    config = ModelConfig(**({"lm_head_stats_backend": backend} if backend != "auto" else {}))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: device_name)
    monkeypatch.setenv("WORLD_SIZE", str(8 * nodes))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")

    from unittest.mock import Mock

    logger = Mock()
    monkeypatch.setattr(lm_head, "get_logger", lambda: logger)

    def load_backend(name):
        if not has_triton:
            raise ImportError(name)
        return object()

    monkeypatch.setattr(lm_head, "import_module", load_backend)

    with torch.device("meta"):
        model = torch.nn.Module()
        model.model = torch.nn.Identity()
        model.config = LlamaConfig()
        model.lm_head = torch.nn.Linear(2560, vocab, bias=False)
        old_weight = model.lm_head.weight
        chunk_size = config.fused_lm_head_token_chunk_size if chunk is None else chunk
        inject_prime_lm_head(model, chunk_size=chunk_size, stats_backend=config.lm_head_stats_backend)
    logger.info.assert_called_once()
    record = logger.info.call_args.args[0]
    assert ("logit gradient=triton" if expected_device is not None else "logit gradient=torch") in record
    assert model.lm_head.weight is old_weight
    assert model.lm_head.triton_grad_device == expected_device


def test_cpu_head_keeps_eager_outputs_and_gradients():
    from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear

    generator = torch.Generator().manual_seed(42)
    head = FusedOutputLinear(8, 35, chunk_size=3)
    hidden = torch.randn(1, 7, 8, generator=generator, requires_grad=True)
    labels = torch.randint(35, (1, 7), generator=generator)
    temp = torch.linspace(0.6, 1.4, 7)[None]
    upstream = torch.randn(1, 7, generator=generator)
    # Also covers moving an already-configured CUDA head back to the CPU.
    head.triton_grad_device = 0
    out = head(hidden, labels, temp)
    assert not out["logprobs"].grad_fn.next_functions[0][0].fused_grad
    logits = hidden @ head.weight.t() / temp[..., None]
    dense = logits.log_softmax(-1)
    score = dense.gather(-1, labels[..., None]).squeeze(-1)
    torch.testing.assert_close(out["logprobs"], score)
    torch.testing.assert_close(out["entropy"], -(dense.exp() * dense).sum(-1))
    expected = torch.autograd.grad(score, (hidden, head.weight), upstream)
    actual = torch.autograd.grad(out["logprobs"], (hidden, head.weight), upstream)
    for a, b in zip(expected, actual, strict=True):
        torch.testing.assert_close(a, b)
