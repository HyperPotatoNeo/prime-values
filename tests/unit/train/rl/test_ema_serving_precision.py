import copy
from types import SimpleNamespace

import torch
from torch import nn

from prime_rl.trainer.rl.ema import EMAReference


def test_ema_preserves_fp32_serving_parameters_across_updates_and_restore():
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_5")
    model.layer = nn.Module()
    model.layer.linear_attn = nn.Module()
    model.layer.linear_attn.A_log = nn.Parameter(torch.tensor([1.001]))
    model.layer.projection = nn.Parameter(torch.tensor([1.001]))
    reference = EMAReference(copy.deepcopy(model), model, decay=0.95)
    fp32 = reference.model.layer.linear_attn.A_log
    rounded = reference.model.layer.projection
    torch.testing.assert_close(fp32, model.layer.linear_attn.A_log, rtol=0, atol=0)
    torch.testing.assert_close(rounded, model.layer.projection.bfloat16().float(), rtol=0, atol=0)
    with torch.no_grad():
        model.layer.linear_attn.A_log.add_(0.003)
        model.layer.projection.add_(0.003)
    expected = fp32.detach().clone().mul_(0.95).add_(model.layer.linear_attn.A_log.detach(), alpha=0.05)
    reference.update(model, 1)
    torch.testing.assert_close(fp32, expected, rtol=0, atol=0)
    restored = EMAReference(copy.deepcopy(model), model, decay=0.95)
    restored.load_state_dict(reference.state_dict())
    restored.update(model, 2)
    reference.update(model, 2)
    for actual, wanted in zip(restored.model.parameters(), reference.model.parameters(), strict=True):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    assert (restored.updates, restored.last_publication) == (2, 2)
