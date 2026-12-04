import copy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, distribute_tensor

from prime_rl.trainer.rl.ema import EMAReference
from prime_rl.trainer.serving_weights import canonical_state_dict
from prime_rl.trainer.weights import gather_weights_on_master


@pytest.mark.parametrize("transport", ["filesystem", "nccl"])
def test_sharded_publication_and_ema_use_serving_precision(tmp_path, transport):
    def publish(model, *, serving=True):
        if transport == "filesystem":
            return gather_weights_on_master(model, is_master=True, for_serving=serving)
        from prime_rl.trainer.rl.broadcast.nccl import resolve_dtensors

        return resolve_dtensors(
            model, canonical_state_dict(model), torch.bfloat16, quantize_in_weight_transfer=not serving
        )

    dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        model = nn.Module()
        model.config = SimpleNamespace(model_type="qwen3_5")
        model.layer = nn.Module()
        model.layer.linear_attn = nn.Module()
        source = torch.tensor([1.001, -1.003])
        for name in ("A_log", "dt_bias"):
            param = nn.Parameter(distribute_tensor(source.clone(), mesh, [Replicate()]))
            model.layer.linear_attn.register_parameter(name, param)
        model.layer.register_buffer("counter", torch.tensor(13))
        model.layer.linear_attn = torch.compile(model.layer.linear_attn, backend="eager")

        ema = EMAReference(copy.deepcopy(model), model, decay=0.75)
        first = publish(model)
        a_log, bias, counter = "layer.linear_attn.A_log", "layer.linear_attn.dt_bias", "layer.counter"
        assert set(first) == {a_log, bias, counter}
        torch.testing.assert_close(first[a_log], source, rtol=0, atol=0)
        torch.testing.assert_close(first[bias], source.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(first[counter], torch.tensor(13))
        torch.testing.assert_close(publish(model, serving=False)[a_log], source.bfloat16(), rtol=0, atol=0)
        expected = {name: value.float().clone() for name, value in first.items()}

        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.003)
            model.layer.counter.add_(1)
        second = publish(model)
        ema.update(model, 1)
        reference = canonical_state_dict(ema.model)
        for name in (a_log, bias):
            expected[name].mul_(0.75).add_(second[name].float(), alpha=0.25)
            torch.testing.assert_close(reference[name].full_tensor(), expected[name], rtol=0, atol=0)
        torch.testing.assert_close(reference[counter], torch.tensor(14))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("model_class", "protected", "ordinary"),
    [
        ("Qwen3_5MoeForCausalLM", ["linear_attn.A_log"], "linear_attn.norm.weight"),
        ("Glm4MoeForCausalLM", ["mlp.expert_bias"], "mlp.gate.weight"),
        ("GlmMoeDsaForCausalLM", ["mlp.expert_bias"], "mlp.gate.weight"),
        ("NemotronHForCausalLM", ["mamba.A_log", "mamba.D", "mlp.router.e_score_correction_bias"], "mamba.dt_bias"),
    ],
)
def test_native_model_serving_precision(model_class, protected, ordinary):
    from prime_rl.trainer import models
    from prime_rl.trainer.serving_weights import serving_dtype

    model = getattr(models, model_class)
    for suffix in protected:
        assert serving_dtype(model, f"model.layers.0.{suffix}", torch.bfloat16) == torch.float32
    assert serving_dtype(model, f"model.layers.0.{ordinary}", torch.bfloat16) == torch.bfloat16
