import copy

import pytest
import torch

from prime_rl.configs.sft import SFTConfig
from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer.token_tiled_linear import _TokenTiledLinear, apply_token_tiled_linears


@pytest.mark.parametrize("bias", [False, True])
def test_projection_derivative_and_parameter_identity(bias):
    torch.manual_seed(8)
    layer = torch.nn.Linear(3, 5, bias=bias).double()
    original = copy.deepcopy(layer)
    weight = layer.weight
    keys = tuple(layer.state_dict())
    apply_token_tiled_linears(layer, rows=4)
    assert layer.weight is weight
    assert tuple(layer.state_dict()) == keys
    x = torch.randn(2, 7, 3, dtype=torch.float64, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    # Mixed signs and nonzero bias exercise the padded tail's zero derivative.
    cotangent = torch.randn(2, 7, 5, dtype=torch.float64)
    actual = layer(x)
    expected = original(reference_x)
    (actual * cotangent).sum().backward()
    (expected * cotangent).sum().backward()
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(x.grad, reference_x.grad, atol=1e-14, rtol=1e-14)
    for p, ref in zip(layer.parameters(), original.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref.grad, atol=1e-14, rtol=1e-14)


def test_projection_finite_difference_and_copied_context():
    torch.manual_seed(12)
    x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, c, d: _TokenTiledLinear.apply(a, c, d, 4), (x, w, b))
    # Adding an unrelated, zero-loss segment must not alter retained outputs or
    # contribute to the parameter gradient, even across a tile boundary.
    y = _TokenTiledLinear.apply(x, w, b, 4)
    ref = torch.autograd.grad(y.square().sum(), (x, w, b))
    joined = torch.cat([x, torch.ones(6, 3, dtype=x.dtype)])
    padded_y = _TokenTiledLinear.apply(joined, w, b, 4)[:5]
    actual = torch.autograd.grad(padded_y.square().sum(), (x, w, b))
    torch.testing.assert_close(padded_y, y, atol=0, rtol=0)
    for g, desired in zip(actual, ref, strict=True):
        torch.testing.assert_close(g, desired, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize(
    "override",
    [
        {"impl": "custom"},
        {"attn": "flash_attention_3"},
        {"compile": {}},
        {"cp": 2},
        {"ep": 2},
        {"fp8": True},
        {"fused_lm_head_token_chunk_size": "disabled"},
        {"fused_lm_head_token_chunk_size": 4096},
        {"fused_lm_head_token_chunk_size": 2048},
    ],
)
def test_stable_packing_rejects_unvalidated_execution(override):
    with pytest.raises(ValueError, match="qwen3_5_stable_packing requires"):
        ModelConfig.model_validate({"qwen3_5_stable_packing": True, "impl": "hf", "compile": None, **override})


def test_stable_packing_is_opt_in():
    assert ModelConfig().qwen3_5_stable_packing is False
    assert ModelConfig(impl="hf", compile=None, qwen3_5_stable_packing=True).qwen3_5_stable_packing is True


STABLE = {"impl": "hf", "compile": None, "qwen3_5_stable_packing": True}


def test_lm_head_chunk_default_and_stable_packing_qualified_head():
    assert ModelConfig().fused_lm_head_token_chunk_size == 4096
    assert ModelConfig.model_validate(STABLE).fused_lm_head_token_chunk_size == 1024
    # Saved stable configs that spelled out the qualified head keep loading.
    explicit = ModelConfig.model_validate({**STABLE, "fused_lm_head_token_chunk_size": 1024})
    assert explicit.fused_lm_head_token_chunk_size == 1024


@pytest.mark.parametrize("value", [1024, 2048, 8192, "disabled"])
def test_explicit_lm_head_chunk_is_kept_without_stable_packing(value):
    cfg = ModelConfig.model_validate({"fused_lm_head_token_chunk_size": value})
    assert cfg.fused_lm_head_token_chunk_size == value
    assert ModelConfig.model_validate_json(cfg.model_dump_json()).fused_lm_head_token_chunk_size == value


@pytest.mark.parametrize("stable", [False, True])
def test_lm_head_chunk_survives_json_reload(stable):
    cfg = ModelConfig.model_validate({**STABLE, "qwen3_5_stable_packing": stable})
    expected = 1024 if stable else 4096
    for dumped in (cfg.model_dump_json(), cfg.model_dump_json(exclude_unset=True)):
        reloaded = ModelConfig.model_validate_json(dumped)
        assert reloaded.fused_lm_head_token_chunk_size == expected
        assert reloaded.qwen3_5_stable_packing is stable


def test_stable_packing_enabled_after_validation_uses_qualified_head():
    # Parent configs can flip the flag on an already-validated model config.
    implicit = ModelConfig(impl="hf", compile=None)
    implicit.qwen3_5_stable_packing = True
    implicit.validate_stable_qwen_packing()
    assert implicit.fused_lm_head_token_chunk_size == 1024
    explicit = ModelConfig(impl="hf", compile=None, fused_lm_head_token_chunk_size=4096)
    explicit.qwen3_5_stable_packing = True
    with pytest.raises(ValueError, match="1024-token LM head"):
        explicit.validate_stable_qwen_packing()


@pytest.mark.parametrize("loss_impl", ["torch", "liger", "liger_fused", "quack_fused"])
def test_stable_packing_rejected_before_sft_mutates_head(loss_impl):
    with pytest.raises(ValueError, match="policy RL, not SFT"):
        SFTConfig.model_validate(
            {"model": {"impl": "hf", "compile": None, "qwen3_5_stable_packing": True}, "loss_impl": loss_impl}
        )


@pytest.mark.gpu
def test_bfloat16_projection_packing_and_signed_gradient():
    torch.manual_seed(19)
    layer = torch.nn.Linear(9216, 2560, bias=False, device="cuda", dtype=torch.bfloat16)
    apply_token_tiled_linears(layer)
    x = torch.randn(245, 9216, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cotangent = torch.randn(245, 2560, device="cuda", dtype=torch.bfloat16)
    result = layer(x)
    gx, gw = torch.autograd.grad(result, (x, layer.weight), cotangent)
    # A signed linear objective has an independent FP64 derivative oracle.
    reference_w = (cotangent.double().t() @ x.double()).to(torch.bfloat16)
    relative = (gw.float() - reference_w.float()).norm() / reference_w.float().norm()
    assert relative < 0.004  # BF16 output rounding; accumulation is not BF16.
    # Put the middle of x on a tile boundary in the packed call.
    offset = layer._prime_token_tile_rows - len(x) // 2
    prefix = x.new_zeros((offset, x.shape[1]))
    packed = layer(torch.cat([prefix, x]))[offset:]
    actual_x, actual_w = torch.autograd.grad(packed, (x, layer.weight), cotangent)
    torch.testing.assert_close(packed, result, atol=0, rtol=0)
    torch.testing.assert_close(actual_x, gx, atol=0, rtol=0)
    assert (actual_w.float() - gw.float()).norm() / gw.float().norm() < 0.004
    negative = torch.autograd.grad(layer(x), layer.weight, -cotangent)[0]
    torch.testing.assert_close(negative, -gw, atol=0, rtol=0)
