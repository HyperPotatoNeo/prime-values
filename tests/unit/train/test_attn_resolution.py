"""Model-load resolution of ``attn`` with mocked hardware and packages (CPU only, no kernels)."""

from types import SimpleNamespace

import pytest

import prime_rl.trainer.model as model_module
from prime_rl.configs.trainer import ModelConfig
from prime_rl.utils.sequence import VALIDATED_FA4_VERSION

DENSE = {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "head_dim": 256}}
OTHER = {"model_type": "qwen3", "head_dim": 128}
DIMS = SimpleNamespace(ep_enabled=False, cp_enabled=False)
REAL_FA4_INSTALL_STATUS = model_module._fa4_install_status


def hf(config):
    return SimpleNamespace(to_dict=lambda: config)


@pytest.fixture
def environment(monkeypatch):
    def configure(capability=(9, 0), fa3=True, fa4=VALIDATED_FA4_VERSION):
        monkeypatch.setattr(model_module.torch.cuda, "is_available", lambda: capability is not None)
        monkeypatch.setattr(model_module.torch.cuda, "get_device_capability", lambda: capability)
        monkeypatch.setattr(model_module, "is_flash_attn_3_available", lambda: fa3)
        status = (fa4, None) if fa4 else (None, "flash-attn-4 is not installed")
        monkeypatch.setattr(model_module, "_fa4_install_status", lambda: status)

    return configure


def stable(**overrides):
    return ModelConfig(name="m", impl="hf", compile=None, qwen3_5_stable_packing=True, **overrides)


@pytest.mark.parametrize(
    "model_config,capability,fa3,fa4,make,expected",
    [
        (DENSE, (9, 0), True, VALIDATED_FA4_VERSION, lambda: ModelConfig(name="m", impl="hf"), "flash_attention_3"),
        (DENSE, (9, 0), True, VALIDATED_FA4_VERSION, stable, "flash_attention_4"),
        (DENSE, (9, 0), True, VALIDATED_FA4_VERSION, lambda: stable(cp=2, cp_style="ulysses"), "flash_attention_4"),
        (DENSE, (9, 0), True, None, lambda: stable(cp=2, cp_style="ulysses"), "flash_attention_2"),
        (
            DENSE,
            (9, 0),
            True,
            VALIDATED_FA4_VERSION,
            lambda: ModelConfig(cp=2, cp_style="ulysses"),
            "flash_attention_2",
        ),
        (DENSE, (9, 0), False, None, lambda: ModelConfig(name="m"), "flash_attention_2"),
        (DENSE, (9, 0), True, None, stable, "flash_attention_2"),
        (DENSE, (10, 0), True, VALIDATED_FA4_VERSION, stable, "flash_attention_2"),
        (DENSE, None, True, VALIDATED_FA4_VERSION, stable, "flash_attention_2"),
        (OTHER, (9, 0), True, VALIDATED_FA4_VERSION, lambda: ModelConfig(name="m"), "flash_attention_2"),
    ],
)
def test_auto_resolves_in_a_copy(environment, model_config, capability, fa3, fa4, make, expected):
    environment(capability, fa3, fa4)
    declared = make()
    resolved = model_module.resolve_attn_implementation(declared, hf(model_config))
    assert resolved.attn == expected and declared.attn == "auto"
    assert {**resolved.model_dump(), "attn": "auto"} == declared.model_dump()


@pytest.mark.parametrize("attn", ["eager", "sdpa", "flash_attention_2", "flash_attention_3"])
def test_explicit_kernels_pass_through(attn):
    config = ModelConfig(name="m", attn=attn)
    assert model_module.resolve_attn_implementation(config, None) is config


@pytest.mark.parametrize(
    "model_config,capability,fa4,match",
    [
        (DENSE, (9, 0), VALIDATED_FA4_VERSION, None),
        (OTHER, (9, 0), VALIDATED_FA4_VERSION, "validated only"),
        (DENSE, (8, 0), VALIDATED_FA4_VERSION, "validated only"),
        (DENSE, (9, 0), None, "flash-attn-4 extra"),
    ],
)
def test_explicit_hf_fa4_only_on_the_qualified_path(environment, model_config, capability, fa4, match):
    environment(capability, fa4=fa4)
    config = ModelConfig(name="m", impl="hf", attn="flash_attention_4")
    if match is None:
        assert model_module.resolve_attn_implementation(config, hf(model_config)) is config
    else:
        with pytest.raises(ValueError, match=match):
            model_module.resolve_attn_implementation(config, hf(model_config))


@pytest.mark.parametrize("error", [OSError("libcuda.so.1: cannot open shared object file"), RuntimeError("no GPU")])
def test_fa4_that_fails_to_load_warns_under_auto_and_errors_when_explicit(environment, monkeypatch, error):
    # Importing flash_attn.cute on a host without working CUDA libraries raises these, not ImportError.
    import importlib.metadata
    import re

    environment()
    monkeypatch.setattr(model_module, "_fa4_install_status", REAL_FA4_INSTALL_STATUS)

    def broken():
        raise error

    warnings = []
    monkeypatch.setattr(importlib.metadata, "version", lambda name: VALIDATED_FA4_VERSION)
    monkeypatch.setattr(model_module, "_validate_flash_attn_4_installed", broken)
    monkeypatch.setattr(
        model_module, "get_logger", lambda: SimpleNamespace(warning=warnings.append, info=lambda message: None)
    )
    assert model_module.resolve_attn_implementation(stable(), hf(DENSE)).attn == "flash_attention_2"
    [warning] = warnings
    cause = f"flash-attn-4 {VALIDATED_FA4_VERSION} is unusable ({type(error).__name__}: {error})"
    assert cause in warning and "using flash_attention_2" in warning
    with pytest.raises(ValueError, match="flash-attn-4 extra " + re.escape(f"({cause})")):
        model_module.resolve_attn_implementation(stable(attn="flash_attention_4"), hf(DENSE))


def test_hf_setter_applies_the_resolved_kernel_to_every_sub_config():
    # get_model relies on this HF behavior instead of re-checking sub-configs itself.
    from transformers import Qwen3_5Config

    config = Qwen3_5Config()
    config._attn_implementation = "flash_attention_4"
    assert {config._attn_implementation, config.text_config._attn_implementation} == {"flash_attention_4"}
    assert config.vision_config._attn_implementation == "flash_attention_4"


@pytest.mark.parametrize("attn,loaded_with", [("auto", None), ("flash_attention_4", "flash_attention_4")])
def test_preparation_loads_the_hf_config_once_and_launches_the_resolved_kernel(
    environment, monkeypatch, attn, loaded_with
):
    from transformers import Qwen3_5Config

    environment()
    loads = []

    def from_pretrained(name, attn_implementation, **kwargs):
        loads.append((attn_implementation, Qwen3_5Config(text_config={"head_dim": 256})))
        if attn_implementation is not None:
            loads[-1][1]._attn_implementation = attn_implementation
        return loads[-1][1]

    class Loaded(Exception):
        pass

    def stop(*args, **kwargs):  # the first use of the loaded config after resolution
        raise Loaded

    monkeypatch.setattr(model_module.AutoConfig, "from_pretrained", from_pretrained)
    monkeypatch.setattr(model_module, "qwen35_delta_requires_single_sequence", stop)
    with pytest.raises(Loaded):
        model_module._prepare_model(stable(attn=attn), DIMS)
    [(loaded, config)] = loads
    assert loaded == loaded_with and config.text_config._attn_implementation == "flash_attention_4"


def test_legacy_fa4_mutated_in_after_validation_is_rejected_by_every_entrypoint(monkeypatch):
    # ModelConfig rejects fa4; these cover configs changed afterwards, including the
    # direct get_model path (value evaluator) that bypasses _prepare_model.
    def unexpected(*args, **kwargs):
        raise AssertionError("loaded an HF config for legacy fa4")

    monkeypatch.setattr(model_module.AutoConfig, "from_pretrained", unexpected)
    config = ModelConfig(name="m", impl="custom").model_copy(update={"attn": "fa4"})
    with pytest.raises(ValueError, match="legacy custom-model FA4"):
        model_module._prepare_model(config, DIMS, validation_attention="sdpa")
    with pytest.raises(ValueError, match="legacy custom-model FA4"):
        model_module.get_model(config)


def test_explicit_fa3_requires_its_locked_extra(environment):
    environment(fa3=False)
    with pytest.raises(ValueError, match="--extra flash-attn-3"):
        model_module._prepare_model(ModelConfig(name="m", attn="flash_attention_3"), DIMS)


@pytest.mark.parametrize("vlm", [False, True])
def test_dense_qwen_composite_cp_selects_text_backbone_and_rejects_images(tmp_path, vlm):
    from transformers import Qwen3_5Config

    from prime_rl.trainer.models.layers.qwen35_cp_dense import PackedQwen35TextModel

    # The dense composite checkpoint falls back to HF when impl="custom". Load on
    # meta using the same SDPA override as the native CPU checkpoint validator.
    Qwen3_5Config(
        text_config={"num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"]}
    ).save_pretrained(tmp_path)
    config = ModelConfig(
        name=str(tmp_path),
        impl="custom",
        cp=2,
        cp_style="ulysses",
        vlm={"vision_encoder_attr": "model.visual", "language_model_attr": "model.language_model"} if vlm else None,
    )
    config = config.model_copy(update={"attn": "sdpa"})
    device = model_module.torch.device("meta")
    if vlm:
        with pytest.raises(ValueError, match="text-only"):
            model_module.get_model(config, device=device)
    else:
        model = model_module.get_model(config, device=device)
        assert model.supports_packed_context_parallel
        assert isinstance(model.model.language_model, PackedQwen35TextModel)
