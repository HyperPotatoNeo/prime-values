"""Automatic attention selection and FA4 config gates (CPU only, no kernels)."""

import pytest
from pydantic import ValidationError

from prime_rl.configs.trainer import ModelConfig
from prime_rl.utils.sequence import (
    VALIDATED_FA4_VERSION,
    VARLEN_ATTENTION,
    qwen35_dense_fa4_qualified,
    select_attn_implementation,
)

# Shapes of the actual dense Qwen3.5-4B / 27B HF configs that matter here.
COMPOSITE = {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "head_dim": 256}}
TEXT = {"model_type": "qwen3_5_text", "head_dim": 256}
QUALIFIED = dict(impl="hf", cp=1, vlm=False, capability=(9, 0))


@pytest.mark.parametrize("model_config", [COMPOSITE, TEXT])
def test_dense_qwen35_on_sm90_qualifies(model_config):
    assert qwen35_dense_fa4_qualified(model_config, **QUALIFIED)
    assert qwen35_dense_fa4_qualified(model_config, **{**QUALIFIED, "impl": "auto"})
    assert qwen35_dense_fa4_qualified(model_config, **{**QUALIFIED, "cp": 2}, cp_style="ulysses")


@pytest.mark.parametrize(
    "model_config,overrides",
    [
        ({"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text", "head_dim": 256}}, {}),
        ({"model_type": "qwen3", "head_dim": 128}, {}),
        ({"model_type": "qwen3_5_text", "head_dim": 128}, {}),
        (TEXT, {"impl": "custom"}),
        (TEXT, {"cp": 2}),
        (TEXT, {"vlm": True}),
        (TEXT, {"capability": (10, 0)}),
        (TEXT, {"capability": (8, 0)}),
        (TEXT, {"capability": None}),
    ],
)
def test_other_models_and_hardware_do_not_qualify(model_config, overrides):
    assert not qwen35_dense_fa4_qualified(model_config, **{**QUALIFIED, **overrides})


@pytest.mark.parametrize(
    "qualified,stable,fa3,fa4,expected",
    [
        (False, False, True, VALIDATED_FA4_VERSION, "flash_attention_2"),
        (False, True, True, VALIDATED_FA4_VERSION, "flash_attention_2"),
        (True, False, True, None, "flash_attention_3"),
        (True, False, False, None, "flash_attention_2"),
        (True, True, True, VALIDATED_FA4_VERSION, "flash_attention_4"),
        # FA3 has no deterministic backward at head_dim 256: never a stable fallback.
        (True, True, True, None, "flash_attention_2"),
        (True, True, True, "4.0.0b39", "flash_attention_2"),
    ],
)
def test_auto_selection(qualified, stable, fa3, fa4, expected):
    assert (
        select_attn_implementation(qualified=qualified, stable_packing=stable, fa3_available=fa3, fa4_version=fa4)
        == expected
    )


def test_hf_fa4_is_a_varlen_packing_kernel():
    assert {"flash_attention_2", "flash_attention_3", "flash_attention_4", "fa4"} == VARLEN_ATTENTION


def test_omitted_attention_defaults_to_auto_and_survives_serialization():
    config = ModelConfig(name="Qwen/Qwen3.5-4B")
    assert config.attn == "auto"
    assert ModelConfig.model_validate_json(config.model_dump_json()).attn == "auto"


@pytest.mark.parametrize("attn", ["eager", "sdpa", "flash_attention_2", "flash_attention_3"])
def test_explicit_and_saved_kernels_are_preserved(attn):
    config = ModelConfig.model_validate({"name": "m", "attn": attn})
    assert config.attn == attn
    assert ModelConfig.model_validate_json(config.model_dump_json()).attn == attn


def test_stable_packing_accepts_auto_fa2_and_hf_fa4_only():
    base = dict(name="m", impl="hf", compile=None, qwen3_5_stable_packing=True)
    for attn in ("auto", "flash_attention_2", "flash_attention_4"):
        assert ModelConfig(**base, attn=attn).attn == attn
    for attn in ("flash_attention_3", "sdpa"):
        with pytest.raises(ValidationError, match="qwen3_5_stable_packing"):
            ModelConfig(**base, attn=attn)


@pytest.mark.parametrize("overrides", [{"impl": "custom"}, {"impl": "auto"}, {"impl": "hf", "cp": 2}])
def test_hf_fa4_requires_hf_and_a_supported_cp_style(overrides):
    with pytest.raises(ValidationError):
        ModelConfig(name="m", attn="flash_attention_4", **overrides)


@pytest.mark.parametrize("attn", ["auto", "flash_attention_2", "flash_attention_4"])
def test_stable_qwen_cp_roundtrip(attn):
    config = ModelConfig(impl="hf", cp_style="ulysses", cp=2, attn=attn, compile=None, qwen3_5_stable_packing=True)
    assert ModelConfig.model_validate_json(config.model_dump_json()) == config
    assert config.fused_lm_head_token_chunk_size == 1024


@pytest.mark.parametrize("overrides", [{"impl": "custom"}, {"impl": "custom", "cp": 2}, {"impl": "hf"}, {}])
def test_legacy_fa4_is_rejected_at_config_validation(overrides):
    with pytest.raises(ValidationError, match="legacy custom-model FA4"):
        ModelConfig(name="m", attn="fa4", **overrides)


def _fake_fa4(tmp_path, interface: bytes, record_hash: bytes | None = None):
    import base64
    import hashlib
    import importlib.metadata as metadata

    (tmp_path / "flash_attn/cute").mkdir(parents=True)
    (tmp_path / "flash_attn/cute/interface.py").write_bytes(interface)
    digest = base64.urlsafe_b64encode(hashlib.sha256(record_hash or interface).digest()).rstrip(b"=").decode()
    info = tmp_path / "flash_attn_4-4.0.0b40.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: flash-attn-4\nVersion: 4.0.0b40\n")
    (info / "RECORD").write_text(f"flash_attn/cute/interface.py,sha256={digest},{len(interface)}\n")
    return metadata.PathDistribution(info)


def test_fa4_interface_matches_its_record_hash(tmp_path):
    from prime_rl.utils.fa4_install import verified_fa4_interface

    dist = _fake_fa4(tmp_path, b"def flash_attn_varlen_func(): ...\n")
    assert verified_fa4_interface(dist) == tmp_path / "flash_attn/cute/interface.py"


def test_overwritten_fa4_interface_is_rejected(tmp_path):
    from prime_rl.utils.fa4_install import verified_fa4_interface

    dist = _fake_fa4(tmp_path, b"# another package's stub\n", record_hash=b"the recorded FA4 interface\n")
    with pytest.raises(ValueError, match="does not match the flash-attn-4 RECORD"):
        verified_fa4_interface(dist)


def test_auto_is_allowed_with_cp_and_resolves_to_fa2_there():
    assert ModelConfig(name="m", cp=2).attn == "auto"
    assert (
        select_attn_implementation(
            qualified=qwen35_dense_fa4_qualified(TEXT, **{**QUALIFIED, "cp": 2}),
            stable_packing=False,
            fa3_available=True,
            fa4_version=VALIDATED_FA4_VERSION,
        )
        == "flash_attention_2"
    )
