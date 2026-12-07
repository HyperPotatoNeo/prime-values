import json

import pytest
from pydantic import ValidationError
from transformers import AutoConfig

from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer.parallel_dims import ParallelDims, get_parallel_dims, resolve_ep


@pytest.mark.parametrize(
    "family,world,replicas,cp,expected",
    [
        ("qwen3_5_moe", 12, 1, 2, 4),
        ("qwen3_moe", 32, 4, 2, 8),
        ("minimax_m2", 8, 2, 1, 4),
        ("gpt_oss", 8, 1, 1, 1),
        ("llama", 8, 1, 2, 1),
    ],
)
def test_auto_ep_fits_routed_experts_and_training_mesh(tmp_path, family, world, replicas, cp, expected):
    AutoConfig.for_model(family).save_pretrained(tmp_path)
    model = ModelConfig(name=str(tmp_path), dp_replicate=replicas, cp=cp)
    resolve_ep(model, world_size=world)
    assert model.ep == expected
    dims = ParallelDims(replicas, -1, cp, 1, model.ep, world)
    assert dims.dp_shard * cp * replicas == world


@pytest.mark.parametrize("value", [{"ep": 0}, {"dp_replicate": 0}])
def test_positive_parallel_degrees(value):
    with pytest.raises(ValidationError):
        ModelConfig(**value)


def test_olmicro_auto_ep_uses_local_config_without_remote_code(tmp_path, monkeypatch):
    from transformers import CONFIG_MAPPING

    extra_configs = CONFIG_MAPPING._extra_content.copy()
    extra_configs.pop("olmicro", None)
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", extra_configs)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "olmicro", "auto_map": {"AutoConfig": "missing.OlmicroConfig"}})
    )
    model = ModelConfig(name=str(tmp_path))
    resolve_ep(model, world_size=8)
    assert model.ep == 1


def test_deepep_requires_actual_expert_parallelism_even_after_auto_resolution(tmp_path):
    AutoConfig.for_model("llama").save_pretrained(tmp_path)
    for impl in ("auto", "hf"):
        config = ModelConfig(name=str(tmp_path), impl=impl, ep_comm_backend="deepep")
        with pytest.raises(ValueError, match="requires ep > 1"):
            resolve_ep(config, world_size=4)
        assert config.ep == "auto"


def test_contiguous_context_shards_and_incompatible_world(monkeypatch):
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: 2)
    for style in ("ring", "ulysses"):
        assert get_parallel_dims(ModelConfig(cp=2, cp_style=style, ep=1), 6).seq_len_divisor == 2
    assert get_parallel_dims(ModelConfig(ep=1), 3).seq_len_divisor == 1
    with pytest.raises(ValueError, match="Sequence length"):
        get_parallel_dims(ModelConfig(cp=2, ep=1), 5)
    with pytest.raises(ValueError, match="must divide"):
        ParallelDims(1, -1, 2, 1, 8, 12)


def test_explicit_ep_checks_actual_expert_modules_before_sharding():
    from transformers import LlamaConfig, LlamaForCausalLM

    from prime_rl.trainer.model import apply_ep
    from prime_rl.trainer.models.layers.moe import MoE, MoEArgs

    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=32,
        )
    )
    config = ModelConfig(ep=2)
    dims = ParallelDims(1, -1, 1, 1, 2, 2)
    with pytest.raises(ValueError, match="native expert-parallel layers"):
        apply_ep(model, config, dims)
    model.model.layers[0].mlp = MoE(MoEArgs(num_experts=3, top_k=1), dim=16, hidden_dim=32)
    with pytest.raises(ValueError, match=r"routed experts \(3\)"):
        apply_ep(model, config, dims)


@pytest.mark.parametrize(
    "family,expert_field",
    [("afmoe", "num_experts"), ("glm4_moe", "n_routed_experts"), ("glm_moe_dsa", "n_routed_experts")],
)
def test_auto_ep_obeys_dense_prefix_and_dispatcher_widths(tmp_path, family, expert_field):
    AutoConfig.for_model(family, **{expert_field: 160}).save_pretrained(tmp_path)
    for layers, backend, expected in [(1, "torch", 1), (8, "torch", 5), (8, "deepep", 2)]:
        model = ModelConfig(name=str(tmp_path), debug={"num_layers": layers}, ep_comm_backend=backend)
        resolve_ep(model, world_size=10)
        assert model.ep == expected
    with pytest.raises(ValueError, match="supported rank count"):
        ModelConfig(ep=5, ep_comm_backend="deepep")


@pytest.mark.parametrize("backend, value_head", [("torch", None), ("deepep", None), ("torch", 1)])
def test_cpu_export_builds_all_experts_at_declared_ep128(tmp_path, backend, value_head, monkeypatch):
    from transformers import Qwen3MoeConfig

    from prime_rl.trainer import model as model_module
    from prime_rl.utils.logger import setup_logger

    setup_logger()
    Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_experts=128,
        num_experts_per_tok=2,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=None,
    ).save_pretrained(tmp_path)
    config = ModelConfig(name=str(tmp_path), impl="custom", ep=128, ep_comm_backend=backend, ac=None, compile=None)

    def unexpected_dispatch(*args):
        pytest.fail("CPU checkpoint validation initialized the expert-parallel dispatcher")

    monkeypatch.setattr(model_module, "configure_moe_ep_backend", unexpected_dispatch)
    restored = model_module.setup_checkpoint_validation_model(
        config, max_bytes=1 << 24, value_head_output_size=value_head, validation_attention="sdpa"
    )
    experts = restored.model.layers[0].mlp.experts
    assert experts.num_experts == 128
    weights = list(experts.parameters())
    assert weights and all(p.device.type == "cpu" and p.shape[0] == 128 for p in weights)
    assert config.ep == 128 and config.ep_comm_backend == backend
    # Even a metadata-only validation must reject impossible shard counts before allocating CPU tensors.
    with pytest.raises(ValueError, match="must divide the number of routed experts"):
        model_module.setup_checkpoint_validation_model(
            config.model_copy(update={"ep": 3}), max_bytes=1, validation_attention="sdpa"
        )
