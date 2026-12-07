from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp

from prime_rl.configs.trainer import TrainerConfig
from prime_rl.trainer.binary_batch import BinaryPrefixBudget
from prime_rl.trainer.rl import auto_prefix
from prime_rl.trainer.runs import Progress


@pytest.mark.parametrize("old_checkpoint", [True, False])
def test_default_judge_sharing_preserves_historical_dense_or_new_enrollment_on_resume(tmp_path, old_checkpoint):
    progress = Progress()
    if not old_checkpoint:
        assert progress.resolve_judge_prefix_sharing("auto", restored=False)
    path = tmp_path / "checkpoint"
    dcp.save({"app": {"progress": progress.checkpoint_fields()}}, checkpoint_id=path, no_dist=True)
    metadata = dcp.FileSystemReader(path).read_metadata()
    restored = Progress()
    restored.bind_checkpoint_fields(metadata)
    state = {"app": {"progress": restored.checkpoint_fields()}}
    dcp.load(state, checkpoint_id=path, no_dist=True)
    restored = Progress(**state["app"]["progress"])
    assert restored.resolve_judge_prefix_sharing("auto", restored=True) is (not old_checkpoint)
    assert restored.resolve_judge_prefix_sharing(True, restored=True)
    assert not restored.resolve_judge_prefix_sharing(False, restored=True)
    assert not restored.resolve_judge_prefix_sharing(None, restored=True)


@pytest.mark.parametrize("saved", [None, "qualified", "auto"])
def test_fresh_uses_ordinary_and_resume_inherits_the_saved_policy(tmp_path, saved):
    assert auto_prefix.auto_prefix_policy(None, False, saved) is None
    assert auto_prefix.auto_prefix_policy("off", False, None) is None
    assert auto_prefix.auto_prefix_policy("auto", False, None) == "auto"
    progress = Progress(step=7, total_samples=12, binary_prefix_policy=saved)
    root = tmp_path / "dcp"
    source = {"app": {"progress": progress.checkpoint_fields()}}
    dcp.save(source, checkpoint_id=root, no_dist=True)
    metadata = dcp.FileSystemReader(root).read_metadata()
    assert ("app.progress.binary_prefix_policy" in metadata.state_dict_metadata) == (saved is not None)
    restored = Progress()
    restored.bind_checkpoint_fields(metadata)
    state = {"app": {"progress": restored.checkpoint_fields()}}
    dcp.load(state, checkpoint_id=root, no_dist=True)
    restored = Progress(**state["app"]["progress"])
    assert restored == progress
    assert auto_prefix.auto_prefix_policy(None, True, restored.binary_prefix_policy) == saved
    assert auto_prefix.auto_prefix_policy("off", True, restored.binary_prefix_policy) is None
    assert auto_prefix.auto_prefix_policy("auto", True, restored.binary_prefix_policy) == "auto"


def test_auto_memory_guard_checks_external_and_allocator_limits(monkeypatch):
    gib = 2**30
    budget = BinaryPrefixBudget(131072, 172032, 2560, 4, 3072 * 2**20, fork_alignment=64)
    state = auto_prefix.AutomaticBinaryPrefix(budget, None)
    assert state.next_budget() is None
    state.observe_ordinary(96 * gib, 98000)
    assert state.local_cap(143 * gib) == 0
    assert state.local_cap(144 * gib) == 131072
    # A later smaller warmup never erases the known ordinary high water.
    state.observe_ordinary(92 * gib, 131072)
    device = torch.cuda
    monkeypatch.setattr(device, "mem_get_info", lambda: (70 * gib, 150109880320))
    monkeypatch.setattr(device, "memory_reserved", lambda: 50 * gib)
    monkeypatch.setattr(device, "get_per_process_memory_fraction", lambda: 0.75)
    votes = []

    def minimum(local, _):
        votes.append(local)
        return local

    monkeypatch.setattr(auto_prefix, "minimum_on_data_ranks", minimum)
    assert state.next_budget() is None
    monkeypatch.setattr(device, "get_per_process_memory_fraction", lambda: 1.0)
    assert state.next_budget() is budget
    assert votes == [0, 131072]
    assert budget.physical == 131072


def test_auto_requires_the_measured_training_geometry():
    config = TrainerConfig.model_validate(
        {
            "model": {
                "name": "Qwen/Qwen3.5-4B",
                "impl": "hf",
                "seq_len": 131072,
                "qwen3_5_stable_packing": True,
                "compile": None,
                "ac": {"mode": "full", "freq": 1},
                "ac_offloading": None,
                "optim_cpu_offload": False,
                "optimization_dtype": "float32",
                "reduce_dtype": "float32",
            }
        }
    )
    assert auto_prefix.auto_prefix_config(config)
    assert not auto_prefix.auto_prefix_config(TrainerConfig())
    for owner, field, value in [
        (config.data, "pack_max_tokens", 196608),
        (config.model, "seq_len", 32768),
        (config.model, "cp", 2),
        (config.model, "ac", None),
        (config.model, "lm_head_stats_backend", "torch"),
        (config.model, "optim_cpu_offload", True),
        (config, "max_concurrent_runs", 2),
        (config, "enable_token_export", True),
    ]:
        original = getattr(owner, field)
        setattr(owner, field, value)
        assert not auto_prefix.auto_prefix_config(config)
        setattr(owner, field, original)
    assert TrainerConfig.model_validate({"data": {"binary_prefix": "off"}}).data.binary_prefix == "off"


def test_head_and_shape_filter():
    text = SimpleNamespace(
        hidden_size=2560,
        intermediate_size=9216,
        vocab_size=248320,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
    )
    head = SimpleNamespace(triton_grad_device=0)
    assert auto_prefix.qualified_prefix_device(text, head, 0)
    assert not auto_prefix.qualified_prefix_device(text, head, 1)
    text.hidden_size = 4096
    assert not auto_prefix.qualified_prefix_device(text, head, 0)
