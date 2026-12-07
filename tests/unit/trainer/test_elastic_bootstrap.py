"""Adapter-zero publication exports the initialized policy without an update."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from prime_rl.configs.trainer import FileSystemWeightBroadcastConfig, LoRAConfig
from prime_rl.trainer.models.layers.lora import MultiLoRALinear
from prime_rl.trainer.models.layers.lora import base as lora_base
from prime_rl.trainer.rl.broadcast import filesystem
from prime_rl.trainer.runs import MultiRunManager
from prime_rl.utils.elastic_execution.storage import read_json, verify_artifact_manifest
from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle


def test_idle_batch_wait_rejoins_short_collectives_without_recursive_waits(monkeypatch):
    from prime_rl.trainer.rl import data

    decisions = iter([{"kind": "WAIT"}] * 5000 + [{"kind": "TRAIN", "batch": {"step": 4}}])
    events = []
    loader = SimpleNamespace(
        elastic_lifecycle=SimpleNamespace(completed_step=3, broadcast=lambda _: next(decisions)),
        world=SimpleNamespace(is_master=False),
        receiver=SimpleNamespace(wait=lambda: events.append("receive")),
        multi_run_manager=SimpleNamespace(synchronize_state=lambda: events.append("sync")),
    )
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    assert data.DataLoader._wait_elastic(loader) is True
    assert loader.prepared_identity == {"step": 4}
    assert events == ["receive", "sync"]


def test_empty_batch_poll_does_not_hold_peers_waiting_for_data():
    from prime_rl.trainer.rl.packer import SinglePacker

    packer = SinglePacker.__new__(SinglePacker)
    packer._heartbeat = lambda: None
    packer.elastic_lifecycle = SimpleNamespace(stop_requested=lambda: False)
    packer.multi_run_manager = SimpleNamespace(discover_runs=lambda: None)
    packer.receiver = SimpleNamespace(receive=lambda: [])
    assert packer.pack(wait=False) is None


@pytest.fixture
def lifecycle(tmp_path):
    lifecycle = TrainerLifecycle(
        TrainerContext(
            {
                "run_uid": "run",
                "attempt_uid": "attempt",
                "term": 1,
                "generation": 0,
                "restored_step": 0,
                "scratch_dir": str(tmp_path / "trainer"),
                "canonical_dir": str(tmp_path / "canonical"),
            }
        ),
        rank=0,
        world_size=1,
    )
    lifecycle.broadcast = lambda value: value  # One writer, no distributed group required for CPU export.
    return lifecycle


def test_adapter_zero_publication_preserves_initialized_parameters_and_update_cursors(tmp_path, monkeypatch, lifecycle):
    monkeypatch.setattr(lora_base, "LORA_NUM_TOKENS", torch.zeros(1, dtype=torch.int32))
    monkeypatch.setattr(lora_base, "SCALING_FACTORS", torch.ones(1))
    model = torch.nn.Module()
    model.proj = MultiLoRALinear(torch.nn.Linear(8, 8), rank=2, n_adapters=1)
    model.config = SimpleNamespace(_name_or_path="pinned/base")
    for parameter in model.proj.base_layer.parameters():
        parameter.requires_grad_(False)
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    lora = LoRAConfig(rank=2, alpha=4)
    runs = MultiRunManager.__new__(MultiRunManager)
    runs._modules = [("proj", model.proj)]
    runs._adapter_state_dict_converter = None
    runs.output_dir = tmp_path / "trainer"
    runs.idx_2_id, runs.id_2_idx = {0: "run_default"}, {"run_default": 0}
    runs.ready_to_update = [True]
    runs.progress = {0: SimpleNamespace(step=1)}
    runs.config = {0: SimpleNamespace(model=SimpleNamespace(name="pinned/base", lora=lora))}
    runs.elastic_lifecycle = lifecycle
    monkeypatch.setattr(filesystem, "get_multi_run_manager", lambda: runs)
    monkeypatch.setattr(filesystem, "get_world", lambda: SimpleNamespace(is_master=True))
    writer = filesystem.FileSystemWeightBroadcast(
        runs.output_dir, FileSystemWeightBroadcastConfig(save_sharded=True), lora
    )
    writer.broadcast_weights(model, step=0)
    lifecycle.settle_publication()  # train.py settles the startup publication before READY
    ref = read_json(tmp_path / "canonical/policy-publications/step_0.json")
    manifest = read_json(ref["manifest_path"])
    verify_artifact_manifest(ref["path"], manifest)
    saved = load_file(str(tmp_path / "trainer/run_default/broadcasts/step_0/adapter_model.safetensors"))
    torch.testing.assert_close(saved["proj.lora_A.weight"], initial["proj.lora_A.0"], atol=0, rtol=0)
    torch.testing.assert_close(saved["proj.lora_B.weight"], initial["proj.lora_B.0"], atol=0, rtol=0)
    assert (ref["step"], ref["kind"], ref["base_model"]) == (0, "lora", "pinned/base")
    assert (lifecycle.completed_step, runs.progress[0].step, runs.ready_to_update) == (0, 1, [False])
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, initial[name], atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["elastic", "replaced", "hash-error", "fixed"])
def test_sharded_serving_publication(tmp_path, monkeypatch, lifecycle, mode):
    from huggingface_hub import split_torch_state_dict_into_shards
    from transformers import core_model_loading

    from prime_rl.trainer import weights
    from prime_rl.utils.elastic_execution import storage
    from prime_rl.utils.elastic_execution import trainer as elastic_trainer

    # Exercise the stock shard writer and real publisher with a one-process gathered CPU state.
    runs = SimpleNamespace(
        elastic_lifecycle=None if mode == "fixed" else lifecycle,
        ready_to_update_idxs=[0],
        ready_to_update=[True],
        config={0: SimpleNamespace(model=SimpleNamespace(name="test"))},
        progress={0: SimpleNamespace(step=2)},
        get_run_dir=lambda _: tmp_path,
        idx_2_id={0: "run"},
        get_orchestrator_config=lambda _: True,
    )
    monkeypatch.setattr(filesystem, "get_multi_run_manager", lambda: runs)
    monkeypatch.setattr(filesystem, "get_world", lambda: SimpleNamespace(is_master=True))
    tensors = {
        "scalar": torch.tensor(1.25),
        "empty": torch.empty(0),
        "single": torch.arange(8, dtype=torch.bfloat16)[3:4:2],
        "ints": torch.arange(6, dtype=torch.int32),
        "floats": torch.arange(12, dtype=torch.bfloat16),
        "complex": torch.tensor([1 + 2j] * 8),
        "tail": torch.arange(8),
    }
    monkeypatch.setattr(filesystem, "gather_weights_on_master", lambda *a, **kw: tensors.copy())
    monkeypatch.setattr(core_model_loading, "revert_weight_conversion", lambda _, state: state)
    monkeypatch.setattr(
        weights,
        "split_torch_state_dict_into_shards",
        lambda state, **kw: split_torch_state_dict_into_shards(state, max_shard_size=32, **kw),
    )
    producer_reads = []
    digest = storage.artifact_digest

    def counted(root, name):
        producer_reads.append(name)
        return digest(root, name)

    monkeypatch.setattr(storage, "artifact_digest", counted)
    inventory = storage.weight_manifest
    recorded = set()

    def inspect_before_commit(root, files, **kwargs):
        recorded.update(kwargs["written_shards"])
        if mode == "replaced":
            path = root / next(iter(kwargs["written_shards"]))
            replacement = root / "replacement"
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
        return inventory(root, files, **kwargs)

    monkeypatch.setattr(elastic_trainer, "weight_manifest", inspect_before_commit)

    writer = filesystem.FileSystemWeightBroadcast(tmp_path, FileSystemWeightBroadcastConfig(save_sharded=True))
    export = tmp_path / "broadcasts/step_1"
    ref_path = tmp_path / "canonical/policy-publications/step_1.json"
    if mode == "hash-error":
        from prime_rl.trainer.rl.broadcast import shards

        third_write = Event()
        save_file = weights.save_file

        def slow_failure(*_):
            assert third_write.wait(5), "Writer blocked on a busy digest before the third shard"
            raise OSError("source digest failed")

        def write_shard(data, path, **kwargs):
            if "00003-of-" in path.name:
                third_write.set()
            save_file(data, path, **kwargs)

        monkeypatch.setattr(shards, "_digest_shard", slow_failure)
        monkeypatch.setattr(weights, "save_file", write_shard)
        with pytest.raises(RuntimeError, match="source digest failed"):
            writer.broadcast_weights(torch.nn.Module(), step=1)
        assert not (export / "STABLE").exists() and not ref_path.exists()
        return

    writer.broadcast_weights(torch.nn.Module(), step=1)
    if mode == "fixed":
        assert (export / "STABLE").read_bytes() == b""
        assert producer_reads == []
        return
    if mode == "replaced":
        with pytest.raises(ValueError, match="changed before publication"):
            lifecycle.join_publication()
        assert not (export / "STABLE").exists() and not ref_path.exists()
        return
    # Training may mutate the source immediately after broadcast returns.
    for tensor in tensors.values():
        tensor.zero_()
    lifecycle.join_publication()
    ref = read_json(ref_path)
    manifest = read_json(ref["manifest_path"])
    files = sorted(p.name for p in export.iterdir() if p.name != "STABLE")
    shards = sorted(export.glob("*.safetensors"))
    assert len(shards) >= 3
    assert shards[0].name in recorded and shards[-1].name not in recorded
    assert read_json(export / "model.safetensors.index.json")["weight_map"]["complex"] in producer_reads
    assert set(producer_reads) == set(files) - recorded
    assert manifest == storage.artifact_manifest(export, files, identity=manifest["identity"])
    with shards[0].open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="hash mismatch"):
        storage.verify_weight_manifest(Path(ref["path"]), manifest)
