from types import SimpleNamespace

import pytest
import torch

from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import FakeDataLoaderConfig
from prime_rl.trainer.rl import data


def test_synthetic_step_preserves_geometry_vocabulary_masks_and_resume(monkeypatch):
    monkeypatch.setattr(data, "get_world", lambda: SimpleNamespace(world_size=8, rank=3))
    monkeypatch.setattr(data, "get_multi_run_manager", lambda: SimpleNamespace(max_runs=1))

    def loader(pack, **kwargs):
        return data.FakeDataLoader(
            FakeDataLoaderConfig(generate_samples=True, **kwargs),
            7,
            4,
            vocab_size=5,
            pack_sequences=pack,
            completed_steps=12,
        )

    for pack in (False, True):
        batch = loader(pack).get_batch()
        assert len(batch) == 1
        row = batch[0]
        assert row["input_ids"].max() < 5 and row["input_ids"].shape == (1, 7)
        assert bool(row["loss_mask"].any()) and torch.equal(row["loss_mask"], row["position_ids"] != 0)
        assert (len(row["sequence_lengths"]) > 1) == pack
        assert torch.equal(row["input_ids"], loader(pack).get_batch()[0]["input_ids"])
        torch.testing.assert_close(row["inference_logprobs"].exp(), torch.full((1, 7), 0.2))
    with pytest.raises(ValueError, match="divisible"):
        loader(True, batch_size=6)


def test_top_level_bench_global_rows_respect_user_batch_and_data_ranks(monkeypatch):
    monkeypatch.setattr(data, "get_multi_run_manager", lambda: SimpleNamespace(max_runs=1))

    def resolve(deployment, orch_batch=None, fake_batch=None, cp=1):
        orch = {"train": {"env": []}}
        if orch_batch is not None:
            orch["batch_size"] = orch_batch
        return RLConfig(
            trainer={"data": {"fake": {"batch_size": fake_batch}}, "model": {"cp": cp}},
            orchestrator=orch,
            inference={} if deployment["type"] == "single_node" else None,
            deployment=deployment,
            bench=True,
            slurm={} if deployment["type"] == "multi_node" else None,
        )

    single = {"type": "single_node", "num_train_gpus": 7, "num_infer_gpus": 1}
    trainer_only = {"type": "multi_node", "num_train_nodes": 2, "gpus_per_node": 7, "num_infer_nodes": 0}
    for config, world_size, expected in [
        (resolve(single), 7, 126),
        (resolve(single, orch_batch=112), 7, 112),
        (resolve(single, orch_batch=128, fake_batch=14), 7, 14),
        (resolve(trainer_only, cp=2), 14, 126),
    ]:
        monkeypatch.setattr(data, "get_world", lambda: SimpleNamespace(world_size=world_size, rank=0))
        for cfg in (config, RLConfig.model_validate_json(config.model_dump_json())):
            loader = data.FakeDataLoader(cfg.trainer.data.fake, 8, 7, vocab_size=8, pack_sequences=False)
            assert loader.num_micro_batches * 7 == expected
    with pytest.raises(ValueError, match="divisible by data-parallel size 7"):
        resolve(single, orch_batch=128)
    with pytest.raises(ValueError, match="divisible by data-parallel size 7"):
        resolve(single, fake_batch=128)
