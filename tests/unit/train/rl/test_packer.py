import math
from pathlib import Path
from types import SimpleNamespace
from typing import Generator

import pytest
import tomli_w
import torch
import torch.distributed as dist

import prime_rl.trainer.runs as runs
from prime_rl.configs.shared import FileSystemTransportConfig
from prime_rl.configs.trainer import FakeDataLoaderConfig
from prime_rl.trainer.rl.data import FakeDataLoader
from prime_rl.trainer.rl.packer import MultiPacker
from prime_rl.trainer.runs import setup_multi_run_manager
from prime_rl.trainer.utils import build_bin_cost
from prime_rl.trainer.world import reset_world
from prime_rl.transport.types import TrainingSample


@pytest.fixture(autouse=True, scope="module")
def init_process_group() -> Generator[None, None, None]:
    dist.init_process_group(backend="gloo", init_method="tcp://localhost:12356", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def create_run_with_config(output_dir: Path, run_name: str) -> Path:
    run_dir = output_dir / run_name
    run_dir.mkdir()
    control_dir = run_dir / "control"
    control_dir.mkdir()
    config = {
        "model": {"name": "test-model"},
        "batch_size": 2,
        "group_size": 1,
        "env": [{"name": "test-env", "env": {"taskset": {"id": "reverse-text"}, "agent": {"harness": {"id": "null"}}}}],
        "sampling": {"temperature": 1.0},
        # test-model isn't in MODEL_RENDERER_MAP; use the explicit default renderer.
        "renderer": {"name": "default"},
    }
    with open(control_dir / "orch.toml", "wb") as f:
        tomli_w.dump(config, f)
    return run_dir


def make_training_sample() -> TrainingSample:
    return TrainingSample(
        token_ids=[1, 2],
        mask=[False, True],
        logprobs=[0.0, -0.1],
        temperatures=[1.0, 1.0],
        advantages=[0.0, 1.0],
        env_name="test-env",
    )


def test_packer_progress_updates_once_per_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reset_world()
    runs._MULTI_RUN_MANAGER = None
    manager = setup_multi_run_manager(output_dir=tmp_path, max_runs=1, device=torch.device("cpu"))

    create_run_with_config(tmp_path, "run_test123")
    manager.discover_runs()
    run_idx = manager.id_2_idx["run_test123"]

    class DummyReceiver:
        def receive(self):
            return []

        def reset_run(self, idx: int) -> None:
            pass

    class DummySender:
        def __init__(self):
            self.sent = []

        def send(self, micro_batch_grid):
            self.sent.append(micro_batch_grid)

    sender_holder: dict[str, DummySender] = {}

    def fake_receiver(_config):
        return DummyReceiver()

    def fake_sender(_output_dir, _data_world_size, _current_step, _config):
        sender = DummySender()
        sender_holder["sender"] = sender
        return sender

    monkeypatch.setattr("prime_rl.trainer.rl.packer.setup_training_batch_receiver", fake_receiver)
    monkeypatch.setattr("prime_rl.trainer.rl.packer.setup_micro_batch_sender", fake_sender)

    packer = MultiPacker(
        dp_world_size=1,
        seq_len=4,
        pad_to_multiple_of=1,
        config=FileSystemTransportConfig(),
        bin_cost=build_bin_cost(None),
        start_step=0,
    )

    # Steps are 1-indexed: a fresh run starts at step 1, so the first batch's samples carry step 1.
    packer.buffers[run_idx].append((make_training_sample(), 1))
    packer.buffers[run_idx].append((make_training_sample(), 1))

    packer.pack()

    progress = manager.progress[run_idx]
    assert progress.total_samples == 2
    assert progress.total_tokens == 4
    assert progress.step == 2

    sender = sender_holder["sender"]
    assert len(sender.sent) == 1
    assert len(sender.sent[0][0]) == 1
    micro_batch = sender.sent[0][0][0]
    assert micro_batch.run_id == "run_test123"
    assert micro_batch.run_step == 1


@pytest.mark.parametrize("pack_sequences", [False, True])
def test_ema_fake_records_and_resume(pack_sequences, monkeypatch):
    monkeypatch.setattr("prime_rl.trainer.rl.data.get_world", lambda: SimpleNamespace(world_size=4, rank=2))
    monkeypatch.setattr("prime_rl.trainer.rl.data.get_multi_run_manager", lambda: SimpleNamespace(max_runs=1))
    config = FakeDataLoaderConfig(generate_samples=True)
    kwargs = dict(seq_len=7, dp_world_size=4, pack_sequences=pack_sequences, vocab_size=5)
    loader = FakeDataLoader(config, **kwargs)
    (first,) = loader.get_batch()
    assert first["input_ids"].max() < 5
    assert torch.equal(first["loss_mask"], first["position_ids"] != 0)
    assert first["loss_mask"].any()
    assert len(first["sequence_lengths"]) == (4 if pack_sequences else 1)
    torch.testing.assert_close(first["inference_logprobs"], torch.full((1, 7), -math.log(5)))
    (second,) = loader.get_batch()
    (resumed,) = FakeDataLoader(config, **kwargs, completed_steps=1).get_batch()
    for key in ("input_ids", "advantages", "loss_mask"):
        assert torch.equal(resumed[key], second[key])
    with pytest.raises(ValueError, match="divisible"):
        FakeDataLoader(FakeDataLoaderConfig(batch_size=3), **kwargs)
    with pytest.raises(ValueError, match="at least two tokens"):
        FakeDataLoader(config, **{**kwargs, "seq_len": 1})
