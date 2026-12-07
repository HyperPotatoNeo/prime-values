from pathlib import Path
from typing import Generator

import pytest
import tomli_w
import torch
import torch.distributed as dist

import prime_rl.trainer.runs as runs
from prime_rl.configs.shared import FileSystemTransportConfig
from prime_rl.trainer.rl.packer import setup_packer
from prime_rl.trainer.runs import setup_multi_run_manager
from prime_rl.trainer.utils import build_bin_cost
from prime_rl.trainer.world import reset_world
from prime_rl.transport.types import PackedAuditIdentity, TrainingBatch, TrainingSample


@pytest.fixture(autouse=True, scope="module")
def init_process_group() -> Generator[None, None, None]:
    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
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


@pytest.mark.parametrize("max_runs", [1, 2])
def test_packer_progress_updates_once_per_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_runs: int) -> None:
    reset_world()
    runs._MULTI_RUN_MANAGER = None
    manager = setup_multi_run_manager(output_dir=tmp_path, max_runs=max_runs, device=torch.device("cpu"))

    create_run_with_config(tmp_path, "run_test123")
    if max_runs > 1:
        create_run_with_config(tmp_path, "run_other")
    manager.discover_runs()
    # The multi-run case must exercise an adapter other than slot zero.
    run_idx = max_runs - 1
    run_id = manager.idx_2_id[run_idx]

    samples = [make_training_sample() for _ in range(3)]
    batch = TrainingBatch(examples=samples, run_idx=run_idx, step=1)
    if max_runs == 1:
        batch.audit_source, batch.audit_shipment = "source", "shipment"
    incoming = [batch]

    class DummyReceiver:
        def receive(self):
            return [incoming.pop()] if incoming else []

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

    packer = setup_packer(
        dp_world_size=2,
        seq_len=3,
        pack_max_tokens=4,
        pad_to_multiple_of=1,
        transport_config=FileSystemTransportConfig(),
        bin_cost=build_bin_cost(None),
        start_step=0,
    )

    # Steps are 1-indexed: a fresh run starts at step 1, so the first batch's samples carry step 1.
    packer.pack()

    progress = manager.progress[run_idx]
    if max_runs > 1:
        assert progress.total_samples == 3
        assert progress.total_tokens == 6
    assert progress.step == 2

    sender = sender_holder["sender"]
    # With the legacy 3-token cap these three 2-token samples need a fourth dummy slot.
    (grid,) = sender.sent
    assert [len(rank) for rank in grid] == [1, 1]
    assert sorted(rank[0].sequence_lengths for rank in grid) == [[2], [2, 2]]
    assert sorted(len(rank[0].input_ids) for rank in grid) == [2, 4]
    assert all(rank[0].run_id == run_id and rank[0].run_step == 1 for rank in grid)
    for (micro_batch,) in grid:
        if max_runs == 1:
            assert micro_batch.audit_identity == PackedAuditIdentity("source", "shipment")
        assert micro_batch.lora_num_tokens == [0] * run_idx + [len(micro_batch.input_ids)]
