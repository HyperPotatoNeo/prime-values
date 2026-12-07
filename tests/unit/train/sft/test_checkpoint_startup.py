import os
import shutil
import time
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import save

from prime_rl.configs.sft import SFTConfig
from prime_rl.trainer.rl import fixed_checkpoint
from prime_rl.trainer.sft.checkpoint import distributed_sft_checkpoint, preflight_sft_destination


def _resume(rank, root, config):
    dist.init_process_group(
        "gloo", init_method=(root / "group").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=2)
    )
    scan = fixed_checkpoint._check_relocated_shard
    scans = 0

    def slow_scan(shard, ranges):
        nonlocal scans
        scans += 1
        assert rank == 0
        time.sleep(3)  # Longer than this group's collective timeout.
        scan(shard, ranges)

    try:
        with patch.object(fixed_checkpoint, "_check_relocated_shard", slow_scan):
            cut = config.output_dir / "checkpoints/step_4/trainer"
            assert distributed_sft_checkpoint(config) == (4, cut)
            if rank == 0:
                with next(cut.glob("*.distcp")).open("r+b") as stream:
                    stream.write(b"BAD!")
            # Reuse the same process group. The second selection needs a fresh ready signal.
            with pytest.raises(ValueError, match="relocated SFT shard"):
                distributed_sft_checkpoint(config)
            assert scans == (2 if rank == 0 else 0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_relocated_sft_resume_outlasts_training_timeout_and_propagates_source_change(tmp_path):
    original = tmp_path / "original/checkpoints/step_4/trainer"
    save(
        {
            "app": {
                "model": {"w": torch.ones(1)},
                "optimizers": {"x": 1},
                "scheduler": {"last_epoch": 4},
                "progress": {"step": 4},
            }
        },
        checkpoint_id=original,
        no_dist=True,
    )
    destination = tmp_path / "relocated"
    cut = destination / "checkpoints/step_4/trainer"
    shutil.copytree(original, cut, copy_function=shutil.copyfile)
    shard = next(cut.glob("*.distcp"))
    timestamp = (cut / ".metadata").stat().st_mtime_ns + 10_000_000
    os.utime(shard, ns=(timestamp, timestamp))
    config = SFTConfig(
        output_dir=destination, max_steps=10, dist_timeout_seconds=2, ckpt={"resume_step": 4, "skip_dataloader": True}
    )
    with patch.object(
        fixed_checkpoint, "_check_relocated_shard", side_effect=AssertionError("launcher scanned payload")
    ):
        preflight_sft_destination(config)
        config.ckpt.resume_from = tmp_path / "original"
        with pytest.raises(ValueError, match="overlap this fork"):
            preflight_sft_destination(config)
        config.ckpt.resume_from = None
        config.ckpt.resume_step = 3
        with pytest.raises(ValueError, match="overlap this restart"):
            preflight_sft_destination(config)
    config.ckpt.resume_step = 4
    torch.multiprocessing.spawn(_resume, (tmp_path, config), nprocs=2, join=True)
