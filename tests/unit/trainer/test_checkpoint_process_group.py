"""Exercise managed DCP planning with the normal CUDA/NCCL trainer world."""

import os
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _checkpoint_rank(rank, size, root):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    from prime_rl.configs.trainer import CheckpointConfig
    from prime_rl.trainer.ckpt import CheckpointManager
    from prime_rl.trainer.runs import Progress
    from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(size), LOCAL_WORLD_SIZE=str(size))
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=size,
        device_id=torch.device("cuda", rank),
        timeout=timedelta(seconds=120),
    )
    try:
        mesh = init_device_mesh("cuda", (size,))

        def create(value):
            model = torch.nn.Module()
            weight = distribute_tensor(value.cuda(), mesh, [Shard(0)])
            model.register_parameter("weight", torch.nn.Parameter(weight))
            return model, torch.optim.AdamW(model.parameters(), lr=0.03)

        def update(model, optimizer):
            model.weight.grad = torch.ones_like(model.weight)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        source, optimizer = create(torch.arange(size * 8, dtype=torch.float32))
        update(source, optimizer)
        target, restored = create(torch.zeros(size * 8))
        lifecycle = TrainerLifecycle(
            TrainerContext(
                dict(
                    run_uid="run",
                    attempt_uid="attempt",
                    term=1,
                    generation=0,
                    slot_uid="slot",
                    pod_uid="pod",
                    incarnation="trainer",
                    role="trainer",
                    restored_step=0,
                    control_dir=str(root / "control"),
                    canonical_dir=str(root / "canonical"),
                    scratch_dir=str(root / "scratch"),
                )
            ),
            rank=rank,
            world_size=size,
        )
        manager = CheckpointManager(root, CheckpointConfig())
        manager.elastic_lifecycle = lifecycle
        lifecycle.current_batch = {"step": 1}
        path = manager.get_ckpt_path(1)
        progress = Progress()
        original_gather = dist.gather_object
        backends = []

        def gather(obj, object_gather_list=None, dst=0, group=None, **kwargs):
            backends.append(dist.get_backend(group))
            return original_gather(obj, object_gather_list, dst=dst, group=group, **kwargs)

        with patch.object(dist, "gather_object", gather):
            manager.save(1, source, [optimizer], None, Progress(step=1))
            assert backends and set(backends) == {"gloo"}
            backends.clear()
            manager.load_from_path(path, target, [restored], None, progress)
            assert backends and set(backends) == {"gloo"}
        assert progress.step == 1 and dist.get_backend() == "nccl"
        torch.testing.assert_close(target.weight.to_local(), source.weight.to_local(), atol=0, rtol=0)
        for key in ("exp_avg", "exp_avg_sq"):
            actual = restored.state[target.weight][key]
            expected = optimizer.state[source.weight][key]
            assert actual.device.type == "cuda" and actual.placements == expected.placements
            torch.testing.assert_close(actual.to_local(), expected.to_local(), atol=0, rtol=0)
        assert restored.state[target.weight]["step"].item() == optimizer.state[source.weight]["step"].item()
        update(source, optimizer)
        update(target, restored)
        torch.testing.assert_close(target.weight.to_local(), source.weight.to_local(), atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_managed_checkpoint_cpu_plans_cuda_shards(tmp_path):
    mp.spawn(_checkpoint_rank, args=(2, tmp_path), nprocs=2)
