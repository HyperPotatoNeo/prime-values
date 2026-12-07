"""Run with torchrun --standalone --nproc-per-node=4 tests/integration/hsdp_accumulation_probe.py."""

import os
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from prime_rl.trainer.parallel_dims import set_hsdp_microbatch_sync


def run(mesh, device, defer):
    torch.manual_seed(73)
    model = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 8)).to(device)
    for layer in (model[0], model[2], model):
        fully_shard(layer, mesh=mesh)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    steps = []
    for step, count in enumerate((4, 1, 3)):
        optimizer.zero_grad(set_to_none=True)
        for micro in range(count):
            rank = dist.get_rank()
            generator = torch.Generator().manual_seed(413 * rank + 17 * step + micro)
            inputs = torch.randn(3 + rank, 16, generator=generator).to(device)
            loss = model(inputs).square().mean()
            if rank == 1 and micro == count - 1:
                loss = loss * 0  # Final backward with no local loss contribution.
            if defer:
                set_hsdp_microbatch_sync(model, micro, count)
            with (
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as replica,
                patch.object(dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single) as shard,
            ):
                loss.backward()
            assert shard.call_count == 2
            assert replica.call_count == (2 if not defer or micro == count - 1 else 0)
        gradients = [p.grad.to_local().detach().clone() for p in model.parameters()]
        optimizer.step()
        steps.append((gradients, [p.to_local().detach().clone() for p in model.parameters()]))
    return steps


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        mesh = init_device_mesh(device.type, (2, 2), mesh_dim_names=("replica", "shard"))
        torch.testing.assert_close(run(mesh, device, True), run(mesh, device, False), rtol=1e-5, atol=2e-7)
    finally:
        dist.destroy_process_group()
