from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor

from prime_rl.trainer.distributed.grad_norm import clip_grad_norm_
from prime_rl.trainer.parallel_dims import ParallelDims

WORLD_SIZE = 4
LAYOUT_ERROR_MATCH = "fully reduced DTensor gradients on the trainer mesh"


def _make_dtensor_param(
    full_grad: torch.Tensor | None,
    mesh,
    placements: list,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = True,
) -> nn.Parameter:
    if full_grad is not None:
        shape, dtype = tuple(full_grad.shape), full_grad.dtype
    assert shape is not None
    param = nn.Parameter(
        distribute_tensor(torch.zeros(shape, dtype=dtype), mesh, placements),
        requires_grad=requires_grad,
    )
    if full_grad is not None:
        param.grad = distribute_tensor(full_grad, mesh, placements)
    return param


def _local_grad(param: nn.Parameter) -> torch.Tensor:
    grad = param.grad
    assert isinstance(grad, DTensor)
    return grad.to_local()


def _check_mixed_layouts(dims: ParallelDims) -> None:
    world_mesh = dims.world_mesh
    hsdp_mesh = dims.get_mesh("hsdp")
    ep_mesh = world_mesh["dp_shard_in_ep"]

    specs = [
        # Dense HSDP (bf16 and fp32), expert 3D HSDP+EP, submesh EP, and explicit Replicate DTensors.
        (torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16), hsdp_mesh, [Replicate(), Shard(0)]),
        (torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float32), hsdp_mesh, [Replicate(), Shard(0)]),
        (torch.arange(1, 9, dtype=torch.bfloat16).reshape(2, 2, 2), world_mesh, [Replicate(), Shard(1), Shard(0)]),
        (torch.tensor([[3.0, 4.0], [0.0, 5.0]], dtype=torch.float32), ep_mesh, [Shard(0)]),
        (
            torch.tensor([[1.0, 3.0], [2.0, 2.0]], dtype=torch.bfloat16),
            world_mesh,
            [Replicate(), Replicate(), Replicate()],
        ),
        (torch.tensor([3.0, 4.0], dtype=torch.float32), hsdp_mesh, [Replicate(), Replicate()]),
    ]
    active_params = [_make_dtensor_param(grad, mesh, placements) for grad, mesh, placements in specs]

    frozen_param = _make_dtensor_param(torch.full((2, 2), 9.0), hsdp_mesh, [Replicate(), Shard(0)], requires_grad=False)
    none_param = _make_dtensor_param(None, hsdp_mesh, [Replicate(), Shard(0)], shape=(2, 2))

    orig_locals = [_local_grad(p).clone() for p in active_params]
    frozen_orig = _local_grad(frozen_param).clone()

    active_full_grads = [grad for grad, _, _ in specs]
    expected_norm = torch.stack([g.float().pow(2).sum() for g in active_full_grads]).sum().sqrt()
    max_norm = 5.0
    expected_coeff = (max_norm / (expected_norm + 1e-6)).clamp(max=1.0)

    got_norm = clip_grad_norm_(
        [*active_params, frozen_param, none_param],
        max_norm=max_norm,
        parallel_dims=dims,
        ep_comm_backend="deepep",
    )
    torch.testing.assert_close(got_norm, expected_norm, rtol=1e-5, atol=1e-5)
    for param, orig in zip(active_params, orig_locals):
        expected = (orig.float() * expected_coeff).to(orig.dtype)
        tol = {"rtol": 1e-2, "atol": 1e-3} if orig.dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-6}
        torch.testing.assert_close(_local_grad(param), expected, **tol)
    assert torch.equal(_local_grad(frozen_param), frozen_orig)
    assert none_param.grad is None


def _check_empty_and_invalid(rank: int, dims: ParallelDims) -> None:
    world_mesh = dims.world_mesh
    hsdp_mesh = dims.get_mesh("hsdp")

    # No gradients on any rank.
    none_param = _make_dtensor_param(None, hsdp_mesh, [Replicate(), Shard(0)], shape=(2, 2))
    assert clip_grad_norm_([none_param], max_norm=1.0, parallel_dims=dims, ep_comm_backend="deepep").item() == 0.0
    assert clip_grad_norm_([], max_norm=1.0, parallel_dims=dims, ep_comm_backend="deepep").item() == 0.0

    # Local empty shard on half the ranks (dim 0 size 1 across shard size 2) with a replicated DTensor peer.
    empty_shard_param = _make_dtensor_param(torch.full((1, 4), 3.0), hsdp_mesh, [Replicate(), Shard(0)])
    assert (_local_grad(empty_shard_param).numel() == 0) == (hsdp_mesh.get_local_rank(1) == 1)
    peer_param = _make_dtensor_param(torch.tensor([8.0]), hsdp_mesh, [Replicate(), Replicate()])

    got_norm = clip_grad_norm_(
        [empty_shard_param, peer_param], max_norm=5.0, parallel_dims=dims, ep_comm_backend="deepep"
    )
    expected_coeff = 5.0 / (10.0 + 1e-6)
    torch.testing.assert_close(got_norm, torch.tensor(10.0), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(_local_grad(peer_param), torch.tensor([8.0 * expected_coeff]), rtol=1e-5, atol=1e-5)
    local_shard = _local_grad(empty_shard_param)
    if local_shard.numel() > 0:
        torch.testing.assert_close(local_shard, torch.full((1, 4), 3.0 * expected_coeff), rtol=1e-5, atol=1e-5)

    # A plain Tensor grad only on rank 0 must fail coherently with ValueError on all ranks.
    if rank == 0:
        plain_param = nn.Parameter(torch.zeros(2, 2))
        plain_param.grad = torch.ones(2, 2)
    else:
        plain_param = nn.Parameter(DTensor.from_local(torch.zeros(2, 2), hsdp_mesh, [Replicate(), Replicate()]))
        plain_param.grad = DTensor.from_local(torch.ones(2, 2), hsdp_mesh, [Replicate(), Replicate()])
    with pytest.raises(ValueError, match=LAYOUT_ERROR_MATCH):
        clip_grad_norm_([plain_param], max_norm=1.0, parallel_dims=dims, ep_comm_backend="deepep")

    # One Partial DTensor only on rank 0 must fail coherently with ValueError on all ranks.
    placements = [Partial(), Replicate(), Replicate()] if rank == 0 else [Replicate(), Replicate(), Replicate()]
    partial_param = nn.Parameter(
        DTensor.from_local(torch.zeros(2, 2), world_mesh, [Replicate(), Replicate(), Replicate()])
    )
    partial_param.grad = DTensor.from_local(torch.ones(2, 2), world_mesh, placements)
    with pytest.raises(ValueError, match=LAYOUT_ERROR_MATCH):
        clip_grad_norm_([partial_param], max_norm=1.0, parallel_dims=dims, ep_comm_backend="deepep")


def _worker(rank: int, init_method: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=30),
    )
    try:
        dims = ParallelDims(dp_replicate=2, dp_shard=2, cp=1, pp=1, ep=2, world_size=WORLD_SIZE, mesh_device_type="cpu")
        _check_mixed_layouts(dims)
        _check_empty_and_invalid(rank, dims)
    finally:
        dist.destroy_process_group()


def test_deepep_clip_grad_norm_cpu(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=WORLD_SIZE, join=True)
