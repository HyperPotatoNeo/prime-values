from collections import defaultdict
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torchtitan.distributed.utils import clip_grad_norm_ as torchtitan_clip_grad_norm_

if TYPE_CHECKING:
    from prime_rl.configs.trainer import EPCommBackend
    from prime_rl.trainer.parallel_dims import ParallelDims


@torch.no_grad()
def clip_grad_norm_(
    parameters: Iterable[nn.Parameter],
    max_norm: float,
    *,
    parallel_dims: "ParallelDims",
    ep_comm_backend: "EPCommBackend",
) -> Tensor:
    """Clip synchronized gradients and return the global L2 norm before clipping."""
    if ep_comm_backend != "deepep" or not parallel_dims.ep_enabled:
        return torchtitan_clip_grad_norm_(parameters, max_norm, ep_enabled=parallel_dims.ep_enabled)
    if parallel_dims.pp != 1:
        raise ValueError("DeepEP gradient clipping requires pipeline parallelism degree 1")
    if dist.get_world_size() != parallel_dims.world_size:
        raise ValueError("DeepEP gradient clipping requires the default process group to match the trainer world size")

    # The trainer uses FSDP for every trainable parameter. A submesh of the
    # trainer mesh repeats across the omitted axes. Count each shard only once.
    world_size = parallel_dims.world_size
    norm_groups: dict[tuple[torch.device, torch.dtype, int], list[Tensor]] = defaultdict(list)
    has_invalid_layout = False
    for parameter in parameters:
        grad = parameter.grad
        if not parameter.requires_grad or grad is None:
            continue
        if not isinstance(grad, DTensor):
            has_invalid_layout = True
            continue
        mesh = grad.device_mesh
        if (
            mesh._get_root_mesh().size() != world_size
            or mesh.get_coordinate() is None
            or any(placement.is_partial() for placement in grad.placements)
        ):
            has_invalid_layout = True
            continue
        local = grad.to_local()
        if local.numel():
            copies = world_size // mesh.size()
            for axis, placement in enumerate(grad.placements):
                if placement.is_replicate():
                    copies *= mesh.size(axis)
            norm_groups[local.device, local.dtype, copies].append(local)

    # Use the training device for the collective even if FSDP offloads the
    # gradient shards to CPU. Only scalars cross devices.
    device = torch.device(parallel_dims.device_type)
    local_squares: dict[torch.device, list[Tensor]] = defaultdict(list)
    for (grad_device, dtype, copies), group in norm_groups.items():
        squares = torch._foreach_powsum(group, 2, dtype=torch.promote_types(dtype, torch.float32))
        local_squares[grad_device].append(torch.stack(squares).sum() / copies)
    totals = torch.zeros(2, dtype=torch.float32, device=device)
    total_square, invalid_count = totals.unbind()
    for values in local_squares.values():
        total_square.add_(torch.stack(values).sum().to(device))
    if has_invalid_layout:
        invalid_count.fill_(1)
    # Every rank participates, including ranks with empty or malformed shards.
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    layout_error = "Gradient clipping requires fully reduced DTensor gradients on the trainer mesh"
    if total_square.is_cuda:
        # Keep this fail-stop check on the device for the normal training path.
        torch._assert_async(invalid_count == 0, layout_error)
    elif invalid_count.item():
        raise ValueError(layout_error)
    total_norm = total_square.sqrt()
    coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    coefficients = {grad_device: coefficient.to(grad_device) for grad_device in local_squares}
    for (grad_device, _, _), group in norm_groups.items():
        torch._foreach_mul_(group, coefficients[grad_device])
    return total_norm
