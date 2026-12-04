"""Expose a dedicated reference through the ordinary EMA checkpoint schema.

Only the checkpoint payload crosses back to the trainer. CPU DTensors describe
the same global shards as the policy, so ordinary DCP can reshard them on load.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from prime_rl.trainer.rl.ema_transport import DedicatedEMAClient


def _empty_shard(tensor: torch.Tensor, device: str, mesh=None):
    if not isinstance(tensor, DTensor):
        return torch.empty_like(tensor, device=device)
    local = torch.empty_like(tensor.to_local(), device=device)
    return DTensor.from_local(
        local,
        mesh if mesh is not None else tensor.device_mesh,
        tensor.placements,
        run_check=False,
        shape=tensor.shape,
        stride=tensor.stride(),
    )


def _model_metadata(policy):
    meshes = {}
    result = {}
    for name, tensor in get_model_state_dict(policy).items():
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            raise ValueError(f"Dedicated EMA requires strided checkpoint tensors: {name}")
        mesh = None
        if isinstance(tensor, DTensor):
            source = tensor.device_mesh
            if source not in meshes:
                # DCP needs rank coordinates and placements only. No auxiliary
                # trainer collective or GPU allocation is needed for host staging.
                meshes[source] = (
                    source
                    if source.device_type == "cpu"
                    else DeviceMesh("cpu", source.mesh, mesh_dim_names=source.mesh_dim_names, _init_backend=False)
                )
            mesh = meshes[source]
        result[name] = _empty_shard(tensor, "meta", mesh)
    return result


class DedicatedEMAReference(DedicatedEMAClient):
    def __init__(self, policy, decay: float, *, timeout_seconds: int, restoring_from_checkpoint: bool = False):
        self._metadata = _model_metadata(policy)
        super().__init__(
            policy,
            decay,
            timeout_seconds=timeout_seconds,
            restoring_from_checkpoint=restoring_from_checkpoint,
        )

    def checkpoint_load_template(self):
        return {
            "model": {name: _empty_shard(tensor, "cpu") for name, tensor in self._metadata.items()},
            "updates": self.updates,
            "last_publication": self.last_publication,
            "decay": self.decay,
        }

    def state_dict(self) -> dict[str, Any]:
        self._require_loaded()
        state = self.checkpoint_load_template()
        self.download_state(state["model"])
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.upload_state(
            state["model"], updates=state["updates"], last_publication=state["last_publication"], decay=state["decay"]
        )
