"""Sharded moving average of the policy in serving precision, checkpointed with the trainer."""

from typing import Any

import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import _get_fqns, get_model_state_dict, set_model_state_dict
from torch.distributed.fsdp import FSDPModule

from prime_rl.trainer.serving_weights import serving_dtype


def freeze_reference(model: nn.Module) -> None:
    model.requires_grad_(False)
    model.eval()
    if isinstance(model, FSDPModule):
        # Reference forwards have no backward pass to restore sharded parameters.
        model.set_reshard_after_forward(True, recurse=True)


def copy_or_average_(dest, published, decay: float) -> None:
    value = published.to(device=dest.device, dtype=dest.dtype)
    if decay == 0:
        dest.copy_(value)
    else:
        dest.mul_(decay).add_(value, alpha=1 - decay)


def check_checkpoint_step(step: int, last_publication: int) -> None:
    if type(step) is not int or step < max(0, last_publication):
        raise ValueError("EMA reference is newer than the restored training step")


@torch.no_grad()
def score_reference(model, input_ids, position_ids, *, labels, temperature, packing_metadata):
    from prime_rl.trainer.model import forward
    from prime_rl.trainer.rl.loss import complete_token_scores, shift_tensor_right

    output = forward(
        model, input_ids, position_ids, labels=labels, temperature=temperature, packing_metadata=packing_metadata
    )
    complete_token_scores(output, labels, temperature, with_entropy=False)
    return shift_tensor_right(output["logprobs"])


class EMAReference:
    def __init__(self, reference: nn.Module, policy: nn.Module, decay: float):
        self.model = reference
        self.decay = decay
        self.updates = 0
        self.last_publication = -1
        self.reference_version = 0
        freeze_reference(self.model)
        # Resolve canonical names once. Serving can keep individual parameters (such as
        # Qwen3.5's Gated DeltaNet A_log) in FP32 while the rest are published in BF16.
        self._publication_dtypes = {}
        for name, _ in policy.named_parameters():
            (canonical_name,) = _get_fqns(policy, name)
            self._publication_dtypes[name] = serving_dtype(policy, canonical_name, torch.bfloat16)
        self._copy(policy, 0.0)

    @torch.no_grad()
    def _copy(self, policy: nn.Module, decay: float) -> None:
        target = dict(self.model.named_parameters())
        source = dict(policy.named_parameters())
        if target.keys() != source.keys():
            raise ValueError("EMA reference parameter topology differs from policy")
        for name, dest in target.items():
            copy_or_average_(dest, source[name].detach().to(self._publication_dtypes[name]), decay)
        buffers = dict(policy.named_buffers())
        for name, dest in self.model.named_buffers():
            dest.copy_(buffers[name])

    def update(self, policy: nn.Module, publication: int) -> None:
        if publication <= self.last_publication:
            raise ValueError("EMA publications must be strictly increasing")
        self._copy(policy, self.decay)
        self.updates += 1
        self.last_publication = publication
        self.reference_version = publication

    def bind_checkpoint_step(self, step: int) -> None:
        # Older trainers only updated EMA when they published weights. The
        # saved reference is authoritative at the cut even if its last update
        # came earlier. Preserve its actual weights and historical counters.
        check_checkpoint_step(step, self.last_publication)
        self.reference_version = step

    def score(self, input_ids, position_ids, *, labels, temperature, packing_metadata, expected_version):
        if expected_version != self.reference_version:
            raise ValueError("EMA scores must use the reference from the preceding optimizer step")
        return score_reference(
            self.model,
            input_ids,
            position_ids,
            labels=labels,
            temperature=temperature,
            packing_metadata=packing_metadata,
        )

    def close(self) -> None:
        """The trainer owns the lifetime of its local model."""

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": get_model_state_dict(self.model),
            "updates": self.updates,
            "last_publication": self.last_publication,
            "decay": self.decay,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["decay"] != self.decay:
            raise ValueError("EMA decay cannot change silently on resume")
        set_model_state_dict(self.model, state["model"])
        self.updates = state["updates"]
        self.last_publication = state["last_publication"]
        self.reference_version = max(0, self.last_publication)


def setup_ema_reference(config, policy, reference_factory, *, restoring_from_checkpoint):
    from prime_rl.configs.trainer import ResidentEMAKLOwner

    spec = config.loss.resident_reference() if isinstance(config.loss, ResidentEMAKLOwner) else None
    if spec is None:
        return None
    if config.dedicated_ema:
        from prime_rl.trainer.rl.ema_checkpoint import DedicatedEMAReference

        return DedicatedEMAReference(
            policy,
            spec.decay,
            timeout_seconds=config.dist_timeout_seconds,
            restoring_from_checkpoint=restoring_from_checkpoint,
        )
    return EMAReference(reference_factory(), policy, spec.decay)
