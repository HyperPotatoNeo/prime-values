"""Sharded moving average of the policy in serving precision, checkpointed with the trainer."""

from functools import partial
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
    elif dest.dtype in (torch.float16, torch.bfloat16):
        # The lerp kernel interpolates in FP32 and rounds once on storage. Two
        # low-precision in-place operations round the decayed reference twice.
        dest.lerp_(value, 1 - decay)
    else:
        dest.mul_(decay).add_(value, alpha=1 - decay)


def check_checkpoint_step(step: int, last_publication: int) -> None:
    if type(step) is not int or step < max(0, last_publication):
        raise ValueError("EMA reference is newer than the restored training step")


def configure_reference_scoring(model, config, dims):
    """Bind the frozen model's own CP group and attention kernels once at startup."""
    if not dims.cp_enabled:
        return score_reference
    from prime_rl.utils.cp import configure_context_parallel

    packed_ulysses = configure_context_parallel(model, config, dims)
    return partial(
        score_reference,
        cp_group=dims.world_mesh["cp"].get_group(),
        cp_style=config.cp_style,
        packed_ulysses=packed_ulysses,
    )


@torch.no_grad()
def score_reference(
    model,
    input_ids,
    position_ids,
    *,
    labels,
    temperature,
    packing_metadata,
    prediction_rows,
    cp_group=None,
    cp_style="ring",
    packed_ulysses=False,
    shift=True,
):
    """Score a complete policy record and shift once, including predictions across CP shard boundaries."""
    if cp_group is not None and (input_ids.ndim != 2 or input_ids.shape[0] != 1):
        raise ValueError("Context-parallel EMA scoring requires one packed [1, tokens] record per data rank")

    from prime_rl.trainer.model import forward, model_supports_packed_sequence_metadata
    from prime_rl.trainer.models.layers.lm_head import restrict_lm_head_rows
    from prime_rl.trainer.rl.loss import complete_token_scores, shift_tensor_right

    tokens = input_ids.shape[1]
    packed_cp = None
    if cp_group is not None:
        from prime_rl.utils.cp import gather_for_cp_wo_grad, prepare_packed_cp, setup_cp_params, shard_for_cp
        from prime_rl.utils.sequence import prepare_packed_sequence_metadata

        size, rank = cp_group.size(), cp_group.rank()
        padding = -tokens % size
        if padding:
            # A dedicated scorer can have a different CP degree. Append a causal suffix
            # to the last record and discard its scores before returning to the trainer.
            from torch.nn.functional import pad

            input_ids = pad(input_ids, (0, padding))
            labels = pad(labels, (0, padding))
            temperature = pad(temperature, (0, padding), value=1)
            # Keep the effective maximum position unchanged for dynamic RoPE models.
            suffix = position_ids[:, -1:].expand(-1, padding)
            position_ids = torch.cat((position_ids, suffix), dim=1)
            if packing_metadata is not None:
                lengths = list(packing_metadata.lengths)
                lengths[-1] += padding
                packing_metadata = prepare_packed_sequence_metadata(
                    lengths, total_tokens=tokens + padding, device=input_ids.device
                )
        if packed_ulysses:
            packed_cp = prepare_packed_cp(model, packing_metadata, cp_group)
        input_ids, position_ids = setup_cp_params(
            input_ids, position_ids, rank, size, cp_group, cp_style, packed_cp or packing_metadata
        )
        labels = shard_for_cp(labels, rank, size)
        temperature = shard_for_cp(temperature, rank, size)
        if prediction_rows is not None:
            start = rank * input_ids.shape[1]
            local = prediction_rows - start
            prediction_rows = local[(local >= 0) & (local < input_ids.shape[1])]
        if packing_metadata is not None and packed_cp is None and model_supports_packed_sequence_metadata(model):
            packing_metadata = packing_metadata.for_cp(rank, size)
    if packed_cp is not None or not model_supports_packed_sequence_metadata(model):
        packing_metadata = None
    with restrict_lm_head_rows(model, prediction_rows):
        output = forward(
            model,
            input_ids,
            position_ids,
            labels=labels,
            temperature=temperature,
            packing_metadata=packing_metadata,
            packed_cp=packed_cp,
        )
    complete_token_scores(output, labels, temperature, with_entropy=False)
    scores = output["logprobs"]
    if cp_group is not None:
        scores = gather_for_cp_wo_grad(scores, size, cp_group)[:, :tokens]
    return shift_tensor_right(scores) if shift else scores


class EMAReference:
    state_schema_version = 1

    def __init__(self, reference: nn.Module, policy: nn.Module, decay: float, *, initialize_from_policy=True):
        self.model = reference
        self.score_fn = score_reference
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
        if initialize_from_policy:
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

    def score(
        self, input_ids, position_ids, *, labels, temperature, packing_metadata, prediction_rows, expected_version
    ):
        if expected_version != self.reference_version:
            raise ValueError("EMA scores must use the reference from the preceding optimizer step")
        return self.score_fn(
            self.model,
            input_ids,
            position_ids,
            labels=labels,
            temperature=temperature,
            packing_metadata=packing_metadata,
            prediction_rows=prediction_rows,
        )

    def begin_score(self, *args, **kwargs):
        # Colocated attention uses this process's CP state. Finish its forward
        # before the policy configures attention for the same record.
        scores = self.score(*args, **kwargs)
        return lambda: scores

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
