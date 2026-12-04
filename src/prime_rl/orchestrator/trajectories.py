"""Turn a v1 `Trace` (the env server's native, typed output) into training data.

The orchestrator holds a real `vf.Trace` (validated in `envs.py`), so everything here is
attribute access — no dicts. The trace is a message graph (`trace.nodes`); each `trace.branches`
entry (a root→leaf path) is first-class and carries its own flat token sequence
(`branch.token_ids` / `branch.sampled_mask` / `branch.logprobs`), so a branch yields one
training sample directly. Token-length readers (`completion_len`, `total_tokens`, `num_turns`)
live on `vf.Trace` itself.

Training is renderer-only across every mode (RL/OPD student, SFT teacher), so every node
always carries its physical tokens — no backfill needed. This native producer profile
admits text graphs; multimodal media reconstruction is an explicit migration prerequisite,
not an implicit text-only fallback.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import repeat

import numpy as np
import verifiers.v1 as vf

from prime_rl.orchestrator.provenance import MIN_POSITIVE_TEMPERATURE_KEY, node_policy_versions
from prime_rl.transport import TrainingSample
from prime_rl.transport.provenance import encode_policy_versions
from prime_rl.transport.types import EncodedTensor, RoutedExperts
from prime_rl.utils.logger import get_logger


@dataclass(frozen=True)
class TrainableSpan:
    """One contiguous run of uniquely trainable tokens in a materialized sample."""

    node_index: int
    sample_index: int
    node_start: int
    sample_start: int
    length: int


@dataclass(frozen=True)
class TrainingLayout:
    """Projection from trace nodes to their materialized branch samples.

    ``trainable_spans`` follows ``Trace.nodes`` creation order, which is model-call
    generation order for sequential harnesses.
    """

    sample_branch_indices: tuple[int, ...]
    sample_node_indices: tuple[tuple[int, ...], ...]
    trainable_spans: tuple[TrainableSpan, ...]


@dataclass(frozen=True)
class TrainingMaterialization:
    samples: list[TrainingSample]
    layout: TrainingLayout | None
    sampled_masks: tuple[tuple[bool, ...], ...]


@dataclass(frozen=True)
class _TrainableBranch:
    branch: vf.Branch
    node_indices: tuple[int, ...]
    mask: list[bool]


def _to_numpy(val) -> np.ndarray:
    """A renderer mm item value (torch tensor or numpy array) -> a contiguous numpy array."""
    if hasattr(val, "detach"):  # torch tensor
        val = val.detach().cpu().numpy()
    return np.ascontiguousarray(val)


def _encode_mm_kwargs(mm_items: dict[str, list[dict]]) -> dict[str, EncodedTensor] | None:
    """Concatenate the branch's per-image renderer items into the flat `mm_kwargs` the trainer
    forwards — one `EncodedTensor` per kwarg key (e.g. `pixel_values`, `image_grid_thw`), images
    cat'd along dim 0 in branch token order. Model-agnostic: the keys are whatever the processor
    emits. Returns None when there are no items."""
    bins: dict[str, list[np.ndarray]] = {}
    for items in mm_items.values():  # per modality
        for item in items:  # per image
            for key, val in item.items():
                bins.setdefault(key, []).append(_to_numpy(val))
    encoded: dict[str, EncodedTensor] = {}
    for key, arrs in bins.items():
        arr = np.concatenate(arrs, axis=0)
        encoded[key] = EncodedTensor(dtype=str(arr.dtype), shape=list(arr.shape), data=arr.tobytes())
    return encoded or None


def _encode_routed_experts(arr: np.ndarray | None, num_tokens: int) -> RoutedExperts | None:
    """The branch's router-replay array (`[tokens, layers, top_k]`) -> the transport
    `RoutedExperts` the trainer replays. Defensively realigns the token axis to `num_tokens`
    (the trainer asserts `routed_experts.shape[0] == len(token_ids)`): truncate if longer,
    zero-pad the tail if shorter. `Branch.routed_experts` already guarantees alignment, so this
    is a backstop."""
    if arr is None:
        return None
    arr = np.ascontiguousarray(arr)
    if arr.shape[0] > num_tokens:
        arr = arr[:num_tokens]
    elif arr.shape[0] < num_tokens:
        pad = np.zeros((num_tokens - arr.shape[0], *arr.shape[1:]), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
    return RoutedExperts(data=arr.tobytes(), shape=list(arr.shape), dtype=str(arr.dtype))


def _iter_trainable_branches(trace: vf.Trace, branches: list[vf.Branch] | None = None) -> Iterator[_TrainableBranch]:
    branches = trace.branches if branches is None else branches
    if not branches:
        return

    if len(branches) == 1:
        branch = branches[0]
        mask = branch.sampled_mask
        if any(mask):
            yield _TrainableBranch(
                branch=branch,
                node_indices=(),
                mask=mask,
            )
        return

    node_indices = {id(node): index for index, node in enumerate(trace.nodes)}
    trained_nodes: set[int] = set()
    for branch in branches:
        branch_node_indices: list[int] = []
        mask: list[bool] = []
        for node in branch.nodes:
            node_index = node_indices[id(node)]
            branch_node_indices.append(node_index)
            has_trainable = node.sampled and any(node.mask)
            if has_trainable and node_index in trained_nodes:
                mask.extend([False] * len(node.mask))
            else:
                if has_trainable:
                    trained_nodes.add(node_index)
                mask.extend(node.mask)
        if any(mask):
            yield _TrainableBranch(
                branch=branch,
                node_indices=tuple(branch_node_indices),
                mask=mask,
            )


def iter_trainable_branches(trace: vf.Trace) -> Iterator[tuple[vf.Branch, list[bool]]]:
    """Yield each branch that yields a training sample, with its trainable-token mask.

    The mask is `branch.sampled_mask` except that a sampled node shared by several branches
    (a mid-trajectory fork) is trainable only in the first branch containing it; later
    branches carry its tokens as context (mask False). Branches left with no trainable
    tokens are skipped, so consumers pairing branches with `trace_to_samples` output
    (e.g. echo's observation weighting) must filter through here to stay aligned.
    """
    for item in _iter_trainable_branches(trace):
        yield item.branch, item.mask


def _true_runs(mask: list[bool]) -> Iterator[tuple[int, int]]:
    start: int | None = None
    for index, trainable in enumerate(mask):
        if trainable and start is None:
            start = index
        elif not trainable and start is not None:
            yield start, index
            start = None
    if start is not None:
        yield start, len(mask)


def _rl_temperatures(trace: vf.Trace, configured_temperature: float) -> dict[int, float]:
    from prime_rl.orchestrator.episodes import UnsupportedEpisodeError

    def reject(reason: str) -> None:
        raise UnsupportedEpisodeError(f"trace {trace.id!r}: {reason}")

    floor = trace.info.get(MIN_POSITIVE_TEMPERATURE_KEY, 0.0)
    if type(floor) not in (int, float) or not math.isfinite(floor) or floor < 0:
        reject("invalid recorded sampling temperature floor")

    sampled = {i: node for i, node in enumerate(trace.nodes) if any(node.mask)}
    call_temperatures = {}
    for call in trace.calls:
        if call.node is None:
            continue
        if type(call.node) is not int or not 0 <= call.node < len(trace.nodes):
            reject("model call points outside the physical trace")
        if call.node not in sampled:
            continue
        if call.node in call_temperatures or call.error is not None:
            reject(f"ambiguous sampled call for node {call.node}")
        call_temperatures[call.node] = call.sampling.temperature if call.sampling is not None else None

    has_call_temperatures = any(value is not None for value in call_temperatures.values())
    agent_sampling = trace.agent.config.sampling
    fallback = agent_sampling.temperature if agent_sampling is not None else None
    if fallback is None:
        fallback = configured_temperature
    resolved = {}
    for index, node in sampled.items():
        if not node.sampled or len(node.mask) != len(node.token_ids):
            reject(f"invalid sampled token mask for node {index}")
        if len(node.logprobs) != sum(node.mask) or not all(map(math.isfinite, node.logprobs)):
            reject(f"sampled tokens need finite behavior logprobs for node {index}")
        temperature = call_temperatures.get(index) if has_call_temperatures else fallback
        if temperature is None:
            reject(f"missing recorded sampling temperature for node {index}")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
            reject(f"sampled tokens need a positive temperature for node {index}")
        resolved[id(node)] = max(temperature, floor)
    return resolved


def materialize_training_data(
    trace: vf.Trace,
    *,
    env_name: str = "",
    mm_token_type_ids_mapping: dict[int, int] | None = None,
    capture_sampled_masks: bool = False,
    capture_policy_versions: bool = False,
    rl_temperature: float | None = None,
) -> TrainingMaterialization:
    """Convert a v1 `Trace` into `TrainingSample`s — one per branch.

    Each `trace.branches` entry is already a flat token sequence (`branch.token_ids` /
    `branch.sampled_mask` / `branch.logprobs`), so a sample carries it directly: `mask` marks
    the trainable (model-sampled) tokens, the context tokens between completions stay masked
    out. Errored rollouts are dropped upstream (`TrainSink.process_rollout`), so no error
    handling happens here. Materialization supports text-only branches. A renderer can
    advertise media token types on a text-only trace. Branches with no sampled tokens
    yield nothing.

    When `rl_temperature` is provided, use recorded call temperatures at sampled
    positions. The legacy fallback applies only to traces without any recorded
    per-call temperatures.
    """
    from prime_rl.orchestrator.episodes import validate_training_trace

    validate_training_trace(trace)
    rl_temperatures = _rl_temperatures(trace, rl_temperature) if rl_temperature is not None else None
    unit_temperature = rl_temperatures is not None and all(value == 1.0 for value in rl_temperatures.values())
    samples: list[TrainingSample] = []
    sampled_masks: list[tuple[bool, ...]] = []
    sample_branch_indices: list[int] = []
    sample_node_indices: list[tuple[int, ...]] = []
    branches = trace.branches
    spans_by_node: list[list[TrainableSpan]] | None = [[] for _ in trace.nodes] if len(branches) > 1 else None
    for item in _iter_trainable_branches(trace, branches):
        branch = item.branch
        mask = item.mask
        if capture_sampled_masks:
            sampled_masks.append(tuple(branch.sampled_mask))
        token_ids = branch.token_ids
        mm_kwargs: dict[str, EncodedTensor] | None = None
        mm_token_type_ids: list[int] | None = None
        # The native text producer has no image tensor sidecar. Refuse media
        # rather than silently materializing text-only samples from image tokens.
        if any(branch.mm_token_type_ids or []):
            raise ValueError("Multimodal training requires the native physical-media adapter")
        temperatures = []
        if unit_temperature:
            temperatures = [1.0] * len(mask)
        elif rl_temperatures is not None:
            for node in branch.nodes:
                temperature = rl_temperatures.get(id(node), 1.0)
                if temperature == 1.0 or all(node.mask):
                    temperatures.extend(repeat(temperature, len(node.mask)))
                else:
                    temperatures.extend(temperature if sampled else 1.0 for sampled in node.mask)
        samples.append(
            TrainingSample(
                token_ids=token_ids,
                token_policy_versions=(
                    encode_policy_versions(np.concatenate([node_policy_versions(node) for node in branch.nodes]))
                    if capture_policy_versions and any(node.weight_versions for node in branch.nodes)
                    else None
                ),
                mask=mask,
                logprobs=branch.logprobs,
                temperatures=temperatures,
                env_name=env_name,
                mm_kwargs=mm_kwargs,
                mm_token_type_ids=mm_token_type_ids,
                routed_experts=_encode_routed_experts(branch.routed_experts, len(token_ids)),
            )
        )
        if spans_by_node is not None:
            sample_index = len(samples) - 1
            sample_branch_indices.append(branch.index)
            sample_node_indices.append(item.node_indices)
            sample_offset = 0
            for node_index in item.node_indices:
                node = trace.nodes[node_index]
                node_length = len(node.token_ids)
                node_mask = mask[sample_offset : sample_offset + node_length]
                for start, stop in _true_runs(node_mask):
                    spans_by_node[node_index].append(
                        TrainableSpan(
                            node_index=node_index,
                            sample_index=sample_index,
                            node_start=start,
                            sample_start=sample_offset + start,
                            length=stop - start,
                        )
                    )
                sample_offset += node_length
    if not samples:
        get_logger().warning(
            f"No trainable samples (error={trace.has_error}, stop={trace.stop_condition}, num_turns={trace.num_turns})."
        )
    layout = (
        TrainingLayout(
            sample_branch_indices=tuple(sample_branch_indices),
            sample_node_indices=tuple(sample_node_indices),
            trainable_spans=tuple(span for node_spans in spans_by_node for span in node_spans),
        )
        if spans_by_node is not None
        else None
    )
    return TrainingMaterialization(samples=samples, layout=layout, sampled_masks=tuple(sampled_masks))


def trace_to_samples(
    trace: vf.Trace,
    *,
    env_name: str = "",
    mm_token_type_ids_mapping: dict[int, int] | None = None,
) -> list[TrainingSample]:
    """Compatibility view returning only the materialized branch samples."""
    return materialize_training_data(
        trace,
        env_name=env_name,
        mm_token_type_ids_mapping=mm_token_type_ids_mapping,
    ).samples
