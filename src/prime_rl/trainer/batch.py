import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from prime_rl.configs.trainer import resolve_pack_max_tokens
from prime_rl.trainer.binary_batch import BinaryPrefixBudget
from prime_rl.trainer.packed_prefix import JudgePrefixBudget
from prime_rl.trainer.prefix_packing import judge_sibling_groups, prefix_blocks
from prime_rl.trainer.token_tiled_linear import STABLE_QWEN3_5_TOKEN_TILE_ROWS
from prime_rl.trainer.utils import balanced_partition
from prime_rl.transport.provenance import decode_policy_versions, encode_policy_versions
from prime_rl.transport.token_streams import BOOL, FLOAT, INT, TokenStream, position_streams
from prime_rl.transport.types import (
    CreditSpan,
    EncodedTensor,
    MicroBatch,
    RoutedExperts,
    SamplerHead,
    TrainingSample,
    validate_judge_loss_weight,
)

ROUTED_EXPERTS_DTYPE_ITEMSIZE = {
    "uint8": 1,
    "int16": 2,
    "int32": 4,
}

# Backfill value per component weight stream when a packed sample doesn't
# carry it: absent rl means weight 1.0 on the loss mask, absent ce/ref_kl
# means no component (weight 0.0).
STREAM_FILL = {"rl_weights": 1.0, "ce_weights": 0.0, "ref_kl_weights": 0.0}


def _copy_routed_experts(routed_experts: RoutedExperts) -> RoutedExperts:
    return RoutedExperts(
        data=routed_experts.data,
        shape=list(routed_experts.shape),
        dtype=routed_experts.dtype,
    )


def _routed_experts_row_size(routed_experts: RoutedExperts) -> int:
    return routed_experts.shape[1] * routed_experts.shape[2] * ROUTED_EXPERTS_DTYPE_ITEMSIZE[routed_experts.dtype]


def _slice_routed_experts(routed_experts: RoutedExperts, seq_len: int) -> RoutedExperts:
    row_size = _routed_experts_row_size(routed_experts)
    return RoutedExperts(
        data=routed_experts.data[: seq_len * row_size],
        shape=[seq_len, routed_experts.shape[1], routed_experts.shape[2]],
        dtype=routed_experts.dtype,
    )


def _pad_routed_experts(micro_batch: MicroBatch, padding_size: int) -> None:
    routed_experts = micro_batch.routed_experts
    assert routed_experts is not None
    row_size = _routed_experts_row_size(routed_experts)
    routed_experts.data += b"\0" * (padding_size * row_size)
    routed_experts.shape[0] += padding_size


def _slice_encoded(tensor: EncodedTensor, n_rows: int) -> EncodedTensor:
    """First `n_rows` rows of a dim-0-stacked encoded tensor (e.g. pixel_values, image_grid_thw)."""
    row = int(np.prod(tensor.shape[1:])) if len(tensor.shape) > 1 else 1
    itemsize = np.dtype(tensor.dtype).itemsize
    return EncodedTensor(
        dtype=tensor.dtype,
        shape=[n_rows, *tensor.shape[1:]],
        data=tensor.data[: n_rows * row * itemsize],
    )


def _truncate_mm(
    mm_token_type_ids: list[int], mm_kwargs: dict[str, EncodedTensor], seq_len: int
) -> tuple[int, dict[str, EncodedTensor] | None]:
    """Truncating a sample must not split an image's placeholder block, else the surviving image
    token count no longer matches the image embeddings in `mm_kwargs`. Returns the cut point
    (<= seq_len, never inside an image block) and `mm_kwargs` sliced to the images whose
    placeholders fully survive (None if no image survives)."""
    grid = np.frombuffer(bytearray(mm_kwargs["image_grid_thw"].data), dtype=mm_kwargs["image_grid_thw"].dtype).reshape(
        mm_kwargs["image_grid_thw"].shape
    )
    patches_per_image = [int(g.prod()) for g in grid]
    total_patches = mm_kwargs["pixel_values"].shape[0]
    total_tokens = sum(1 for t in mm_token_type_ids if t)
    ppt = total_patches // total_tokens if total_tokens else 1  # patches per token (merge^2)
    tokens_per_image = [p // ppt for p in patches_per_image]

    surviving = sum(1 for t in mm_token_type_ids[:seq_len] if t)
    kept = acc = 0
    for n in tokens_per_image:
        if acc + n > surviving:
            break
        acc += n
        kept += 1
    if acc == surviving:
        cut = seq_len  # surviving image tokens are exactly `kept` whole images
    else:
        # `surviving` lands inside image `kept`; cut to its first placeholder, dropping it.
        seen, cut = 0, seq_len
        for i, t in enumerate(mm_token_type_ids):
            if t:
                seen += 1
                if seen == acc + 1:
                    cut = i
                    break
    if not kept:
        return cut, None
    kept_patches = sum(patches_per_image[:kept])
    sliced = {k: _slice_encoded(v, kept if k == "image_grid_thw" else kept_patches) for k, v in mm_kwargs.items()}
    return cut, sliced


def prepare_sample(training_example: TrainingSample, seq_len: int) -> MicroBatch:
    """
    Prepare a problem for sequence packing training.
    Tokenize and prepare tensors.
    """
    return _prepare_sample(training_example, seq_len, positions=None)


def _copy_optional(values: list[float] | None) -> list[float] | None:
    return None if values is None else list(values)


def _prepare_sample(
    training_example: TrainingSample, seq_len: int, positions: Callable[[int], list[int] | TokenStream] | None
) -> MicroBatch:
    """``positions`` is None for ``prepare_sample``, which copies the advantage and component weight
    lists and builds fresh ``position_ids``. ``prepare_batch`` passes its call's ``_batch_positions``,
    and the advantage and weight lists are not copied because ``_materialize_bin`` builds new lists."""
    standalone = positions is None

    policy_versions = training_example.token_policy_versions
    if policy_versions is not None:
        decode_policy_versions(policy_versions, len(training_example.token_ids))
    input_ids = training_example.token_ids
    judge_loss_weight = training_example.judge_loss_weight
    if judge_loss_weight is not None:
        validate_judge_loss_weight(judge_loss_weight)
        if len(input_ids) > seq_len:
            raise ValueError(f"Cannot truncate judge sample of length {len(input_ids)} to {seq_len}")
    loss_mask = training_example.mask
    inference_logprobs = training_example.logprobs
    if training_example.advantages is not None:
        advantages = training_example.advantages
        if standalone:
            advantages = list(advantages)
    else:
        rl_w = training_example.rl_weights
        has_rl_members = any(loss_mask) if rl_w is None else any(m and w != 0 for m, w in zip(loss_mask, rl_w))
        if has_rl_members:
            raise ValueError(
                f"sample from env '{training_example.env_name}' has rl member tokens but no advantages — "
                "the producer must stamp the advantage stream (the orchestrator broadcasts the rollout scalar)"
            )
        advantages = [0.0] * len(input_ids)
    # Component weight streams: keep absent streams None (rl weight 1.0 on the
    # loss mask, no ce/ref_kl component) so the packed batch stays as small as before.
    rl_weights = training_example.rl_weights
    ce_weights = training_example.ce_weights
    ref_kl_weights = training_example.ref_kl_weights
    if standalone:
        rl_weights = _copy_optional(rl_weights)
        ce_weights = _copy_optional(ce_weights)
        ref_kl_weights = _copy_optional(ref_kl_weights)
    mm_token_type_ids = training_example.mm_token_type_ids
    mm_kwargs = training_example.mm_kwargs
    assert training_example.env_name != "all", "env_name='all' is reserved for aggregate metric keys"
    env_names = [training_example.env_name] * len(input_ids)

    # Per-token sampling temperatures (context tokens are masked out, so theirs are don't-care).
    temperatures = training_example.temperatures

    # Ref logprobs already cover the full sequence (prompt + completion),
    # computed via prefill in the orchestrator when the algorithm scores against a reference
    ref_logprobs = training_example.ref_logprobs
    routed_experts = (
        _copy_routed_experts(training_example.routed_experts) if training_example.routed_experts is not None else None
    )

    if len(input_ids) > seq_len:
        # Multimodal: never split an image's placeholder block — cut to a whole-image boundary
        # and slice mm_kwargs to match, so image-token count == image-embedding count.
        cut = seq_len
        if mm_token_type_ids is not None and mm_kwargs is not None:
            cut, mm_kwargs = _truncate_mm(mm_token_type_ids, mm_kwargs, seq_len)
        if policy_versions is not None:
            policy_versions = encode_policy_versions(decode_policy_versions(policy_versions, len(input_ids))[:cut])
        input_ids = input_ids[:cut]
        loss_mask = loss_mask[:cut]
        inference_logprobs = inference_logprobs[:cut]
        advantages = advantages[:cut]
        temperatures = temperatures[:cut]
        if ref_logprobs is not None:
            ref_logprobs = ref_logprobs[:cut]
        if rl_weights is not None:
            rl_weights = rl_weights[:cut]
        if ce_weights is not None:
            ce_weights = ce_weights[:cut]
        if ref_kl_weights is not None:
            ref_kl_weights = ref_kl_weights[:cut]
        if routed_experts is not None:
            routed_experts = _slice_routed_experts(routed_experts, cut)
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids[:cut]
        env_names = env_names[:cut]

    # Positions are built only for the emitted (post-truncation) length.
    num_tokens = len(input_ids)
    heads = None
    if training_example.sampler_heads is not None:
        heads = []
        previous_end = 0
        for head in training_example.sampler_heads:
            end = head.start + head.rows
            if not previous_end <= head.start < end <= len(training_example.token_ids):
                raise ValueError("Sampler head extends outside its source sequence or overlaps another head")
            if head.start < num_tokens:
                heads.append(head.at(head.start, min(end, num_tokens) - head.start))
            previous_end = end
    position_ids = list(range(num_tokens)) if standalone else positions(num_tokens)

    assert (
        len(input_ids)
        == len(advantages)
        == len(loss_mask)
        == len(position_ids)
        == len(inference_logprobs)
        == len(temperatures)
    ), (
        f"input_ids: {len(input_ids)}, advantages: {len(advantages)}, loss_mask: {len(loss_mask)}, position_ids: {len(position_ids)}, inference_logprobs: {len(inference_logprobs)}, temperatures: {len(temperatures)}"
    )
    if ref_logprobs is not None:
        assert len(ref_logprobs) == len(input_ids), f"ref_logprobs: {len(ref_logprobs)}"
    for stream_name, stream in (
        ("rl_weights", rl_weights),
        ("ce_weights", ce_weights),
        ("ref_kl_weights", ref_kl_weights),
    ):
        if stream is not None:
            assert len(stream) == len(input_ids), f"{stream_name}: {len(stream)}"

    if routed_experts is not None:
        assert routed_experts.shape[0] == len(input_ids), (
            f"routed_experts: {routed_experts.shape}, input_ids: {len(input_ids)}"
        )
        assert len(routed_experts.data) == len(input_ids) * _routed_experts_row_size(routed_experts)

    if mm_token_type_ids is not None:
        assert len(mm_token_type_ids) == len(input_ids), (
            f"mm_token_type_ids: {len(mm_token_type_ids)}, input_ids: {len(input_ids)}"
        )
    assert len(env_names) == len(input_ids), f"env_names: {len(env_names)}, input_ids: {len(input_ids)}"

    truncated = None
    spans = training_example.credit_spans
    if spans is not None:
        previous_end = 0
        kept = []
        for span in spans:
            if not (previous_end <= span.start < span.end <= len(training_example.token_ids)) or not span.id:
                raise ValueError("Invalid rollout credit interval")
            if span.start < num_tokens:
                kept.append(CreditSpan(span.start, min(span.end, num_tokens), span.id))
            if span.end > num_tokens:
                if truncated is None:
                    truncated = {}
                clipped = span.end - max(span.start, num_tokens)
                truncated[span.id] = truncated.get(span.id, 0) + clipped
            previous_end = span.end
        spans = kept

    return MicroBatch(
        input_ids=input_ids,
        credit_spans=spans,
        credit_truncated=truncated,
        token_policy_versions=policy_versions,
        advantages=advantages,
        loss_mask=loss_mask,
        position_ids=position_ids,
        inference_logprobs=inference_logprobs,
        sequence_lengths=[len(input_ids)],
        sampler_heads=heads,
        judge_loss_weights=[judge_loss_weight] if judge_loss_weight is not None else None,
        replay_keys=[training_example.replay_key] if training_example.replay_key is not None else None,
        ref_logprobs=ref_logprobs,
        temperatures=temperatures,
        routed_experts=routed_experts,
        mm_token_type_ids=mm_token_type_ids,
        env_names=env_names,
        mm_kwargs=mm_kwargs,
        rl_weights=rl_weights,
        ce_weights=ce_weights,
        ref_kl_weights=ref_kl_weights,
    )


def _is_multimodal_sample(sample: MicroBatch) -> bool:
    """Check if a sample contains multimodal data (images)."""
    return sample.mm_kwargs is not None


@dataclass
class _MicroBatchBin:
    samples: list[tuple[int, MicroBatch]]
    length: int
    judge_shared_prefix: int = 0

    @classmethod
    def from_sample(cls, lora_idx: int, sample: MicroBatch) -> "_MicroBatchBin":
        return cls(samples=[(lora_idx, sample)], length=len(sample.input_ids))

    @property
    def first_sample(self) -> MicroBatch:
        return self.samples[0][1]

    def can_add(self, sample: MicroBatch, max_seq_len: int) -> bool:
        # Loss routing is per token (component weight streams), so samples of
        # different loss types pack together freely — only modality, length and
        # routed-experts presence constrain packing.
        first_sample = self.first_sample
        return (
            not _is_multimodal_sample(first_sample)
            and not _is_multimodal_sample(sample)
            and self.length + len(sample.input_ids) <= max_seq_len
            and (first_sample.routed_experts is None) == (sample.routed_experts is None)
        )

    def add(self, lora_idx: int, sample: MicroBatch) -> None:
        self.samples.append((lora_idx, sample))
        self.length += len(sample.input_ids)

    def workload(self, bin_cost: Callable[[Sequence[int]], int]) -> int:
        return bin_cost([len(sample.input_ids) for _, sample in self.samples])

    def split_by_workload(self, bin_cost: Callable[[Sequence[int]], int]) -> tuple["_MicroBatchBin", "_MicroBatchBin"]:
        # Greedily place the heaviest sample on the currently lighter side (longest-processing-time).
        ranked = sorted(self.samples, key=lambda pair: -bin_cost([len(pair[1].input_ids)]))
        left: list[tuple[int, MicroBatch]] = []
        right: list[tuple[int, MicroBatch]] = []
        left_workload = right_workload = 0
        for lora_idx, sample in ranked:
            sample_workload = bin_cost([len(sample.input_ids)])
            if left_workload <= right_workload:
                left.append((lora_idx, sample))
                left_workload += sample_workload
            else:
                right.append((lora_idx, sample))
                right_workload += sample_workload
        return (
            _MicroBatchBin(left, sum(len(sample.input_ids) for _, sample in left)),
            _MicroBatchBin(right, sum(len(sample.input_ids) for _, sample in right)),
        )


def _materialize_bin(bin_content: _MicroBatchBin, num_loras: int) -> MicroBatch:
    has_policy_versions = any(sample.token_policy_versions is not None for _, sample in bin_content.samples)
    policy_chunks: list[bytes] = []
    has_ref_logprobs = any(sample.ref_logprobs is not None for _, sample in bin_content.samples)
    has_mm_token_type_ids = any(sample.mm_token_type_ids is not None for _, sample in bin_content.samples)
    # A weight stream materializes as soon as one packed sample carries it; the
    # samples that lack it get the stream's identity fill (STREAM_FILL).
    has_stream = {name: any(getattr(s, name) is not None for _, s in bin_content.samples) for name in STREAM_FILL}
    # Streams accept both streams and lists, keeping the bytes msgspec writes for the same values.
    as_streams = any(isinstance(s.input_ids, TokenStream) for _, s in bin_content.samples)

    def new(kind: str) -> list | TokenStream:
        return TokenStream(kind) if as_streams else []

    input_ids: list[int] = new(INT)
    loss_mask: list[bool] = new(BOOL)
    advantages: list[float] = new(FLOAT)
    inference_logprobs: list[float] = new(FLOAT)
    position_ids: list[int] = new(INT)
    temperatures: list[float] = new(FLOAT)
    env_names: list[str] = []
    ref_logprobs: list[float] | None = new(FLOAT) if has_ref_logprobs else None
    mm_token_type_ids: list[int] | None = new(INT) if has_mm_token_type_ids else None
    streams: dict[str, list[float] | None] = {name: (new(FLOAT) if has_stream[name] else None) for name in STREAM_FILL}
    routed_experts: RoutedExperts | None = None
    lora_num_tokens = [0] * num_loras

    truncated = None
    spans = None
    heads = None
    judge_weights = [] if any(s.judge_loss_weights is not None for _, s in bin_content.samples) else None
    keys = [] if any(s.replay_keys is not None for _, s in bin_content.samples) else None
    for lora_idx, sample in bin_content.samples:
        if sample.sampler_heads is not None:
            if heads is None:
                heads = []
            heads.extend(
                SamplerHead(len(input_ids) + h.start, h.width, h.ids, h.logprobs) for h in sample.sampler_heads
            )
        if judge_weights is not None:
            judge_weights.extend(sample.judge_loss_weights or [None] * len(sample.sequence_lengths))
        if keys is not None:
            keys.extend(sample.replay_keys or [None])
        if sample.credit_truncated:
            if truncated is None:
                truncated = {}
            for owner, count in sample.credit_truncated.items():
                truncated[owner] = truncated.get(owner, 0) + count
        if sample.credit_spans is not None:
            if spans is None:
                spans = []
            offset = len(input_ids)
            spans.extend(CreditSpan(s.start + offset, s.end + offset, s.id) for s in sample.credit_spans)
        sample_len = len(sample.input_ids)
        if has_policy_versions:
            if sample.token_policy_versions is not None:
                decode_policy_versions(sample.token_policy_versions, sample_len)
                policy_chunks.append(sample.token_policy_versions.data)
            else:
                policy_chunks.append(b"\xff" * (8 * sample_len))
        input_ids.extend(sample.input_ids)
        loss_mask.extend(sample.loss_mask)
        advantages.extend(sample.advantages)
        inference_logprobs.extend(sample.inference_logprobs)
        position_ids.extend(sample.position_ids)
        temperatures.extend(sample.temperatures)
        env_names.extend(sample.env_names)
        if ref_logprobs is not None:
            ref_logprobs.extend(sample.ref_logprobs if sample.ref_logprobs is not None else [0.0] * sample_len)
        for name, fill in STREAM_FILL.items():
            stream = streams[name]
            if stream is not None:
                sample_stream = getattr(sample, name)
                stream.extend(sample_stream if sample_stream is not None else [fill] * sample_len)
        if mm_token_type_ids is not None:
            mm_token_type_ids.extend(
                sample.mm_token_type_ids if sample.mm_token_type_ids is not None else [0] * sample_len
            )
        if sample.routed_experts is not None:
            if routed_experts is None:
                routed_experts = _copy_routed_experts(sample.routed_experts)
            else:
                assert routed_experts.dtype == sample.routed_experts.dtype
                assert routed_experts.shape[1:] == sample.routed_experts.shape[1:]
                routed_experts.data += sample.routed_experts.data
                routed_experts.shape[0] += sample.routed_experts.shape[0]
        lora_num_tokens[lora_idx] += sample_len

    sequence_lengths = [len(sample.input_ids) for _, sample in bin_content.samples]
    assert sum(sequence_lengths) == len(input_ids), (sequence_lengths, len(input_ids))
    first_sample = bin_content.first_sample
    policy_versions = (
        EncodedTensor(dtype="int64", shape=[len(input_ids)], data=b"".join(policy_chunks))
        if has_policy_versions
        else None
    )

    return MicroBatch(
        input_ids=input_ids,
        credit_spans=spans,
        credit_truncated=truncated,
        sampler_heads=heads,
        replay_keys=keys,
        judge_loss_weights=judge_weights,
        judge_shared_prefix=bin_content.judge_shared_prefix,
        token_policy_versions=policy_versions,
        advantages=advantages,
        loss_mask=loss_mask,
        position_ids=position_ids,
        inference_logprobs=inference_logprobs,
        sequence_lengths=sequence_lengths,
        ref_logprobs=ref_logprobs,
        temperatures=temperatures,
        lora_num_tokens=lora_num_tokens,
        routed_experts=routed_experts,
        mm_token_type_ids=mm_token_type_ids,
        env_names=env_names,
        mm_kwargs=first_sample.mm_kwargs if _is_multimodal_sample(first_sample) else None,
        rl_weights=streams["rl_weights"],
        ce_weights=streams["ce_weights"],
        ref_kl_weights=streams["ref_kl_weights"],
    )


def _expand_bins_by_splitting(
    bins: list[_MicroBatchBin], target_count: int, bin_cost: Callable[[Sequence[int]], int]
) -> None:
    while len(bins) < target_count:
        candidates = [
            (bin_content.workload(bin_cost), idx)
            for idx, bin_content in enumerate(bins)
            if len(bin_content.samples) > 1
        ]
        if not candidates:
            break
        _, idx = max(candidates)
        left, right = bins[idx].split_by_workload(bin_cost)
        bins[idx] = left
        bins.append(right)


def _partition_rows(weights: list[int], workers: int) -> list[list[int]]:
    partitions = balanced_partition(weights, workers)
    if workers > 1:
        # Align costly microbatches across ranks at the same FSDP collectives.
        for partition in partitions:
            partition.sort(key=weights.__getitem__, reverse=True)
    return partitions


def _pack_bins(
    samples: list[tuple[int, MicroBatch]],
    max_seq_len: int,
    num_train_workers: int,
    bin_cost: Callable[[Sequence[int]], int],
) -> list[_MicroBatchBin]:
    # Sort by (lora_idx, -length) for packing efficiency
    samples.sort(key=lambda x: (x[0], -len(x[1].input_ids)))

    bins: list[_MicroBatchBin] = []

    for idx, sample in samples:
        # Try to find a bin that can fit this sequence (only pack text-only samples)
        for bin_content in bins:
            if bin_content.can_add(sample, max_seq_len):
                bin_content.add(idx, sample)
                break
        else:
            bins.append(_MicroBatchBin.from_sample(idx, sample))

    if num_train_workers > 1:
        target_count = max(
            ((len(bins) + num_train_workers - 1) // num_train_workers) * num_train_workers,
            num_train_workers,
        )
        _expand_bins_by_splitting(bins, target_count, bin_cost)

    return bins


def packed_samples_into_micro_bs(
    samples: list[tuple[int, MicroBatch]],
    max_seq_len: int,
    num_loras: int,
    num_train_workers: int,
    bin_cost: Callable[[Sequence[int]], int],
) -> list[MicroBatch]:
    """
    Pack samples into micro_batch efficiently.
    We follow the First Fit Decreasing algorithm to pack the samples into bins and minimize potential padding while never truncating.
    With per-token temperatures, samples can be packed together regardless of their temperature values.

    NOTE: Multimodal samples (with mm_kwargs) are NOT packed together as they have variable-sized
    vision data that doesn't pack well. Each multimodal sample becomes its own micro batch.
    """
    bins = _pack_bins(samples, max_seq_len, num_train_workers, bin_cost)
    return [_materialize_bin(bin_content, num_loras) for bin_content in bins]


def _distribute_group(
    group: list[MicroBatch],
    num_train_workers: int,
    bin_cost: Callable[[Sequence[int]], int],
) -> list[list[MicroBatch]]:
    # Callers pad each group to a positive multiple of num_train_workers first.
    assert len(group) % num_train_workers == 0, "Number of micro batches is not divisible by number of data ranks"
    if not group:
        return [[] for _ in range(num_train_workers)]

    weights = [bin_cost(micro_batch.sequence_lengths) for micro_batch in group]
    partitions = _partition_rows(weights, num_train_workers)
    return [[group[i] for i in partition] for partition in partitions]


def pad_micro_batch(micro_batch: MicroBatch, pad_to_multiple_of: int) -> MicroBatch:
    """
    Pad a micro batch with the given padding size sample
    Return the padded micro batch.
    Args:
        micro_batch: The micro batch to pad.
        padding_size: The number of padding tokens to add.
    Returns:
        The padded micro batch.
    """

    padding_size = (pad_to_multiple_of - (len(micro_batch.input_ids) % pad_to_multiple_of)) % pad_to_multiple_of

    if len(micro_batch.env_names) != len(micro_batch.input_ids):
        raise ValueError(
            f"MicroBatch.env_names must match input_ids length before padding: "
            f"env_names={len(micro_batch.env_names)}, input_ids={len(micro_batch.input_ids)}"
        )

    if micro_batch.token_policy_versions is not None:
        decode_policy_versions(micro_batch.token_policy_versions, len(micro_batch.input_ids))

    if not (pad_to_multiple_of > 1 and padding_size > 0):
        return micro_batch

    if micro_batch.token_policy_versions is not None:
        payload = micro_batch.token_policy_versions
        micro_batch.token_policy_versions = EncodedTensor(
            dtype="int64",
            shape=[len(micro_batch.input_ids) + padding_size],
            data=payload.data + b"\xff" * (8 * padding_size),
        )
    micro_batch.input_ids.extend([1] * padding_size)
    micro_batch.advantages.extend([0.0] * padding_size)
    micro_batch.loss_mask.extend([False] * padding_size)
    micro_batch.position_ids.extend(list(range(padding_size)))
    micro_batch.sequence_lengths.append(padding_size)
    if micro_batch.judge_loss_weights is not None:
        micro_batch.judge_loss_weights.append(None)
    if micro_batch.replay_keys is not None:
        micro_batch.replay_keys.append(None)
    micro_batch.inference_logprobs.extend([0.0] * padding_size)
    # Use temperature 1.0 for padding tokens (doesn't matter since loss_mask is False)
    micro_batch.temperatures.extend([1.0] * padding_size)
    if micro_batch.ref_logprobs is not None:
        micro_batch.ref_logprobs.extend([0.0] * padding_size)
    # Padding is loss-masked, so no component trains it; fill every stream
    # with 0.0 (not the pack-boundary defaults) so a padded pure-ce batch
    # still reads as rl-empty in token export, which keys off nonzero weights.
    for stream_name in STREAM_FILL:
        stream = getattr(micro_batch, stream_name)
        if stream is not None:
            stream.extend([0.0] * padding_size)
    if micro_batch.lora_num_tokens is not None:
        # MultiPacker isolates runs. Grouped MoE selects one adapter from its local
        # CP shard's counts, so padding on that shard must belong to the same run.
        active = [idx for idx, count in enumerate(micro_batch.lora_num_tokens) if count]
        padding_adapter = active[0] if len(active) == 1 else -1
        micro_batch.lora_num_tokens[padding_adapter] += padding_size
    if micro_batch.mm_token_type_ids is not None:
        micro_batch.mm_token_type_ids.extend([0] * padding_size)
    if micro_batch.routed_experts is not None:
        _pad_routed_experts(micro_batch, padding_size)
    micro_batch.env_names.extend([""] * padding_size)

    return micro_batch


def _assert_token_arrays_aligned(micro_batch: MicroBatch) -> None:
    """Every per-token array must stay position-aligned with ``input_ids``
    through packing and padding — a field extended without backfill would
    corrupt training silently."""
    num_tokens = len(micro_batch.input_ids)
    if micro_batch.token_policy_versions is not None:
        decode_policy_versions(micro_batch.token_policy_versions, num_tokens)
    per_token_fields = (
        "loss_mask",
        "advantages",
        "inference_logprobs",
        "position_ids",
        "temperatures",
        "env_names",
        "ref_logprobs",
        "rl_weights",
        "ce_weights",
        "ref_kl_weights",
        "mm_token_type_ids",
    )
    for name in per_token_fields:
        values = getattr(micro_batch, name)
        assert values is None or len(values) == num_tokens, (
            f"{name} misaligned after packing: {len(values)} != {num_tokens} tokens"
        )
    assert sum(micro_batch.sequence_lengths) == num_tokens, (
        f"sequence_lengths sum {sum(micro_batch.sequence_lengths)} != {num_tokens} tokens"
    )
    if micro_batch.routed_experts is not None:
        assert micro_batch.routed_experts.shape[0] == num_tokens, (
            f"routed_experts misaligned after packing: {micro_batch.routed_experts.shape[0]} != {num_tokens} tokens"
        )


def _make_dummy_batch(source: MicroBatch) -> MicroBatch:
    """Create a zero-loss dummy batch from an existing batch, preserving its modality."""
    dummy = copy.deepcopy(source)
    dummy.advantages = [0.0] * len(dummy.input_ids)
    dummy.loss_mask = [False] * len(dummy.input_ids)
    # ce/ref_kl membership is weight != 0 (independent of loss_mask), so the
    # streams must go too or the dummy would still train those tokens.
    dummy.rl_weights = None
    dummy.ce_weights = None
    dummy.ref_kl_weights = None
    dummy.token_policy_versions = None
    dummy.credit_truncated = None
    dummy.credit_spans = [] if source.credit_spans is not None else None
    dummy.sampler_heads = None
    dummy.replay_keys = None
    dummy.judge_loss_weights = None
    dummy.judge_shared_prefix = 0
    return dummy


def _pad_group_for_distribution(group: list[MicroBatch], num_train_workers: int) -> list[MicroBatch]:
    """Pad a group of micro batches so its length is divisible by num_train_workers."""
    num_padding = -len(group) % num_train_workers
    if num_padding > 0 and len(group) > 0:
        dummy = _make_dummy_batch(group[0])
        group.extend([dummy] * num_padding)
    return group


def _scheduled_projection_tiles(lengths: list[int], partitions: list[list[int]]) -> tuple[int, int]:
    """Count synchronous forwards and the critical rank's padded stable-linear tiles at each forward."""
    tiles = 0
    for wave in zip(*partitions, strict=True):
        longest = max(lengths[i] for i in wave)
        tiles += (longest + STABLE_QWEN3_5_TOKEN_TILE_ROWS - 1) // STABLE_QWEN3_5_TOKEN_TILE_ROWS
    return len(partitions[0]), tiles


def _ordinary_projection_work(
    bins: list[_MicroBatchBin], workers: int, bin_cost: Callable[[Sequence[int]], int]
) -> tuple[int, int]:
    if not bins:
        return 0, 0
    # Binary packing only admits unpadded text. Native distribution duplicates the first
    # row's geometry for zero-loss placeholders, then uses these same cost partitions.
    rows = bins + [bins[0]] * (-len(bins) % workers)
    ranks = _partition_rows([row.workload(bin_cost) for row in rows], workers)
    return _scheduled_projection_tiles([row.length for row in rows], ranks)


def _plan_judge_bins(samples, groups, cap, workers, bin_cost, *, allow_extra_row):
    ordinary = _pack_bins(samples.copy(), cap, workers, bin_cost)
    ordinary_calls, ordinary_tiles = _ordinary_projection_work(ordinary, workers, bin_cost)
    keep = len(groups)
    extra_plan = None
    while keep:
        # Retain the most valuable groups first. If all groups create extra calls or
        # stragglers, release half for ordinary packing and retry, down to a single group.
        members = {}
        candidate = []
        for group_id, (indices, shared) in enumerate(groups[:keep]):
            tracks = [samples[i] for i in indices]
            candidate.append(_MicroBatchBin(tracks, sum(len(s.input_ids) for _, s in tracks)))
            for _, track in tracks:
                members[id(track)] = (group_id, shared)
        candidate.extend(_pack_bins([s for s in samples if id(s[1]) not in members], cap, 1, bin_cost))
        extra = allow_extra_row and workers == 1 and len(candidate) == len(ordinary) + 1
        if len(candidate) <= len(ordinary) or extra:
            _expand_bins_by_splitting(candidate, len(ordinary), bin_cost)
            rows = candidate + [candidate[0]] * (-len(candidate) % workers)
            ranks = _partition_rows([row.workload(bin_cost) for row in rows], workers)
            logical = [row.length for row in rows]
            compact = logical.copy()
            # Zero-loss rank padding retains dense geometry. Account for native DP bin splits.
            for i, row in enumerate(candidate):
                key = members.get(id(row.first_sample))
                if len(row.samples) > 1 and key is not None and all(members.get(id(s)) == key for _, s in row.samples):
                    row.judge_shared_prefix = key[1]
                    compact[i] -= (len(row.samples) - 1) * key[1]
            calls, policy_tiles = _scheduled_projection_tiles(compact, ranks)
            _, dense_tiles = _scheduled_projection_tiles(logical, ranks)
            # The vocabulary head and possible reference policy still process logical rows.
            if (
                calls <= ordinary_calls
                and policy_tiles < ordinary_tiles
                and dense_tiles + policy_tiles < 2 * ordinary_tiles
            ):
                return candidate
            # Allow an extra call only when every row shares a judge prefix and
            # the combined backbone and dense-head tile count falls sufficiently.
            if (
                extra
                and extra_plan is None
                and ordinary_tiles >= 5
                and all(c < n for c, n in zip(compact, logical, strict=True))
                and 2 * policy_tiles <= ordinary_tiles
                and 5 * (policy_tiles + dense_tiles) <= 8 * ordinary_tiles
            ):
                extra_plan = candidate
        keep //= 2
    return extra_plan if extra_plan is not None else ordinary


def _batch_positions(
    rollouts: list[TrainingSample], seq_len: int, count: int
) -> Callable[[int], list[int] | TokenStream]:
    """``position_ids`` of each length for one ``prepare_batch`` call, slices or views of one table.

    Only the first ``count`` rollouts are prepared (``zip`` with ``idxs``). A received batch holds
    ``TokenStream`` lists in every sample or in none; streams get views of one encoding sized to the
    longest prepared sample (no sample emits more than ``seq_len`` tokens), and the rare mixed batch
    still packs the same values, just more slowly. Lists get slices of a table grown on demand, so
    nothing is read from a sample before ``_prepare_sample`` has validated and truncated it."""
    count = min(count, len(rollouts))
    if count and isinstance(rollouts[0].token_ids, TokenStream):
        return position_streams(min(seq_len, max(len(rollouts[i].token_ids) for i in range(count))))
    table: list[int] = []

    def positions(n: int) -> list[int]:
        if len(table) < n:
            table.extend(range(len(table), n))
        return table[:n]

    return positions


def prepare_batch(
    rollouts: list[TrainingSample],
    seq_len: int,
    num_train_workers: int,
    idxs: list[int],
    num_loras: int,
    bin_cost: Callable[[Sequence[int]], int],
    pad_to_multiple_of: int = 1,
    *,
    pack_sequences: bool = True,
    pack_max_tokens: int | None = None,
    binary_budget: BinaryPrefixBudget | None = None,
    judge_budget: JudgePrefixBudget | None = None,
) -> list[list[MicroBatch]]:
    """
    Prepare a batch of problems for each GPU. Each batch is a list of micro batches.
    Each sample is truncated to ``seq_len``. Each micro batch is shape [1, n] with ``n`` at most
    ``pack_max_tokens`` after padding when set (else ``seq_len`` before padding); the number of
    samples is not fixed per micro batch.

    FSDP requires all ranks to execute the same operations at each step. If one rank
    processes a multimodal batch (triggering the vision encoder) while another processes
    a text-only batch, the all-gather will hang. We separate micro batches by modality
    and distribute them so that at each step index, all ranks see the same modality.
    """
    max_pack_tokens = resolve_pack_max_tokens(seq_len, pad_to_multiple_of, pack_max_tokens)
    positions = _batch_positions(rollouts, seq_len, len(idxs))
    all_samples = [(idx, _prepare_sample(rollout, seq_len, positions)) for idx, rollout in zip(idxs, rollouts)]

    # Keep both original records separately readable. Place complete, rank-aligned binary pairs
    # at the front of the grid. Every rank can safely execute either one joined or two ordinary steps.
    paired = [[] for _ in range(num_train_workers)]
    planned_bins = None
    if (
        binary_budget is not None
        and len(all_samples) >= 2 * num_train_workers
        and binary_budget.physical <= max_pack_tokens
        and pack_sequences
        and pad_to_multiple_of == 1
        and num_loras == 1
    ):
        pairs = prefix_blocks(all_samples, binary_budget.logical, shared_tokens=binary_budget.shared_tokens)
        pairs = pairs[: len(pairs) // num_train_workers * num_train_workers]
        if pairs:
            costs = [
                bin_cost([len(all_samples[i][1].input_ids), len(all_samples[j][1].input_ids)]) - bin_cost([p])
                for i, j, p in pairs
            ]
            partitions = _partition_rows(costs, num_train_workers)
            used = {member for i, j, _ in pairs for member in (i, j)}
            remaining = [s for index, s in enumerate(all_samples) if index not in used]
            candidate_bins = _pack_bins(remaining, max_pack_tokens, num_train_workers, bin_cost)
            ordinary_bins = _pack_bins(all_samples.copy(), max_pack_tokens, num_train_workers, bin_cost)
            lengths = [len(s.input_ids) for _, s in all_samples]
            compact = [lengths[i] + lengths[j] - shared for i, j, shared in pairs]
            calls, tiles = _scheduled_projection_tiles(compact, partitions)
            rest_calls, rest_tiles = _ordinary_projection_work(candidate_bins, num_train_workers, bin_cost)
            ordinary_calls, ordinary_tiles = _ordinary_projection_work(ordinary_bins, num_train_workers, bin_cost)
            calls += rest_calls
            tiles += rest_tiles
            # Repacking unpaired trajectories can cost more than a small tile saving.
            # Automatic mixed schedules must also remove a synchronized forward.
            tile_only = tiles < ordinary_tiles and (rest_calls == 0 or not binary_budget.require_fewer_mixed_calls)
            improves = calls < ordinary_calls or tile_only
            if improves and calls <= ordinary_calls and tiles <= ordinary_tiles:
                planned_bins = candidate_bins
            else:
                partitions = []
                planned_bins = ordinary_bins

            for rank, indices in enumerate(partitions):
                for index in indices:
                    i, j, _ = pairs[index]
                    for member in (i, j):
                        idx, sample = all_samples[member]
                        record = _materialize_bin(_MicroBatchBin.from_sample(idx, sample), num_loras)
                        _assert_token_arrays_aligned(record)
                        paired[rank].append(record)
            if partitions:
                all_samples = remaining
                if not all_samples:
                    return paired

    if judge_budget is not None and binary_budget is None and pack_sequences and pad_to_multiple_of == num_loras == 1:
        groups = judge_sibling_groups(all_samples, max_pack_tokens, judge_budget)
        if groups:
            planned_bins = _plan_judge_bins(
                all_samples,
                groups,
                max_pack_tokens,
                num_train_workers,
                bin_cost,
                allow_extra_row=judge_budget.allow_extra_row,
            )

    if planned_bins is not None:
        micro_batches = [_materialize_bin(row, num_loras) for row in planned_bins]
    elif pack_sequences:
        micro_batches = packed_samples_into_micro_bs(
            all_samples,
            max_pack_tokens,
            num_loras,
            num_train_workers,
            bin_cost,
        )
    else:
        # Some attention backends see a single causal sequence even when positions restart.
        micro_batches = [
            _materialize_bin(_MicroBatchBin.from_sample(idx, sample), num_loras) for idx, sample in all_samples
        ]
    micro_batches = [pad_micro_batch(micro_batch, pad_to_multiple_of) for micro_batch in micro_batches]

    # Separate by modality so each step index has uniform modality across all ranks
    mm_batches = [b for b in micro_batches if _is_multimodal_sample(b)]
    text_batches = [b for b in micro_batches if not _is_multimodal_sample(b)]

    # Pad each group independently so its count is divisible by num_train_workers
    mm_batches = _pad_group_for_distribution(mm_batches, num_train_workers)
    text_batches = _pad_group_for_distribution(text_batches, num_train_workers)

    # Alignment check after distribution padding so the dummy batches are covered too
    for micro_batch in (*mm_batches, *text_batches):
        _assert_token_arrays_aligned(micro_batch)

    batches_per_gpu: list[list[MicroBatch]] = paired
    for group in (mm_batches, text_batches):
        group_batches_per_gpu = _distribute_group(group, num_train_workers, bin_cost)
        for worker_idx, worker_batches in enumerate(group_batches_per_gpu):
            batches_per_gpu[worker_idx].extend(worker_batches)

    return batches_per_gpu
