"""The seeded SGLang rollout sampler, with Proximax's processed action likelihoods."""

import secrets
from typing import NamedTuple

import torch

from prime_rl.inference.sglang.protocol import STOCHASTIC_TOP_ONE

# This is the ATen build pinned by SGLang 0.5.23. Keep the noise clamp on
# unqualified builds, whose CUDA exponential kernel may change its endpoints.
_CUDA_EXPONENTIAL_HAS_POSITIVE_FLOOR = torch.__version__.split("+", 1)[0] == "2.14.1"

# Keep only these host-side sampling flags across changes to the scheduled rows.
_GREEDY, _TOP_K, _TOP_P, _MIN_P, _SEEDED = 1, 2, 4, 8, 16


class FilterRows(NamedTuple):
    flags: tuple[int, ...]
    min_p: torch.Tensor | None
    sort: torch.Tensor | None
    has_seed: bool
    seeded: torch.Tensor | None


_NO_FILTERS = FilterRows((), None, None, False, None)


def _selection(flags, mask, device):
    selected = [i for i, flag in enumerate(flags) if flag & mask]
    # The batch flags distinguish the empty selection from the full-batch fast path.
    if not selected or len(selected) == len(flags):
        return None
    return torch.tensor(selected, dtype=torch.long, pin_memory=device.type == "cuda").to(device, non_blocking=True)


def _set_rows(info, flags):
    # SGLang's native filter_batch slices the per-row tensors but leaves its Boolean
    # summaries sticky. Recompute from the matching host rows, without reading the GPU.
    mask = 0
    for flag in flags:
        mask |= flag
    info.is_any_greedy = bool(mask & _GREEDY)
    info.is_all_greedy = bool(flags) and all(flag & _GREEDY for flag in flags)
    info.need_top_k_sampling = bool(mask & _TOP_K)
    info.need_top_p_sampling = bool(mask & _TOP_P)
    info.need_min_p_sampling = bool(mask & _MIN_P)
    info.policy_filter_rows = (
        FilterRows(
            flags,
            _selection(flags, _MIN_P, info.top_ks.device),
            _selection(flags, _TOP_K | _TOP_P, info.top_ks.device),
            bool(mask & _SEEDED),
            _selection(flags, _SEEDED, info.top_ks.device),
        )
        if mask
        else _NO_FILTERS
    )


def prepare_sampling_rows(info, cls, batch, vocab_size):
    """Build the stable seed tensor and distinguish greedy from stochastic top-one."""
    if info.sampling_seed is None:
        # Pinned SGLang omits this tensor with the ordinary model kernels. Build
        # one entry per request so the native filter/merge/forward-copy stay aligned.
        device = info.top_ks.device
        seeds = [r.sampling_params.sampling_seed or 0 for r in batch.reqs]
        info.sampling_seed = torch.tensor(seeds, dtype=torch.long, pin_memory=device.type == "cuda").to(
            device, non_blocking=True
        )
    if not (
        info.is_any_greedy or info.need_top_k_sampling or info.need_top_p_sampling or info.need_min_p_sampling
    ) and all(request.sampling_params.sampling_seed is None for request in batch.reqs):
        info.policy_filter_rows = _NO_FILTERS
        return info

    flags = []
    for request in batch.reqs:
        p = request.sampling_params
        if p.top_k == 1 and not (p.custom_params or {}).get(STOCHASTIC_TOP_ONE):
            flags.append(_GREEDY)
        else:
            flags.append(
                (_SEEDED if p.sampling_seed is not None else 0)
                | (_TOP_K if 0 < p.top_k < vocab_size else 0)
                | (_TOP_P if p.top_p < 1 else 0)
                | (_MIN_P if p.min_p > 0 else 0)
            )
    _set_rows(info, tuple(flags))
    if info.is_all_greedy:
        info.top_ks.zero_()
    elif info.is_any_greedy:
        info.top_ks.masked_fill_(torch.tensor([bool(flag & _GREEDY) for flag in flags], device=info.top_ks.device), 0)
    return info


def _filter_rows(_result, info, keep_indices, keep_indices_device):
    if flags := info.policy_filter_rows.flags:
        _set_rows(info, tuple(flags[i] for i in keep_indices))


def _merge_rows(_result, info, other):
    left, right = info.policy_filter_rows.flags, other.policy_filter_rows.flags
    if left or right:
        right_size = other.top_ks.shape[0]
        left_size = info.top_ks.shape[0] - right_size  # native tensors have already been merged
        _set_rows(info, (left or (0,) * left_size) + (right or (0,) * right_size))


def _copy_rows(result, info):
    # Native copy_for_forward uses dataclasses.replace and shares its GPU parameter tensors.
    # A later merge or removal replaces the immutable selection on the scheduler copy.
    result.policy_filter_rows = info.policy_filter_rows
    return result


def filtered_logits(logits, info):
    """Apply vLLM's filter order, sorting only the rows with active top-k or top-p."""
    scaled = logits / info.temperatures
    if info.need_min_p_sampling:
        rows = info.policy_filter_rows.min_p
        active = scaled if rows is None else scaled.index_select(0, rows)
        min_ps = info.min_ps if rows is None else info.min_ps.index_select(0, rows)
        probs = active.softmax(dim=-1)
        cutoff = probs.amax(dim=-1, keepdim=True) * min_ps[:, None]
        active.masked_fill_(probs < cutoff, -torch.inf)
        if rows is not None:
            scaled.index_copy_(0, rows, active)
    if info.need_top_k_sampling or info.need_top_p_sampling:
        rows = info.policy_filter_rows.sort
        active = scaled if rows is None else scaled.index_select(0, rows)
        ordered, ids = active.sort(dim=-1)
        if info.need_top_k_sampling:
            width = scaled.shape[-1]
            k = info.top_ks if rows is None else info.top_ks.index_select(0, rows)
            cutoff = ordered.gather(1, (width - k.clamp(1, width).long())[:, None])
            ordered.masked_fill_(ordered < cutoff, -torch.inf)
        if info.need_top_p_sampling:
            p = info.top_ps if rows is None else info.top_ps.index_select(0, rows)
            cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
            exclude = (p[:, None] < 1) & (cumulative <= 1 - p[:, None])
            exclude[:, -1] = False
            ordered.masked_fill_(exclude, -torch.inf)
        active.scatter_(1, ids, ordered)
        if rows is not None:
            scaled.index_copy_(0, rows, active)
    return scaled


def replica_generator(tp_group):
    # Sampling RNG only. Replicas/restores receive fresh entropy, and every rank
    # within a model replica advances the same independent generator.
    seed = tp_group.broadcast_object(secrets.randbits(63) if tp_group.rank_in_group == 0 else None)
    return torch.Generator(device=tp_group.device).manual_seed(seed)


def draw_policy_rows(probs, info, positions, generator, seeded_draw):
    """Use the native independent draw, hashing the vocabulary only for explicit seeds."""
    rows = info.policy_filter_rows
    if rows.has_seed and rows.seeded is None:
        return seeded_draw(probs, info.sampling_seed, positions)
    # The pinned native unseeded sampler uses this exponential draw. Provide a
    # private generator so identical model launch seeds on two replicas stay independent.
    noise = torch.empty_like(probs, dtype=torch.float32).exponential_(generator=generator)
    # ATen's CUDA exponential kernel already bounds a unit-rate FP32 draw at
    # epsilon / 2. The host implementation can draw zero.
    if not (noise.is_cuda and _CUDA_EXPONENTIAL_HAS_POSITIVE_FLOOR):
        noise.clamp_min_(torch.finfo(torch.float32).tiny)
    torch.div(probs.float(), noise, out=noise)
    result = noise.argmax(dim=-1).to(torch.int32)
    if not rows.has_seed:
        return result
    # A mixed batch replaces only its explicit rows with their request-local draw.
    indices = rows.seeded
    replayed = seeded_draw(
        probs.index_select(0, indices),
        info.sampling_seed.index_select(0, indices),
        positions.index_select(0, indices),
    )
    return result.index_copy_(0, indices, replayed)


def install_policy_sampler():
    from sglang.srt.layers.sampler import Sampler, register_sampler_backend, sampling_from_probs_torch
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    class PolicySampler(Sampler):
        def __init__(self):
            super().__init__()
            # Keep the same FP32 softmax, log-softmax and seeded draw as the
            # deterministic sampler. Only the model's global kernel mode differs.
            self.enable_deterministic = True
            self.ordinary_generator = replica_generator(get_parallel().tp_group)

        def _sample_from_probs(self, probs, sampling_info, positions, simple_sampling_case):
            if simple_sampling_case and sampling_info.sampling_mask_batch_indices is None:
                return draw_policy_rows(
                    probs, sampling_info, positions, self.ordinary_generator, sampling_from_probs_torch
                ), None
            return super()._sample_from_probs(probs, sampling_info, positions, simple_sampling_case)

        def forward(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            positions,
            *,
            logprob_logits=None,
        ):
            info = sampling_info
            if info.is_all_greedy or not (
                info.is_any_greedy or info.need_top_k_sampling or info.need_top_p_sampling or info.need_min_p_sampling
            ):
                # Preserve the stock unfiltered Duel path and native greedy scores.
                return super().forward(
                    logits_output,
                    info,
                    return_logprob,
                    top_logprobs_nums,
                    token_ids_logprobs,
                    positions,
                    logprob_logits=logprob_logits,
                )
            if logprob_logits is not None or info.sampling_mask_batch_indices is not None:
                raise ValueError("The filtered rollout sampler requires ordinary token generation")
            logits = self._preprocess_logits(logits_output.next_token_logits, info)
            processed = filtered_logits(logits, info)
            # The pinned native unfiltered sampler hashes (seed, position, token ID). Feed
            # it a distribution in that same order even in a heterogeneous filtered batch.
            token_ids = draw_policy_rows(
                processed.softmax(dim=-1), info, positions, self.ordinary_generator, sampling_from_probs_torch
            )
            if info.is_any_greedy:
                token_ids = torch.where(info.top_ks == 0, logits.argmax(dim=-1).to(token_ids.dtype), token_ids)
            if return_logprob:
                # Rank before the token endpoint clamps its wire representation.
                scores = processed.log_softmax(dim=-1)
                result = self.output_logprob_processor.compute_logprobs(
                    scores, top_logprobs_nums, token_ids_logprobs, token_ids
                )
                result.write_output_to(logits_output)
            self._sync_token_ids_across_tp(token_ids, info)
            return token_ids

    # Both scheduler topology changes expose post-processing hooks. The forward copy
    # receives the same immutable rows, including when overlap scheduling is enabled.
    hooks = {
        "from_schedule_batch": prepare_sampling_rows,
        "adjusted_filter_batch": _filter_rows,
        "adjusted_merge_batch": _merge_rows,
        "copy_for_forward": _copy_rows,
    }
    originals = {name: SamplingBatchInfo.__dict__[name] for name in hooks}
    for name, hook in hooks.items():
        HookRegistry.register(f"{SamplingBatchInfo.__module__}.SamplingBatchInfo.{name}", hook, HookType.AFTER)
    HookRegistry.apply_hooks()
    for name, original in originals.items():
        if SamplingBatchInfo.__dict__[name] is original:
            raise RuntimeError(f"SGLang did not install rollout sampling metadata on {name}")
    # The worker selects the pytorch sampler explicitly. Only this scheduler process
    # replaces that factory; other SGLang jobs on the host use the stock sampler.
    register_sampler_backend("pytorch", PolicySampler)
    return PolicySampler
