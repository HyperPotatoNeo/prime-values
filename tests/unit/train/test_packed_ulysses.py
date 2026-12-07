from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

from prime_rl.trainer.packed_ulysses import PackedUlyssesAttention, _kv_repeats, configure_packed_ulysses
from prime_rl.utils.sequence import PackedContextParallel, prepare_packed_sequence_metadata


def _packed_sdpa(
    q,
    k,
    v,
    *,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    causal,
    softmax_scale,
    deterministic,
    window_size=(-1, -1),
):
    assert causal and deterministic
    # FA4's CuTe consumes detached DLPack tensors before running any ATen op.
    assert all(torch.from_dlpack(t.detach()).data_ptr() != 0 for t in (q, k, v))
    assert cu_seqlens_q is cu_seqlens_k
    boundaries = cu_seqlens_q.tolist()
    assert max_seqlen_q == max_seqlen_k == max(b - a for a, b in zip(boundaries, boundaries[1:]))
    parts = []
    for start, end in zip(boundaries, boundaries[1:]):
        qh = q[start:end].transpose(0, 1)
        kh, vh = [x[start:end].transpose(0, 1).repeat_interleave(q.shape[1] // k.shape[1], 0) for x in (k, v)]
        positions = torch.arange(end - start)
        distance = positions[:, None] - positions[None, :]
        mask = distance >= 0
        if window_size != (-1, -1):
            assert window_size[1] == 0
            mask &= distance <= window_size[0]
        parts.append(
            torch.nn.functional.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=softmax_scale).transpose(
                0, 1
            )
        )
    return torch.cat(parts)


def _compare_cpu_shards(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=path, world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(831)
        seq = slice(rank * 6, (rank + 1) * 6)
        for kv_heads, window in [(1, 3), (4, None)]:
            reference = [
                torch.randn(12, h, 8, dtype=torch.float64, requires_grad=True) for h in (8, kv_heads, kv_heads)
            ]
            local = [x[seq].detach().requires_grad_() for x in reference]
            backend = PackedUlyssesAttention(_packed_sdpa, 4, dist.group.WORLD, 2, True)
            # Two outstanding forwards with different boundaries. Row one splits a sequence across
            # the ranks, row two splits exactly between sequences. Reentrant backward revisits both.
            losses = []
            ref_losses = []
            for lengths in [(1, 7, 4), (6, 2, 4)]:
                meta = prepare_packed_sequence_metadata(lengths, total_tokens=12, device="cpu")
                ctx = PackedContextParallel(meta, dist.group.WORLD)

                def run(q, k, v, ctx):
                    return backend(q, k, v, ctx, scaling=0.19, sliding_window=window)

                actual = checkpoint(run, *local, ctx, use_reentrant=True)
                expected = _packed_sdpa(
                    *reference,
                    cu_seqlens_q=meta.cu_seqlens,
                    cu_seqlens_k=meta.cu_seqlens,
                    max_seqlen_q=meta.max_seqlen,
                    max_seqlen_k=meta.max_seqlen,
                    causal=True,
                    softmax_scale=0.19,
                    deterministic=True,
                    window_size=(window - 1, 0) if window is not None else (-1, -1),
                )
                torch.testing.assert_close(actual, expected[seq], atol=1e-12, rtol=1e-12)
                cotangent = torch.randn_like(expected)
                losses.append((actual * cotangent[seq]).sum())
                ref_losses.append((expected * cotangent).sum())
            sum(losses).backward()
            sum(ref_losses).backward()
            for shard, full in zip(local, reference, strict=True):
                torch.testing.assert_close(shard.grad, full.grad[seq], atol=1e-12, rtol=1e-12)
        for family in ("qwen2", "llama", "mistral", "qwen3", "qwen3_moe"):
            _compare_hf_model(rank, family)
    finally:
        dist.destroy_process_group()


def _compare_hf_model(rank, family):
    import copy

    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(712)
    options = {}
    if family in {"qwen2", "qwen3"}:
        options.update(use_sliding_window=True, sliding_window=3, layer_types=["full_attention", "sliding_attention"])
    elif family == "mistral":
        options.update(sliding_window=3)
    elif family == "qwen3_moe":
        options.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16)
    config = AutoConfig.for_model(
        family,
        vocab_size=43,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=48,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=1,
        use_cache=False,
        **options,
    )
    if family == "qwen3_moe":
        config._experts_implementation = "eager"
    ref = AutoModelForCausalLM.from_config(config).double()
    model = copy.deepcopy(ref)
    model.config._attn_implementation = "flash_attention_2"
    model.model._prime_stable_packing = True
    with patch("prime_rl.trainer.packed_ulysses._load_kernel", return_value=(_packed_sdpa, 2)):
        assert configure_packed_ulysses(model, dist.group.WORLD)
    lengths = [2, 7, 3]
    ids = torch.randint(0, config.vocab_size, (1, sum(lengths)))
    positions = torch.cat([torch.arange(length) for length in lengths])[None]
    ctx = PackedContextParallel(
        prepare_packed_sequence_metadata(lengths, total_tokens=ids.numel(), device="cpu"), dist.group.WORLD
    )
    shard = slice(rank * 6, (rank + 1) * 6)
    actual = model(ids[:, shard], position_ids=positions[:, shard], packed_cp=ctx).logits
    # Independent examples run the upstream local model's full and sliding SDPA paths.
    expected = torch.cat([ref(row).logits for row in ids.split(lengths, dim=1)], dim=1)
    torch.testing.assert_close(actual, expected[:, shard], atol=2e-6, rtol=2e-6)
    weights = torch.randn_like(expected)
    (actual * weights[:, shard]).sum().backward()
    (expected * weights).sum().backward()
    for (name, param), (ref_name, ref_param) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
        assert name == ref_name
        dist.all_reduce(param.grad)
        torch.testing.assert_close(param.grad, ref_param.grad, atol=5e-5, rtol=1e-5, msg=lambda msg: name + " " + msg)


def test_two_rank_gqa_matches_packed_attention_and_checkpointed_gradients(tmp_path):
    mp.spawn(_compare_cpu_shards, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


@pytest.mark.parametrize(("window", "expected"), [(None, (-1, -1)), (2, (1, 0)), (4, (3, 0))])
def test_hf_fallback_uses_global_causal_window(monkeypatch, window, expected):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from transformers import modeling_flash_attention_utils, modeling_utils

    from prime_rl.trainer.models.layers import ulysses_attn

    registry = {}
    monkeypatch.setattr(modeling_utils, "ALL_ATTENTION_FUNCTIONS", registry)
    monkeypatch.setattr(modeling_flash_attention_utils, "_flash_attention_forward", None)
    monkeypatch.setitem(sys.modules, "flash_attn", SimpleNamespace(flash_attn_varlen_func=object()))
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ulysses_attn, "ULYSSES_PARAMS", {})
    local = torch.randn(1, 2, 3, 8)
    attention = Mock(return_value=local.transpose(1, 2).squeeze(0))
    monkeypatch.setattr(ulysses_attn, "ulysses_flash_attn_varlen_func", attention)
    ulysses_attn.substitute_hf_ulysses_attn(object())
    ulysses_attn.update_ulysses_params(torch.tensor([0, 6]), 6)

    registry["flash_attention_2"](SimpleNamespace(is_causal=True), local, local, local, sliding_window=window)
    assert attention.call_args.kwargs["window_size"] == expected
    assert attention.call_args.kwargs["max_seqlen_k"] == 6


@pytest.mark.parametrize(("q", "kv", "size", "copies"), [(32, 4, 8, 2), (12, 3, 4, 4), (24, 6, 4, 2), (32, 8, 4, 1)])
def test_minimal_head_replication(q, kv, size, copies):
    assert _kv_repeats(q, kv, size) == copies


@pytest.mark.parametrize(("q", "kv", "size"), [(6, 4, 2), (6, 3, 4)])
def test_incompatible_head_geometry(q, kv, size):
    with pytest.raises(ValueError, match="divisible"):
        _kv_repeats(q, kv, size)


def test_hf_configuration_is_local_to_selected_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    kwargs = dict(
        vocab_size=80,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=48,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=1,
    )
    first, second = [Qwen3ForCausalLM(Qwen3Config(**kwargs)) for _ in range(2)]
    first.config._attn_implementation = second.config._attn_implementation = "flash_attention_2"
    builtin = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
    original = first.config.to_dict()
    with (
        patch("prime_rl.trainer.packed_ulysses.dist.get_world_size", return_value=2),
        patch("prime_rl.trainer.packed_ulysses._load_kernel", return_value=(_packed_sdpa, 2)),
    ):
        assert configure_packed_ulysses(first, object())
        second.model.rotary_emb.rope_type = "dynamic"
        with pytest.raises(ValueError, match="shard-independent RoPE"):
            configure_packed_ulysses(second, object())
    assert first.config.to_dict() == original
    assert second.model.layers[0].self_attn.config is second.config
    assert second.config._attn_implementation == first.config._attn_implementation == "flash_attention_2"
    assert first.model.layers[0].self_attn.config._attn_implementation == "prime_packed_ulysses"
    assert ALL_ATTENTION_FUNCTIONS["flash_attention_2"] is builtin


def test_custom_llama_is_left_to_its_existing_cp_backend():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=32,
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(config)
    model.model.layers[0].self_attn = torch.nn.Identity()
    with patch("prime_rl.trainer.packed_ulysses.dist.get_world_size", return_value=2):
        assert not configure_packed_ulysses(model, object())
    assert not hasattr(model, "supports_packed_context_parallel")
