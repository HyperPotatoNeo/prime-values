from contextlib import nullcontext

import pytest
import torch

from prime_rl.trainer.models.layers.attn import FlashAttention
from prime_rl.utils.sequence import (
    get_cu_seqlens_from_position_ids,
    validate_batched_varlen_mask,
)


class _StubFlashAttention:
    def __init__(self) -> None:
        self.calls = 0
        self.is_causal = True

    def _compute_attention(self, q, k, v, *args, **kwargs):
        self.calls += 1
        return torch.zeros_like(q)


class _StubRingFlashAttention(_StubFlashAttention):
    def _compute_attention(self, q, k, v, *args, **kwargs):
        return super()._compute_attention(q, k, v, *args, **kwargs)

    _compute_attention.requires_single_row = True


def _assert_metadata(cu_seqlens, max_seqlen, expected_offsets, expected_max):
    assert isinstance(cu_seqlens, torch.Tensor)
    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens.device.type == "cpu"
    assert cu_seqlens.tolist() == expected_offsets
    assert isinstance(max_seqlen, int) and not isinstance(max_seqlen, bool)
    assert max_seqlen == expected_max


def test_nonzero_continuation_at_each_physical_row_start():
    pos = torch.tensor([[2, 3, 4], [5, 6, 7]], dtype=torch.long)
    cu, max_len = get_cu_seqlens_from_position_ids(pos, input_shape=(2, 3))
    _assert_metadata(cu, max_len, [0, 3, 6], 3)


def test_interior_position_resets_differing_by_row():
    pos = torch.tensor([[0, 1, 0, 1, 2], [0, 0, 1, 0, 1]], dtype=torch.long)
    cu, max_len = get_cu_seqlens_from_position_ids(pos, input_shape=(2, 5))
    _assert_metadata(cu, max_len, [0, 2, 5, 6, 8, 10], 3)


def test_broadcast_and_noncontiguous_expanded_positions():
    base = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)
    expanded = base.expand(3, 4)
    assert not expanded.is_contiguous()
    for pos in (base, expanded):
        cu, max_len = get_cu_seqlens_from_position_ids(pos, input_shape=(3, 4))
        _assert_metadata(cu, max_len, [0, 2, 4, 6, 8, 10, 12], 2)


def test_single_row_shape_compatibility():
    pos = torch.tensor([[0, 1, 0, 1, 2]], dtype=torch.long)
    cu, max_len = get_cu_seqlens_from_position_ids(pos, input_shape=(1, 5))
    _assert_metadata(cu, max_len, [0, 2, 5], 3)


@pytest.mark.parametrize(
    ("pos_shape", "input_shape"),
    [((2, 4), (3, 4)), ((1, 3), (2, 4)), ((2, 5), (2, 4))],
)
def test_bad_broadcast_sizes_raise_value_error(pos_shape, input_shape):
    pos = torch.zeros(pos_shape, dtype=torch.long)
    with pytest.raises(ValueError):
        get_cu_seqlens_from_position_ids(pos, input_shape=input_shape)


@pytest.mark.parametrize("use_inference_mode", [False, True])
def test_attention_core_rejects_mutated_terminal_offset(use_inference_mode):
    ctx = torch.inference_mode() if use_inference_mode else nullcontext()
    with ctx:
        pos = torch.tensor([[0, 1, 0, 1], [0, 1, 2, 0]], dtype=torch.long)
        cu, max_len = get_cu_seqlens_from_position_ids(pos, input_shape=(2, 4))
        _assert_metadata(cu, max_len, [0, 2, 4, 7, 8], 3)
        q, k, v = (torch.randn(2, 4, 2, 8) for _ in range(3))
        stub = _StubFlashAttention()

        out = FlashAttention._attention_core(stub, q, k, v, cu, max_len)
        assert stub.calls == 1
        assert out.shape == (2, 4, 16)
        assert out.dtype == q.dtype

        cu[-1] = cu[-1] + 1
        with pytest.raises((ValueError, AssertionError, RuntimeError)):
            FlashAttention._attention_core(stub, q, k, v, cu, max_len)
        assert stub.calls == 1


@pytest.mark.parametrize(
    "attention_mask",
    [
        None,
        torch.ones(2, 4, dtype=torch.long),
    ],
)
def test_validate_batched_varlen_mask_accepts_valid_inputs(attention_mask):
    inputs = torch.zeros(2, 4, dtype=torch.long)
    validate_batched_varlen_mask(attention_mask, inputs, "flash_attention_2")


@pytest.mark.parametrize(
    "attention_mask",
    [
        torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long),
        torch.ones(2, 3, dtype=torch.long),
        torch.ones(3, 4, dtype=torch.long),
        torch.ones(2, 1, 4, 4, dtype=torch.float32),
    ],
)
def test_validate_batched_varlen_mask_rejects_invalid_masks(attention_mask):
    inputs = torch.zeros(2, 4, dtype=torch.long)
    with pytest.raises(ValueError):
        validate_batched_varlen_mask(attention_mask, inputs, "flash_attention_2")


def test_ring_requires_single_row_rejects_batched_inputs():
    stub = _StubRingFlashAttention()
    assert stub._compute_attention.__func__.requires_single_row is True

    pos_batched = torch.tensor([[0, 1, 0, 1], [0, 1, 2, 0]], dtype=torch.long)
    cu_batched, max_len_batched = get_cu_seqlens_from_position_ids(pos_batched, input_shape=(2, 4))
    q_b, k_b, v_b = (torch.randn(2, 4, 2, 8) for _ in range(3))

    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        FlashAttention._attention_core(stub, q_b, k_b, v_b, cu_batched, max_len_batched)
    assert stub.calls == 0

    pos_single = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)
    cu_single, max_len_single = get_cu_seqlens_from_position_ids(pos_single, input_shape=(1, 4))
    q_s, k_s, v_s = (torch.randn(1, 4, 2, 8) for _ in range(3))

    out = FlashAttention._attention_core(stub, q_s, k_s, v_s, cu_single, max_len_single)
    assert stub.calls == 1
    assert out.shape == (1, 4, 16)
