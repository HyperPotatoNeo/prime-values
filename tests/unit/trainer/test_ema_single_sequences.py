from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from prime_rl.trainer.rl.ema_transport import _score_single_sequences
from prime_rl.trainer.rl.loss import shift_tensor_right
from prime_rl.utils.sequence import prepare_packed_sequence_metadata


def _make_packed_record():
    # Three packed sequences of lengths [3, 2, 3] (total_tokens=8).
    ids = torch.tensor([[1, 2, 3, 10, 20, 100, 200, 300]], dtype=torch.long)
    positions = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2]], dtype=torch.long)
    labels = torch.tensor([[0, 1, 0, 2, 1, 0, 3, 0]], dtype=torch.long)
    temperature = torch.tensor([[1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0]], dtype=torch.float32)
    metadata = prepare_packed_sequence_metadata([3, 2, 3], total_tokens=8, device=ids.device)
    return ids, positions, labels, temperature, metadata


def _causal_sum_oracle(
    model,
    ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    labels: torch.Tensor,
    temperature: torch.Tensor,
    prediction_rows: torch.Tensor | None = None,
    packing_metadata=None,
    shift: bool = True,
) -> torch.Tensor:
    """Deterministic causal scorer whose prefix sums expose cross-sequence mixing and shift bugs."""
    assert ids.ndim == 2 and ids.shape[0] == 1
    assert positions.shape == ids.shape
    assert labels.shape == ids.shape
    assert temperature.shape == ids.shape
    if packing_metadata is not None:
        packing_metadata.validate_shape(*ids.shape, ids.device)
        assert packing_metadata.lengths == (ids.shape[1],)
        assert packing_metadata.offsets == (0, ids.shape[1])

    scores = (
        torch.cumsum(ids.to(torch.float32), dim=1) + positions.to(torch.float32) + labels.to(torch.float32)
    ) / temperature.to(torch.float32)

    if prediction_rows is not None:
        assert prediction_rows.ndim == 1
        masked = torch.zeros_like(scores)
        if prediction_rows.numel() > 0:
            assert int(prediction_rows.min()) >= 0
            assert int(prediction_rows.max()) < ids.shape[1]
            masked[:, prediction_rows] = scores[:, prediction_rows]
        scores = masked

    return shift_tensor_right(scores) if shift else scores


def test_packed_sequences_isolate_causal_context_and_preserve_boundary_shift():
    assert not (dist.is_available() and dist.is_initialized())
    ids, positions, labels, temperature, metadata = _make_packed_record()

    scores = _score_single_sequences(
        _causal_sum_oracle,
        object(),
        ids,
        positions,
        labels=labels,
        temperature=temperature,
        packing_metadata=metadata,
        prediction_rows=None,
    )

    # Hand-calculated per-sequence unshifted scores:
    #   seq 0 (0:3): [(1+0+0)/1, (3+1+1)/1, (6+2+0)/2]       = [1, 5, 4]
    #   seq 1 (3:5): [(10+0+2)/1, (30+1+1)/2]                = [12, 16]
    #   seq 2 (5:8): [(100+0+0)/1, (300+1+3)/2, (600+2+0)/1] = [100, 152, 602]
    # Concatenated then shifted right by 1 so seq 0's last score (4) lands at index 3
    # and seq 1's last score (16) lands at index 5:
    expected = torch.tensor([[0.0, 1.0, 5.0, 4.0, 12.0, 16.0, 100.0, 152.0]], dtype=torch.float32)
    assert scores.shape == ids.shape
    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, expected, rtol=0.0, atol=0.0)


def test_sparse_prediction_rows_rebase_and_preserve_empty_sequence():
    assert not (dist.is_available() and dist.is_initialized())
    ids, positions, labels, temperature, metadata = _make_packed_record()
    # Select rows in seq 0 (1, 2 — including its boundary token) and seq 2 (5, 6),
    # leaving seq 1 (tokens 3, 4) with no selected prediction rows.
    prediction_rows = torch.tensor([1, 2, 5, 6], dtype=torch.long)

    scores = _score_single_sequences(
        _causal_sum_oracle,
        object(),
        ids,
        positions,
        labels=labels,
        temperature=temperature,
        packing_metadata=metadata,
        prediction_rows=prediction_rows,
    )

    # Unshifted masked concat: [0, 5, 4,  0, 0,  100, 152, 0] -> right-shifted:
    expected = torch.tensor([[0.0, 0.0, 5.0, 4.0, 0.0, 0.0, 100.0, 152.0]], dtype=torch.float32)
    assert scores.shape == ids.shape
    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, expected, rtol=0.0, atol=0.0)


def test_single_sequence_shifts_and_preserves_sparse_rows():
    assert not (dist.is_available() and dist.is_initialized())
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    positions = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    labels = torch.tensor([[0, 0, 1, 0]], dtype=torch.long)
    temperature = torch.tensor([[1.0, 1.0, 2.0, 1.0]], dtype=torch.float32)
    metadata = prepare_packed_sequence_metadata([4], total_tokens=4, device=ids.device)
    prediction_rows = torch.tensor([0, 2], dtype=torch.long)

    scores = _score_single_sequences(
        _causal_sum_oracle,
        object(),
        ids,
        positions,
        labels=labels,
        temperature=temperature,
        packing_metadata=metadata,
        prediction_rows=prediction_rows,
    )

    # Unshifted masked: [(1+0+0)/1, 0, (6+2+1)/2, 0] = [1.0, 0.0, 4.5, 0.0] -> right-shifted:
    expected = torch.tensor([[0.0, 1.0, 0.0, 4.5]], dtype=torch.float32)
    assert scores.shape == ids.shape
    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "bad_metadata",
    [None, prepare_packed_sequence_metadata([3, 2], total_tokens=5, device=torch.device("cpu"))],
)
def test_rejects_missing_or_mismatched_packing_metadata_before_running_model(bad_metadata):
    assert not (dist.is_available() and dist.is_initialized())
    ids, positions, labels, temperature, _ = _make_packed_record()
    calls = 0

    def _forbid_score_fn(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("score_fn must not be invoked when packing metadata is missing or invalid")

    with pytest.raises(ValueError):
        _score_single_sequences(
            _forbid_score_fn,
            object(),
            ids,
            positions,
            labels=labels,
            temperature=temperature,
            packing_metadata=bad_metadata,
            prediction_rows=None,
        )

    assert calls == 0
