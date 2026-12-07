from contextlib import nullcontext

import pytest
import torch

from prime_rl.utils.sequence import (
    PackedSequenceMetadata,
    prepare_packed_sequence_metadata,
)

CPU = torch.device("cpu")
ERR = (ValueError, TypeError, AssertionError)


def _handwritten(**overrides) -> PackedSequenceMetadata:
    base = dict(
        lengths=(2, 3),
        offsets=(0, 2, 5),
        max_seqlen=3,
        cu_seqlens=torch.tensor([0, 2, 5], dtype=torch.int32),
    )
    return PackedSequenceMetadata(**(base | overrides))


def test_handwritten_valid_and_shape_mismatches():
    meta = _handwritten()
    meta.validate_shape(1, 5, CPU)
    with pytest.raises(ERR):
        meta.validate_shape(2, 5, CPU)
    with pytest.raises(ERR):
        meta.validate_shape(1, 4, CPU)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"cu_seqlens": torch.tensor([0, 2, 6], dtype=torch.int32)}, id="wrong-terminal-offset"),
        pytest.param({"cu_seqlens": torch.tensor([0, 3, 5], dtype=torch.int32)}, id="malformed-interior-offset"),
        pytest.param({"max_seqlen": 2}, id="bad-max-seqlen"),
        pytest.param({"offsets": (0, 1, 5)}, id="invalid-host-offsets"),
        pytest.param({"cu_seqlens": torch.tensor([0, 2, 5], dtype=torch.int64)}, id="wrong-dtype"),
    ],
)
def test_handwritten_rejects_invalid_metadata(overrides):
    with pytest.raises(ERR):
        _handwritten(**overrides).validate_shape(1, 5, CPU)


@pytest.mark.parametrize("ctx", [nullcontext, torch.inference_mode], ids=["ordinary", "inference-mode"])
@pytest.mark.parametrize("idx,val", [(1, 1), (-1, 4)], ids=["interior-edit", "terminal-edit"])
def test_factory_accepts_then_rejects_inplace_edit(ctx, idx, val):
    with ctx():
        meta = prepare_packed_sequence_metadata([2, 3], total_tokens=5, device="cpu")
        meta.validate_shape(1, 5, CPU)
        meta.cu_seqlens[idx] = val
        with pytest.raises(ERR):
            meta.validate_shape(1, 5, CPU)


def test_repeated_factory_checks_avoid_host_sync_and_tensor_compare(monkeypatch):
    meta = prepare_packed_sequence_metadata([2, 3], total_tokens=5, device="cpu")
    meta.validate_shape(1, 5, CPU)
    for target, attr in (
        (torch.Tensor, "item"),
        (torch.Tensor, "tolist"),
        (torch.Tensor, "__eq__"),
        (torch.Tensor, "__ne__"),
        (torch, "equal"),
        (torch, "eq"),
        (torch, "ne"),
    ):
        monkeypatch.setattr(target, attr, lambda *_, **__: pytest.fail("unexpected sync or tensor compare"))
    for _ in range(3):
        meta.validate_shape(1, 5, CPU)
