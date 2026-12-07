import math
import zipfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from internal.elastic_run.checkpoint_stream import WINDOW, TensorArena, WindowReader, _check_chunks


def test_checkpoint_stream_roundtrip_and_corruption(tmp_path):
    shape = (10, 512, 512)
    expected = torch.arange(1, math.prod(shape) + 1, dtype=torch.float32).reshape(shape)
    assert expected.nbytes > WINDOW

    ckpt_dir = tmp_path / "ckpt"
    dcp.save(
        {"app": {"experts": expected}},
        storage_writer=dcp.FileSystemWriter(ckpt_dir),
        no_dist=True,
    )

    arena = TensorArena(tmp_path, max_disk_bytes=32 << 20)
    try:
        with arena:
            restored = torch.empty(shape, dtype=torch.float32).transpose(1, 2)
            assert not restored.is_contiguous()
            assert restored.untyped_storage().data_ptr() in arena.maps

            reader = WindowReader(ckpt_dir, arena)
            dcp.load({"app": {"experts": restored}}, storage_reader=reader, no_dist=True)
            reader.verify_transfers()

            assert reader.loaded_bytes == expected.nbytes
            assert arena.allocated >= expected.nbytes
            assert arena.writebacks > 0

            reader.compare_tensor("app.experts", restored)
            assert reader.compared_bytes == expected.nbytes
            assert torch.equal(restored, expected)

            record = reader._record(next(iter(reader.transferred)))
            with record.path.open("r+b") as stream:
                stream.seek(record.data_start + expected.nbytes - 1)
                corrupted = stream.read(1)[0] ^ 0xFF
                stream.seek(record.data_start + expected.nbytes - 1)
                stream.write(bytes([corrupted]))

            corrupt_reader = WindowReader(ckpt_dir, arena)
            with pytest.raises((zipfile.BadZipFile, ValueError)):
                corrupt_reader.compare_tensor("app.experts", restored)
    finally:
        arena.close()


@pytest.mark.parametrize("tied", [True, False])
def test_materialize_validation_model_preserves_parameter_sharing(tied: bool):
    from prime_rl.trainer.model import _materialize_validation_model

    model = nn.Module()
    model.a, model.b = nn.Module(), nn.Module()
    shared = nn.Parameter(torch.empty(2, 2, device="meta"))
    model.a.weight = shared
    model.b.weight = shared if tied else nn.Parameter(torch.empty(2, 2, device="meta"))

    _materialize_validation_model(model, device="cpu")

    assert model.a.weight.device.type == "cpu"
    assert model.b.weight.device.type == "cpu"
    assert (model.a.weight is model.b.weight) is tied

    w_a = torch.ones(2, 2)
    w_b = torch.full((2, 2), 2.0)
    model.load_state_dict({"a.weight": w_a, "b.weight": w_b})

    expected_a = w_b if tied else w_a
    assert torch.equal(model.a.weight, expected_a)
    assert torch.equal(model.b.weight, w_b)


def test_compare_tensor_catches_shifted_noncontiguous_record(tmp_path, monkeypatch):
    import dataclasses
    import pickle

    from torch.distributed.checkpoint.metadata import MetadataIndex

    base = torch.arange(1, 11 * 515 * 517 + 1, dtype=torch.float32).reshape(11, 515, 517)
    view = base[1:, 1:513, 1:514].transpose(1, 2)
    assert not view.is_contiguous() and view.storage_offset() > 0 and view.nbytes > WINDOW

    ckpt_dir = tmp_path / "ckpt"
    metadata = dcp.save(
        {"app": {"experts": view}},
        storage_writer=dcp.FileSystemWriter(ckpt_dir),
        no_dist=True,
    )
    idx = MetadataIndex("app.experts", torch.Size((0, 0, 0)))
    info = metadata.storage_data[idx]
    shard_path = ckpt_dir / info.relative_path
    with shard_path.open("wb") as stream:
        torch.save(view, stream)
    metadata.storage_data[idx] = dataclasses.replace(info, offset=0, length=shard_path.stat().st_size)
    with (ckpt_dir / ".metadata").open("wb") as stream:
        pickle.dump(metadata, stream)

    arena = TensorArena(tmp_path, max_disk_bytes=32 << 20)
    try:
        with arena:
            restored = torch.empty(view.shape, dtype=view.dtype)
            assert restored.untyped_storage().data_ptr() in arena.maps

            reader = WindowReader(ckpt_dir, arena, metadata)
            orig_record = reader._record
            good_record = orig_record(idx)
            bad_record = dataclasses.replace(good_record, data_start=good_record.data_start - view.element_size())
            monkeypatch.setattr(
                reader, "_record", lambda item_idx: bad_record if item_idx == idx else orig_record(item_idx)
            )

            dcp.load({"app": {"experts": restored}}, storage_reader=reader, no_dist=True)
            reader.verify_transfers()
            assert not torch.equal(restored, view)
            with pytest.raises((AssertionError, ValueError)):
                reader.compare_tensor("app.experts", restored)
    finally:
        arena.close()


def test_canary_catches_missed_transfer_for_zero_moments(tmp_path, monkeypatch):
    shape = (8, 64, 64)
    ckpt_dir = tmp_path / "ckpt"
    dcp.save(
        {
            "app": {
                "optimizers": {
                    "exp_avg": torch.zeros(shape),
                    "exp_avg_sq": torch.zeros(shape),
                }
            }
        },
        storage_writer=dcp.FileSystemWriter(ckpt_dir),
        no_dist=True,
    )

    arena = TensorArena(tmp_path, max_disk_bytes=8 << 20)
    try:
        with arena:
            exp_avg = torch.zeros(shape, dtype=torch.float32)
            exp_avg_sq = torch.zeros(shape, dtype=torch.float32)
            reader = WindowReader(ckpt_dir, arena)
            monkeypatch.setattr(WindowReader, "transfer", lambda *args, **kwargs: None)

            dcp.load(
                {
                    "app": {
                        "optimizers": {
                            "exp_avg": exp_avg,
                            "exp_avg_sq": exp_avg_sq,
                        }
                    }
                },
                storage_reader=reader,
                no_dist=True,
            )
            reader.verify_transfers()
            with pytest.raises((AssertionError, ValueError)):
                reader.compare_tensor("app.optimizers.exp_avg", exp_avg)
            with pytest.raises((AssertionError, ValueError)):
                reader.compare_tensor("app.optimizers.exp_avg_sq", exp_avg_sq)
    finally:
        arena.close()


def test_compare_tensor_catches_full_storage_transposed_record_with_contiguous_descriptor(tmp_path, monkeypatch):
    import dataclasses
    import pickle

    from torch.distributed.checkpoint.metadata import MetadataIndex

    base = torch.arange(1, 10 * 512 * 513 + 1, dtype=torch.float32).reshape(10, 512, 513)
    saved = base.transpose(1, 2)
    raw_storage_view = base.reshape(saved.shape)
    assert not saved.is_contiguous()
    assert saved.storage_offset() == 0
    assert saved.untyped_storage().nbytes() == saved.nbytes
    assert saved.nbytes > WINDOW

    ckpt_dir = tmp_path / "ckpt"
    metadata = dcp.save(
        {"app": {"experts": saved}},
        storage_writer=dcp.FileSystemWriter(ckpt_dir),
        no_dist=True,
    )
    idx = MetadataIndex("app.experts", torch.Size((0, 0, 0)))
    info = metadata.storage_data[idx]
    shard_path = ckpt_dir / info.relative_path
    with shard_path.open("wb") as stream:
        torch.save(saved, stream)
    metadata.storage_data[idx] = dataclasses.replace(info, offset=0, length=shard_path.stat().st_size)
    with (ckpt_dir / ".metadata").open("wb") as stream:
        pickle.dump(metadata, stream)

    # Verify the on-disk native record is actually > WINDOW, full-storage, and transposed.
    assert metadata.storage_data[idx].length > WINDOW
    with zipfile.ZipFile(shard_path) as archive:
        (data_member,) = [m for m in archive.infolist() if m.filename.endswith("/data/0")]
        assert data_member.file_size == saved.nbytes

    arena = TensorArena(tmp_path, max_disk_bytes=32 << 20)
    try:
        with arena:
            restored = torch.empty(saved.shape, dtype=saved.dtype)
            assert restored.untyped_storage().data_ptr() in arena.maps

            reader = WindowReader(ckpt_dir, arena, metadata)
            orig_record = reader._record
            good_record = orig_record(idx)
            assert good_record.shape == tuple(saved.shape)
            assert good_record.strides == tuple(saved.stride())
            assert not torch.empty_strided(good_record.shape, good_record.strides, device="meta").is_contiguous()

            contiguous_strides = tuple(torch.empty(saved.shape, dtype=saved.dtype, device="meta").stride())
            assert contiguous_strides != good_record.strides
            bad_record = dataclasses.replace(good_record, strides=contiguous_strides)
            monkeypatch.setattr(
                reader,
                "_record",
                lambda item_idx: bad_record if item_idx == idx else orig_record(item_idx),
            )

            dcp.load({"app": {"experts": restored}}, storage_reader=reader, no_dist=True)
            reader.verify_transfers()

            # Prove numerically that the bad descriptor loaded raw storage order instead of saved.
            assert not torch.equal(restored, saved)
            assert torch.equal(restored, raw_storage_view)

            # Must fail specifically for state mismatch, not an unrelated error.
            with pytest.raises(ValueError, match=r"^Ordinary consumer state differs at app\.experts$"):
                reader.compare_tensor("app.experts", restored)
            assert reader.compared_bytes == 0

            # Control check: the same patched reader must accept the true transposed tensor,
            # disproving false passes from broken checkpoint/fixture or unrelated exceptions.
            clean_reader = WindowReader(ckpt_dir, arena, metadata)
            expected = torch.empty(saved.shape, dtype=saved.dtype)
            assert expected.untyped_storage().data_ptr() in arena.maps
            dcp.load({"app": {"experts": expected}}, storage_reader=clean_reader, no_dist=True)
            clean_reader.verify_transfers()
            assert torch.equal(expected, saved)

            reader.compare_tensor("app.experts", expected)
            assert reader.compared_bytes == saved.nbytes
    finally:
        arena.close()


@pytest.mark.parametrize(
    ("size", "specs", "expect_overlap"),
    [
        pytest.param(
            (6, 4),
            [((4, 0), (2, 4)), ((1, 0), (3, 4)), ((0, 0), (1, 4))],
            False,
            id="reverse-order",
        ),
        pytest.param(
            (6, 4),
            [((0, 0), (2, 4)), ((1, 0), (2, 4)), ((4, 0), (2, 4))],
            True,
            id="interior-overlap-with-equal-volume-gap",
        ),
        pytest.param(
            (2, 6, 3),
            [((0, 4, 0), (2, 2, 3)), ((0, 0, 0), (2, 4, 3))],
            False,
            id="nonleading-dimension",
        ),
        pytest.param(
            (4, 6),
            [((0, 0), (4, 3)), ((0, 3), (4, 3)), ((1, 1), (0, 2))],
            False,
            id="zero-volume-chunk-ignored",
        ),
        pytest.param(
            (4, 4),
            [((0, 0), (2, 4)), ((2, 0), (2, 2)), ((2, 2), (2, 2))],
            False,
            id="mixed-axis-fallback-valid",
        ),
        pytest.param(
            (4, 4),
            [((0, 0), (2, 4)), ((1, 0), (2, 2)), ((2, 2), (2, 2))],
            True,
            id="mixed-axis-fallback-same-volume-overlap",
        ),
    ],
)
def test_check_chunks_partitions(size, specs, expect_overlap):
    entry = SimpleNamespace(
        size=size,
        chunks=[SimpleNamespace(offsets=offsets, sizes=sizes) for offsets, sizes in specs],
    )
    if expect_overlap:
        with pytest.raises(ValueError, match="overlapping"):
            _check_chunks(entry)
    else:
        _check_chunks(entry)
