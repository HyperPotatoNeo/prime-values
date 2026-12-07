from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest

from prime_rl.configs.shared import FileSystemTransportConfig
from prime_rl.trainer.batch import prepare_batch
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.transport import setup_micro_batch_receiver, setup_micro_batch_sender
from prime_rl.transport.filesystem import decode_rank_file
from prime_rl.transport.types import EncodedTensor, MicroBatch, TrainingSample


def _batch(names, lengths):
    n = len(names)
    return MicroBatch(
        input_ids=list(range(n)),
        loss_mask=[True] * n,
        advantages=[1.0] * n,
        inference_logprobs=[-0.3] * n,
        position_ids=list(range(n)),
        sequence_lengths=lengths,
        temperatures=[1.0] * n,
        env_names=names,
        run_step=7,
        mm_kwargs={"image": EncodedTensor("uint8", [3], b"abc")},
    )


def test_rank_files_read_dense_and_compact_rows(tmp_path: Path):
    batch = _batch(["math"] * 32 + ["算数"] * 20 + [""] * 8, [32, 20, 8])
    mixed = msgspec.structs.replace(batch, env_names=["a", "b"] * 30)
    rows = [batch, mixed]
    encode = msgspec.msgpack.encode
    original = encode(rows)
    config = FileSystemTransportConfig()
    writer = setup_micro_batch_sender(tmp_path, 1, 0, config)
    reader = setup_micro_batch_receiver(tmp_path, 0, 0, config)

    writer.send([rows])
    payload = (tmp_path / "rollouts/step_0/rank_0.bin").read_bytes()
    assert len(payload) < len(original)
    with pytest.raises(msgspec.ValidationError):
        msgspec.msgpack.decode(payload, type=list[MicroBatch])
    assert encode(reader.receive()) == original == encode(rows)

    writer.send([[mixed]])
    assert (tmp_path / "rollouts/step_1/rank_0.bin").read_bytes() == encode([mixed])
    assert reader.receive() == [mixed]

    # Historical positional rows can omit every trailing optional field.
    legacy = encode([msgspec.structs.astuple(batch)[:8]])
    assert decode_rank_file(legacy) == msgspec.msgpack.decode(legacy, type=list[MicroBatch])


@pytest.mark.parametrize("names,lengths", [(["x"], [10, 10]), (["x"], [10**12]), (["x", "y"], [21, -1])])
def test_compact_rank_file_rejects_invalid_spans(names, lengths):
    batch = msgspec.structs.replace(_batch(["x"] * 20, [20]), env_names=names, sequence_lengths=lengths)
    with pytest.raises(msgspec.ValidationError):
        decode_rank_file(msgspec.msgpack.encode([{"seq_env_v1": batch}]))


@pytest.mark.parametrize("multimodal", [False, True])
def test_packed_receiver_accepts_native_position_resets_including_padding(tmp_path, multimodal):
    sample = TrainingSample(
        token_ids=[1, 2, 3],
        mask=[False, False, True],
        logprobs=[0.0, 0.0, -0.5],
        advantages=[0.0, 0.0, 1.0],
        temperatures=[1.0] * 3,
        env_name="env",
        mm_token_type_ids=[0, 1, 0] if multimodal else None,
        mm_kwargs={"pixels": EncodedTensor("uint8", [3], b"abc")} if multimodal else None,
    )
    samples = [sample] if multimodal else [sample, sample]
    packed = prepare_batch(samples, 8, 1, [0] * len(samples), 1, sum, pad_to_multiple_of=8)
    config = FileSystemTransportConfig()
    setup_micro_batch_sender(tmp_path, 1, 0, config).send(packed)
    (received,) = setup_micro_batch_receiver(tmp_path, 0, 0, config).receive()
    converted = DataLoader._micro_batch_to_tensor(SimpleNamespace(), received)
    assert converted["sequence_lengths"] == ([3, 5] if multimodal else [3, 3, 2])
    assert converted["position_ids"].tolist() == [[p for n in received.sequence_lengths for p in range(n)]]
    if multimodal:
        assert converted["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0, 0, 0, 0]]
        assert converted["mm_kwargs"]["pixels"].tolist() == [97, 98, 99]


@pytest.mark.parametrize(
    "lengths,positions",
    [
        ([6], [0, 1, 2, 0, 1, 2]),  # hidden second physical sequence
        ([3, 3], [0, 1, 2, 3, 4, 5]),  # invented second boundary
        ([2, 4], [0, 1, 2, 0, 1, 2]),  # right count, wrong location
        ([3, 3], [1, 0, 2, 0, 1, 2]),  # first sequence lacks a reset
        ([3, 3], [0, 1, 2, 0, 1]),  # truncated position stream
    ],
)
def test_packed_receiver_rejects_disagreeing_physical_boundaries(lengths, positions):
    batch = _batch(["env"] * 6, lengths)
    batch.position_ids = positions
    batch.loss_mask = [False] * 6
    batch.ce_weights = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="position (resets|IDs)"):
        DataLoader._micro_batch_to_tensor(SimpleNamespace(), batch)
