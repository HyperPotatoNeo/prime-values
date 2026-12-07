"""Exercise real worker artifacts through packed, checkpointed learner replay on CPU."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from prime_rl.inference.vllm.replay_capture import Recorder, _RecordWriter
from prime_rl.trainer.rl.sampler_replay import SamplerReplay
from prime_rl.utils.replay_files import record_path, replay_key, settle_group, write_metadata


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3)
        self.layers = nn.ModuleList([checkpoint_wrapper(nn.Linear(3, 3, bias=False)) for _ in range(2)])
        self.norm = nn.LayerNorm(3)

    def forward(self, hidden):
        for layer in self.layers:
            hidden = layer(hidden).tanh()
        return self.norm(hidden)


def publish(root, group, tokens, prompt, states):
    key = replay_key(group, uuid4())
    writer = _RecordWriter(root, states.shape[1], states.shape[2])
    ids = torch.tensor(tokens[:-1], dtype=torch.int32)
    writer.write(key, 0, states[:1], ids[:1])
    writer.write(key, 1, states[1:], ids[1:])
    writer.finish([key])
    write_metadata(root, key, prompt, tokens)
    return key


def test_replayed_forward_atw_and_checkpointed_gradient_match_explicit_substitutions(tmp_path):
    import copy

    torch.manual_seed(13)
    decoder = Decoder()
    reference = copy.deepcopy(decoder)
    replay = SamplerReplay(decoder, 0.8, tmp_path)
    states = torch.randn(4, 4, 3).bfloat16()
    # Physical actions begin at index 2; only action 3 has nonzero RL credit.
    key = publish(tmp_path, uuid4(), [2, 4, 7, 1, 8], 2, states)
    batch = dict(
        input_ids=torch.tensor([[9, 2, 4, 7, 1, 8, 1, 1]]),
        loss_mask=torch.tensor([[False, False, False, True, True, True, False, False]]),
        rl_weights=torch.tensor([[0, 0, 0, 0, 1, 0, 0, 0]]),
        sequence_lengths=[1, 5, 2],
        replay_keys=[None, key, None],
    )
    members = batch["loss_mask"] & (batch["rl_weights"] != 0)
    source = torch.randn(1, 8, 3)
    hidden = source.clone().requires_grad_()
    expected_hidden = source.clone().requires_grad_()
    rows = torch.arange(1, 5)

    def substitute(x, indices, recorded):
        # Independent differentiable reference. Scatter the detached difference
        # into the live tensor, then add the correction on the residual path.
        diff = torch.zeros_like(x)
        diff[0, indices] = recorded.float() - x[0, indices].detach()
        return x + diff

    x = expected_hidden
    cosine = []
    for i, layer in enumerate(reference.layers):
        x = layer(substitute(x, rows, states[:, i])).tanh()
        cosine.append(torch.nn.functional.cosine_similarity(x[0, rows], states[:, i + 1].float()))
    x = reference.norm(substitute(x, rows, states[:, 2]))
    expected = substitute(x, rows[1:], states[1:, -1])
    distance = (1 - torch.stack(cosine).min(dim=0).values).clamp_min(0)
    expected_atw = (1 - distance[2] / 0.8).clamp_min(0)
    grad_out = torch.randn_like(expected)
    expected.backward(grad_out)

    for _ in replay.batches([batch], device="cpu"):
        out = decoder(hidden)
        trust = replay.weights(members)
        torch.testing.assert_close(out, expected, rtol=0, atol=5e-7)
        torch.testing.assert_close(trust[members], expected_atw.detach()[None])
        torch.testing.assert_close(replay.distance[members], distance[2].detach()[None])
        assert not trust.requires_grad
        out.backward(grad_out)
        replay.release()
    torch.testing.assert_close(hidden.grad, expected_hidden.grad, atol=3e-6, rtol=3e-6)
    for p, q in zip(decoder.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-6)
    # An identical batch can be repeated from an earlier durable checkpoint.
    for _ in replay.batches([batch], device="cpu"):
        torch.testing.assert_close(decoder(source), expected, atol=5e-7, rtol=0)
        replay.weights(members)


def test_record_binding_truncation_and_late_discard(tmp_path):
    group = uuid4()
    tokens = [10, 11, 12, 13]
    states = torch.randn(3, 4, 3).bfloat16()
    key = publish(tmp_path, group, tokens, 2, states)
    # Settlement may race with the worker finish and API publication for a rejected sibling.
    settle_group(tmp_path, group, [key])
    discarded = publish(tmp_path, group, tokens, 2, states)
    assert not any(record_path(tmp_path, discarded).parent.glob(discarded[33:] + "*"))
    replay = SamplerReplay(Decoder(), 0.25, tmp_path)
    batch = dict(
        input_ids=torch.tensor([[10, 11]]),
        loss_mask=torch.zeros(1, 2, dtype=torch.bool),
        replay_keys=[key],
        sequence_lengths=[2],
    )
    for _ in replay.batches([batch], device="cpu"):
        assert replay.records is None
        assert replay.weights(batch["loss_mask"]).numel() == 2
    batch.update(input_ids=torch.tensor([[10, 11, 55]]), loss_mask=torch.tensor([[False, False, True]]))
    batch["sequence_lengths"] = [3]
    with pytest.raises(ValueError, match="Packed tokens"):
        list(replay.batches([batch], device="cpu"))
    batch["input_ids"][0, -1] = 12
    path = record_path(tmp_path, key)
    with path.with_suffix(".ids").open("r+b") as ids:
        ids.seek(-8, 2)
        ids.write(bytes(4))
    with pytest.raises(ValueError, match="Worker predictor"):
        list(replay.batches([batch], device="cpu"))


def test_chunked_prefill_reorder_and_preempted_prefix_rows():
    first, second = [replay_key(uuid4(), uuid4()) for _ in range(2)]
    recorder = object.__new__(Recorder)
    recorder.active_keys, recorder.requests = set(), {}
    requests = {
        k: SimpleNamespace(sampling_params=SimpleNamespace(extra_args={"replay_key": k})) for k in (first, second)
    }
    batch = SimpleNamespace(req_ids=[first, second], num_computed_tokens_cpu=[0, 0])
    runner = SimpleNamespace(input_batch=batch, requests=requests)
    assert recorder._spans(runner, [0, 3, 5]) == [(first, 0, 0, 3), (second, 0, 3, 5)]
    batch.req_ids, batch.num_computed_tokens_cpu = [second, first], [0, 3]
    assert recorder._spans(runner, [0, 4, 5]) == [(second, 0, 0, 4), (first, 3, 4, 5)]


def test_consumption_binds_run_and_retires_after_or_before_worker_completion(tmp_path, monkeypatch):
    from prime_rl.utils.replay_files import (
        FIXED_CONSUMER_ENV,
        bind_fixed_consumer,
        require_fixed_consumer,
        retire_records,
    )

    root = tmp_path / "captures"
    out = tmp_path / "run"
    binding = bind_fixed_consumer(root, out)
    with pytest.raises(ValueError, match="owning.*launcher"):
        require_fixed_consumer(root, out)
    monkeypatch.setenv(FIXED_CONSUMER_ENV, binding[FIXED_CONSUMER_ENV])
    require_fixed_consumer(root, out)
    with pytest.raises(ValueError, match="owning.*launcher"):
        require_fixed_consumer(root, tmp_path / "other")
    monkeypatch.setenv("PRIME_ELASTIC_CONTEXT", "managed")
    with pytest.raises(ValueError, match="owning.*launcher"):
        require_fixed_consumer(root, out)
    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT")
    group = uuid4()
    tokens = [10, 11, 12]
    states = torch.ones(2, 3, 4, dtype=torch.bfloat16)
    completed = publish(root, group, tokens, 1, states)
    late = replay_key(group, uuid4())
    writer = _RecordWriter(root, 3, 4)
    writer.write(late, 0, states, torch.tensor(tokens[:-1], dtype=torch.int32))
    write_metadata(root, late, 1, tokens)
    settle_group(root, group, [late, completed])
    retire_records(root, [late, completed, late])
    assert record_path(root, late).with_suffix(".pending").exists()
    writer.finish([late])
    retire_records(root, [late, completed])
    for key in (completed, late):
        assert [p.suffix for p in record_path(root, key).parent.glob(key[33:] + "*")] == [".retired"]
    bind_fixed_consumer(root, out)
    with pytest.raises(ValueError, match="owning.*launcher"):
        require_fixed_consumer(root, out)


@pytest.mark.parametrize("change", ["activation", "predictor_id", "missing_row"])
def test_recomputed_prefix_must_match_without_poisoning_other_requests(tmp_path, change):
    from prime_rl.utils.replay_files import replay_capture_valid

    group = uuid4()
    good, bad = [replay_key(group, uuid4()) for _ in range(2)]
    states = torch.randn(5, 4, 3).bfloat16()
    ids = torch.arange(5, dtype=torch.int32)
    writer = _RecordWriter(tmp_path, 4, 3)
    for key in (good, bad):
        writer.write(key, 0, states[:3], ids[:3])
    changed_states, changed_ids = states[1:4].clone(), ids[1:4].clone()
    if change == "activation":
        changed_states[1, 1, 2] += 1
    elif change == "predictor_id":
        changed_ids[1] += 1
    writer.write(bad, 4 if change == "missing_row" else 1, changed_states, changed_ids)
    writer.write(good, 1, states[1:4], ids[1:4])
    for key in (good, bad):
        writer.write(key, 4, states[4:], ids[4:])
    writer.finish([bad, good])
    assert not replay_capture_valid(tmp_path, bad, timeout=0)
    assert replay_capture_valid(tmp_path, good, timeout=0)
    received = torch.from_file(str(record_path(tmp_path, good)), size=states.numel(), dtype=states.dtype)
    assert torch.equal(received.reshape_as(states), states)
    assert not record_path(tmp_path, bad).exists()
    assert not record_path(tmp_path, bad).with_suffix(".pending").exists()
