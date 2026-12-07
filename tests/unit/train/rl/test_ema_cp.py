"""Check packed EMA token scores, projection rows and CP shard boundaries with two Gloo ranks."""

from __future__ import annotations

import math
import socket
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear, PrimeLmOutput
from prime_rl.trainer.rl.ema import score_reference
from prime_rl.trainer.rl.loss import shift_tensor_left, shift_tensor_right
from prime_rl.utils.cp import gather_for_cp_wo_grad, shard_for_cp
from prime_rl.utils.sequence import prepare_packed_sequence_metadata

VOCAB_SIZE = 11
HIDDEN_SIZE = 6
LENGTHS = [3, 4]  # Total 7 tokens (nondivisible by cp=2); record 1 crosses shard boundary (3 -> 4).
POLICY_POSITIONS = [1, 2, 4, 5, 6]


def _packed_causal_mean(x: torch.Tensor, offsets: tuple[int, ...]) -> torch.Tensor:
    out = torch.empty_like(x)
    for start, end in zip(offsets[:-1], offsets[1:]):
        seg = x[:, start:end]
        denom = torch.arange(1, end - start + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        out[:, start:end] = seg.cumsum(dim=1) / denom
    return out


class _TinyPackedModel(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__()
        self.config = SimpleNamespace()
        gen = torch.Generator().manual_seed(0)
        self.tok_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(16, hidden_size)
        self.lm_head = FusedOutputLinear(hidden_size, vocab_size, chunk_size=4)
        with torch.no_grad():
            self.tok_emb.weight.copy_(torch.randn(vocab_size, hidden_size, generator=gen))
            self.pos_emb.weight.copy_(torch.randn(16, hidden_size, generator=gen) * 0.5)
            self.lm_head.weight.copy_(torch.randn(vocab_size, hidden_size, generator=gen))
        self.seen_offsets: tuple[int, ...] | None = None
        self.seen_max_pos: int | None = None
        self.ring_cp: tuple[tuple[int, ...], dist.ProcessGroup] | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: torch.Tensor | None = None,
        packed_cp=None,
        **kwargs,
    ) -> PrimeLmOutput:
        local_x = self.tok_emb(input_ids) + self.pos_emb(position_ids)
        cp_ctx = (tuple(packed_cp.global_metadata.offsets), packed_cp.group) if packed_cp is not None else self.ring_cp
        if cp_ctx is not None:
            self.seen_offsets, group = cp_ctx
            self.seen_max_pos = int(position_ids.max().item())
            shards = [torch.empty_like(local_x) for _ in range(group.size())]
            dist.all_gather(shards, local_x.contiguous(), group=group)
            full_h = _packed_causal_mean(torch.cat(shards, dim=1), self.seen_offsets)
            start = group.rank() * local_x.shape[1]
            hidden = full_h[:, start : start + local_x.shape[1]]
        else:
            hidden = local_x
        if labels is not None and temperature is not None:
            return self.lm_head(hidden, labels=labels, temperature=temperature)
        return PrimeLmOutput(logits=F.linear(hidden, self.lm_head.weight))


def _oracle_scores(
    model: _TinyPackedModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    labels: torch.Tensor,
    temperature: torch.Tensor,
    lengths: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = (0, *torch.tensor(lengths).cumsum(0).tolist())
    x = F.embedding(input_ids, model.tok_emb.weight) + F.embedding(position_ids, model.pos_emb.weight)
    logits = F.linear(_packed_causal_mean(x, offsets), model.lm_head.weight)
    raw = (logits / temperature.unsqueeze(-1)).log_softmax(dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return raw, shift_tensor_right(raw)


def _assert_cases(
    model: _TinyPackedModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    labels: torch.Tensor,
    temperature: torch.Tensor,
    expected: torch.Tensor,
    cases: list[tuple[torch.Tensor | None, list[int], list[int]]],
    *,
    packing_metadata,
    cp_group: dist.ProcessGroup,
    cp_style: str,
    packed_ulysses: bool,
    expected_offsets: tuple[int, ...] | None = None,
) -> None:
    tokens = input_ids.shape[1]
    padded = tokens + (-tokens % cp_group.size())
    for prediction_rows, selected_pos, masked_pos in cases:
        model.seen_offsets = model.seen_max_pos = model.ring_cp = None
        scores = score_reference(
            model,
            input_ids,
            position_ids,
            labels=labels,
            temperature=temperature,
            packing_metadata=packing_metadata,
            prediction_rows=prediction_rows,
            cp_group=cp_group,
            cp_style=cp_style,
            packed_ulysses=packed_ulysses,
        )
        assert scores.shape == (1, tokens) and model.seen_offsets is not None
        if expected_offsets is not None:
            assert model.seen_offsets == expected_offsets
        else:
            assert model.seen_offsets[0] == 0 and model.seen_offsets[1] >= tokens and model.seen_offsets[-1] == padded
        assert model.seen_max_pos is not None and model.seen_max_pos <= int(position_ids.max().item())
        torch.testing.assert_close(scores[:, 0], expected[:, 0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(scores[:, selected_pos], expected[:, selected_pos], atol=1e-5, rtol=1e-5)
        if masked_pos:
            uniform = torch.full((1, len(masked_pos)), -math.log(VOCAB_SIZE), dtype=scores.dtype)
            torch.testing.assert_close(scores[:, masked_pos], uniform, atol=1e-5, rtol=1e-5)


def _worker(rank: int, world_size: int, port: int) -> None:
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        cp_group = dist.new_group(ranks=list(range(world_size)))
        model = _TinyPackedModel().eval()
        input_ids = torch.tensor([[1, 4, 7, 2, 5, 8, 10]], dtype=torch.long)
        position_ids = torch.tensor([[0, 1, 2, 0, 1, 2, 3]], dtype=torch.long)
        labels = shift_tensor_left(input_ids)
        temperature = torch.tensor([[0.7, 0.85, 1.0, 1.15, 1.3, 0.9, 1.2]], dtype=torch.float32)
        tokens = input_ids.shape[1]
        packing_metadata = prepare_packed_sequence_metadata(LENGTHS, total_tokens=tokens, device=input_ids.device)

        raw_oracle, expected = _oracle_scores(model, input_ids, position_ids, labels, temperature, LENGTHS)
        assert torch.diff(expected[0, POLICY_POSITIONS].sort().values).min().item() > 1e-3

        # Negative control: shifting locally per shard before gather corrupts shard-boundary token 4.
        padded_raw = F.pad(raw_oracle, (0, -tokens % world_size))
        local_shifted = gather_for_cp_wo_grad(
            shift_tensor_right(shard_for_cp(padded_raw, rank, world_size)), world_size, cp_group
        )[:, :tokens]
        assert not torch.allclose(local_shifted[:, 4], expected[:, 4], atol=1e-3, rtol=1e-3)

        packed_cases = [
            (None, POLICY_POSITIONS, []),
            (torch.tensor([1, 3, 5], dtype=torch.long), [2, 4, 6], [1, 5]),
        ]
        _assert_cases(
            model,
            input_ids,
            position_ids,
            labels,
            temperature,
            expected,
            packed_cases,
            packing_metadata=packing_metadata,
            cp_group=cp_group,
            cp_style="ulysses",
            packed_ulysses=True,
            expected_offsets=(0, 3, 8),
        )

        ring_calls: list[tuple[tuple[int, ...], dist.ProcessGroup]] = []

        def _ring_hook(cu_seqlens: torch.Tensor, group: dist.ProcessGroup) -> None:
            ctx = (tuple(cu_seqlens.tolist()), group)
            ring_calls.append(ctx)
            model.ring_cp = ctx

        u_tokens = 5  # Un-packed singleton row (nondivisible by cp=2); shard boundary 2 -> 3.
        u_ids = input_ids[:, :u_tokens]
        u_pos = torch.arange(u_tokens, dtype=torch.long).unsqueeze(0)
        u_labels, u_temp = shift_tensor_left(u_ids), temperature[:, :u_tokens]
        _, u_expected = _oracle_scores(model, u_ids, u_pos, u_labels, u_temp, [u_tokens])
        u_cases = [(None, [1, 2, 3, 4], []), (torch.tensor([0, 2, 3], dtype=torch.long), [1, 3, 4], [2])]

        try:
            with patch("prime_rl.utils.cp.update_ring_flash_attn_params", side_effect=_ring_hook):
                _assert_cases(
                    model,
                    input_ids,
                    position_ids,
                    labels,
                    temperature,
                    expected,
                    packed_cases,
                    packing_metadata=packing_metadata,
                    cp_group=cp_group,
                    cp_style="ring",
                    packed_ulysses=False,
                    expected_offsets=(0, 3, 8),
                )
                _assert_cases(
                    model,
                    u_ids,
                    u_pos,
                    u_labels,
                    u_temp,
                    u_expected,
                    u_cases,
                    packing_metadata=None,
                    cp_group=cp_group,
                    cp_style="ring",
                    packed_ulysses=False,
                )
        finally:
            model.ring_cp = None

        assert len(ring_calls) == 4 and all(group is cp_group for _, group in ring_calls)
        assert [offsets for offsets, _ in ring_calls[:2]] == [(0, 3, 8), (0, 3, 8)]
        assert all(off[0] == 0 and off[1] >= u_tokens and off[-1] == 6 for off, _ in ring_calls[2:])
    finally:
        dist.destroy_process_group()


def test_score_reference_cp_packed_dense_and_sparse() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(2, port), nprocs=2, join=True)
