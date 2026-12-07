"""Check shared policy updates against an independent per-token reference on CPU ranks."""

from datetime import timedelta

import msgspec
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.configs.trainer import EMAKLConfig, ReinforceLossConfig
from prime_rl.trainer.batch import prepare_batch, prepare_sample
from prime_rl.trainer.binary_batch import BinaryPrefixBudget, BinaryStep, fuse_rank_records, record_operands
from prime_rl.trainer.packed_prefix import PrefixModelGeometry, policy_prefix_layout
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn, split_token_stream
from prime_rl.trainer.rl.normalization import count_judge_tokens, global_policy_stream_counts
from prime_rl.transport.types import MicroBatch, TrainingBatch, TrainingSample


def example(tokens, mask, advantage, *, judge=None, weights=None):
    return TrainingSample(
        token_ids=tokens,
        mask=mask,
        logprobs=[-1.2] * len(tokens),
        temperatures=[1.0] * len(tokens),
        advantages=[advantage] * len(tokens),
        env_name="duel",
        rl_weights=weights,
        judge_loss_weight=judge,
    )


def examples():
    return [
        example([2, 1, 3, 1], [False, True, True, True], 0.75),
        example([0, 2, 1], [False, True, True], -0.25, weights=[0, 0, 2]),
        example([2, 1, 0, 0, 2, 1], [False, False, True, True, True, True], -0.75, judge=0.3),
        example([2, 1, 3], [False, False, True], 0.25, judge=0.3),
    ]


def parameter():
    return torch.nn.Parameter(torch.tensor([-0.9, -1.1, -1.3, -1.5], dtype=torch.float64))


def step(param):
    opt = torch.optim.Adam([param], lr=0.01)
    grad = param.grad.clone()
    norm = torch.nn.utils.clip_grad_norm_([param], 0.075)
    assert norm > 0
    opt.step()
    assert opt.state[param]["step"].item() == 1
    return [grad, param.detach(), opt.state[param]["exp_avg"], opt.state[param]["exp_avg_sq"]]


def reference(rows):
    learner = parameter()
    sums = [0.0, 0.0]
    counts = [0, 0]
    for row in rows:
        stream = int(row.judge_loss_weight is not None)
        for i, member in enumerate(row.mask):
            weight = 1.0 if row.rl_weights is None else row.rl_weights[i]
            if not member or weight == 0:
                continue
            logp = learner[row.token_ids[i]]
            # Explicit sampled reverse KL (k3) against fixed EMA logp=-1.4.
            delta = -1.4 - logp
            kl = (logp - row.logprobs[i]).exp() * (delta.expm1() - delta)
            sums[stream] += weight * (-row.advantages[i] * logp + 0.2 * kl)
            counts[stream] += 1
    loss = sums[0] / max(counts[0], 1) + 0.3 * sums[1] / max(counts[1], 1)
    loss.backward()
    numerators = torch.tensor([float(torch.as_tensor(value).detach()) for value in sums], dtype=torch.float64)
    return counts, loss.detach(), numerators, step(learner)


def check_update(rows, rank, workers, pack, cp_size=1, binary_budget=None):
    expected_counts, expected_loss, expected_sums, expected_update = reference(rows)
    wire = msgspec.msgpack.decode(msgspec.msgpack.encode(TrainingBatch(rows, 0)), type=TrainingBatch)
    grid = prepare_batch(
        wire.examples,
        binary_budget.physical if binary_budget else 16,
        workers // cp_size,
        [0] * len(rows),
        1,
        sum,
        pad_to_multiple_of=1 if binary_budget else 4,
        pack_sequences=pack,
        binary_budget=binary_budget,
    )
    rank_rows = msgspec.msgpack.decode(msgspec.msgpack.encode(grid[rank // cp_size]), type=list[MicroBatch])
    tensor_rows = [object.__new__(DataLoader)._micro_batch_to_tensor(row) for row in rank_rows]
    (actors, judges, ce, ref), _, _ = global_policy_stream_counts(
        tensor_rows, device="cpu", group=None, cp_size=cp_size
    )
    assert [actors, judges] == [n * cp_size for n in expected_counts]
    learner = parameter()
    policy_loss = setup_rl_loss_fn(ReinforceLossConfig(importance_cap=None, ema_kl=EMAKLConfig(coefficient=0.2)))
    objective = torch.zeros((), dtype=torch.float64)
    numerators = torch.zeros(3, dtype=torch.float64)
    records = fuse_rank_records(tensor_rows, binary_budget, device="cpu") if binary_budget else tensor_rows
    if binary_budget:
        assert any(isinstance(record, BinaryStep) for record in records)
    for record in records:
        row = record.materialize() if isinstance(record, BinaryStep) else record
        binary = row.get("binary_prefix")
        layout = policy_prefix_layout(row, model_geometry=PrefixModelGeometry(4, 64), device="cpu") if binary else None

        def parts(t):
            return split_token_stream(t, row["sequence_lengths"])

        if layout is None:
            logp = learner[row["input_ids"]]
        else:
            compact = learner[row["input_ids"][:, layout.representatives]]
            logp = compact[:, layout.occurrences]
        operands = dict(
            trainer_logprobs=parts(logp),
            inference_logprobs=parts(row["inference_logprobs"].double()),
            ref_logprobs=None,
            advantages=parts(row["advantages"]),
            loss_mask=parts(row["loss_mask"]),
            rl_weights=parts(row["rl_weights"]),
            ce_weights=None,
            ref_kl_weights=None,
            ema_ref_logprobs=parts(torch.full_like(logp, -1.4)),
            judge_loss_weights=row.get("judge_loss_weights"),
        )
        results = [
            compute_loss(
                **fields,
                rl_loss_fn=policy_loss,
                rl_scale=max(actors, 1),
                ce_scale=max(ce, 1),
                ref_kl_scale=max(ref, 1),
                judge_scale=judges,
            )
            for fields in record_operands(operands, binary)
        ]
        for loss, metrics in results:
            if judges:
                numerators += torch.stack(
                    [metrics[key] for key in ("actor_loss_raw", "judge_loss_raw", "judge_loss_weighted")]
                )
            objective += loss.detach()
        sum(loss for loss, _ in results).backward()
    # Equivalent to undoing FSDP averaging before the one joint clip in the production trainer.
    dist.all_reduce(learner.grad)
    dist.all_reduce(objective)
    if judges:
        dist.all_reduce(numerators)
        expected = torch.stack((expected_sums[0], expected_sums[1], 0.3 * expected_sums[1])) * cp_size
        torch.testing.assert_close(numerators, expected, rtol=1e-7, atol=1e-9)
    torch.testing.assert_close(objective, expected_loss, rtol=1e-7, atol=1e-9)
    for actual, expected in zip(step(learner), expected_update, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-9)


def rank_worker(rank, workers, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=workers, timeout=timedelta(seconds=30)
    )
    try:
        rows = examples()
        for subset in (rows, rows[:2], rows[2:], rows[1:3], rows[-1:]):
            for pack in (False, True):
                check_update(subset, rank, workers, pack)
        if workers == 2:
            check_update(rows, rank, workers, pack=True, cp_size=2)
        # K=8 physical siblings interleaved with an actor, compacted by the binary prefix path.
        shared = [
            example(
                [1] * 520 + [i % 4, i // 4],
                [False] * 520 + [True] * 2,
                0.25 if i % 2 else -0.75,
                judge=None if i == 4 else 0.3,
            )
            for i in range(9)
        ]
        budget = BinaryPrefixBudget(560, 1100, 64, 4, 1024**2)
        check_update(shared, rank, workers, pack=True, binary_budget=budget)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("workers", [1, 2])
def test_global_stream_update_and_shared_adam(workers, tmp_path):
    rendezvous = (tmp_path / "gloo").as_uri()
    if workers == 1:
        rank_worker(0, 1, rendezvous)
    else:
        mp.spawn(rank_worker, args=(workers, rendezvous), nprocs=workers, join=True)


def test_judge_rows_require_finite_positive_weight_and_must_fit():
    row = examples()[2]
    with pytest.raises(ValueError, match="judge"):
        prepare_sample(row, seq_len=len(row.token_ids) - 1)
    packed = prepare_batch([row], 16, 1, [0], 1, sum)[0][0]
    packed.loss_mask = [False] * len(packed.input_ids)
    empty = object.__new__(DataLoader)._micro_batch_to_tensor(packed)
    with pytest.raises(ValueError, match="eligible RL tokens"):
        count_judge_tokens([empty])
    for invalid in (True, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            DuelRLAlgoConfig(judge_loss_weight=invalid)
        row.judge_loss_weight = invalid
        with pytest.raises(ValueError, match="judge"):
            prepare_sample(row, seq_len=16)
    assert "judge_loss_weight" not in DuelRLAlgoConfig().model_dump()
