import copy
from collections import Counter

import pytest

from prime_rl.trainer.batch import prepare_batch, prepare_sample
from prime_rl.trainer.binary_batch import BinaryPrefixBudget
from prime_rl.transport.token_streams import BOOL, FLOAT, INT, TokenStream
from prime_rl.transport.types import EncodedTensor, RoutedExperts, TrainingSample


def samples(streams=False):
    result = []
    # Ordinary FFD initially pairs unrelated rows (0, 1) and (2, 3).
    for i, root in enumerate([7, 8, 7, 9]):
        n = 1040
        ids = [root] * 700 + [100 + i] * (n - 700)
        sign = -1.0 if i in (0, 3) else 1.0
        ver = (13 + i).to_bytes(8, "little", signed=True) * n
        r = TrainingSample(
            token_ids=ids,
            mask=[False] * 8 + [True] * (n - 8),
            logprobs=[-1.0 - i] * n,
            temperatures=[1.0 + i / 10] * n,
            env_name=f"arbitrary-{i}",
            advantages=[sign] * n,
            rl_weights=([0.0] * 10 + [2.0] * (n - 10)) if i % 2 == 0 else None,
            token_policy_versions=EncodedTensor(dtype="int64", shape=[n], data=ver),
        )
        if streams:
            for name, kind in (
                ("token_ids", INT),
                ("mask", BOOL),
                ("logprobs", FLOAT),
                ("temperatures", FLOAT),
                ("advantages", FLOAT),
                ("rl_weights", FLOAT),
            ):
                if (v := getattr(r, name)) is not None:
                    setattr(r, name, TokenStream.from_values(kind, v))
        result.append(r)
    return result


def run(rows, enabled, workers=1, **kw):
    return prepare_batch(
        rows,
        seq_len=1040,
        num_train_workers=workers,
        idxs=kw.pop("idxs", [0] * len(rows)),
        num_loras=kw.pop("num_loras", 1),
        bin_cost=sum,
        pack_sequences=kw.pop("pack_sequences", True),
        pack_max_tokens=1460,
        binary_budget=kw.pop("binary_budget", BinaryPrefixBudget(1460, 2080, 16, 4, 1024**2) if enabled else None),
        **kw,
    )


def values(x):
    return x.tolist() if isinstance(x, TokenStream) else x


def sibling_sample(prefix, shared, suffix, length, *, advantage=1.0):
    tail = length - shared
    return TrainingSample(
        env_name="siblings",
        token_ids=[prefix] * shared + [suffix] * tail,
        mask=[False] * shared + [True] * tail,
        logprobs=[-0.5] * length,
        advantages=[advantage] * length,
        temperatures=[1.0] * length,
    )


def targets(grid):
    """Compare all occurrence training operands including signed prompt values and sampled-policy versions."""
    output = Counter()
    for rank in grid:
        for row in rank:
            if not any(values(row.loss_mask)):
                assert all(x == 0 for x in values(row.advantages))
                continue
            v = row.token_policy_versions
            assert v and v.shape == [len(row.input_ids)]
            start = 0
            for n in row.sequence_lengths:
                span = slice(start, start + n)
                operands = [
                    values(getattr(row, k))[span]
                    for k in (
                        "input_ids",
                        "loss_mask",
                        "inference_logprobs",
                        "advantages",
                        "temperatures",
                        "position_ids",
                        "env_names",
                    )
                ]
                assert operands[-2] == list(range(n))
                weight = [1.0] * n if row.rl_weights is None else values(row.rl_weights)[span]
                output[(*map(tuple, operands), tuple(weight), v.data[8 * start : 8 * (start + n)])] += 1
                start += n
            assert start == len(row.input_ids) <= 2080
    return output


@pytest.mark.parametrize("streams", [False, True])
def test_prefix_groups_preserve_signed_occurrences_and_ordered_boundaries(streams):
    rows = samples(streams)
    baseline = run(rows, False)
    candidate = run(rows, True)
    assert targets(baseline) == targets(candidate) and sum(targets(candidate).values()) == 4

    def groups(grid):
        return [
            tuple(values(b.input_ids)[sum(b.sequence_lengths[: j + 1]) - 1] for j in range(len(b.sequence_lengths)))
            for rank in grid
            for b in rank
        ]

    assert groups(baseline) == [(100,), (101,), (102,), (103,)]
    assert groups(candidate) == [(100,), (102,), (101,), (103,)]
    assert groups(candidate) == groups(run(rows, True))
    # A replay rank with no real work still accompanies the others with zero objective.
    padded = run(rows, True, workers=5)
    assert all(len(r) == 1 for r in padded)
    assert targets(padded) == targets(baseline)


@pytest.mark.parametrize(
    "reason",
    [
        "first_target",
        "ce",
        "reference",
        "ref_kl",
        "modal",
        "modal_types",
        "routed",
        "adapters",
        "unpacked",
        "no_prefix",
        "zero_weight",
        "zero_loss",
    ],
)
def test_unavailable_prefix_paths_retain_ordinary_grid(reason):
    rows = samples()
    kw = {}
    if reason == "first_target":
        rows[0].mask[0] = True
    if reason == "ce":
        rows[0].ce_weights = [0.0] * len(rows[0].mask)
    if reason == "ref_kl":
        rows[0].ref_kl_weights = [0.0] * len(rows[0].mask)
    if reason == "modal_types":
        rows[0].mm_token_type_ids = [0] * len(rows[0].mask)
    if reason == "routed":
        n = len(rows[0].mask)
        rows[0].routed_experts = RoutedExperts(dtype="uint8", shape=[n, 1, 1], data=bytes(n))
    if reason == "zero_weight":
        rows[0].rl_weights = [0.0] * len(rows[0].mask)
    if reason == "zero_loss":
        rows[0].mask = [False] * len(rows[0].mask)
    if reason == "reference":
        rows[0].ref_logprobs = [0.0] * len(rows[0].mask)
    if reason == "modal":
        rows[0].mm_kwargs = {}
    if reason == "adapters":
        kw.update(num_loras=2, idxs=[0, 1, 0, 1])
    if reason == "unpacked":
        kw["pack_sequences"] = False
    if reason == "no_prefix":
        rows[2].token_ids[0] = 500
    assert run(copy.deepcopy(rows), True, **kw) == run(copy.deepcopy(rows), False, **kw)


def test_mixed_run_tags_preserve_ordinary_pairing():
    pairs = [(0, prepare_sample(r, 1040)) for r in samples()]
    pairs[0][1].run_id = "a"
    for _, r in pairs[1:]:
        r.run_id = "b"

    from prime_rl.trainer.prefix_packing import prefix_blocks

    budget = BinaryPrefixBudget(1460, 2080, 16, 4, 1024**2)
    assert prefix_blocks(pairs, budget.logical, shared_tokens=budget.shared_tokens) == []


@pytest.mark.parametrize("mismatch", [(255, 254), (517, 518), (0x10000, 0x10001), (0x12345678, 0x1235FFFF)])
def test_wire_prefix_counts_complete_integers(mismatch):
    from prime_rl.trainer.prefix_packing import _shared, _wire_key

    common = [1, 128, 0xCD, 0xCAFE, 0x10001, 10] * 100
    a, b = [*common, mismatch[0], 1], [*common, mismatch[1], 2]
    x, y = _wire_key(a), _wire_key(TokenStream.from_values(INT, b))
    assert _shared(x, y, len(a), len(b)) == len(common)
    assert _shared(x, x, len(a), len(a)) == len(a)
    assert _shared(_wire_key(common), x, len(common), len(a)) == len(common)
    assert _shared(_wire_key([3, 2]), _wire_key([4, 2]), 2, 2) == 0


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("cap,expected_calls", [(4096, 1), (700, 2)])
def test_binary_admission_prices_the_whole_rank_grid(monkeypatch, workers, cap, expected_calls):
    import torch

    from prime_rl.trainer import batch
    from prime_rl.trainer.binary_batch import BinaryStep, fuse_rank_records

    n = 600
    rows = [sibling_sample(10 + i // 2, 512, 100 + i, n, advantage=(-1.0) ** i) for i in range(4 * workers)]
    budget = BinaryPrefixBudget(cap, 5000, 2560, 4, 3072 * 2**20, fork_alignment=64)
    kwargs = dict(
        seq_len=n, num_train_workers=workers, idxs=[0] * len(rows), num_loras=1, bin_cost=sum, pack_max_tokens=cap
    )
    ordinary = prepare_batch(rows, **kwargs)
    materialized = []
    original = batch._materialize_bin

    def capture(row, loras):
        result = original(row, loras)
        materialized.append(result)
        return result

    monkeypatch.setattr(batch, "_materialize_bin", capture)
    proposed = prepare_batch(rows, **kwargs, binary_budget=budget)
    assert len(materialized) == sum(len(shard) for shard in proposed)
    if cap == 4096:
        # Four 600-token records fit into one ordinary 4096-row projection tile.
        # Separating two sibling pairs would demand two such calls for every rank.
        assert proposed == ordinary
    else:
        assert all(len(rank) == 4 for rank in ordinary)
    for rank in proposed:
        records = [
            dict(
                sequence_lengths=r.sequence_lengths,
                input_ids=torch.tensor(r.input_ids)[None],
                position_ids=torch.tensor(r.position_ids)[None],
                loss_mask=torch.tensor(r.loss_mask)[None],
            )
            for r in rank
        ]
        steps = fuse_rank_records(records, budget, device="cpu")
        assert len(steps) == expected_calls
        assert all(isinstance(step, BinaryStep) == (cap == 700) for step in steps)


def test_binary_schedule_uses_slowest_per_wave_and_rounded_tiles():
    from prime_rl.trainer.batch import _scheduled_projection_tiles

    # The busiest rank changes at the second collective.
    assert _scheduled_projection_tiles([4097, 4095, 4096, 8193], [[0, 1], [2, 3]]) == (2, 5)


def test_unsupported_streams_skip_binary_planner_scans(monkeypatch):
    from prime_rl.trainer import prefix_packing

    rows = samples()
    rows[-1].ce_weights = [1.0] * len(rows[-1].token_ids)
    ordinary = run(rows, False)

    def forbidden(*args):
        pytest.fail("unsupported records should fall back before scanning loss streams or prefix keys")

    monkeypatch.setattr(prefix_packing, "_has_rl_targets", forbidden)
    monkeypatch.setattr(prefix_packing, "_wire_key", forbidden)
    budget = BinaryPrefixBudget(1460, 4096, 2560, 4, 3072 * 2**20)
    assert run(rows, False, binary_budget=budget) == ordinary


def test_same_wave_count_rejects_larger_projection_grid():
    lengths_and_prefixes = [(4500, 1), (1100, 1), (2200, 2), (1950, 3)]
    rows = [sibling_sample(prefix, 576, 10 + i, length) for i, (length, prefix) in enumerate(lengths_and_prefixes)]
    kwargs = dict(seq_len=4500, num_train_workers=1, idxs=[0] * 4, num_loras=1, bin_cost=sum, pack_max_tokens=8192)
    ordinary = prepare_batch(rows, **kwargs)
    assert [len(r.input_ids) for r in ordinary[0]] == [7800, 1950]
    # The candidate's 5024 compact rows and 4150 ordinary rows would occupy four tiles.
    # The ordinary 7800 and 1950 require three, with the same two calls.
    budget = BinaryPrefixBudget(8192, 8192, 2560, 4, 3072 * 2**20, fork_alignment=64)
    assert prepare_batch(rows, **kwargs, binary_budget=budget) == ordinary


@pytest.mark.parametrize("mixed", [False, True])
def test_automatic_tied_call_savings_require_a_fully_paired_batch(mixed):
    from dataclasses import replace

    rows = [sibling_sample(1, 3072, 10, 3500), sibling_sample(1, 3072, 11, 3500, advantage=-1.0)]
    if mixed:
        rows.append(sibling_sample(2, 3072, 12, 5500))
    kwargs = dict(seq_len=8192, num_train_workers=1, idxs=[0] * len(rows), num_loras=1, bin_cost=sum)
    ordinary = prepare_batch(rows, **kwargs)
    budget = BinaryPrefixBudget(8192, 8192, 2560, 4, 3072 * 2**20, fork_alignment=64)
    manual = prepare_batch(rows, **kwargs, binary_budget=budget)
    automatic = prepare_batch(rows, **kwargs, binary_budget=replace(budget, require_fewer_mixed_calls=True))

    # The siblings fit one ordinary 7000-row call. Reuse shrinks it to 3928 rows.
    # The optional 5500-row trajectory still occupies a separate, unshared call.
    assert len(ordinary[0]) == 1 + mixed
    assert [row.sequence_lengths for row in manual[0]][:2] == [[3500], [3500]]
    assert automatic == (ordinary if mixed else manual)


def test_judge_layout_obeys_accepted_schedule_after_rank_transport():
    import msgspec

    from prime_rl.trainer.batch import _make_dummy_batch
    from prime_rl.trainer.packed_prefix import JudgePrefixBudget, PrefixModelGeometry, judge_prefix_layout
    from prime_rl.trainer.rl.data import DataLoader
    from prime_rl.transport.filesystem import _pack_rank_row, decode_rank_file

    budget = JudgePrefixBudget(PrefixModelGeometry(4, 4 * 32 * 128 * 128 * 24, 64), 2560)
    for prompt, expected in ((512, 0), (1024, 1024)):
        rows = [sibling_sample(1, prompt, 2 + i, prompt + 12) for i in range(4)]
        for row in rows:
            row.judge_loss_weight = 0.25
        (packed,) = prepare_batch(rows, 8192, 1, [0] * len(rows), 1, sum, judge_budget=budget)[0]
        assert packed.judge_shared_prefix == expected
        (wire,) = decode_rank_file(msgspec.msgpack.encode([_pack_rank_row(packed)]))
        batch = object.__new__(DataLoader)._micro_batch_to_tensor(wire)
        layout = judge_prefix_layout(batch, budget, "cpu")
        assert (layout.binary.shared if layout is not None else 0) == expected

        # A stale/mismatched plan cannot override the actual logical records.
        assert judge_prefix_layout({**batch, "judge_shared_prefix": 42}, budget, "cpu") is None
        assert _make_dummy_batch(packed).judge_shared_prefix == 0
        # Historical MessagePack rows have no planner decision.
        fields = msgspec.msgpack.decode(msgspec.msgpack.encode(packed))
        (old,) = decode_rank_file(msgspec.msgpack.encode([fields[:-1]]))
        assert old.judge_shared_prefix == 0
