"""Numerical and native-registration contracts for filtered SGLang rollout sampling."""

import copy
import pickle
from types import SimpleNamespace

import pytest
import torch

from prime_rl.inference.sglang.protocol import STOCHASTIC_TOP_ONE, GenerateRequest, build_native_generate
from prime_rl.inference.sglang.sampling import (
    _copy_rows,
    _filter_rows,
    _merge_rows,
    draw_policy_rows,
    filtered_logits,
    prepare_sampling_rows,
    replica_generator,
)


def _info(temperatures, ks, ps, min_ps, *, width=6, seeds=None):
    # Mirror the pinned batch constructor: temperature-zero is encoded by native
    # top-one, stochastic top-one keeps the request annotation, unfiltered uses TOP_K_ALL.
    info = SimpleNamespace(
        temperatures=torch.as_tensor(temperatures, dtype=torch.float32)[:, None],
        top_ks=torch.as_tensor([k or 1 for k in ks], dtype=torch.int32),
        top_ps=torch.as_tensor(ps, dtype=torch.float32),
        min_ps=torch.as_tensor(min_ps, dtype=torch.float32),
        need_top_k_sampling=True,
        need_top_p_sampling=True,
        need_min_p_sampling=True,
        is_any_greedy=True,
    )
    seeds = [None] * len(ks) if seeds is None else seeds
    info.sampling_seed = None  # The native constructor omits its seed tensor under normal model kernels.
    reqs = [
        SimpleNamespace(
            sampling_params=SimpleNamespace(
                sampling_seed=seed,
                top_k=int(k) or 1,
                top_p=float(p),
                min_p=float(m),
                custom_params={STOCHASTIC_TOP_ONE: True} if k == 1 else None,
            )
        )
        for k, p, m, seed in zip(ks, ps, min_ps, seeds, strict=True)
    ]
    return prepare_sampling_rows(info, None, SimpleNamespace(reqs=reqs), width)


def test_tp_worker_startup_rejects_a_sampler_factory_bypass():
    from prime_rl.inference.sglang.scheduler import _require_policy_sampler

    class StockSampler:
        pass

    class RegisteredSampler(StockSampler):
        pass

    runner = SimpleNamespace(sampler=RegisteredSampler())
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
    _require_policy_sampler(None, scheduler, expected=RegisteredSampler)
    runner.sampler = StockSampler()
    with pytest.raises(RuntimeError, match=r"expected .*RegisteredSampler, got .*StockSampler"):
        _require_policy_sampler(None, scheduler, expected=RegisteredSampler)


def test_seeded_row_dispatch_and_replica_rng_independence(monkeypatch):
    entropy = iter((157, 971))
    monkeypatch.setattr("prime_rl.inference.sglang.sampling.secrets.randbits", lambda bits: next(entropy))
    seeds = []

    def broadcast(value):
        if value is not None:
            seeds.append(value)
        return seeds[-1]

    group = SimpleNamespace(rank_in_group=0, device="cpu", broadcast_object=broadcast)
    group_worker = SimpleNamespace(rank_in_group=1, device="cpu", broadcast_object=broadcast)
    args = ([1.0] * 32, [6] * 32, [1.0] * 32, [0.0] * 32)
    info = _info(*args)
    probs = torch.full((32, 6), 1 / 6)
    positions = torch.arange(32)
    hashed = []

    def seeded_draw(p, s, pos):
        hashed.append((p.shape, s.tolist(), pos.tolist()))
        return torch.full((len(s),), 4, dtype=torch.int32)

    global_rng_before = torch.random.get_rng_state()
    first, partner = replica_generator(group), replica_generator(group_worker)
    second = replica_generator(group)
    original = draw_policy_rows(probs, info, positions, first, seeded_draw)
    assert torch.equal(original, draw_policy_rows(probs, info, positions, partner, seeded_draw))
    assert not torch.equal(original, draw_policy_rows(probs, info, positions, second, seeded_draw))
    assert not torch.equal(original, draw_policy_rows(probs, info, positions, first, seeded_draw))
    assert not hashed

    info = _info(*args, seeds=[None, -1] + [None] * 30)
    original_probs = probs.clone()
    result = draw_policy_rows(probs, info, positions, first, seeded_draw)
    assert torch.equal(probs, original_probs)
    assert hashed == [((1, 6), [-1], [1])] and result[1] == 4
    uniform_seed = _info(*args, seeds=[0] * 32)
    before = first.get_state()
    draw_policy_rows(probs, uniform_seed, positions, first, seeded_draw)
    assert torch.equal(before, first.get_state())
    assert hashed[-1] == ((32, 6), [0] * 32, positions.tolist())
    assert torch.equal(torch.random.get_rng_state(), global_rng_before)


def test_sort_only_active_rows_and_clear_filter_flags_after_retirement(monkeypatch):
    sizes = []
    sort = torch.Tensor.sort

    def record_sort(tensor, *args, **kwargs):
        sizes.append(tuple(tensor.shape))
        return sort(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "sort", record_sort)

    # Add a single stochastic top-one request to greedy, unfiltered and min-p
    # rows. A scheduler does this when it merges a prefill into an active decode.
    regular = _info([1.0] * 7, [0] + [6] * 6, [1.0] * 7, [0.0] * 6 + [0.2])
    top_one = _info([1.0], [1], [1.0], [0.0])
    logits = torch.arange(48, dtype=torch.float32).view(8, 6)
    for name in ("temperatures", "top_ks", "top_ps", "min_ps"):
        setattr(regular, name, torch.cat([getattr(regular, name), getattr(top_one, name)]))
    _merge_rows(None, regular, top_one)
    scheduled_copy = _copy_rows(copy.copy(regular), regular)
    filtered_logits(logits, scheduled_copy)
    assert sizes == [(1, 6)]

    # Retire the top-one request. A prior forward copy still owns the old selection.
    for keep in ([1, 0], [0]):
        for name in ("temperatures", "top_ks", "top_ps", "min_ps"):
            setattr(regular, name, getattr(regular, name)[keep])
        _filter_rows(None, regular, keep, torch.tensor(keep))
        assert regular.is_any_greedy == (len(keep) == 2)
        assert not regular.need_top_k_sampling and not regular.need_min_p_sampling
    assert not regular.is_any_greedy and not regular.need_top_k_sampling
    assert not regular.need_top_p_sampling and not regular.need_min_p_sampling
    assert regular.policy_filter_rows.flags == ()
    filtered_logits(logits, scheduled_copy)
    assert sizes == [(1, 6), (1, 6)]

    # A homogeneous filtered batch sorts its existing tensor directly.
    both = _info([1.0, 1.0], [2, 3], [1.0, 1.0], [0.0, 0.0])
    assert both.policy_filter_rows.sort is None
    filtered_logits(logits[:2], both)
    assert sizes[-1] == (2, 6)


def test_mixed_action_scores_match_the_pinned_vllm_reference():
    # Golden output from vLLM 0.32.0's MinPLogitsProcessor.apply then
    # apply_top_k_top_p_pytorch, including its threshold ties and post-filter normalization.
    # ID 1 is the argmax, deliberately different from rank index 0.
    logits = torch.tensor([[2.0, 4.0, -1.0, 3.0, 1.0, 0.0]] * 6)
    temperatures = [1.0, 1.0, 1.0, 0.8, 1.0, 1.0]
    ks, ps, mins = [0, 1, 3, 5, 6, 6], [1.0, 1.0, 0.9, 0.7, 0.95, 0.51], [0.0, 0.0, 0.0, 0.04, 0.17, 0.0]
    info = _info(temperatures, ks, ps, mins)
    scored = filtered_logits(logits, info).log_softmax(-1)
    impossible = -torch.inf
    only_best = [impossible, 0.0, impossible, impossible, impossible, impossible]
    best_two = [impossible, -0.31326165795326233, impossible, -1.31326162815094, impossible, impossible]
    expected = torch.tensor(
        [
            [
                -2.456193447113037,
                -0.45619338750839233,
                -5.456193447113037,
                -1.456193447113037,
                -3.456193447113037,
                -4.456193447113037,
            ],
            only_best,
            best_two,
            only_best,
            best_two,
            only_best,
        ]
    )
    torch.testing.assert_close(scored, expected, atol=1e-6, rtol=0)
    for row in range(len(ks)):
        alone = _info([temperatures[row]], [ks[row]], [ps[row]], [mins[row]])
        torch.testing.assert_close(
            filtered_logits(logits[row : row + 1], alone).log_softmax(-1), scored[row : row + 1], atol=0, rtol=0
        )


def test_filtered_support_matches_pinned_vllm_processors_on_tied_logits():
    from importlib.util import find_spec

    if find_spec("vllm") is None:
        pytest.skip("pinned vLLM installation required for the direct engine comparison")
    from vllm.v1.sample.logits_processor.builtin import MinPLogitsProcessor
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    rng = torch.Generator().manual_seed(3507)
    for i in range(8):
        logits = torch.randint(-6, 8, (16, 55), generator=rng).float()
        temp = torch.rand(16, generator=rng) * 2 + 0.1
        ks = torch.randint(1, 56, (16,), generator=rng)
        ps = torch.rand(16, generator=rng) * 0.99 + 0.01
        mins = torch.rand(16, generator=rng)
        if i % 2:
            ks[2:], ps[2:], mins[3:] = logits.shape[-1], 1, 0
            # These unrestricted rows also avoid floating-point underflow in the
            # pinned batched processor when it runs top-p=1 alongside top-p<1.
            temp[2:] = 1
        info = _info(temp, ks, ps, mins, width=logits.shape[-1])
        reference = MinPLogitsProcessor.apply(
            SimpleNamespace(min_p_count=1, min_p=mins[:, None]), logits / temp[:, None]
        )
        reference = apply_top_k_top_p_pytorch(reference, ks, ps, allow_cpu_sync=False)
        torch.testing.assert_close(filtered_logits(logits, info), reference, atol=0, rtol=0)


def test_greedy_and_stochastic_top_one_survive_native_temperature_normalization():
    batch = []
    for temp in [0, 0.001]:
        req = GenerateRequest(
            token_ids=[9],
            sampling_params={"temperature": temp, "top_k": 1, "top_p": 0.55, "min_p": 0.1, "max_tokens": 1},
        )
        native = build_native_generate(req, served_model="policy", rid="r", weight_version="0")["sampling_params"]
        if not temp:
            assert (native["temperature"], native["top_p"], native["min_p"]) == (0, 1.0, 0.0)
        else:
            assert (native["temperature"], native["custom_params"]) == (0.01, {STOCHASTIC_TOP_ONE: True})
        batch.append(
            SimpleNamespace(
                sampling_params=SimpleNamespace(
                    sampling_seed=None,
                    top_k=1,
                    top_p=native["top_p"],
                    min_p=native["min_p"],
                    custom_params=native.get("custom_params"),
                )
            )
        )
    info = SimpleNamespace(sampling_seed=None, top_ks=torch.tensor([1, 1]), is_all_greedy=True, is_any_greedy=True)
    prepare_sampling_rows(info, None, SimpleNamespace(reqs=batch), 100)
    assert not info.is_all_greedy and info.is_any_greedy
    torch.testing.assert_close(info.top_ks, torch.tensor([0, 1]), atol=0, rtol=0)


def test_native_wire_seed_survives_msgpack_without_global_kernel_mode():
    import msgspec

    NativeParams = pytest.importorskip("sglang.srt.sampling.sampling_params").SamplingParams
    cases = [(None, None), (-1, None), (0, 0), (-2, -2), (2**63, -(2**63)), (2**64 - 1, -1)]
    native = []
    for user_seed, expected in cases:
        params = {"temperature": 1, "max_tokens": 3, "top_k": -1}
        if user_seed is not None:
            params["seed"] = user_seed
        request = GenerateRequest(token_ids=[1, 2], sampling_params=params)
        wire = build_native_generate(request, served_model="policy", rid="pv-native-schema", weight_version="0")
        resolved = NativeParams(**wire["sampling_params"])
        resolved.normalize(tokenizer=None)
        resolved.verify(vocab_size=300)
        ipc = msgspec.msgpack.decode(msgspec.msgpack.encode(resolved), type=NativeParams)
        assert ipc.sampling_seed == expected
        native.append(ipc)
    info = SimpleNamespace(
        top_ks=torch.tensor([r.top_k for r in native], dtype=torch.int32),
        sampling_seed=None,
        is_any_greedy=False,
        is_all_greedy=False,
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=False,
    )
    reqs = [SimpleNamespace(sampling_params=params) for params in native]
    prepare_sampling_rows(info, None, SimpleNamespace(reqs=reqs), 300)
    assert info.sampling_seed.tolist() == [0, 0, 0, -2, -(2**63), -1]
    assert info.policy_filter_rows.seeded.tolist() == [2, 3, 4, 5]


@pytest.mark.parametrize("managed", [False, True])
def test_scheduler_extension_uses_the_concrete_pinned_engine(managed):
    pytest.importorskip("sglang")
    from sglang.srt.entrypoints.engine import Engine

    from prime_rl.inference.sglang.runtime import policy_engine_type
    from prime_rl.inference.sglang.scheduler import run_fixed_scheduler, run_scheduler_process

    engine = policy_engine_type(managed=managed)
    assert issubclass(engine, Engine)
    assert pickle.loads(pickle.dumps(engine.run_scheduler_process_func)) is (
        run_scheduler_process if managed else run_fixed_scheduler
    )
