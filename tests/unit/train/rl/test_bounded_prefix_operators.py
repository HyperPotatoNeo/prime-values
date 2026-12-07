from contextlib import nullcontext
from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear
from prime_rl.trainer.prefix_attention import BinaryPrefixAttention


class TensorShapes(TorchDispatchMode):
    def __init__(self):
        self.shapes = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for tensor in result if isinstance(result, (tuple, list)) else [result]:
            if isinstance(tensor, torch.Tensor):
                self.shapes.add(tuple(tensor.shape))
        return result


@pytest.mark.parametrize("rows", [None, [1, 6, 8, 9, 10], []])
def test_mapped_head_crosses_token_and_vocab_tiles_with_tied_weight(rows):
    # Two branches share compact hidden states but take different actions at different temperatures.
    torch.manual_seed(902)
    head = FusedOutputLinear(7, 8201, 5)
    original = deepcopy(head)
    source = torch.tensor([4, 5, 6, 7, 8, 9, 0, 1])
    mapping = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 6, 7])
    labels = torch.tensor([[5, 6, 7, 8191, 9, 3, 5, 6, 8193, 0, 8200, 2]])
    temp = torch.linspace(0.5, 1.8, len(mapping))[None]
    credit = torch.tensor([[1, 2, 3, 4, 5, 6, -1, -2, -4, -2, -5, -6]]) / 31

    def compute(module, mapped):
        compact = F.embedding(source, module.weight).tanh()[None]
        compact.retain_grad()
        x = compact if mapped else compact.index_select(1, mapping)
        with module.restrict_to_rows(torch.tensor(rows, dtype=torch.long)) if rows is not None else nullcontext():
            out = module(x, labels, temp, occurrence_rows=mapping if mapped else None)
        (out["logprobs"] * credit).sum().backward()
        return out["logprobs"], out["entropy"], compact.grad, module.weight.grad

    reference = compute(original, False)
    with TensorShapes() as seen:
        actual = compute(head, True)
    for a, b in zip(actual, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=4e-7)
    # The logical dH workspace intentionally spans all occurrences until the native cast.
    assert (len(mapping), head.out_features) not in seen.shapes
    if rows == []:
        assert torch.count_nonzero(actual[-1]) == 0
    if rows is None:
        # Independent dense-logit oracle catches errors shared by mapped and ordinary chunked heads.
        weight = head.weight.detach().clone().requires_grad_()
        hidden = F.embedding(source, weight).tanh().index_select(0, mapping)
        log_probs = (hidden @ weight.T / temp.T).log_softmax(dim=-1)
        scores = log_probs.gather(-1, labels.T).T
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
        (gradient,) = torch.autograd.grad((scores * credit).sum(), weight)
        torch.testing.assert_close(actual[0], scores, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(actual[1][0], entropy, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(actual[3], gradient, rtol=1e-4, atol=5e-7)


def test_mapped_bfloat16_head_faithfully_reduces_nearly_cancelling_occurrences():
    torch.manual_seed(314)
    # Three real vocabulary tiles and a shared predictor with opposite signed policy credit.
    source = torch.randn(1, 1, 64).to(torch.bfloat16)
    head = FusedOutputLinear(64, 16457, 1).to(torch.bfloat16)
    ref = deepcopy(head)
    mapping = torch.tensor([0, 0])
    labels = torch.tensor([[37, 37]])
    scales = torch.tensor([[0.5, -0.49975]])
    start = torch.randn_like(source, dtype=torch.float32)
    warm = torch.randn_like(start) * 0.0002

    def gradient_and_update(module, mapped):
        compact = source.clone().requires_grad_()
        with TensorShapes() as seen:
            output = module(
                compact if mapped else compact.index_select(1, mapping),
                labels,
                torch.ones_like(scales),
                occurrence_rows=mapping if mapped else None,
            )
        if mapped:
            assert (2, 64) not in seen.shapes and (2, 16457) not in seen.shapes
        (output["logprobs"] * scales).sum().backward()
        param = torch.nn.Parameter(start.clone())
        opt = torch.optim.AdamW([param], lr=1e-4)
        param.grad = warm.clone()
        opt.step()
        param.grad = compact.grad.float()
        opt.step()
        return compact.grad, module.weight.grad, param, *opt.state[param].values()

    for actual, expected in zip(gradient_and_update(head, True), gradient_and_update(ref, False), strict=True):
        assert torch.equal(actual, expected)


def test_invalid_or_empty_mapping():
    head = FusedOutputLinear(5, 11, 2)
    x = torch.rand(1, 3, 5, requires_grad=True)
    for invalid in (torch.tensor([0.0]), torch.ones((1, 1), dtype=torch.long)):
        with pytest.raises(ValueError):
            head(x, torch.ones(1, 1, dtype=torch.long), torch.ones(1, 1), occurrence_rows=invalid)
    empty = head(
        x, torch.empty(1, 0, dtype=torch.long), torch.empty(1, 0), occurrence_rows=torch.empty(0, dtype=torch.long)
    )
    empty["logprobs"].sum().backward()
    assert (x.grad == 0).all() and (head.weight.grad == 0).all()


def sdpa(q, k, v, scale):
    nq, nk = q.size(2), k.size(2)
    bottom_right = torch.arange(nk)[None, :] <= torch.arange(nk - nq, nk)[:, None]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bottom_right, enable_gqa=True, scale=scale).transpose(1, 2)


@pytest.mark.parametrize("q_heads,kv_heads", [(2, 2), (4, 2)])
def test_binary_attention_matches_two_independent_siblings(q_heads, kv_heads):
    torch.manual_seed(1041)
    p, a, b = 6, 3, 4
    plan = BinaryPrefixAttention(p, a, b)
    q, k, v = [torch.randn(p + a + b, h, 4, requires_grad=True) for h in (q_heads, kv_heads, kv_heads)]
    second = torch.tensor([*range(p), *range(p + a, p + a + b)])
    scale = 0.375

    def independent(indices):
        qs, ks, vs = [t.index_select(0, indices).transpose(0, 1)[None] for t in (q, k, v)]
        return sdpa(qs, ks, vs, scale)[0]

    scores_a, scores_b = independent(torch.arange(p + a)), independent(second)
    sign_a, sign_b = torch.rand_like(scores_a), -torch.rand_like(scores_b)
    ref_grads = torch.autograd.grad((scores_a * sign_a).sum() + (scores_b * sign_b).sum(), (q, k, v))
    storages = []
    shapes = []

    def kernel(
        query,
        keys,
        values,
        *,
        attention_mask,
        dropout,
        scaling,
        is_causal,
        deterministic,
        cu_seq_lens_q,
        cu_seq_lens_k,
        max_length_q,
        max_length_k,
    ):
        assert [0, query.size(2)] == cu_seq_lens_q.tolist() and max_length_q == query.size(2)
        assert [0, keys.size(2)] == cu_seq_lens_k.tolist() and max_length_k == keys.size(2)
        assert attention_mask is None and dropout == 0 and is_causal and deterministic and scaling == scale
        assert all(t.transpose(1, 2).is_contiguous() for t in (query, keys, values))
        storages.append([t.untyped_storage().data_ptr() for t in (query, keys, values)])
        shapes.append((query.size(2), keys.size(2)))
        return sdpa(query, keys, values, scaling), None

    saved = set()

    def record(t):
        if t.is_floating_point() and t.numel():
            saved.add(t.untyped_storage().data_ptr())
        return t

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        out = plan.apply(q, k, v, attention=kernel, scale=scale)
    compact_storages = [t.untyped_storage().data_ptr() for t in (q, k, v)]
    assert storages[0] == compact_storages and storages[1][0] == compact_storages[0]
    assert not set(storages[1][1:]).intersection(compact_storages)
    if q_heads == kv_heads:
        assert set(compact_storages + storages[1][1:]) <= saved
    torch.testing.assert_close(out[: p + a], scores_a)
    torch.testing.assert_close(out.index_select(0, second), scores_b)
    loss = (out[: p + a] * sign_a).sum() + (out.index_select(0, second) * sign_b).sum()
    grads = torch.autograd.grad(loss, (q, k, v))
    assert shapes == [(9, 9), (4, 10)]  # backward invokes no second forward
    for actual, expected in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_real_qwen_projection_gate_and_rope_fit_the_binary_interface(monkeypatch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    torch.manual_seed(4127)
    cfg = Qwen3_5TextConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
    )
    cfg._attn_implementation = "eager"
    ref = hf.Qwen3_5Attention(cfg, 0)
    candidate = deepcopy(ref)
    rotary = hf.Qwen3_5TextRotaryEmbedding(cfg)
    p, a, b = 7, 3, 5
    plan = BinaryPrefixAttention(p, a, b)

    def operator(module, q, k, v, attention_mask, scaling, **kwargs):
        def cpu_kernel(q, k, v, **kwargs):
            return sdpa(q, k, v, kwargs["scaling"]), None

        sequence_major = [t[0].transpose(0, 1) for t in (q, k, v)]
        return plan.apply(*sequence_major, attention=cpu_kernel, scale=scaling)[None], None

    name = "test_binary_prefix_sibling_attention"
    monkeypatch.setitem(hf.ALL_ATTENTION_FUNCTIONS, name, operator)
    candidate.config._attn_implementation = name
    x = torch.randn(1, p + a + b, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_()

    def apply(module, features, positions, mask):
        pos = positions[None, None].expand(3, 1, -1)
        return module(features, position_embeddings=rotary(features, pos), attention_mask=mask)[0]

    idx_a = torch.arange(p + a)
    idx_b = torch.tensor([*range(p), *range(p + a, p + a + b)])
    old = []
    for idx in (idx_a, idx_b):
        length = len(idx)
        mask = torch.full((length, length), float("-inf")).triu(1)
        old.append(apply(ref, x.index_select(1, idx), torch.arange(length), mask[None, None]))
    compact = apply(candidate, y, torch.cat((idx_a, torch.arange(p, p + b))), None)
    new = [compact.index_select(1, idx) for idx in (idx_a, idx_b)]
    signed = [torch.rand_like(old[0]), -torch.rand_like(old[1])]
    for actual, expected in zip(new, old, strict=True):
        torch.testing.assert_close(actual, expected, atol=4e-6, rtol=2e-5)

    def loss(outputs):
        return sum((o * w).sum() for o, w in zip(outputs, signed, strict=True))

    expected = torch.autograd.grad(loss(old), (x, *ref.parameters()))
    actual = torch.autograd.grad(loss(new), (y, *candidate.parameters()))
    for grad, ref_grad in zip(actual, expected, strict=True):
        torch.testing.assert_close(grad, ref_grad, atol=8e-6, rtol=1e-4)


def test_unaligned_projected_inputs_are_rejected_before_kernel_dispatch():
    plan = BinaryPrefixAttention(6, 3, 4)
    aligned = torch.randn(13, 2, 4)
    misaligned = torch.empty(13 * 2 * 4 + 1)[1:].reshape(13, 2, 4)
    with pytest.raises(ValueError, match="FA4-aligned"):
        plan.apply(misaligned, aligned, aligned, attention=None, scale=0.5)


@pytest.mark.gpu
def test_mapped_head_uses_logical_rows_for_native_backward_tiles():
    from unittest.mock import patch

    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA H200":
        pytest.skip("requires the qualified H200 vocabulary backward")
    from prime_rl.trainer.models.layers import lm_head, rl_head_triton

    device, _ = lm_head._triton_grad_device("auto", 8195, 1024, True)
    assert device is not None
    generator = torch.Generator(device="cuda").manual_seed(172)
    head = FusedOutputLinear(16, 8195, 1024).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.normal_(generator=generator)
    # Compact positions alone do not fill a native tile. Logical occurrences do,
    # and the last three logical rows and vocabulary columns stay on eager code.
    n = 1027
    compact = torch.randn(1, 768, 16, device="cuda", dtype=torch.bfloat16, generator=generator, requires_grad=True)
    rows = torch.arange(n, device="cuda") % compact.size(1)
    labels = torch.randint(0, 8195, (1, n), device="cuda", generator=generator)
    temperature = torch.linspace(0.75, 1.5, n, device="cuda")[None]
    credit = torch.ones(1, n, device="cuda")
    credit[:, 768:] = -0.9995
    results = []
    for mapped in (False, True):
        head.triton_grad_device = device if mapped else None
        with patch.object(rl_head_triton, "logit_grad", wraps=rl_head_triton.logit_grad) as launch:
            hidden = compact if mapped else compact.index_select(1, rows)
            out = head(hidden, labels, temperature, occurrence_rows=rows if mapped else None)
            grad = torch.autograd.grad(out["logprobs"], (compact, head.weight), credit)
            assert launch.call_count == int(mapped)
            if mapped:
                assert launch.call_args.args[0].shape == (1024, 8192)
        results.append((out["logprobs"], out["entropy"], *grad))
    for expanded, mapped in zip(*results, strict=True):
        torch.testing.assert_close(mapped, expanded, rtol=0, atol=0)


@pytest.mark.parametrize(("shared", "width"), [(0, 3), (1, 3), (8, 0), (8, 3)])
def test_shared_conv_halo_casts_once_after_ordered_sibling_accumulation(shared, width):
    from prime_rl.trainer.packed_prefix import _binary_layout
    from prime_rl.trainer.qwen35_prefix import SharedConvHalo

    layout = _binary_layout(BinaryPrefixAttention(shared, 5, 2, (3, 1)), width + 1, "cpu")
    x = torch.randn(1, 7, layout.representatives.numel(), dtype=torch.bfloat16, requires_grad=True)
    oracle = x.detach().double().requires_grad_()
    reference = F.pad(oracle, (0, 1)).index_select(2, layout.conv_tape)
    actual = SharedConvHalo.apply(x, layout, width)
    torch.testing.assert_close(actual, reference.bfloat16(), rtol=0, atol=0)
    upstream = torch.rand_like(actual)
    history = min(shared, width)
    if history:
        # Arrange the four copies to lose the small residual with BF16 intermediate additions.
        offset = width + shared
        for length, value in zip(layout.binary.suffixes, (256.0, 1.0, -256.0, 0.5), strict=True):
            upstream[..., offset + width - history : offset + width] = value
            offset += width + length
    expected = torch.autograd.grad(reference, oracle, upstream.double())[0].bfloat16()
    torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0], expected, rtol=0, atol=0)
