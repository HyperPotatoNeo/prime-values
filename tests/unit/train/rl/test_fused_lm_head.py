import pytest
import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama.configuration_llama import LlamaConfig

from prime_rl.trainer.models import cast_float_and_contiguous
from prime_rl.trainer.models.layers.lm_head import (
    FusedOutputLinear,
    VanillaOutputLinear,
    _quack_has_square_dx_chunk,
    inject_prime_lm_head,
)
from prime_rl.trainer.models.llama import LlamaForCausalLM as PrimeRLLlamaForCausalLM
from prime_rl.trainer.rl.loss import compute_entropy, selective_log_softmax, shift_tensor_left, shift_tensor_right
from prime_rl.utils.utils import default_dtype


def _baseline_logprobs_and_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, *, temperature: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Baseline logprobs and entropy with per-token temperature tensor."""
    logits = hidden @ weight.t()
    # temperature is [b, s], logits is [b, s, v]
    logits = logits / temperature.unsqueeze(-1)
    logp = torch.log_softmax(logits, dim=-1).gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    ent = compute_entropy(logits)
    return logp, ent


def test_fused_lm_head_matches_full_logits_forward_and_backward_cpu():
    torch.manual_seed(0)
    b, s, h, v = 2, 4, 8, 37
    temperature = torch.full((b, s), 1.7, dtype=torch.float32)
    chunk_size = 3

    hidden0 = torch.randn(b, s, h, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, v, (b, s), dtype=torch.long)
    weight0 = torch.randn(v, h, dtype=torch.float32, requires_grad=True)

    # Baseline
    logp0, ent0 = _baseline_logprobs_and_entropy(hidden0, weight0, labels, temperature=temperature)
    loss0 = logp0.sum()
    loss0.backward()
    grad_hidden0 = hidden0.grad.detach().clone()
    grad_weight0 = weight0.grad.detach().clone()

    # Fused
    hidden1 = hidden0.detach().clone().requires_grad_(True)
    weight1 = weight0.detach().clone().requires_grad_(True)
    lm = FusedOutputLinear(in_features=h, out_features=v, chunk_size=chunk_size)
    lm.weight = torch.nn.Parameter(weight1)

    out = lm(hidden1, labels, temperature=temperature)
    assert out.get("logits") is None
    assert out.get("logprobs") is not None
    assert out.get("entropy") is not None

    loss1 = out["logprobs"].sum()
    loss1.backward()
    grad_hidden1 = hidden1.grad.detach().clone()
    grad_weight1 = lm.weight.grad.detach().clone()

    torch.testing.assert_close(out["logprobs"], logp0, rtol=0, atol=1e-5)
    torch.testing.assert_close(out["entropy"], ent0, rtol=0, atol=1e-5)
    torch.testing.assert_close(grad_hidden1, grad_hidden0, rtol=0, atol=1e-5)
    torch.testing.assert_close(grad_weight1, grad_weight0, rtol=0, atol=1e-5)


def test_confident_actions_keep_their_logprob_and_signed_gradient():
    # One runner-up shares the winner's vocabulary tile; the other is in the next tile.
    vocab = 8194
    head = FusedOutputLinear(2, vocab, chunk_size=2)
    with torch.no_grad():
        head.weight.fill_(-64)
        head.weight[8192:, 0] = torch.tensor([32.0, 18.0])
        head.weight[2, 1], head.weight[8192, 1] = 64, 24
    hidden = torch.eye(2).unsqueeze(0)
    labels = torch.tensor([[8192, 2]])
    temperature = torch.tensor([[1.0, 2.0]])
    credit = torch.tensor([[0.75, -1.25]])
    output = head(hidden, labels, temperature)
    (dw,) = torch.autograd.grad(output["logprobs"], head.weight, credit)

    weight64 = head.weight.detach().double().requires_grad_()
    logits64 = (hidden.double() @ weight64.T) / temperature.unsqueeze(-1)
    all_logp = logits64.log_softmax(-1)
    reference = all_logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    (dw64,) = torch.autograd.grad(reference, weight64, credit.double())
    torch.testing.assert_close(output["logprobs"].double(), reference, rtol=2e-6, atol=0)
    torch.testing.assert_close(output["entropy"].double(), -(all_logp.exp() * all_logp).sum(-1), rtol=2e-6, atol=0)
    rows, cols = [8192, 8193, 2, 8192], [0, 0, 1, 1]
    torch.testing.assert_close(dw[rows, cols].double(), dw64[rows, cols], rtol=2e-6, atol=0)


def test_candidate_gradients_keep_duplicate_winner_and_small_rival_credits():
    vocab, rival, winner = 8194, 2, 8192
    head = FusedOutputLinear(2, vocab, chunk_size=2)
    with torch.no_grad():
        head.weight.fill_(-256)
        head.weight[rival] = torch.tensor([16.0, 12.0])
        head.weight[winner] = torch.tensor([16.0, 32.0])
    hidden = torch.eye(2).unsqueeze(0).requires_grad_()
    # Rows 0 and 3 share a confident prediction; row 1 ties across vocabulary tiles.
    occurrences = torch.tensor([1, 0, 0, 1])
    rows = torch.tensor([0, 1, 3])
    labels = torch.tensor([[winner, rival, rival, winner]])
    candidates = torch.tensor(
        [[[rival, winner, rival], [winner, rival, rival], [winner, rival, rival], [winner, rival, rival]]]
    )
    temperatures = torch.tensor([[1.0, 2.0, 1.0, 1.0]])
    # The rival's credit in row 0 is below one ULP of the summed winner credit and
    # reverses its derivative. In row 3, equal and opposite credits on the rival
    # must preserve its contribution from the normalizer. Row 2 is out of scope.
    credits = torch.tensor([[[1.0, 2**-28, -0.25, 0], [-0.5, 0.75, 1.0, 0], [2, 3, 4, 5], [-1, 0.5, 1, -1]]])
    with head.restrict_to_rows(rows):
        out = head(hidden, labels, temperatures, occurrence_rows=occurrences, candidate_ids=candidates)
    scores = torch.cat((out["logprobs"][..., None], out["topk_logprobs"]), dim=-1)
    dw, dh = torch.autograd.grad(scores, (head.weight, hidden), credits)

    w64 = head.weight.detach().double().requires_grad_()
    h64 = hidden.detach().double().requires_grad_()
    logits64 = h64[:, occurrences[rows]] @ w64.T / temperatures[:, rows, None]
    logp64 = logits64.log_softmax(-1)
    ids = torch.cat((labels[..., None], candidates), dim=-1)
    reference = logp64.gather(-1, ids[:, rows])
    dw64, dh64 = torch.autograd.grad(reference, (w64, h64), credits[:, rows].double())
    torch.testing.assert_close(scores[:, rows].double(), reference, rtol=2e-6, atol=0)
    torch.testing.assert_close(out["entropy"][:, rows].double(), -(logp64.exp() * logp64).sum(-1), rtol=2e-6, atol=0)
    assert dw64[winner, 1] < 0
    torch.testing.assert_close(dw[[rival, winner]].double(), dw64[[rival, winner]], rtol=2e-6, atol=0)
    torch.testing.assert_close(dh.double(), dh64, rtol=2e-6, atol=1e-14)


@pytest.mark.parametrize(
    ("candidates", "credits", "residual"),
    [([1], [1 + 2**-23, 1], 2**-24), ([1, 0], [1, 1, 2**-28], 2**-29)],
)
def test_tied_selected_ids_keep_both_sides_of_a_small_signed_residual(candidates, credits, residual):
    head = FusedOutputLinear(1, 2, chunk_size=1)
    with torch.no_grad():
        head.weight.fill_(1)
    out = head(torch.ones(1, 1, 1), torch.tensor([[0]]), torch.ones(1, 1), candidate_ids=torch.tensor([[candidates]]))
    selected = torch.cat((out["logprobs"][..., None], out["topk_logprobs"]), dim=-1)
    (dw,) = torch.autograd.grad(selected, head.weight, torch.tensor([[credits]]))
    torch.testing.assert_close(dw[:, 0], torch.tensor([residual, -residual]), rtol=0, atol=0)


@pytest.mark.parametrize("gap", [20.0, 40.0])
def test_tied_candidate_credits_preserve_tiny_unselected_mass(gap):
    head = FusedOutputLinear(1, 3, chunk_size=1)
    with torch.no_grad():
        head.weight[:, 0] = torch.tensor([0, 0, -gap])
    out = head(torch.ones(1, 1, 1), torch.tensor([[0]]), torch.ones(1, 1), candidate_ids=torch.tensor([[[1]]]))
    (dw,) = torch.autograd.grad(out["logprobs"].sum() + out["topk_logprobs"].sum(), head.weight)
    tail = torch.tensor(-gap, dtype=torch.float64).exp()
    expected = torch.tensor([1, 1, -2]) * (tail / (2 + tail))
    torch.testing.assert_close(dw[:, 0].double(), expected.double(), rtol=2e-6, atol=0)


def test_finite_candidate_credits_with_sum_outside_fp32_still_give_finite_gradients():
    head = FusedOutputLinear(1, 4, chunk_size=1)
    with torch.no_grad():
        head.weight.zero_()
    out = head(torch.ones(1, 1, 1), torch.tensor([[0]]), torch.ones(1, 1), candidate_ids=torch.tensor([[[1]]]))
    (dw,) = torch.autograd.grad((out["logprobs"].sum() + out["topk_logprobs"].sum()) * 2e38, head.weight)
    torch.testing.assert_close(dw[:, 0], torch.tensor([1e38, 1e38, -1e38, -1e38]), rtol=1e-6, atol=0)


def test_fp64_temperature_retains_its_scaled_row_max_in_backward():
    head = FusedOutputLinear(1, 2, chunk_size=1)
    with torch.no_grad():
        head.weight.fill_(1e8)
    out = head(torch.ones(1, 1, 1), torch.tensor([[0]]), torch.tensor([[3.0]], dtype=torch.float64))
    (dw,) = torch.autograd.grad(out["logprobs"].sum(), head.weight)
    torch.testing.assert_close(dw[:, 0], torch.tensor([1 / 6, -1 / 6]), rtol=1e-7, atol=0)


def test_leading_negative_infinity_tile_contributes_zero_mass():
    head = FusedOutputLinear(1, 8194, chunk_size=1)
    with torch.no_grad():
        head.weight.fill_(-torch.inf)
        head.weight[-2:] = 0
    hidden, label, temperature = torch.ones(1, 1, 1), torch.tensor([[8192]]), torch.ones(1, 1)
    out = head(hidden, label, temperature)
    (dw,) = torch.autograd.grad(out["logprobs"], head.weight)
    log_two = torch.tensor([[2.0]]).log()
    torch.testing.assert_close(out["logprobs"], -log_two)
    torch.testing.assert_close(out["entropy"], log_two)
    assert torch.count_nonzero(dw[:-2]) == 0
    torch.testing.assert_close(dw[-2:, 0], torch.tensor([0.5, -0.5]))
    with torch.no_grad():
        head.weight.fill_(-torch.inf)
        undefined = head(hidden, label, temperature)
        assert undefined["logprobs"].isnan().all() and undefined["entropy"].isnan().all()


def test_underflowed_competitor_has_zero_entropy_and_backward_uses_private_state():
    head = FusedOutputLinear(2, 2, chunk_size=2)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[3e38, 32.0], [-3e38, 12.0]]))
    out = head(torch.eye(2)[None], torch.zeros(1, 2, dtype=torch.long), torch.ones(1, 2))
    assert out["entropy"][0, 0] == out["logprobs"][0, 0] == 0
    # Consumer-side edits to the reported scores must not change the saved Jacobian.
    out["logprobs"].detach().zero_()
    (dw,) = torch.autograd.grad(out["logprobs"].sum(), head.weight)
    mass = torch.tensor(-20.0, dtype=torch.float64).exp()
    expected = mass / (1 + mass)
    torch.testing.assert_close(dw[:, 0], torch.zeros(2))
    torch.testing.assert_close(dw[:, 1].double(), torch.stack((expected, -expected)), rtol=1e-6, atol=0)


def test_fused_lm_head_requires_labels():
    """Test that FusedOutputLinear raises assertion error when labels is None."""
    torch.manual_seed(0)
    b, s, h, v = 2, 3, 4, 9

    hidden = torch.randn(b, s, h, dtype=torch.float32)
    weight = torch.randn(v, h, dtype=torch.float32)
    temperature = torch.full((b, s), 1.0, dtype=torch.float32)

    lm = FusedOutputLinear(in_features=h, out_features=v, chunk_size=5)
    lm.weight = torch.nn.Parameter(weight)

    with pytest.raises(AssertionError, match="FusedOutputLinear requires labels"):
        lm(hidden, labels=None, temperature=temperature)


def test_vanilla_lm_head_returns_logits():
    """Test that VanillaOutputLinear returns logits."""
    torch.manual_seed(0)
    b, s, h, v = 2, 3, 4, 9

    hidden = torch.randn(b, s, h, dtype=torch.float32)
    weight = torch.randn(v, h, dtype=torch.float32)

    lm = VanillaOutputLinear(in_features=h, out_features=v)
    lm.weight = torch.nn.Parameter(weight)

    # VanillaOutputLinear doesn't use temperature - it just returns logits
    out = lm(hidden, labels=None, temperature=None)
    assert out.get("logits") is not None
    assert out.get("logprobs") is None
    assert out.get("entropy") is None

    logits_ref = hidden @ weight.t()
    torch.testing.assert_close(out["logits"], logits_ref, rtol=0, atol=1e-6)


def test_fused_vs_vanilla_integration():
    """Integration test comparing fused and vanilla outputs after postprocessing."""
    torch.manual_seed(42)
    b, s, h, v = 2, 4, 8, 37
    temp_value = 1.7
    temperature = torch.full((b, s), temp_value, dtype=torch.float32)
    chunk_size = 3

    hidden = torch.randn(b, s, h, dtype=torch.float16)
    labels = torch.randint(0, v, (b, s), dtype=torch.long)
    weight = torch.randn(v, h, dtype=torch.float16)

    # Vanilla path: get logits, compute logprobs manually
    vanilla_lm = VanillaOutputLinear(in_features=h, out_features=v)
    vanilla_lm.weight = torch.nn.Parameter(weight.clone())
    vanilla_out = cast_float_and_contiguous(vanilla_lm(hidden, labels=None, temperature=None))

    assert vanilla_out.get("logits") is not None
    logits = vanilla_out["logits"] / temp_value
    vanilla_logprobs = torch.log_softmax(logits, dim=-1).gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    vanilla_entropy = compute_entropy(logits)

    # Fused path: get logprobs and entropy directly
    fused_lm = FusedOutputLinear(in_features=h, out_features=v, chunk_size=chunk_size)
    fused_lm.weight = torch.nn.Parameter(weight.clone())
    fused_out = cast_float_and_contiguous(fused_lm(hidden, labels=labels, temperature=temperature))

    assert fused_out.get("logprobs") is not None
    assert fused_out.get("entropy") is not None

    # Compare: fused should match vanilla within tolerance
    torch.testing.assert_close(fused_out["logprobs"], vanilla_logprobs, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(fused_out["entropy"], vanilla_entropy, rtol=1e-3, atol=1e-4)


@pytest.mark.gpu
def test_full_model_fused_vs_vanilla():
    """Full model integration test comparing fused vs vanilla LM head across multiple training steps."""
    torch.manual_seed(123)

    # Create tiny Llama model for fast testing
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        max_position_embeddings=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=1000,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        attention_bias=False,
        mlp_bias=False,
    )

    with torch.device("cuda"), default_dtype(torch.float32):
        # Create two identical models
        model_vanilla = PrimeRLLlamaForCausalLM._from_config(config)
        model_fused = PrimeRLLlamaForCausalLM._from_config(config)

        # Share weights between models
        model_fused.load_state_dict(model_vanilla.state_dict())

        # Wrap with different LM heads
        inject_prime_lm_head(model_vanilla, chunk_size=None)  # Vanilla
        inject_prime_lm_head(model_fused, chunk_size=32)  # Fused with chunking

    # Setup optimizers
    optimizer_vanilla = torch.optim.AdamW(model_vanilla.parameters(), lr=1e-4)
    optimizer_fused = torch.optim.AdamW(model_fused.parameters(), lr=1e-4)

    # Run a few training steps
    num_steps = 3
    batch_size, seq_len = 2, 64
    temp_value = 1.5

    for step in range(num_steps):
        # Generate random batch
        with torch.device("cuda"):
            labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))
            position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
            temperature = torch.full((batch_size, seq_len), temp_value, dtype=torch.float32, device="cuda")

        # Vanilla forward (returns logits, compute logprobs/entropy using RL train functions)
        optimizer_vanilla.zero_grad()
        out_vanilla = cast_float_and_contiguous(
            model_vanilla(labels, position_ids, labels=labels, temperature=temperature)
        )
        if out_vanilla.get("logprobs") is None:
            assert out_vanilla.get("logits") is not None
            logits = out_vanilla["logits"] / temp_value
            out_vanilla["logprobs"] = selective_log_softmax(logits, labels)
            out_vanilla["entropy"] = compute_entropy(logits)
        loss_vanilla = -out_vanilla["logprobs"].mean()
        loss_vanilla.backward()
        optimizer_vanilla.step()

        # Fused forward (returns logprobs and entropy directly)
        optimizer_fused.zero_grad()
        out_fused = cast_float_and_contiguous(model_fused(labels, position_ids, labels=labels, temperature=temperature))
        if out_fused.get("logprobs") is None:
            assert out_fused.get("logits") is not None
            logits = out_fused["logits"] / temp_value
            out_fused["logprobs"] = selective_log_softmax(logits, labels)
            out_fused["entropy"] = compute_entropy(logits)
        loss_fused = -out_fused["logprobs"].mean()
        loss_fused.backward()
        optimizer_fused.step()

        # Compare outputs (should be very close since models started identical)
        torch.testing.assert_close(out_fused["logprobs"], out_vanilla["logprobs"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(out_fused["entropy"], out_vanilla["entropy"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(loss_fused, loss_vanilla, rtol=1e-4, atol=1e-5)

    # After training, weights should still be close (optimizer steps should be similar)
    for (name_v, param_v), (name_f, param_f) in zip(model_vanilla.named_parameters(), model_fused.named_parameters()):
        if "lm_head" not in name_v:  # Compare non-lm_head params
            torch.testing.assert_close(param_f, param_v, rtol=1e-3, atol=1e-4)


def test_fused_lm_head_correct_shift():
    """
    End-to-end test that the fused LM head with shifted labels, after shift_tensor_right,
    produces logprobs aligned with the inference convention.

    This simulates the full training loop behavior and verifies the importance ratio
    (trainer_logprobs - inference_logprobs) is ~0 for positions that matter in training.
    """
    torch.manual_seed(999)
    b, s, h, v = 2, 16, 32, 50
    temp_value = 1.5
    temperature = torch.full((b, s), temp_value, dtype=torch.float32)
    chunk_size = 13

    hidden = torch.randn(b, s, h, dtype=torch.float32)
    weight = torch.randn(v, h, dtype=torch.float32)
    input_ids = torch.randint(0, v, (b, s), dtype=torch.long)

    # Create shifted labels as done in training
    labels = shift_tensor_left(input_ids)

    # === Fused path (as in training) ===
    fused_lm = FusedOutputLinear(in_features=h, out_features=v, chunk_size=chunk_size)
    fused_lm.weight = torch.nn.Parameter(weight.clone())
    fused_out = fused_lm(hidden, labels=labels, temperature=temperature)
    trainer_logprobs = shift_tensor_right(fused_out["logprobs"])

    # === Inference convention (baseline) ===
    logits = hidden @ weight.t()
    logits = logits / temp_value
    # Shift logits right (prepend zeros, drop last) to get inference convention
    shifted_logits = torch.cat([torch.zeros(b, 1, v, dtype=logits.dtype), logits[:, :-1, :]], dim=1)
    inference_logprobs = (
        torch.log_softmax(shifted_logits, dim=-1).gather(dim=-1, index=input_ids.unsqueeze(-1)).squeeze(-1)
    )

    assert torch.all(trainer_logprobs[:, 0] == 0), "Position 0 should be 0 after shift_tensor_right"

    importance_ratio = trainer_logprobs[:, 1:] - inference_logprobs[:, 1:]
    torch.testing.assert_close(
        importance_ratio,
        torch.zeros(b, s - 1),
        rtol=0,
        atol=1e-4,
        msg="Importance ratio at positions 1 to s-1 should be ~0 (same token probs)",
    )


@pytest.mark.gpu
def test_inject_prime_lm_head_vanilla():
    """Test that inject_prime_lm_head correctly wraps HF model with VanillaOutputLinear."""
    torch.manual_seed(123)

    # Create tiny Llama model using HuggingFace AutoModelForCausalLM
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        max_position_embeddings=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=1000,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        attention_bias=False,
        mlp_bias=False,
    )

    with torch.device("cuda"), default_dtype(torch.float32):
        model = AutoModelForCausalLM.from_config(config)

    # Wrap with VanillaOutputLinear (chunk_size=None)
    inject_prime_lm_head(model, chunk_size=None)

    assert isinstance(model.lm_head, VanillaOutputLinear), "lm_head should be VanillaOutputLinear"

    # Test forward with labels and temperature
    batch_size, seq_len = 2, 64

    with torch.device("cuda"):
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        temperature = torch.full((batch_size, seq_len), 1.5, dtype=torch.float32)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=input_ids, position_ids=position_ids, labels=labels, temperature=temperature)

    # VanillaOutputLinear returns logits
    assert isinstance(out, dict), "Output should be PrimeLmOutput (dict)"
    assert out.get("logits") is not None, "Vanilla path should return logits"
    assert out.get("logprobs") is None, "Vanilla path should not return logprobs"
    assert out["logits"].shape == (batch_size, seq_len, config.vocab_size), "Logits shape mismatch"


@pytest.mark.gpu
def test_inject_prime_lm_head_fused():
    """Test that inject_prime_lm_head correctly wraps HF model with FusedOutputLinear."""
    torch.manual_seed(123)

    # Create tiny Llama model using HuggingFace AutoModelForCausalLM
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        max_position_embeddings=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=1000,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        attention_bias=False,
        mlp_bias=False,
    )

    with torch.device("cuda"), default_dtype(torch.float32):
        model = AutoModelForCausalLM.from_config(config)

    # Wrap with FusedOutputLinear
    inject_prime_lm_head(model, chunk_size=512)

    assert isinstance(model.lm_head, FusedOutputLinear), "lm_head should be FusedOutputLinear"

    # Test forward with labels and temperature
    batch_size, seq_len = 2, 64

    with torch.device("cuda"):
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        temperature = torch.full((batch_size, seq_len), 1.5, dtype=torch.float32)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=input_ids, position_ids=position_ids, labels=labels, temperature=temperature)

    # FusedOutputLinear returns logprobs and entropy
    assert isinstance(out, dict), "Output should be PrimeLmOutput (dict)"
    assert out.get("logprobs") is not None, "Fused path should return logprobs"
    assert out.get("entropy") is not None, "Fused path should return entropy"
    assert out.get("logits") is None, "Fused path should not return logits"
    assert out["logprobs"].shape == (batch_size, seq_len), "Logprobs shape mismatch"
    assert out["entropy"].shape == (batch_size, seq_len), "Entropy shape mismatch"


@pytest.mark.gpu
def test_hf_model_fused_vs_vanilla_matches():
    """Test that fused and vanilla paths produce equivalent results for HF models."""
    torch.manual_seed(42)

    # Create tiny Llama model using HuggingFace AutoModelForCausalLM
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        max_position_embeddings=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=1000,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        attention_bias=False,
        mlp_bias=False,
    )

    with torch.device("cuda"), default_dtype(torch.float32):
        model_vanilla = AutoModelForCausalLM.from_config(config)
        model_fused = AutoModelForCausalLM.from_config(config)
        # Share weights
        model_fused.load_state_dict(model_vanilla.state_dict())

    # Wrap models
    inject_prime_lm_head(model_vanilla, chunk_size=None)
    # Vanilla under BF16 autocast writes a BF16 projection. Match that output contract.
    inject_prime_lm_head(model_fused, chunk_size=32, fp32_logits=False)

    # Test data
    batch_size, seq_len = 2, 64
    temp_value = 1.5

    with torch.device("cuda"):
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        temperature = torch.full((batch_size, seq_len), temp_value, dtype=torch.float32)

    # Run vanilla model
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_vanilla = model_vanilla(
            input_ids=input_ids, position_ids=position_ids, labels=labels, temperature=temperature
        )

    # Compute logprobs and entropy from vanilla logits
    logits = out_vanilla["logits"].float() / temp_value
    vanilla_logprobs = selective_log_softmax(logits, labels)
    vanilla_entropy = compute_entropy(logits)

    # Run fused model
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_fused = model_fused(input_ids=input_ids, position_ids=position_ids, labels=labels, temperature=temperature)

    fused_logprobs = out_fused["logprobs"].float()
    fused_entropy = out_fused["entropy"].float()

    # Compare results
    torch.testing.assert_close(fused_logprobs, vanilla_logprobs, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(fused_entropy, vanilla_entropy, rtol=1e-3, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,softcap,fused_stats",
    [
        (torch.bfloat16, None, False),
        (torch.bfloat16, 3.0, False),
        (torch.float16, None, False),
        (torch.bfloat16, None, True),
        (torch.float16, None, True),
    ],
)
def test_chunked_head_precision_against_dense_reference(dtype, softcap, fused_stats, monkeypatch):
    from prime_rl.trainer.models.layers.lm_head_gemma import GemmaFusedOutputLinear

    # Three vocabulary tiles, eleven token tiles, partial final tiles on both axes.
    generator = torch.Generator(device="cuda").manual_seed(427)
    n, h, v = 53, 32, 2 * 8192 + 17
    hidden = torch.randn(1, n, h, generator=generator, device="cuda").to(dtype).requires_grad_()
    weight = (torch.randn(v, h, generator=generator, device="cuda") * 0.3).to(dtype)
    labels = torch.tensor([0, 8191, 8192, v - 1, -100, v], device="cuda").repeat(9)[:n].view(1, n)
    temperature = torch.linspace(0.7, 1.6, n, device="cuda").view(1, n)
    upstream = torch.randn(1, n, generator=generator, device="cuda")

    with torch.device("meta"):
        head = FusedOutputLinear(h, v, 5) if softcap is None else GemmaFusedOutputLinear(h, v, 5, softcap)
    head.weight = torch.nn.Parameter(weight)
    head.triton_grad_device = torch.cuda.current_device() if fused_stats else None

    # Autograd through a single dense FP64 softmax gives an independent reference.
    # Quantize its derivative exactly once at the BF16/FP16 gradient GEMM boundary.
    x, w = hidden.detach()[0].double(), weight.double()
    projection = (x @ w.t()).requires_grad_()
    logits = projection if softcap is None else softcap * torch.tanh(projection / softcap)
    scaled = logits / temperature[0, :, None].double()
    valid = (labels >= 0) & (labels < v)
    target = scaled.gather(1, labels.clamp(0, v - 1).t()).t()
    ref_lp = torch.where(valid, target, 0.0) - torch.logsumexp(scaled, dim=1)
    ref_entropy = -(scaled.softmax(1) * scaled.log_softmax(1)).sum(1)
    (dlogits,) = torch.autograd.grad(ref_lp, projection, upstream.double())
    g = dlogits.to(dtype).double()
    refs = (g @ w, g.t() @ x)

    def run(expect_fused=False):
        output = head(hidden, labels, temperature)
        assert output["logprobs"].grad_fn.next_functions[0][0].fused_grad == expect_fused
        grads = torch.autograd.grad(output["logprobs"], (hidden, head.weight), upstream)
        assert all(grad.dtype == dtype for grad in grads)
        actual = (grads[0][0], grads[1])
        errors = [(a.double() - r).norm() / r.norm() for a, r in zip(actual, refs, strict=True)]
        return output, errors

    if fused_stats:
        from unittest.mock import Mock

        from prime_rl.trainer.models.layers import rl_head_triton

        grad = Mock(wraps=rl_head_triton.logit_grad)
        monkeypatch.setattr(rl_head_triton, "logit_grad", grad)
    result, errors = run(fused_stats and dtype == torch.bfloat16)
    if fused_stats:
        expected = (n // head.chunk_size) * (v // 8192) if dtype == torch.bfloat16 else 0
        assert grad.call_count == expected
        assert all(args[0].shape == (head.chunk_size, 8192) for args, _ in grad.call_args_list)

    torch.testing.assert_close(result["logprobs"].double(), ref_lp, rtol=0, atol=4e-6)
    torch.testing.assert_close(result["entropy"][0].double(), ref_entropy, rtol=0, atol=8e-6)

    head.fp32_grad_accumulation = False
    forward_only, rounded_errors = run()
    torch.testing.assert_close(forward_only["logprobs"], result["logprobs"], atol=4e-6 if fused_stats else 0, rtol=0)
    for err, rounded in zip(errors, rounded_errors, strict=True):
        assert err < 0.3 * torch.finfo(dtype).eps
        assert err < rounded

    head.fp32_logits = False
    legacy, _ = run()
    legacy_error = (legacy["logprobs"].double() - ref_lp).abs().mean()
    assert legacy_error > 10 * (result["logprobs"].double() - ref_lp).abs().mean()


@pytest.mark.gpu
@pytest.mark.parametrize("train_weight", [False, True])
def test_cuda_autocast_head_replays_operands_and_returns_original_gradient_dtype(train_weight):
    torch.manual_seed(338)
    head = FusedOutputLinear(32, 129, 7).cuda()
    head.weight.requires_grad_(train_weight)
    hidden = torch.randn(1, 11, 32, device="cuda", dtype=torch.bfloat16, requires_grad=not train_weight)
    labels = torch.arange(11, device="cuda").unsqueeze(0)
    temperature = torch.ones(1, 11, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lp = head(hidden, labels, temperature)["logprobs"]
    loss = -lp.mean()
    loss.backward()

    x, w = hidden.detach()[0].double(), head.weight.detach().bfloat16().double()
    logits = (x @ w.t()).requires_grad_()
    ref_lp = logits.log_softmax(1).gather(1, labels.t()).t()
    (g,) = torch.autograd.grad(-ref_lp.mean(), logits)
    g = g.bfloat16().double()
    torch.testing.assert_close(lp.double(), ref_lp, atol=2e-6, rtol=0)
    if train_weight:
        torch.testing.assert_close(head.weight.grad, (g.t() @ x).float(), atol=1e-7, rtol=2e-5)
        assert hidden.grad is None
    else:
        torch.testing.assert_close(hidden.grad[0], (g @ w).bfloat16(), atol=0, rtol=0)
        assert head.weight.grad is None


@pytest.mark.gpu
def test_fused_stats_preserve_masked_nan_gradient():
    # Zero upstream times a NaN probability must keep the baseline NaN gradient.
    torch.manual_seed(4)
    head = FusedOutputLinear(16, 8192 + 17, 2).to(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(1, 3, 16, device="cuda", dtype=torch.bfloat16)
    hidden[0, 1, 1] = torch.nan
    hidden.requires_grad_()
    labels = torch.tensor([[8192, 128, -100]], device="cuda")
    upstream = torch.tensor([[0.4, 0.0, -0.9]], device="cuda")
    temp = torch.tensor([[0.7, 1.3, 2.0]], device="cuda")

    def run(value):
        head.triton_grad_device = torch.cuda.current_device() if value else None
        result = head(hidden, labels, temp)
        assert result["logprobs"].grad_fn.next_functions[0][0].fused_grad == value
        grads = torch.autograd.grad(result["logprobs"], (hidden, head.weight), upstream)
        return result["logprobs"], result["entropy"], *grads

    eager, fused = run(False), run(True)
    for a, b in zip(eager, fused, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=5e-6, equal_nan=True)
    assert eager[2][0, 1].isnan().all()


@pytest.mark.gpu
def test_fused_stats_preserve_eager_label_dtypes():
    head = FusedOutputLinear(16, 8192 + 17, 3).to(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(1, 3, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Eager converts the per-tile gather indices to int64 and accepts these integral-valued FP32 labels.
    labels = torch.tensor([[0.0, 64.0, 127.0]], device="cuda")
    temperature = torch.ones_like(labels)

    def run(flag):
        head.triton_grad_device = torch.cuda.current_device() if flag else None
        result = head(hidden, labels, temperature)
        assert not result["logprobs"].grad_fn.next_functions[0][0].fused_grad
        return result["logprobs"], *torch.autograd.grad(result["logprobs"].sum(), (hidden, head.weight))

    for a, b in zip(run(False), run(True), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("rows", "hidden", "expected"),
    [
        (2, 128, True),  # tiny shard
        (1920, 2048, False),
        (1921, 2048, True),  # first padded tail reaching hidden
        (2048, 2048, True),  # 4096-token SFT pack at CP2
        (2049, 2048, False),
        (4096, 2048, False),  # the same pack at CP1
        (4096 + 1921, 2048, True),  # ragged final chunk after a full one
        (4097, 4096, True),  # square first chunk despite a short tail
        (8192, 5120, False),  # hidden wider than the largest chunk
    ],
)
def test_quack_square_dx_geometry(rows, hidden, expected):
    assert _quack_has_square_dx_chunk(rows, hidden, chunk_size=4096) is expected
