import copy
import math

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from pydantic import ValidationError
from torch import nn

from prime_rl.configs.trainer import EMAKLConfig, ReinforceLossConfig, TrainerConfig
from prime_rl.trainer.rl.ema import EMAReference, copy_or_average_, score_reference
from prime_rl.trainer.rl.loss import LossInputs, reverse_kl_under_sampler, setup_rl_loss_fn


@pytest.mark.parametrize("logits", [[-0.2, 1.7, -2.0], [-1000.0, 0.0, -30.0]])
def test_reverse_kl_matches_exact_off_policy_expectation_and_gradient(logits):
    logits = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    sampler = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64).log().requires_grad_()
    reference = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64).log().requires_grad_()
    policy = logits.log_softmax(-1)
    estimate = (sampler.detach().exp() * reverse_kl_under_sampler(policy, reference, sampler)).sum()
    exact = (policy.exp() * (policy - reference.detach())).sum()
    gradient = torch.autograd.grad(estimate, logits, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(exact, logits)[0]
    torch.testing.assert_close(estimate, exact, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-12, atol=1e-12)
    assert torch.autograd.grad(estimate, (sampler, reference), allow_unused=True) == (None, None)


def test_reverse_kl_retains_finite_fp32_values_and_gradients_across_likelihood_ratios():
    # Equal and nearly equal distributions with a huge importance ratio, a much
    # likelier reference, and a derivative representable only after loss scaling.
    policy = torch.tensor([-1.0, -1.0, -20.0, -21.0, -1.0], requires_grad=True)
    reference = torch.tensor([-1.0, -1.001, -1.0, -1.0, -1.001])
    sampler = torch.tensor([-1000.0, -92.0, -19.0, -1.0, -98.0])
    weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.01])
    statistic = reverse_kl_under_sampler(policy, reference, sampler)
    (gradient,) = torch.autograd.grad(statistic, policy, weights)

    delta = reference.double() - policy.detach().double()
    ratio = (policy.detach().double() - sampler.double()).exp()
    expected = torch.where(delta == 0, 0.0, ratio * (delta.expm1() - delta))
    expected_gradient = torch.where(delta == 0, 0.0, -weights * ratio * delta)
    torch.testing.assert_close(statistic.double(), expected, rtol=1e-5, atol=0)
    torch.testing.assert_close(gradient.double(), expected_gradient, rtol=1e-5, atol=0)


@pytest.mark.parametrize("cap", [None, 0.5, 2.0])
@pytest.mark.parametrize("coefficient", [0.0, 0.03])
def test_reinforce_matches_matched_objective_with_masks_and_weights(cap, coefficient):
    policy = torch.tensor([-0.1, -2.4, -0.7, float("nan")], dtype=torch.float64, requires_grad=True)
    sampler = torch.tensor([-4.0, -0.2, -2.0, float("nan")], dtype=torch.float64)
    reference = torch.tensor([-0.8, -0.4, -1.4, float("nan")], dtype=torch.float64)
    advantages = torch.tensor([2.0, -3.0, 0.0, float("nan")], dtype=torch.float64)
    weights = torch.tensor([0.5, 1.25, 2.0, float("nan")], dtype=torch.float64)
    config = ReinforceLossConfig(importance_cap=cap, ema_kl=EMAKLConfig(coefficient=coefficient))
    result = setup_rl_loss_fn(config)(
        LossInputs(
            policy, sampler, reference if coefficient else None, advantages, torch.tensor([1, 1, 1, 0]).bool(), weights
        )
    )
    p, q, e, advantage = policy[:3], sampler[:3], reference[:3], advantages[:3]
    importance = torch.ones_like(p) if cap is None else torch.exp(torch.clamp_max(p.detach() - q, math.log(cap)))
    expected_tokens = -advantage * importance * p
    if coefficient:
        # The policy-gradient ratio is capped; the differentiable KL ratio is not.
        expected_tokens = expected_tokens + coefficient * (p - q).exp() * ((e - p).exp() - (e - p) - 1)
    expected = (expected_tokens * weights[:3]).sum()
    actual_grad = torch.autograd.grad(result.loss, policy, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, policy)[0]
    torch.testing.assert_close(result.loss, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)
    assert actual_grad[-1] == 0
    if coefficient:
        with pytest.raises(ValueError, match="reference forward"):
            setup_rl_loss_fn(config)(LossInputs(policy, sampler, None, advantages, torch.ones(4, dtype=torch.bool)))
    assert bool(actual_grad[2] != 0) == bool(coefficient)
    empty = setup_rl_loss_fn(config)(
        LossInputs(policy, sampler, reference, advantages, torch.zeros(4, dtype=torch.bool), weights)
    )
    assert empty.loss == 0
    assert torch.isfinite(torch.autograd.grad(empty.loss, policy)[0]).all()


@pytest.mark.parametrize("decay", [0.0, 0.95])
def test_ema_tracks_bf16_publications_and_resumes_exactly(tmp_path, decay):
    policy = nn.Linear(3, 2, bias=False)
    policy.register_buffer("counter", torch.tensor(0))
    ema = EMAReference(copy.deepcopy(policy), policy, decay)
    expected = policy.weight.detach().to(torch.bfloat16).float()
    torch.testing.assert_close(ema.model.weight, expected, rtol=0, atol=0)
    assert not ema.model.training and not ema.model.weight.requires_grad
    assert (ema.updates, ema.last_publication) == (0, -1)
    with torch.no_grad():
        policy.weight.add_(0.0103)
        policy.counter.add_(1)
    ema.update(policy, 0)
    expected.mul_(decay).add_(policy.weight.detach().to(torch.bfloat16).float(), alpha=1 - decay)
    torch.testing.assert_close(ema.model.weight, expected, rtol=0, atol=0)
    assert ema.model.counter == 1
    with pytest.raises(ValueError, match="strictly increasing"):
        ema.update(policy, 0)

    dcp.save({"ema_reference": ema}, checkpoint_id=tmp_path / "checkpoint")
    resumed = EMAReference(copy.deepcopy(policy), policy, decay)
    dcp.load({"ema_reference": resumed}, checkpoint_id=tmp_path / "checkpoint")
    assert (resumed.updates, resumed.last_publication) == (1, 0)
    torch.testing.assert_close(resumed.model.weight, ema.model.weight, rtol=0, atol=0)
    with torch.no_grad():
        policy.weight.add_(0.0271)
    ema.update(policy, 3)
    resumed.update(policy, 3)
    torch.testing.assert_close(resumed.model.weight, ema.model.weight, rtol=0, atol=0)
    assert (resumed.updates, resumed.last_publication) == (2, 3)
    incompatible = EMAReference(copy.deepcopy(policy), policy, 0.5)
    with pytest.raises(ValueError, match="decay"):
        incompatible.load_state_dict(ema.state_dict())


def test_ema_config_is_opt_in_and_roundtrips():
    assert TrainerConfig().loss.type == "default"
    assert ReinforceLossConfig().ema_kl is None
    assert EMAKLConfig().coefficient == 0
    assert EMAKLConfig().decay == 0.95
    with pytest.raises(ValidationError):
        EMAKLConfig(decay=1.0)
    disabled = TrainerConfig(model={"lora": {}}, loss={"type": "reinforce", "ema_kl": {"coefficient": 0}})
    assert disabled.loss.ema_kl.coefficient == 0
    enabled = TrainerConfig(
        model={"name": "Qwen/Qwen3-4B", "impl": "custom"},
        loss={"type": "reinforce", "ema_kl": {"coefficient": 0.01}},
    )
    assert enabled.loss.ema_kl.decay == 0.95
    assert TrainerConfig.model_validate_json(enabled.model_dump_json()) == enabled


@pytest.mark.parametrize("field", ["coefficient", "decay"])
@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_ema_config_rejects_invalid_numbers(field, value):
    with pytest.raises(ValidationError):
        EMAKLConfig(**{field: value})


@pytest.mark.parametrize("loss_type", ["reinforce", "default"])
@pytest.mark.parametrize(
    "override",
    [
        {"max_concurrent_runs": 2},
        {"model": {"lora": {}}},
        {"model": {"fp8": True}},
        {"enable_router_replay": True},
        {"weight_broadcast": {"type": "nccl", "quantize_in_weight_transfer": True}},
    ],
)
def test_ema_config_rejects_unsupported_runtime(override, loss_type):
    config = {
        "model": {"name": "Qwen/Qwen3-4B", "impl": "custom", **override.get("model", {})},
        "loss": {"type": loss_type, "ema_kl": {"coefficient": 0.01}},
        **{key: value for key, value in override.items() if key != "model"},
    }
    with pytest.raises(ValidationError, match="EMA KL"):
        TrainerConfig(**config)


@pytest.mark.parametrize("loss_type", ["reinforce", "default"])
@pytest.mark.parametrize(
    "model_override,extra",
    [
        ({"cp": 2}, {}),
        ({"ep": 4}, {}),
        ({"ep": "auto"}, {}),
        ({"ep": 4, "ep_comm_backend": "deepep"}, {"optim": {"max_norm": None}}),
    ],
)
def test_ema_config_allows_cp_and_ep_parallelism(loss_type, model_override, extra):
    config = TrainerConfig(
        model={"name": "Qwen/Qwen3-4B", "impl": "custom", **model_override},
        loss={"type": loss_type, "ema_kl": {"coefficient": 0.01}},
        **extra,
    )
    assert config.loss.resident_reference() == EMAKLConfig(coefficient=0.01, decay=0.95)


def test_ema_model_config_inherits_policy_or_applies_explicit_ema_parallel():
    inherited = TrainerConfig(
        model={"name": "Qwen/Qwen3-4B", "impl": "custom", "dp_replicate": 2, "cp": 2, "ep": 4},
        loss={"type": "default", "ema_kl": {"coefficient": 0.05, "decay": 0.98}},
        dedicated_ema=True,
    )
    scorer = inherited.ema_model_config()
    assert (scorer.dp_replicate, scorer.cp, scorer.ep) == (2, 2, 4)

    explicit = TrainerConfig(
        model={"name": "Qwen/Qwen3-4B", "impl": "custom", "dp_replicate": 2, "cp": 2, "ep": 4},
        loss={"type": "default", "ema_kl": {"coefficient": 0.05, "decay": 0.98}},
        dedicated_ema=True,
        ema_parallel={"dp_replicate": 1, "cp": 1, "ep": 8, "ep_comm_backend": "torch"},
    )
    explicit_scorer = explicit.ema_model_config()
    assert (explicit_scorer.dp_replicate, explicit_scorer.cp, explicit_scorer.ep) == (1, 1, 8)
    assert explicit_scorer.ep_comm_backend == "torch"
    assert (explicit.model.dp_replicate, explicit.model.cp, explicit.model.ep) == (2, 2, 4)
    assert TrainerConfig.model_validate_json(explicit.model_dump_json()) == explicit
    assert explicit.loss.resident_reference() == EMAKLConfig(coefficient=0.05, decay=0.98)


@pytest.mark.parametrize("bad_parallel", [{"dp_replicate": 0}, {"cp": 0}, {"ep": 0}])
def test_ema_parallel_rejects_non_positive_axes(bad_parallel):
    with pytest.raises(ValidationError):
        TrainerConfig(
            loss={"type": "default", "ema_kl": {"coefficient": 0.01}},
            dedicated_ema=True,
            ema_parallel=bad_parallel,
        )


# Revised: the former custom-Qwen3-4B-only restriction was name-based, not a capability. The
# resident reference is built by the same setup_model factory and forward as the policy.
@pytest.mark.parametrize("loss_type", ["reinforce", "default"])
@pytest.mark.parametrize("model", [{"impl": "hf"}, {"name": "Qwen/Qwen3-0.6B"}, {"impl": "auto"}])
def test_ema_config_has_no_model_name_or_implementation_restriction(model, loss_type):
    config = TrainerConfig(model=model, loss={"type": loss_type, "ema_kl": {"coefficient": 0.01}})
    assert config.loss.resident_reference() == EMAKLConfig(coefficient=0.01, decay=0.95)


def test_dense_llama_ema_scores_and_masked_policy_gradient():
    from transformers import LlamaConfig, LlamaForCausalLM

    from prime_rl.trainer.model import forward
    from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
    from prime_rl.trainer.rl.loss import complete_token_scores, shift_tensor_left, shift_tensor_right

    cfg = TrainerConfig(
        model={"impl": "hf", "fused_lm_head_token_chunk_size": "disabled"},
        loss={"type": "default", "adv_tau": 0, "kl_tau": 0, "ema_kl": {"coefficient": 0.01}},
    )
    torch.manual_seed(7)
    policy = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            attn_implementation="eager",
        )
    ).eval()
    inject_prime_lm_head(policy)
    ema = EMAReference(copy.deepcopy(policy), policy, decay=0.95)
    with torch.no_grad():
        policy.lm_head.weight.mul_(1.5)
    ids = torch.tensor([[4, 2, 1, 8], [7, 6, 3, 9]])
    positions = torch.arange(4).expand_as(ids)
    labels = shift_tensor_left(ids)
    temps = torch.tensor([[0.5, 1.7, 0.8, 1.0], [1.2, 0.9, 2.0, 1.0]])
    scores = ema.score(
        ids,
        positions,
        labels=labels,
        temperature=temps,
        packing_metadata=None,
        prediction_rows=None,
        expected_version=0,
    )

    def categorical(model):
        hidden = model.model(ids, position_ids=positions).last_hidden_state
        logits = torch.nn.functional.linear(hidden, model.lm_head.weight) / temps.unsqueeze(-1)
        return shift_tensor_right(logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1))

    torch.testing.assert_close(scores, categorical(ema.model))
    assert not scores.requires_grad
    output = forward(policy, ids, positions, labels=labels, temperature=temps)
    complete_token_scores(output, labels, temps, with_entropy=True)
    logp = shift_tensor_right(output["logprobs"]).flatten()
    oracle = categorical(policy).flatten()
    torch.testing.assert_close(logp, oracle)
    sampler = logp.detach() + 0.17
    mask = torch.tensor([False, True, False, True, False, True, True, False])
    weights = torch.linspace(0.25, 2, logp.numel())
    loss = setup_rl_loss_fn(cfg.loss)(
        LossInputs(logp, sampler, None, torch.zeros_like(logp), mask, weights, scores.flatten())
    ).loss
    grad = torch.autograd.grad(loss, policy.lm_head.weight)[0]
    gap = oracle[mask] - scores.flatten()[mask]
    expected = (0.01 * weights[mask] * (oracle[mask] - sampler[mask]).exp() * gap).detach()
    oracle_grad = torch.autograd.grad(oracle[mask], policy.lm_head.weight, expected)[0]
    torch.testing.assert_close(grad, oracle_grad)


def test_checkpoint_manager_restores_ema_and_rejects_missing_state(tmp_path):
    from torch.distributed.checkpoint.api import CheckpointException

    from prime_rl.configs.trainer import CheckpointConfig
    from prime_rl.trainer.ckpt import AppState, CheckpointManager
    from prime_rl.trainer.runs import Progress

    policy = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    progress = Progress(step=3, total_tokens=27, total_samples=4)
    ema = EMAReference(copy.deepcopy(policy), policy, 0.95)
    policy(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()
    ema.update(policy, progress.step)
    manager = CheckpointManager(tmp_path, CheckpointConfig())
    manager.additional_state["ema_reference"] = ema
    expected_policy = copy.deepcopy(policy.state_dict())
    expected_ema = copy.deepcopy(ema.state_dict())
    manager.save_to_path(tmp_path / "with-ema", policy, [optimizer], scheduler, progress)
    with torch.no_grad():
        policy.weight.zero_()
        ema.model.weight.zero_()
    ema.updates = 0
    ema.last_publication = -1
    progress.step = 99
    manager.load_from_path(tmp_path / "with-ema", policy, [optimizer], scheduler, progress)
    torch.testing.assert_close(policy.state_dict(), expected_policy, rtol=0, atol=0)
    torch.testing.assert_close(ema.state_dict(), expected_ema, rtol=0, atol=0)
    assert progress == Progress(step=3, total_tokens=27, total_samples=4)
    with pytest.raises(ValueError, match="reserved"):
        AppState(policy, [optimizer], scheduler, progress, {"model": ema}).state_dict()

    manager.additional_state.clear()
    manager.save_to_path(tmp_path / "without-ema", policy, [optimizer], scheduler, progress)
    manager.additional_state["ema_reference"] = ema
    with pytest.raises(CheckpointException, match="Missing key.*ema_reference"):
        manager.load_from_path(tmp_path / "without-ema", policy, [optimizer], scheduler, progress)


def test_ema_reshards_fsdp_reference_after_no_grad_forward(tmp_path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import DTensor

    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        policy = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        reference = copy.deepcopy(policy)
        for model in (policy, reference):
            precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
            fully_shard(model[1], mesh=mesh, reshard_after_forward=False, mp_policy=precision)
            fully_shard(model, mesh=mesh, reshard_after_forward=True, mp_policy=precision)
        ema = EMAReference(reference, policy, 0.95)
        for publication in (1, 2):
            with torch.no_grad():
                ema.model(torch.ones(1, 2))
            assert all(isinstance(param, DTensor) and param.dtype == torch.float32 for param in ema.model.parameters())
            expected = {
                name: param.detach().to_local().clone().mul_(0.95) for name, param in ema.model.named_parameters()
            }
            with torch.no_grad():
                for name, param in policy.named_parameters():
                    param.add_(0.013)
                    expected[name].add_(param.detach().to_local().to(torch.bfloat16).float(), alpha=0.05)
            ema.update(policy, publication)
            for name, param in ema.model.named_parameters():
                torch.testing.assert_close(param.to_local(), expected[name], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(("dtype", "ulp", "decay"), [(torch.bfloat16, 2**-7, 0.995), (torch.float16, 2**-10, 0.9994)])
def test_copy_or_average_low_precision_single_rounds_interpolation(dtype, ulp, decay):
    # [0] traps two-step mul_/add_ double rounding; [1] sub-ULP rounds away; [2] cross-sign step.
    initial = torch.tensor([1.0 + ulp, 1.0, -1.0], dtype=dtype)
    published = torch.tensor([0.5, 1.0 + ulp, 2.0], dtype=torch.float32)
    value = published.to(dtype)

    expected = (decay * initial.double() + (1.0 - decay) * value.double()).to(dtype)
    legacy = initial.clone().mul_(decay).add_(value, alpha=1.0 - decay)
    assert not torch.equal(legacy[:1], expected[:1])
    assert torch.equal(expected[1:2], initial[1:2])

    dest = initial.clone()
    copy_or_average_(dest, published, decay)
    assert torch.equal(dest, expected)


def test_copy_or_average_fp32_bit_exact_and_zero_decay_exact():
    import struct
    from fractions import Fraction

    def _f32(value: float) -> float:
        return struct.unpack("!f", struct.pack("!f", value))[0]

    def _expected_two_rounded_fp32(x: float, y: float, decay: float) -> set[float]:
        d32 = _f32(decay)
        a32 = _f32(1.0 - decay)
        scaled_x = _f32(x * d32)
        non_fma = _f32(scaled_x + _f32(y * a32))
        fma = _f32(float(Fraction(scaled_x) + Fraction(y) * Fraction(a32)))
        return {non_fma, fma}

    decay = 0.999
    initial = torch.tensor([1.0, 1.0 + 2**-23, -0.3, 123.456, 1.0], dtype=torch.float32)
    published = torch.tensor([0.5, 0.5, 2.7, -0.125, -999.0], dtype=torch.float32)
    dest_fp32 = initial.clone()
    copy_or_average_(dest_fp32, published, decay)

    for actual, x, y in zip(dest_fp32.tolist(), initial.tolist(), published.tolist(), strict=True):
        assert actual in _expected_two_rounded_fp32(x, y, decay)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        dest = torch.tensor([float("nan"), float("inf"), -1.0], dtype=dtype)
        src = torch.tensor([0.25, -0.5, 1.5], dtype=torch.float32)
        copy_or_average_(dest, src, 0.0)
        assert torch.equal(dest, src.to(dtype))


def test_ema_reference_bf16_update_matches_single_rounded_bf16_operands():
    policy = nn.Linear(2, 1, bias=False, dtype=torch.float32)
    reference = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        policy.weight.copy_(torch.tensor([[1.0 + 2**-7, -1.0]]))
    ema = EMAReference(reference, policy, decay=0.995)
    with torch.no_grad():
        policy.weight.copy_(torch.tensor([[0.5, 2.0]]))
    ema.update(policy, publication=0)

    init_bf16 = torch.tensor([[1.0 + 2**-7, -1.0]], dtype=torch.bfloat16)
    pub_bf16 = torch.tensor([[0.5, 2.0]], dtype=torch.bfloat16)
    expected = (0.995 * init_bf16.double() + 0.005 * pub_bf16.double()).to(torch.bfloat16)
    assert torch.equal(reference.weight, expected)


@pytest.mark.parametrize("shape", [(2, 4), (4,)])
def test_score_reference_rejects_non_singleton_batch_under_cp_before_collectives(monkeypatch, shape):
    class _FailOnUse:
        def __getattr__(self, name):
            raise AssertionError(f"unexpected access: {name}")

        def __call__(self, *args, **kwargs):
            raise AssertionError("unexpected call")

    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: (_ for _ in ()).throw(AssertionError("collective")))
    tokens = torch.zeros(shape, dtype=torch.long)
    with pytest.raises(ValueError, match=r"packed \[1, tokens\]"):
        score_reference(
            _FailOnUse(),
            tokens,
            tokens,
            labels=tokens,
            temperature=torch.ones(shape),
            packing_metadata=None,
            prediction_rows=None,
            cp_group=_FailOnUse(),
        )


def test_checkpoint_manager_parallel_geometry_roundtrip_and_tamper(tmp_path):
    import json

    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint import load as dcp_load

    from internal.elastic_run.fixed_import import PARALLEL_GEOMETRY_PATH, _fixed_geometry, checkpoint_metadata
    from prime_rl.configs.rl import RLConfig
    from prime_rl.configs.trainer import CheckpointConfig
    from prime_rl.trainer.ckpt import CheckpointManager
    from prime_rl.trainer.runs import Progress

    source = RLConfig.model_validate(
        {
            "trainer": {"model": {"cp": 2, "ep": 1}},
            "orchestrator": {},
            "inference": {},
            "deployment": {"type": "single_node", "num_train_gpus": 4},
        }
    ).model_dump(mode="json")
    model_cfg = source["trainer"]["model"]
    expected = {
        "world_size": 4,
        "dp_replicate": model_cfg["dp_replicate"],
        "cp": 2,
        "ep": 2,
        "cp_style": model_cfg["cp_style"],
        "ep_comm_backend": model_cfg["ep_comm_backend"],
    }
    policy = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    progress = Progress(step=3, total_tokens=27, total_samples=4)
    manager = CheckpointManager(tmp_path, CheckpointConfig())
    manager.rl_parallel_geometry = expected
    ckpt = tmp_path / "geom-ckpt"
    manager.save_to_path(ckpt, policy, [optimizer], scheduler, progress)

    ns, key = PARALLEL_GEOMETRY_PATH
    raw = {ns: {key: b""}}
    dcp_load(raw, storage_reader=FileSystemReader(ckpt), no_dist=True)
    assert isinstance(raw[ns][key], bytes) and json.loads(raw[ns][key]) == expected

    meta = checkpoint_metadata(ckpt)
    assert isinstance(meta["parallel_geometry"], dict) and meta["parallel_geometry"] == expected and meta["step"] == 3
    auto_src = copy.deepcopy(source)
    auto_src["trainer"]["model"]["ep"] = "auto"
    geom = _fixed_geometry(auto_src, 4, meta)
    assert auto_src["trainer"]["model"]["ep"] == 2 and (
        geom["island_gpus"],
        geom["dp_shard"],
        geom["cp"],
        geom["ep"],
    ) == (4, 2, 2, 2)

    manager.rl_parallel_geometry = {**expected, "cp": 4}
    manager.save_to_path(tmp_path / "tampered", policy, [optimizer], scheduler, progress)
    for bad_meta in (meta, {"parallel_geometry": raw[ns][key]}, checkpoint_metadata(tmp_path / "tampered")):
        with pytest.raises(ValueError):
            _fixed_geometry(copy.deepcopy(source), 4, bad_meta)
