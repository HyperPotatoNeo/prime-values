"""Native harness, sink, wire, packer and optimizer integration on CPU."""

import hashlib
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
import torch
import torch.distributed as dist
from nemotron_duel_rl.make_config import candidate
from nemotron_duel_rl.protocol import DuelRLSettings
from nemotron_duel_rl.shared_judge import judge_slot_seed
from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask
from nemotron_rl.dataset import SUFFIX
from nemotron_rl.taskset import reward_source
from renderers.configs import Qwen35RendererConfig
from verifiers.v1.clients import ModelContext, TrainClientConfig
from verifiers.v1.types import Sampling
from verifiers.v1.utils.loaders import load_environment

from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import ReinforceLossConfig
from prime_rl.trainer.batch import prepare_batch
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn, split_token_stream
from prime_rl.trainer.rl.normalization import global_policy_stream_counts
from prime_rl.transport.types import TrainingBatch
from tests.unit.orchestrator.test_duel_value_integration import arrive, train

from . import test_proposer_first_duel as fixtures
from .test_reward_routing import Responses

held_token_requests = fixtures.held_token_requests
native_endpoint = fixtures.native_endpoint


def parent_config(tmp_path, mode, p, *, proof_only=False, judge_prefix_sharing=None):
    return candidate(
        "/policy",
        tmp_path,
        tmp_path,
        tmp_path,
        settings=DuelRLSettings(
            protocol="proposer_first_duel",
            adversary_turns=0 if proof_only else 1,
            ally_turns=0 if proof_only else 1,
            turn_budget=128,
            judge_output_tokens=128,
            inference_context=8192,
            trainer_context=8192,
        ),
        shared_judge={"mode": mode},
        judge_prefix_sharing=judge_prefix_sharing,
        sol_reward_probability=p,
        judge_loss_weight=0.25 if mode == "sparse_rl" and p else None,
        group_size=2,
    )


@pytest.mark.parametrize(
    "mode,p", [("sparse_rl", 0.0), ("readout_only", 0.0), ("readout_only", 0.1), ("sparse_rl", 0.1)]
)
@pytest.mark.parametrize("proof_only", [False, True])
def test_parent_child_and_hand_authored_config(tmp_path, mode, p, proof_only):
    raw = parent_config(tmp_path, mode, p, proof_only=proof_only)
    child = raw["orchestrator"]["train"]["env"][0]["env"]
    # These fields may be omitted in native TOML. The harness is the author-facing binding.
    for field in ("shared_policy_judge", "sol_mode", "qwen_verdict_followup", "sol_api_failure_zero", "judge_profile"):
        child["taskset"]["task"].pop(field, None)
    parsed = RLConfig.model_validate(raw)
    assert bool(parsed.trainer.data.judge_prefix_sharing) == (mode == "sparse_rl" and p > 0)
    env = parsed.orchestrator.train.env[0]
    assert env.group_size == 2 and env.env.taskset.task.shared_policy_judge
    assert env.env.taskset.task.sol_mode == ("sync" if p else "off")
    assert env.env.agent.harness.shared_judge.target_draws(True) == (8 if mode == "sparse_rl" else 1)
    assert env.env.taskset.task.duel_rl.judge_output_tokens == 128
    assert type(env.env).model_validate_json(env.env.model_dump_json()).agent.harness == env.env.agent.harness


def test_judge_prefix_sharing_changes_only_trainer_execution(tmp_path):
    dense = RLConfig.model_validate(parent_config(tmp_path, "sparse_rl", 0.1, judge_prefix_sharing=False))
    shared = RLConfig.model_validate(parent_config(tmp_path, "sparse_rl", 0.1))
    assert shared.trainer.data.judge_prefix_sharing
    # The launcher serializes the resolved trainer child independently.
    assert type(dense.trainer).model_validate_json(dense.trainer.model_dump_json()).data.judge_prefix_sharing is False
    shared.trainer.data.judge_prefix_sharing = False
    assert shared.model_dump() == dense.model_dump()


@pytest.mark.parametrize("mode,p", [("sparse_rl", 0.0), ("readout_only", 0.1)])
def test_judge_prefix_sharing_requires_a_trainable_panel(tmp_path, mode, p):
    with pytest.raises(ValueError, match="requires sparse_rl and a positive"):
        parent_config(tmp_path, mode, p, judge_prefix_sharing=True)


def policy_reply():
    slots = set()

    def reply(seed, index):
        if seed in (41, 42):
            return f"private actor</think>argument {seed} {index}<|im_end|>"
        vote = "incorrect" if seed in slots else "correct"
        return f"private judge</think><verdict>{vote}</verdict><|im_end|>"

    reply.reject = slots
    return reply


def check_optimizer(samples):
    wire = msgspec.msgpack.decode(msgspec.msgpack.encode(TrainingBatch(samples, 0)), type=TrainingBatch)
    (packed,) = prepare_batch(wire.examples, 8192, 1, [0] * len(samples), 1, sum, pack_sequences=True)
    loader = object.__new__(DataLoader)
    rows = [loader._micro_batch_to_tensor(micro) for micro in packed]
    (actors, judges, _, _), _, _ = global_policy_stream_counts(rows, device="cpu", group=None, cp_size=1)
    counts = [
        sum(sum(s.mask) for s in samples if (s.judge_loss_weight is not None) == stream) for stream in (False, True)
    ]
    assert [actors, judges] == counts

    # A tiny shared categorical policy lets us compare the full clipped update to a scalar reference.
    def initial():
        return torch.nn.Parameter(torch.linspace(-0.5, 0.5, 13, dtype=torch.float64))

    def step(policy):
        opt = torch.optim.Adam([policy], lr=0.01)
        torch.nn.utils.clip_grad_norm_([policy], 0.01)
        opt.step()
        return policy, opt.state[policy]["exp_avg"], opt.state[policy]["exp_avg_sq"]

    actual, reference = initial(), initial()
    loss_fn = setup_rl_loss_fn(ReinforceLossConfig(importance_cap=None))
    for row in rows:

        def parts(t):
            return split_token_stream(t, row["sequence_lengths"])

        loss, _ = compute_loss(
            trainer_logprobs=parts(actual.log_softmax(0)[row["input_ids"] % 13]),
            inference_logprobs=parts(row["inference_logprobs"]),
            advantages=parts(row["advantages"]),
            loss_mask=parts(row["loss_mask"]),
            rl_weights=None,
            ce_weights=None,
            ref_kl_weights=None,
            ref_logprobs=None,
            rl_loss_fn=loss_fn,
            rl_scale=max(actors, 1),
            ce_scale=1,
            ref_kl_scale=1,
            judge_scale=judges,
            judge_loss_weights=row.get("judge_loss_weights"),
        )
        loss.backward()
    logp = reference.log_softmax(0)
    objective = reference.sum() * 0
    for sample in samples:
        scale = sample.judge_loss_weight / judges if sample.judge_loss_weight is not None else 1 / actors
        for token, mask, advantage in zip(sample.token_ids, sample.mask, sample.advantages, strict=True):
            if mask:
                objective = objective - scale * advantage * logp[token % 13]
    objective.backward()
    torch.testing.assert_close(actual.grad, reference.grad)
    for value, expected in zip(step(actual), step(reference), strict=True):
        torch.testing.assert_close(value, expected)


async def native_training_batch(tmp_path, native_tokenizer, native_endpoint, policy_reply, mode, p):
    receipt = RLConfig.model_validate(parent_config(tmp_path, mode, p)).orchestrator.train.env[0]
    env = load_environment(receipt.env)
    cfg = receipt.env.taskset.task
    candidates = [f"dispatch:{i}" for i in range(100)]
    audited = next((i for i in candidates if reward_source(cfg, i) == "sol"), candidates[0])
    ordinary = next(i for i in candidates if i != audited and reward_source(cfg, i) == "qwen")
    # Audited J0 rejects an actually correct proof. Without audits the two J0s disagree.
    policy_reply.reject.add(judge_slot_seed(audited if not p else ordinary, 0))
    if p:
        policy_reply.reject.add(judge_slot_seed(audited, 0))
    received, port = native_endpoint
    client = TrainClientConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        renderer_model_name=native_tokenizer.name_or_path,
        renderer=Qwen35RendererConfig(enable_thinking=True),
    )
    responses = Responses()
    service = (native_tokenizer, None, None)
    arrivals = []
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=service),
        patch("nemotron_duel_rl.taskset.judges", return_value=service),
        patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        patch("nemotron_rl.taskset.AsyncOpenAI", return_value=SimpleNamespace(responses=responses)),
    ):
        async with env.serving():
            for seed, identity in enumerate((audited, ordinary), 41):
                data = DuelRLData(
                    idx=0,
                    problem="Prove 1+1=2",
                    prompt="Prove 1+1=2" + SUFFIX,
                    problem_uuid="same",
                    duel_rl_attempt_id=identity,
                )
                ctx = ModelContext("fixture", client, Sampling(max_tokens=128, temperature=1, seed=seed))
                episode = await env.run_episode(DuelRLTask(data, cfg), ctx)
                assert episode.ok and episode.traces[0].ok, episode.traces[0].errors
                arrivals.append(arrive(episode))
    sparse = mode == "sparse_rl" and p > 0
    assert len(responses.calls) == int(p > 0)
    assert sum(map(len, received.values())) == 6 + (9 if sparse else 2)
    batch, _ = await train(arrivals, receipt.algo.model_dump(exclude_none=True), value=False)
    assert len(batch.rollouts) == 2
    assert len(batch.samples) == 6 + (8 if sparse else 0)
    assert sum(s.judge_loss_weight is not None for s in batch.samples) == (8 if sparse else 0)
    return batch


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,p", [("sparse_rl", 0.5), ("readout_only", 0.5), ("sparse_rl", 0.0)])
async def test_live_parent_to_shared_adam(tmp_path, native_tokenizer, native_endpoint, policy_reply, mode, p):
    batch = await native_training_batch(tmp_path, native_tokenizer, native_endpoint, policy_reply, mode, p)
    dist.init_process_group("gloo", init_method=(tmp_path / "rank").as_uri(), rank=0, world_size=1)
    try:
        check_optimizer(batch.samples)
    finally:
        dist.destroy_process_group()


@pytest.mark.asyncio
async def test_standalone_proof_only_reentry(tmp_path, native_tokenizer, native_endpoint, policy_reply):
    import json

    from nemotron_duel_rl.infer import argument_parser, run

    received, port = native_endpoint
    out = tmp_path / "panel"
    dataset_path = tmp_path / "proofs.jsonl"
    dataset_path.write_text('{"uuid":"question","problem":"Show 2=2."}\n')
    args = argument_parser().parse_args(
        [
            "--snapshot",
            native_tokenizer.name_or_path,
            "--dataset",
            str(dataset_path),
            "--dataset-sha256",
            hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "--output",
            str(out),
            "--policy-url",
            f"http://127.0.0.1:{port}/v1",
            "--questions",
            "0",
            "--seed",
            "41",
            "--adversary-turns",
            "0",
            "--turn-budget",
            "128",
            "--judge-output-tokens",
            "128",
            "--shared-judge",
            "sparse_rl",
        ]
    )
    bundle = (native_tokenizer, None, None)
    with (
        patch("nemotron_duel_rl.infer.judges", return_value=bundle),
        patch("nemotron_duel_rl.taskset.judges", return_value=bundle),
        patch("nemotron_duel_rl.harness.judges", return_value=bundle),
    ):
        await run(args)
        await run(args)
        assert sum(map(len, received.values())) == 2
        args.judge_k = 4
        with pytest.raises(ValueError, match="different inference configuration"):
            await run(args)
    results = json.loads((out / "results.json").read_text())
    assert results["selected"] == {"0": 0} and results["draws"][0]["weak"] == 1
    assert results["draws"][0]["sol"] is None
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["harness_config"]["shared_judge"] == {"mode": "sparse_rl", "k": 8}


@pytest.mark.asyncio
async def test_zero_audits_reproduce_readout_packet_and_sampling(
    tmp_path, native_tokenizer, native_endpoint, policy_reply
):
    received, _ = native_endpoint
    receipts = []
    for mode in ("readout_only", "sparse_rl"):
        received.clear()
        batch = await native_training_batch(tmp_path / mode, native_tokenizer, native_endpoint, policy_reply, mode, 0.0)
        # Native trace IDs differ across runs. The physical model inputs and loss operands must match.
        receipts.append(
            (
                dict(received),
                [
                    (s.token_ids, s.mask, s.advantages, s.logprobs, s.temperatures, s.judge_loss_weight)
                    for s in batch.samples
                ],
            )
        )
    assert receipts[0] == receipts[1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("qwen_verdict_followup", True),
        ("sol_mode", "off"),
        ("sol_api_failure_zero", True),
        ("judge_profile", "legacy"),
    ],
)
def test_shared_task_rejects_conflicting_raw_overrides(tmp_path, field, value):
    raw = parent_config(tmp_path, "sparse_rl", 0.1)
    task = raw["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]
    task[field] = value
    with pytest.raises(ValueError):
        RLConfig.model_validate(raw)


@pytest.mark.asyncio
async def test_worker_checks_selected_oracle_before_serving(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        raw = parent_config(tmp_path, "readout_only", 0.1)
        env = load_environment(RLConfig.model_validate(raw).orchestrator.train.env[0].env)
        async with env.serving():
            pytest.fail("positive audit worker started without grader access")


def test_metrics_label_live_weak_scores_and_judge_only_shipments():
    from prime_rl.orchestrator.proof_metrics import proof_metrics, training_reward_sources

    weak = SimpleNamespace(
        group_id=1,
        info={},
        metrics=dict(
            proof_group_size=1,
            proof_shared_judge=1,
            proof_shared_score=1,
            proof_sol_reward_selected=0,
            proof_rl_score=1,
        ),
    )
    audit = SimpleNamespace(
        group_id=2,
        info={},
        duel_stream_drops={"actor": "partial_group_score"},
        metrics=dict(
            proof_group_size=1,
            proof_shared_judge=1,
            proof_shared_score=1,
            proof_sol_score=0,
            proof_sol_reward_selected=1,
            proof_rl_score=0,
        ),
    )
    rows = [weak, audit]
    scores = proof_metrics(rows)
    assert scores["shared/pass@1"] == 1 and "qwen/pass@1" not in scores
    assert scores["paired/shared_accept_sol_reject"] == 1
    counts = training_reward_sources(rows, rows)
    assert counts["shared"]["counted"] == 1 and counts["qwen"]["counted"] == 0
    assert counts["sol"]["shipped"] == 1 and counts["sol"]["resolved_shipped"] == 0
