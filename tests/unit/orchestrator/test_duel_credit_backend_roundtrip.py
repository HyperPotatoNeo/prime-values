"""Replay sampled Duel excerpts through each serving protocol and a committed CPU policy update."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from renderers.client import _parse_completion_logprobs
from verifiers.v1.types import WeightVersionSpan

import prime_rl.trainer.runs as runs
import prime_rl.trainer.world as world
from prime_rl.configs.shared import FileSystemTransportConfig
from prime_rl.configs.trainer import DefaultLossConfig
from prime_rl.duel.credit_audit import DuelCreditAudit
from prime_rl.inference.sglang.protocol import SamplingParams, build_generate_response
from prime_rl.rollout_audit import AuditJournal, reconcile
from prime_rl.rollout_audit.journal import read_journal
from prime_rl.trainer.rl.credit_receipt import PolicyCreditReceipt
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn
from prime_rl.trainer.rl.normalization import global_loss_scales
from prime_rl.trainer.rl.packer import SinglePacker
from prime_rl.transport.filesystem import FileSystemMicroBatchReceiver, FileSystemTrainingBatchSender
from prime_rl.transport.types import TrainingBatch
from tests.unit.orchestrator.test_duel_value_integration import Branch, arrive, excerpt_episode, train
from tests.unit.train.rl.test_packer import create_run_with_config


def cases(backend):
    if backend == "vllm":
        rows = json.loads((Path(__file__).parent / "fixtures/duel_value_tokens.json").read_text())["2-2/0"]
        return [(r["reward"], [Branch(**b) for b in r["branches"]]) for r in rows]

    # SGLang reports token IDs beside each sampled logprob for the three turns.
    recorded = [
        ([8160, 369], [-0.2515, -1.3625], [-1.3677, -0.0032, -0.2631], [-1.2821, -0.0176, -0.1074, -0.0037]),
        ([8160, 579], [-0.2515, -0.296], [-0.2863, -0.0032, -0.0077], [-0.495, -0.0023, -0.0099, -0.0041]),
    ]
    return [
        (
            reward,
            [
                Branch("proposer", [198, 248068, 198], ids, proposer),
                Branch("adversary", [198, 248068, 198], [760, 1156, 6587], adversary),
                Branch("ally", [198, 248068, 198], [760, 1156, 6587, 728], ally),
            ],
        )
        for reward, (ids, proposer, adversary, ally) in enumerate(recorded)
    ]


def adapt(backend, branch):
    ids, scores = branch.actions, branch.logprobs
    span = {"version": "9", "start": 0, "end": len(ids)}
    if backend == "sglang":
        native = {
            "output_ids": ids,
            "meta_info": {
                "id": "q",
                "finish_reason": {"type": "length"},
                "completion_tokens": len(ids),
                "prompt_tokens": len(branch.prompt),
                "weight_version": "9",
                "weight_versions": [span],
                "output_token_logprobs": [[lp, token, None] for token, lp in zip(ids, scores, strict=True)],
            },
        }
        response = build_generate_response(
            native,
            request_id="q",
            model="policy",
            created=0,
            rid="q",
            token_ids=branch.prompt,
            params=SamplingParams(logprobs=0),
            return_token_ids=True,
            vocab_size=None,
            known_versions=("9",),
            admitted_index=0,
        )
    else:
        from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateTokensResponse

        from prime_rl.inference.vllm.serving_tokens import _GenerateRoutedExpertsCapture

        native = GenerateTokensResponse.model_validate(
            {
                "request_id": "q",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "token_ids": ids,
                        "weight_versions": [span],
                        "logprobs": {
                            "content": [{"token_id": t, "logprob": lp} for t, lp in zip(ids, scores, strict=True)]
                        },
                    }
                ],
            }
        )

        async def no_pending_outputs():
            for output in ():
                yield output

        response = _GenerateRoutedExpertsCapture(no_pending_outputs()).post_process(native).model_dump(mode="json")
    choice = response["choices"][0]
    assert choice["weight_versions"] == [span]
    normalized = replace(
        branch, actions=choice["token_ids"], logprobs=_parse_completion_logprobs(choice, choice["token_ids"])
    )
    assert normalized == branch
    return normalized, choice


def normalized_rollout(backend, branches, score, slot):
    adapted = [adapt(backend, b) for b in branches]
    episode = excerpt_episode([branch for branch, _ in adapted], score, duel=True)
    episode.id = f"{backend}-sibling-{slot}"
    trace = episode.traces[0]
    trace.id = episode.id
    for call, (_, choice) in zip(trace.calls, adapted, strict=True):
        call.finish_reason = choice["finish_reason"]
        trace.nodes[call.node].weight_versions = [WeightVersionSpan(**span) for span in choice["weight_versions"]]
    return arrive(episode)


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(runs, "_MULTI_RUN_MANAGER", None)
    monkeypatch.setattr(world, "_WORLD", None)
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


async def update(directory, backend, enabled):
    directory.mkdir()
    audit = DuelCreditAudit(directory / "audit", seq_len=128) if enabled else None
    rollouts = [
        normalized_rollout(backend, branches, score, slot) for slot, (score, branches) in enumerate(cases(backend))
    ]
    if audit:
        audit.issue(
            rollouts[0].group_id,
            SimpleNamespace(target_rollouts=len(rollouts), env_name="fixture", task_idx=7, policy_version_at_start=9),
        )
        for slot, r in enumerate(rollouts):
            r.credit_audit_slot = slot
            r.info["duel_rl_attempt_id"] = f"{r.group_id}:{slot}"
            audit.arrive(r)
    batch, _ = await train(rollouts, {"type": "duel_rl"}, value=False, post_filter=True, credit_audit=audit)
    wire = TrainingBatch(batch.samples, step=1)
    if audit:
        wire.audit_source, wire.audit_shipment = audit.session, audit.shipment(1, batch.credit_episodes)

    manager = runs.setup_multi_run_manager(output_dir=directory, max_runs=1, device=torch.device("cpu"))
    run = create_run_with_config(directory, "run_test123")
    manager.discover_runs()
    packer = SinglePacker(1, 128, 1, FileSystemTransportConfig(), sum, start_step=1)
    await FileSystemTrainingBatchSender(run).send(wire)
    packer.pack(wait=False)
    rows = FileSystemMicroBatchReceiver(directory, 0, current_step=1).receive()
    tensors = [object.__new__(DataLoader)._micro_batch_to_tensor(row) for row in rows]
    assert all((b["token_policy_versions"][b["loss_mask"]] == 9).all() for b in tensors)
    scales = global_loss_scales(tensors, device="cpu")
    assert scales == ((70 if backend == "vllm" else 18), 1, 1)

    offsets = torch.nn.Parameter(torch.full((7,), -0.01))
    optimizer = torch.optim.AdamW([offsets], lr=0.001)
    observer = PolicyCreditReceipt() if audit else None
    total_loss = 0.0
    for b in tensors:
        if observer:
            observer.observe(b)
        sizes = b["sequence_lengths"]

        def split(values):
            return list(values.flatten().split(sizes))

        behavior = b["inference_logprobs"]
        learner = behavior + offsets[b["input_ids"] % len(offsets)]
        loss, _ = compute_loss(
            split(learner),
            split(behavior),
            None,
            split(b["advantages"]),
            split(b["loss_mask"]),
            None if b["rl_weights"] is None else split(b["rl_weights"]),
            None,
            None,
            setup_rl_loss_fn(DefaultLossConfig()),
            *scales,
        )
        total_loss += loss.item()
        loss.backward()
    gradient = offsets.grad.clone()
    optimizer.step()
    assert optimizer.state[offsets]["step"].item() == 1 and torch.any(offsets.detach() != -0.01)
    if audit:
        journal = AuditJournal(directory / "audit", "cpu-trainer", "rank-0")
        observer.commit(journal, optimizer_step=1, rank=0, world_size=1, cp_size=1, denominators=scales)
        journal.close()
        audit.journal.close()
        result = reconcile(
            read_journal(audit.journal.path),
            read_journal(journal.path),
            source_session=audit.session,
            trainer_session=journal.session,
        )
        assert result.errors == [] and result.pending["siblings"] == 0
        assert len(result.updates) == 1
        assert (result.updates[0]["episodes"], result.updates[0]["roles"], result.updates[0]["rl_tokens"]) == (
            2,
            len(batch.samples),
            scales[0],
        )
    return total_loss, gradient, offsets.detach()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["vllm", "sglang"])
async def test_backend_duel_optimizer_roundtrip(tmp_path, monkeypatch, single_rank, backend):
    off = await update(tmp_path / "off", backend, False)
    monkeypatch.setattr(runs, "_MULTI_RUN_MANAGER", None)
    on = await update(tmp_path / "on", backend, True)
    assert on[0] == off[0] and torch.equal(on[1], off[1]) and torch.equal(on[2], off[2])
