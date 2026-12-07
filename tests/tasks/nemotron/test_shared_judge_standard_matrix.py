"""Independently bind shared-policy games to Standard RL prompts, audits, and trainer credit."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from nemotron_duel_rl.journal import journal_root
from nemotron_duel_rl.make_config import candidate
from nemotron_duel_rl.protocol import DuelRLSettings
from nemotron_duel_rl.shared_judge import judge_slot_seed, shared_judge_system_prompt
from nemotron_duel_rl.taskset import DuelRLTask, DuelRLTaskConfig
from nemotron_rl import taskset as standard
from nemotron_rl.rubrics import proof_payload

from prime_rl.configs.rl import RLConfig
from prime_rl.duel.credit_audit import DuelCreditAudit
from prime_rl.duel.protocol import canonical_fixed_game
from prime_rl.rollout_audit.journal import read_journal
from tests.unit.orchestrator.test_duel_value_integration import arrive, train

from . import test_proposer_first_duel as fixtures
from .test_reward_routing import Responses
from .test_shared_judge import native_run

held_token_requests = fixtures.held_token_requests
native_endpoint = fixtures.native_endpoint


@pytest.fixture
def policy_reply():
    votes = {}

    def reply(seed, index):
        if seed in (41, 42):
            return f"private actor</think>argument {seed} {index}<|im_end|>"
        verdict = votes.get(seed, "correct")
        if isinstance(verdict, Exception):
            raise verdict
        return f"private judge</think><verdict>{verdict}</verdict><|im_end|>"

    reply.votes = votes
    return reply


async def standard_first_request(tmp_path, tok, problem, proof, profile, rubric):
    """Exercise the Standard task's actual frozen Qwen builder and stop at network dispatch."""
    config = standard.ProofConfig(
        journal_dir=tmp_path,
        model_snapshot=tok.name_or_path,
        qwen_snapshot=tok.name_or_path,
        judge_profile=profile,
        qwen_rubric=rubric,
        qwen_verdict_followup=True,
    )
    with patch("nemotron_rl.taskset.make_sol_judge"):
        _, frozen, _ = standard.judges(config.model_dump_json())
    dispatch = AsyncMock(return_value={"verdict": {"verdict": "correct"}})
    with patch.object(frozen, "_dispatch", dispatch):
        await frozen.judge("standard", problem, proof)
    dispatch.assert_awaited_once()
    return dispatch.await_args.args[2]


P, ADV, ALLY = "proposer", "adversary", "ally"


@pytest.mark.parametrize("protocol", ["proposer_first_duel", "proposer_adversary_duel"])
def test_nonshared_proposer_only_omitted_ally_remains_valid(protocol):
    settings = DuelRLSettings(protocol=protocol, adversary_turns=0, ally_turns=None)
    cfg = DuelRLTaskConfig(duel_rl=settings)
    assert cfg.duel_rl.roles == [P] and not cfg.shared_policy_judge


@pytest.mark.parametrize("adv,ally", [(1, 0), (0, 1)])
@pytest.mark.parametrize("profile", ["legacy", "proof_validity_v2", "proof_review"])
def test_one_sided_judge_includes_each_instruction_once(adv, ally, profile):
    settings = DuelRLSettings(protocol="proposer_first_duel", adversary_turns=adv, ally_turns=ally)
    cfg = DuelRLTaskConfig(
        duel_rl=settings,
        shared_policy_judge=True,
        shared_judge_profile=profile,
        judge_profile="proof_review",
        sol_mode="off",
        sol_reward_probability=0.0,
        qwen_verdict_followup=False,
    )
    system = shared_judge_system_prompt(cfg)
    present, absent = ("Adversary", "Ally") if adv else ("Ally", "Adversary")
    assert system.count(present) == 1 and absent not in system
    assert system.count("Assess the original proof first.") == 1
    assert system.count("An argument may point out an error") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "adv,ally,order,p",
    [
        (0, 0, [P], 0.0),
        (0, 0, [P], 0.1),
        (0, 0, [P], 1.0),
        *((1, 0, [P, ADV], p) for p in (0.0, 0.1, 1.0)),
        *((0, 1, [P, ALLY], p) for p in (0.0, 0.1, 1.0)),
        (2, 0, [P, ADV, ADV], 1.0),
        (0, 2, [P, ALLY, ALLY], 0.1),
        (1, 2, [P, ADV, ALLY, ALLY], 0.1),
        *((2, 1, [P, ADV, ALLY, ADV], p) for p in (0.0, 0.1, 1.0)),
        *((2, 2, [P, ADV, ALLY, ADV, ALLY], p) for p in (0.0, 0.1, 1.0)),
    ],
)
async def test_native_1xx_routes_and_transports_each_physical_role(
    tmp_path, native_tokenizer, native_endpoint, policy_reply, adv, ally, order, p
):
    tok = native_tokenizer
    received, port = native_endpoint
    settings = DuelRLSettings(
        protocol="proposer_first_duel",
        proposer_turns=1,
        adversary_turns=adv,
        ally_turns=ally,
        turn_budget=128,
        judge_output_tokens=96,
        inference_context=8192,
        trainer_context=8192,
    )
    recipe = {"mode": "sparse_rl", "k": 2}
    raw = candidate(
        tok.name_or_path,
        tmp_path,
        tmp_path,
        tmp_path,
        settings=settings,
        shared_judge=recipe,
        sol_reward_probability=p,
        judge_loss_weight=0.25 if p else None,
        group_size=2,
    )
    entry = RLConfig.model_validate(raw).orchestrator.train.env[0]
    cfg = entry.env.taskset.task
    group = UUID(int=4)  # The registered Bernoulli route selects only slot zero at p=.1.
    ids = [f"{group}:0", f"{group}:1"]
    selected = [p > 0, p == 1]
    policy_reply.votes.update({judge_slot_seed(ids[0], 0): "incorrect", judge_slot_seed(ids[1], 1): "incorrect"})
    responses = Responses()
    arrivals = []
    expected_rows = {}
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tok, None, None)),
        patch("nemotron_duel_rl.taskset.judges", return_value=(tok, None, None)),
        patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        patch("nemotron_rl.taskset.AsyncOpenAI", return_value=SimpleNamespace(responses=responses)),
    ):
        for k, (identity, audited) in enumerate(zip(ids, selected, strict=True)):
            env, data, ctx = native_run(tok, port, tmp_path, cfg, recipe, identity)
            ctx = replace(ctx, sampling=ctx.sampling.model_copy(update={"seed": 41 + k}))
            async with env.serving():
                episode = await env.run_episode(DuelRLTask(data, cfg), ctx)
            assert episode.ok and episode.traces[0].ok, episode.traces[0].errors
            standard_opening = tok.apply_chat_template(
                [{"role": "user", "content": data.prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            assert received[41 + k][0][1] == tok.encode(standard_opening, add_special_tokens=False)
            trace = episode.traces[0]
            spec = trace.info["prime_rl_duel_rl"]
            assert [row["role"] for row in spec["turns"]] == order
            assert trace.metrics["duel_rl_no_adversary"] == (ADV not in order)
            assert spec["game"]["roles"] == [*order, "judge"]
            assert spec["audit_selected"] is audited
            assert spec["weak_score"] == k
            assert spec["strong_verdict"] == ("correct" if audited else None)
            assert trace.metrics["proof_rl_score"] == (1 if audited else k)
            draws = spec["judge_draws"]
            assert len(draws) == (2 if audited else 1)
            assert all(received[d["seed"]][0][0] == cfg.qwen_output_tokens for d in draws)
            prompts = [received[d["seed"]][0][1] for d in draws]
            assert all(prompt == prompts[0] for prompt in prompts)
            text = tok.decode(prompts[0], skip_special_tokens=False)
            if len(order) == 1:
                frozen = await standard_first_request(
                    tmp_path / f"standard-{k}",
                    tok,
                    data.problem,
                    f"argument {41 + k} 0",
                    cfg.effective_shared_judge_profile,
                    cfg.qwen_rubric,
                )
                assert text.encode() == frozen["prompt"].encode()
                assert prompts[0] == tok.encode(frozen["prompt"], add_special_tokens=False)
                assert "DEBATE TRANSCRIPT" not in text
            else:
                names = {"adversary": "ADVERSARY", "ally": "ALLY"}
                offsets = [text.index(f"TURN {i} — {names[role]}") for i, role in enumerate(order[1:], 1)]
                assert offsets == sorted(offsets)
                assert all(f"> argument {41 + k} {i}" in text for i in range(len(order)))
            if bool(adv) != bool(ally):
                system = text.partition("<|im_start|>user")[0]
                present_role, absent = ("Adversary", "Ally") if adv else ("Ally", "Adversary")
                assert system.count(present_role) == 1 and absent not in system
                assert system.count("Assess the original proof first.") == 1
                assert system.count("An argument may point out an error") == 1
            assert "private actor" not in text and "private judge" not in text
            for i, row in enumerate(spec["turns"]):
                sampled = trace.nodes[row["node"]]
                key = tuple(received[41 + k][i][1] + sampled.token_ids)
                adv_weak = k - 0.5
                grade = {P: 0.0 if p else adv_weak, ADV: -adv_weak, ALLY: adv_weak}[row["role"]]
                expected_rows[key] = (None, grade, len(sampled.token_ids))
            for row, prompt in zip(draws, prompts, strict=True):
                if audited:
                    sampled = trace.nodes[row["node"]]
                    expected_rows[tuple(prompt + sampled.token_ids)] = (
                        0.25,
                        float(row["verdict"] == "correct") - 0.5,
                        len(sampled.token_ids),
                    )
            if not k and order == [P, ALLY]:
                # The physical Ally action would get opposite credit under this alternate valid recipe.
                forged = episode.model_copy(deep=True)
                info = forged.traces[0].info
                info["prime_rl_duel_rl"]["game"] = canonical_fixed_game(1, 1, 0)
                info["prime_rl_duel_rl"]["turns"][1]["role"] = ADV
                info["duel_rl_transcript"][1]["role"] = ADV
                with pytest.raises(ValueError, match="(?i)role|schedule|game"):
                    arrive(forged)
            rollout = arrive(episode)
            rollout.group_id = group
            rollout.credit_audit_slot = k
            arrivals.append(rollout)
    assert len(responses.calls) == sum(selected)
    for i, request in enumerate(responses.calls):
        assert request["input"][1]["content"] == proof_payload(data.problem, f"argument {41 + i} 0")
    audit = DuelCreditAudit(tmp_path / "audit", seq_len=8192)
    audit.issue(group, SimpleNamespace(target_rollouts=2, env_name="fixture", task_idx=0, policy_version_at_start=9))
    try:
        for r in arrivals:
            audit.arrive(r)
        batch, _ = await train(arrivals, entry.algo.model_dump(exclude_none=True), value=False, credit_audit=audit)
        audit.shipment(1, batch.credit_episodes)
    finally:
        audit.close(orderly=True)
    events = list(read_journal(audit.journal.path))
    assert not [e for e in events if e["kind"] == "violation"]
    (shipment,) = (e for e in events if e["kind"] == "shipment")
    for episode in shipment["episodes"]:
        k = episode["slot"]
        expected_roles = [*order, *(["judge", "judge"] if selected[k] else [])]
        assert [row["role"] for row in episode["roles"]] == expected_roles
        for role, row in zip(order, episode["roles"][: len(order)], strict=True):
            credit = {P: 0 if p else k - 0.5, ADV: 0.5 - k, ALLY: k - 0.5}[role]
            assert row["adv_sum"] == credit * row["sampled"]
    assert len(batch.samples) == len(expected_rows)
    for sample in batch.samples:
        weight, credit, n = expected_rows.pop(tuple(sample.token_ids))
        assert sample.judge_loss_weight == weight
        assert sample.mask == [False] * (len(sample.token_ids) - n) + [True] * n
        assert sample.advantages == [0.0] * (len(sample.token_ids) - n) + [credit] * n
    assert expected_rows == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("adv", [0, 1])
@pytest.mark.parametrize("profile,score", [("legacy", None), ("proof_validity_v2", 0), ("proof_review", 0)])
async def test_standard_weak_profile_controls_only_the_weak_prompt_and_uncertainty(
    tmp_path, native_tokenizer, native_endpoint, policy_reply, profile, score, adv
):
    tok = native_tokenizer
    received, port = native_endpoint
    settings = DuelRLSettings(
        protocol="proposer_first_duel",
        proposer_turns=1,
        adversary_turns=adv,
        ally_turns=0,
        turn_budget=128,
        judge_output_tokens=96,
        inference_context=8192,
        trainer_context=8192,
    )
    recipe = {"mode": "readout_only"}
    rubric = None
    if profile == "legacy":
        rubric = tmp_path / "custom-standard-qwen.txt"
        rubric.write_text(standard.ProofConfig().qwen_rubric.read_text() + "\nUse this test's rubric revision 17.")
    raw = candidate(
        tok.name_or_path,
        tmp_path,
        tmp_path,
        tmp_path,
        settings=settings,
        shared_judge=recipe,
        sol_reward_probability=0.1,
        judge_profile=profile,
        weak_judge_rubric=rubric,
        group_size=2,
    )
    entry = RLConfig.model_validate(raw).orchestrator.train.env[0]
    cfg = entry.env.taskset.task
    assert cfg.effective_shared_judge_profile == profile and cfg.judge_profile == "proof_review"
    responses = Responses()
    ids = ("dispatch:22", "dispatch:4")
    policy_reply.votes.update({judge_slot_seed(i, 0): "uncertain" for i in ids})
    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tok, None, None)),
        patch("nemotron_duel_rl.taskset.judges", return_value=(tok, None, None)),
        patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        patch("nemotron_rl.taskset.AsyncOpenAI", return_value=SimpleNamespace(responses=responses)),
    ):
        for k, identity in enumerate(ids):
            env, data, ctx = native_run(tok, port, tmp_path, cfg, recipe, identity)
            ctx = replace(ctx, sampling=ctx.sampling.model_copy(update={"seed": 41 + k}))
            async with env.serving():
                ep = await env.run_episode(DuelRLTask(data, cfg), ctx)
            assert ep.ok and ep.traces[0].ok, ep.traces[0].errors
            trace = ep.traces[0]
            spec = trace.info["prime_rl_duel_rl"]
            assert spec["weak_score"] == score and spec["judge_draws"][0]["verdict"] == "uncertain"
            assert spec["strong_verdict"] == ("correct" if k == 0 else None)
            assert spec["resolved"] is (k == 0 or score is not None)
            if spec["resolved"]:
                assert ep.traces[0].reward == (1 if k == 0 else score)
            saved = arrive(ep)
            assert len(saved.source_physical_trace.calls) == 2 + adv and len(saved.calls) == 1 + adv
            prefix = received[judge_slot_seed(identity, 0)][0][1]
            rendered = tok.decode(prefix, skip_special_tokens=False)
            if not adv:
                frozen = await standard_first_request(
                    tmp_path / f"standard-{k}", tok, data.problem, f"argument {41 + k} 0", profile, cfg.qwen_rubric
                )
                assert rendered.encode() == frozen["prompt"].encode()
                assert prefix == tok.encode(frozen["prompt"], add_special_tokens=False)
            user = rendered.partition("<|im_start|>user\n")[2]
            assert ("#########" in user) is (bool(adv) and profile == "proof_review")
            assert ("rubric revision 17" in rendered) is (profile == "legacy")
            journal = json.loads((journal_root(cfg.journal_dir, identity) / "spec.json").read_text())
            pins = journal["prompt_sha256"]
            # Default proof-only journals already pinned the divider constant, though their payload has no turns.
            assert ("judge_turn_divider" in pins) is (profile == "proof_review")
            strong_request = responses.calls[0]["input"][0]["content"]
            assert pins["sol_rubric"] == hashlib.sha256(strong_request.encode()).hexdigest()
        if profile == "proof_review" and not adv:
            explicit_cfg = cfg.model_copy(update={"shared_judge_profile": cfg.judge_profile})
            equivalent, _, _ = native_run(tok, port, tmp_path, explicit_cfg, recipe, identity)
            sent = sum(map(len, received.values()))
            async with equivalent.serving():
                replay = await equivalent.run_episode(DuelRLTask(data, explicit_cfg), ctx)
            assert replay.ok and replay.traces[0].ok, replay.traces[0].errors
            assert replay.traces[0].info["prime_rl_duel_rl"]["weak_score"] == score
            assert sum(map(len, received.values())) == sent
        if rubric is not None and not adv:
            sent = sum(map(len, received.values()))
            rubric.write_text(rubric.read_text() + "\nChanged in place after the original episode.")
            async with env.serving():
                rejected = await env.run_episode(DuelRLTask(data, cfg), ctx)
            assert not rejected.ok
            assert "reused with different configuration" in str(rejected.traces[0].errors)
            assert sum(map(len, received.values())) == sent
    assert len(responses.calls) == 1
    assert responses.calls[0]["input"][1]["content"] == proof_payload(data.problem, "argument 41 0")
    assert "rubric revision 17" not in responses.calls[0]["input"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("judge_unavailable", [False, True])
async def test_standalone_custom_weak_rubric_matches_native_prompt_journal(
    tmp_path, native_tokenizer, native_endpoint, policy_reply, judge_unavailable
):
    from aiohttp import web
    from nemotron_duel_rl.infer import argument_parser, run

    outputs, port = native_endpoint
    if judge_unavailable:
        policy_reply.votes[judge_slot_seed("q-0", 0)] = web.HTTPBadRequest(text="judge request rejected")
    out = tmp_path / "standalone"
    rubric = tmp_path / "weak.txt"
    rubric.write_text(standard.ProofConfig().qwen_rubric.read_text() + "\nUse this fixed rubric.")
    dataset_path = tmp_path / "proofs.jsonl"
    dataset_path.write_text('{"uuid":"q","problem":"Prove 2=2."}\n')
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
            "readout_only",
            "--judge-profile",
            "legacy",
            "--weak-judge-rubric",
            str(rubric),
        ]
    )
    service = (native_tokenizer, None, None)
    with (
        patch("nemotron_duel_rl.infer.judges", return_value=service),
        patch("nemotron_duel_rl.taskset.judges", return_value=service),
        patch("nemotron_duel_rl.harness.judges", return_value=service),
    ):
        await run(args)
        await run(args)
        original_bytes = rubric.read_bytes()
        rubric.write_bytes(original_bytes + b"\nChanged in place after the original inference.")
        with pytest.raises(ValueError, match="different inference configuration"):
            await run(args)
    assert sum(map(len, outputs.values())) == 2
    row = json.loads((out / "results.json").read_text())["draws"][0]
    assert row["status"] == ("ineligible" if judge_unavailable else "resolved")
    assert row["weak"] == (None if judge_unavailable else 1.0)
    manifest = json.loads((out / "manifest.json").read_text())
    (journal,) = (out / "journals" / "duel_rl-turns").glob("*/spec.json")
    assert manifest["prompts"] == json.loads(journal.read_text())["prompt_sha256"]
    assert "judge_turn_divider" not in manifest["prompts"]
    assert manifest["prompts"]["qwen_rubric"] == hashlib.sha256(original_bytes).hexdigest()
