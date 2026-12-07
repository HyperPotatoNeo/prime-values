"""Exercise the actual group, value, publication and wire boundaries for turn selection."""

from types import SimpleNamespace

import msgspec
import pytest
from pydantic import ValidationError
from verifiers.v1.types import WeightVersionSpan

from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.duel.credit_audit import DuelCreditAudit
from prime_rl.orchestrator.records import public_rollout_record
from prime_rl.rollout_audit.journal import read_journal
from prime_rl.transport.provenance import decode_policy_versions
from prime_rl.transport.types import TrainingBatch
from tests.unit.orchestrator.test_duel_shared_judge_credit import opening
from tests.unit.orchestrator.test_duel_value_integration import Branch, arrive, excerpt_episode, train


def test_selector_config_roundtrip_and_historical_export():
    assert "trainable_turns" not in DuelRLAlgoConfig().model_dump(mode="json")
    config = DuelRLAlgoConfig(trainable_turns=["proposer", 4])
    assert DuelRLAlgoConfig.model_validate_json(config.model_dump_json()) == config
    for selectors in ([], [True], [0], [-1], [1.5], ["2"], ["judge"], ["typo"]):
        with pytest.raises(ValidationError):
            DuelRLAlgoConfig(trainable_turns=selectors)


def frozen(score):
    roles = ["proposer", "adversary", "ally", "adversary", "ally"]
    turns = [Branch(role, [1, 10 + i], [20 + i, 30 + i], [-0.5, -0.25]) for i, role in enumerate(roles)]
    episode = excerpt_episode(turns, score, duel=True)
    for i, node in enumerate(episode.traces[0].nodes[1::2]):
        node.weight_versions = [
            WeightVersionSpan(start=0, end=1, version=str(2 * i)),
            WeightVersionSpan(start=1, end=2, version=str(2 * i + 1)),
        ]
    return arrive(episode)


@pytest.mark.asyncio
@pytest.mark.parametrize("positions,expected", [(["proposer"], [0]), ([4], [3]), (["adversary", 3], [1, 2, 3])])
async def test_frozen_selected_actor_only_on_policy_and_value_wire(tmp_path, positions, expected):
    rollouts = [frozen(0), frozen(1)]
    audit = DuelCreditAudit(tmp_path, seq_len=64)
    audit.issue(
        rollouts[0].group_id,
        SimpleNamespace(target_rollouts=2, env_name="fixture", task_idx=7, policy_version_at_start=9),
    )
    for i, rollout in enumerate(rollouts):
        rollout.id = f"parent-{i}"
        rollout.credit_audit_slot = i
        audit.arrive(rollout)
    batch, published = await train(
        rollouts, {"type": "duel_rl", "advantage_mode": "max_rl", "trainable_turns": positions}, credit_audit=audit
    )
    wire = msgspec.msgpack.decode(msgspec.msgpack.encode(TrainingBatch(batch.samples, 1)), type=TrainingBatch)
    assert len(wire.examples) == len(expected) * 2
    assert [s.token_ids for v in published for s in v.samples] == [s.token_ids for s in wire.examples]
    for sample, i in zip(wire.examples, expected * 2, strict=True):
        assert sample.token_ids == [1, 10 + i, 20 + i, 30 + i]
        assert sample.mask == [False, False, True, True]
        assert sample.logprobs == [0.0, 0.0, -0.5, -0.25]
        assert decode_policy_versions(sample.token_policy_versions, 4).tolist() == [-1, -1, 2 * i, 2 * i + 1]
    for slot, r in enumerate(rollouts):
        assert r.duel_actor_positions == tuple(expected)
        record = public_rollout_record(r)
        assert len(record["calls"]) == len(record["info"]["prime_rl_duel_rl"]["turns"]) == 5
        assert r.reward == slot
    audit.shipment(1, batch.credit_episodes)
    audit.close(orderly=True)
    events = list(read_journal(audit.journal.path))
    assert all(event["kind"] != "violation" for event in events)
    assert next(event for event in events if event["kind"] == "cohort")["trainable_turns"] == positions
    for slot, episode in enumerate(batch.credit_episodes):
        assert [r["id"] for r in episode["roles"]] == [f"{rollouts[slot].group_id}:{slot}:{i}" for i in expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse", [True, False])
async def test_excluded_weak_roles_cannot_rescue_uniform_proposers(sparse):
    # Both original Sol rewards are zero. The weak grades differ, as do both sparse panels.
    if sparse:
        episodes = [opening(["correct", "incorrect"], slot=0), opening(["incorrect", "correct"], slot=1)]
    else:
        episodes = [
            opening([verdict], mode="readout_only", slot=i) for i, verdict in enumerate(["correct", "incorrect"])
        ]
    rs = [arrive(e) for e in episodes]
    algo = {"type": "duel_rl", "advantage_mode": "max_rl", "trainable_turns": ["proposer"]}
    if sparse:
        algo["judge_loss_weight"] = 0.25
    batch, _ = await train(rs, algo, value=False, post_filter=True)
    assert [r.reward for r in rs] == [0, 0]
    assert [r.info["prime_rl_duel_rl"]["weak_score"] for r in rs] == [1, 0]
    assert len(batch.samples) == (4 if sparse else 0)
    assert all(s.judge_loss_weight == 0.25 for s in batch.samples)
    assert all(r.duel_stream_drops == {"actor": "zero_advantage"} for r in rs)
    assert all(len(public_rollout_record(r)["calls"]) == (5 if sparse else 4) for r in rs)


@pytest.mark.asyncio
async def test_nonprefix_selection_on_a_physical_chain_keeps_exact_masked_prefix():
    from prime_rl.duel.trajectory import select_training_turns

    rollouts = [frozen(0), frozen(1)]
    for r in rollouts:
        r.info["prime_rl_duel_rl"]["history_mode"] = "full"
        r.calls[-1].finish_reason = "length"
        for i in (2, 4, 6, 8):
            r.nodes[i].parent = i - 1
    batch, _ = await train(rollouts, {"type": "duel_rl", "trainable_turns": [4]}, value=False)
    assert len(batch.samples) == 2
    for r, sample in zip(rollouts, batch.samples, strict=True):
        original = r.source_physical_trace
        assert sample.token_ids == [token for node in original.nodes[:8] for token in node.token_ids]
        assert sample.mask == [False] * 14 + [True, True]
        assert decode_policy_versions(sample.token_policy_versions, 16).tolist() == [-1] * 14 + [6, 7]
        assert r.num_turns == 5 and len(original.calls) == 5 and len(r.calls) == 1
        assert r.is_truncated and original.is_truncated and r.calls[-1].finish_reason == "stop"
        assert len(public_rollout_record(r)["calls"]) == 5
        select_training_turns(r, [4])
        assert r.duel_actor_positions == (3,) and len(r.nodes) == 8
        with pytest.raises(ValueError, match="already projected"):
            select_training_turns(r, ["proposer"])


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("overflow", ["inference", None])
async def test_early_stop_before_selected_turn_is_still_a_real_group_member(monkeypatch, value, overflow):
    from prime_rl.orchestrator.train_sink import TrainSink

    episode = excerpt_episode([Branch("proposer", [1], [20], [-0.5])], 0, duel=True)
    episode.traces[0].info["prime_rl_duel_rl"].update(requested_turns=5, resolved=False, overflow=overflow)
    partial = arrive(episode)
    others = [frozen(0), frozen(1)]
    init = TrainSink.__init__

    def group_scored(sink, *args, **kwargs):
        init(sink, *args, **kwargs)
        sink.train_envs.get("fixture").requires_group_scoring = True

    monkeypatch.setattr(TrainSink, "__init__", group_scored)
    batch, published = await train(
        [partial, *others],
        {"type": "duel_rl", "trainable_turns": [4]},
        value=value,
        token_batch_size=4,
        value_parameters={"batch_size": 2},
    )
    if value:
        assert partial.training_layout.trainable_spans == () and partial.value_trajectory.samples == ()
        assert len(published) == 2 and all(len(r.samples) == 1 for r in published)

    assert partial.duel_actor_positions == () and not partial.samples and partial.info["prime_rl_duel_rl_exclude"]
    assert len(batch.samples) == 1 and batch.samples[0].token_ids == [1, 13, 23, 33]
    assert all(r.metrics["duel_rl_valid_group_size"] == 2 for r in others)


@pytest.mark.asyncio
async def test_value_peer_context_matches_the_complete_unselected_game():
    from prime_rl.orchestrator.value_context import group_leave_one_out_prompts

    rollouts = [frozen(0), frozen(1)]
    for slot, r in enumerate(rollouts):
        r.id = f"peer-{slot}"
    expected = group_leave_one_out_prompts(rollouts)
    await train(rollouts, {"type": "duel_rl", "trainable_turns": [4]}, value=True)
    assert [len(r.nodes) for r in rollouts] == [2, 2]
    assert group_leave_one_out_prompts(rollouts) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, False])
async def test_v1_archive_replay_and_peer_conditioning_after_nonprefix_selection(monkeypatch, value):
    import verifiers.v1 as vf

    from prime_rl.duel.wire import canonical_duel_fields
    from prime_rl.orchestrator.value_context import group_leave_one_out_prompts

    episodes = []
    for slot, spelling in enumerate(("dual_rl", "duel_rl")):
        branches = []
        prefix = [8]
        for i, role in enumerate(("proposer", "adversary", "proposer", "adversary")):
            token = 30 + 10 * slot + i
            branches.append(Branch(role, prefix, [token], [-0.1 * (i + 1)]))
            prefix = [*prefix, token, 90 + i]
        episode = excerpt_episode(branches, slot, duel=True)
        trace = episode.traces[0]
        trace.id = f"historical-{slot}"
        spec = trace.info.pop("prime_rl_duel_rl")
        spec.update(version=1, protocol="revisable_answer", history_mode="full")
        trace.info[f"prime_rl_{spelling}"] = spec
        trace.info[f"{spelling}_transcript"] = [
            {**turn, "prompt_ids": b.prompt, "output_ids": b.actions}
            for turn, b in zip(spec["turns"], branches, strict=True)
        ]
        for i, call in enumerate(trace.calls):
            trace.nodes[call.node].weight_versions = [WeightVersionSpan(start=0, end=1, version=str(i + 1))]
        episodes.append(episode)

    rollouts = [arrive(episode) for episode in episodes]
    assert all(len(r.branches) == 1 and len(r.source_physical_trace.branches) == 4 for r in rollouts)
    expected_peers = group_leave_one_out_prompts(rollouts)
    normalized = [(r.nodes, r.calls, r.info) for r in rollouts]
    batch, _ = await train(rollouts, {"type": "duel_rl", "trainable_turns": [3]}, value=value)
    if value:

        def unexpected_reconstruction(*args, **kwargs):
            pytest.fail("LOO reconstructed a complete game already normalized at arrival")

        with monkeypatch.context() as guard:
            guard.setattr("prime_rl.duel.trajectory.prepare_training_trace", unexpected_reconstruction)
            assert group_leave_one_out_prompts(rollouts) == expected_peers
            for r, buffers in zip(rollouts, normalized, strict=True):
                assert all(
                    r.duel_value_peer_graph[key] is buf
                    for key, buf in zip(("nodes", "calls", "info"), buffers, strict=True)
                )
    else:
        assert all(r.duel_value_peer_graph is None for r in rollouts)
        assert group_leave_one_out_prompts(rollouts) == expected_peers

    replayed = []
    for slot, (r, episode, sample) in enumerate(zip(rollouts, episodes, batch.samples, strict=True)):
        assert r.duel_actor_positions == (2,) and sum(sample.mask) == 1
        assert sample.token_ids[-1] == 32 + 10 * slot
        assert decode_policy_versions(sample.token_policy_versions, len(sample.mask)).tolist()[-1] == 3
        record = public_rollout_record(r)
        source = episode.traces[0].to_record()
        info = canonical_duel_fields(record["info"])
        expected_info = canonical_duel_fields(source["info"])
        for field in ("prime_rl_duel_rl", "duel_rl_transcript"):
            assert info[field] == expected_info[field]
        assert record["nodes"] == source["nodes"] and record["calls"] == source["calls"]
        assert len(record["calls"]) == 4 and record["id"] == r.id
        replayed.append(arrive(episode.model_copy(update={"traces": [vf.WireTrace.model_validate(record)]})))
    assert group_leave_one_out_prompts(replayed) == expected_peers
