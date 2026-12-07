"""The original opening is the outer sample; only a qualifying same-prefix panel trains J."""

import hashlib
import json
import uuid

import pytest
from verifiers.v1.types import WeightVersionSpan

from prime_rl.duel.protocol import canonical_fixed_game
from tests.unit.orchestrator.test_duel_value_integration import Branch, arrive, excerpt_episode, train


def opening(verdicts, *, truth="incorrect", selected=True, mode="sparse_rl", k=None, actors=3, slot=None):
    parent = uuid.uuid4().hex if slot is None else f"{uuid.UUID(int=7)}:{slot}"
    roles = ("proposer", "adversary", "ally")[:actors]
    branches = [Branch(role, [1, 10 + i], [20 + i], [-0.4]) for i, role in enumerate(roles)]
    prefix = [1, 77, 20]
    digest = hashlib.sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest()
    for slot in range(len(verdicts)):
        branches.append(Branch("judge", prefix, [100 + slot] * (slot + 1), [-0.3] * (slot + 1)))

    def payoff(verdict):
        return None if verdict is None else int(verdict == "correct")

    weak = payoff(verdicts[0]) if verdicts else None
    reward = payoff(truth) if selected else weak
    episode = excerpt_episode(branches, reward or 0, duel=True)
    trace = episode.traces[0]
    for call in trace.calls:
        n = len(trace.nodes[call.node].token_ids)
        trace.nodes[call.node].weight_versions = [WeightVersionSpan(version="9", start=0, end=n)]
    spec = trace.info["prime_rl_duel_rl"]
    draws = []
    for slot, verdict in enumerate(verdicts):
        call = trace.calls[len(roles) + slot]
        call.sampling.seed = slot + 500
        draws.append(
            dict(
                slot=slot, node=call.node, verdict=verdict, seed=slot + 500, prefix_sha256=digest, finish_reason="stop"
            )
        )
    trace.info.update(duel_rl_attempt_id=parent, duel_rl_reward_judge="sol" if selected else "shared_policy")
    spec.update(
        requested_shared_judge={"mode": mode, "k": k or max(2, len(verdicts))}
        if mode == "sparse_rl"
        else {"mode": mode},
        audit_probability=0.1,
        version=3,
        judge_credit_rule_version=2,
        game=canonical_fixed_game(1, roles.count("adversary"), roles.count("ally")),
        turns=spec["turns"][:actors],
        requested_turns=actors,
        judge_mode=mode,
        judge_k=(k or len(verdicts)),
        judge_draws=draws,
        weak_score=weak,
        audit_selected=selected,
        resolved=reward is not None,
        strong_verdict=truth if selected else None,
        parent_id=parent,
        strong_label={
            "source": "training_audit",
            "parent_id": parent,
            "model": "sol",
            "effort": "medium",
            "request_sha256": "a" * 64,
            "status": "resolved" if truth else "unresolved_verdict",
            "verdict": truth,
            "score": payoff(truth),
        }
        if selected
        else None,
    )
    return episode


@pytest.mark.parametrize(
    "verdicts,selected,truth,expected",
    [
        ([None], False, None, []),
        (["incorrect", None], True, None, []),
        (["uncertain", "incorrect"], True, "uncertain", []),
        ([None, "incorrect"], True, "incorrect", [0, 1]),
    ],
)
def test_judge_receipt_scores_require_a_definite_label(tmp_path, verdicts, selected, truth, expected):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    rollout = arrive(opening(verdicts, truth=truth, selected=selected, slot=0))
    rollout.credit_audit_slot = 0
    audit = DuelCreditAudit(tmp_path, seq_len=64)
    try:
        audit.arrive(rollout)
    finally:
        audit.close(orderly=True)
    arrival = next(event for event in read_journal(audit.journal.path) if event["kind"] == "arrival")
    assert arrival["judge_verdict"] == truth
    assert arrival["judge_scores"] == expected


@pytest.mark.parametrize("k", [2, 4, 8])
@pytest.mark.asyncio
async def test_sparse_and_ordinary_share_outer_baseline(k):
    mixed = ["correct"] + ["incorrect"] * (k - 1)
    episode = opening(mixed)
    if k == 8:
        trace = episode.traces[0]
        for draw in trace.info["prime_rl_duel_rl"]["judge_draws"][2:]:
            trace.nodes[draw["node"]].weight_versions[0].version = "10"
        trace.nodes[-1].weight_versions = [
            WeightVersionSpan(version="10", start=0, end=3),
            WeightVersionSpan(version="11", start=3, end=len(trace.nodes[-1].token_ids)),
        ]
    a = arrive(episode)
    b = arrive(opening(["correct"], selected=False))
    assert len(a.source_physical_trace.calls) == 3 + k
    assert len(b.source_physical_trace.calls) == 4 and len(b.calls) == 3
    batch, _ = await train([a, b], {"type": "duel_rl", "judge_loss_weight": 0.5}, value=False)
    assert len(batch.samples) == 6 + k
    assert len(batch.rollouts) == 2
    assert [r.metrics["duel_rl_proposer_advantage"] for r in (a, b)] == [-0.5, 0.5]
    assert a.metrics["duel_rl_judge_group_mean"] == (k - 1) / k
    assert "duel_rl_judge_group_mean" not in b.metrics
    for slot, sample in enumerate(s for s in batch.samples if s.judge_loss_weight is not None):
        assert sample.judge_loss_weight == 0.5
        assert sample.token_ids == [1, 77, 20] + [100 + slot] * (slot + 1)
        assert sample.mask == [False] * 3 + [True] * (slot + 1)
        assert sample.advantages == [0.0] * 3 + [float(slot > 0) - (k - 1) / k] * (slot + 1)


@pytest.mark.parametrize(
    "verdicts,kwargs",
    [
        (["correct", "correct"], {}),
        (["incorrect", "incorrect"], {}),
        (["correct", "incorrect"], {"truth": "uncertain"}),
        (["correct", "incorrect"], {"truth": None}),
        (["correct", "incorrect"], {"k": 4}),
        (["correct"], {"mode": "readout_only"}),
        (["correct"], {"selected": False}),
    ],
)
def test_ineligible_judge_graph_physically_absent(verdicts, kwargs):
    r = arrive(opening(verdicts, **kwargs))
    assert len(r.calls) == 3
    assert [b.token_ids[-1] for b in r.branches] == [20, 21, 22]
    assert len(r.source_physical_trace.calls) == 3 + len(verdicts)


@pytest.mark.parametrize(
    "corrupt",
    ["prefix", "duplicate", "sampled_parent", "logprobs", "observer", "wrong_parent", "seed", "finish", "weak", "game"],
)
def test_source_rejects_misattributed_evidence(corrupt):
    episode = opening(["correct", "incorrect"])
    trace = episode.traces[0]
    spec = trace.info["prime_rl_duel_rl"]
    draw = spec["judge_draws"][-1]
    if corrupt == "prefix":
        trace.nodes[trace.nodes[draw["node"]].parent].token_ids[-1] = 99
    elif corrupt == "duplicate":
        draw["node"] = spec["turns"][0]["node"]
    elif corrupt == "sampled_parent":
        trace.nodes[draw["node"]].parent = spec["turns"][0]["node"]
    elif corrupt == "logprobs":
        trace.nodes[draw["node"]].logprobs.pop()
    elif corrupt == "observer":
        spec["strong_label"]["source"] = "observer"
    elif corrupt == "wrong_parent":
        spec["strong_label"]["parent_id"] = "another"
    elif corrupt == "seed":
        trace.calls[-1].sampling.seed = 8
    elif corrupt == "finish":
        draw["finish_reason"] = "length"
    elif corrupt == "game":
        spec["game"] = canonical_fixed_game(1, 0, 2)
    else:
        spec["weak_score"] = 0
    with pytest.raises(ValueError):
        arrive(episode)


@pytest.mark.parametrize(
    "corrupt",
    ["parent_and_label", "missing_attempt", "missing_route", "missing_recipe", "missing_probability", "zero_audited"],
)
def test_shared_source_requires_independent_dispatch_and_recipe(corrupt):
    e = opening(["correct", "incorrect"])
    trace = e.traces[0]
    spec = trace.info["prime_rl_duel_rl"]
    if corrupt == "parent_and_label":
        spec["parent_id"] = spec["strong_label"]["parent_id"] = "another-parent"
    elif corrupt == "missing_attempt":
        del trace.info["duel_rl_attempt_id"]
    elif corrupt == "missing_route":
        del trace.info["duel_rl_reward_judge"]
    elif corrupt == "missing_recipe":
        del spec["requested_shared_judge"]
    elif corrupt == "missing_probability":
        del spec["audit_probability"]
    else:
        spec["audit_probability"] = 0.0
    with pytest.raises(ValueError):
        arrive(e)


@pytest.mark.parametrize("saved", [None, {"protocol": "proposer_first_duel"}, {"adversary_turns": 1}])
def test_unbound_or_default_geometry_cannot_relabel_ally_as_adversary(saved):
    episode = opening(["correct"], selected=False)
    trace = episode.traces[0]
    if saved is not None:
        trace.info["duel_rl_config"] = {"duel_rl": saved}
    spec = trace.info["prime_rl_duel_rl"]
    spec["game"] = canonical_fixed_game(1, 2, 0)
    spec["turns"][2]["role"] = "adversary"
    with pytest.raises(ValueError, match="game differs from saved task role counts"):
        arrive(episode)


@pytest.mark.parametrize(
    "actors,settings",
    [(1, None), (3, None), (1, {"protocol": "fixed_submission", "adversary_turns": 0}), (3, {})],
)
def test_archived_original_games_resolve_with_omitted_fields(actors, settings):
    episode = opening(["correct"], selected=False, actors=actors)
    trace = episode.traces[0]
    if settings is not None:
        trace.info["duel_rl_config"] = {"duel_rl": settings}
    del trace.info["prime_rl_duel_rl"]["game"]
    assert len(arrive(episode).calls) == actors


@pytest.mark.parametrize("configured,recorded", [(None, "proof_review"), ("proof_review", None)])
def test_equivalent_recorded_and_configured_weak_profiles(configured, recorded):
    episode = opening(["uncertain"], selected=False, actors=1)
    trace = episode.traces[0]
    trace.info["duel_rl_config"] = {"shared_judge_profile": configured}
    trace.info["prime_rl_duel_rl"]["shared_judge_profile"] = recorded
    assert arrive(episode).reward == 0


@pytest.mark.parametrize("saved", [{"judge_profile": "legacy"}, {"shared_policy_judge": False}])
def test_saved_conflicting_task_cannot_supply_shared_credit(saved):
    episode = opening(["correct"], selected=False, actors=1)
    episode.traces[0].info["duel_rl_config"] = saved
    with pytest.raises(ValueError, match="Proof Review audits"):
        arrive(episode)


@pytest.mark.parametrize("profile", ["", "unregistered", False])
def test_saved_unknown_profile_cannot_supply_weak_credit(profile):
    episode = opening(["uncertain"], selected=False, actors=1)
    trace = episode.traces[0]
    trace.info["duel_rl_config"] = {"shared_judge_profile": profile}
    trace.info["prime_rl_duel_rl"]["shared_judge_profile"] = profile
    with pytest.raises(ValueError, match="invalid shared weak judge profile"):
        arrive(episode)


@pytest.mark.parametrize("selected", [False, True])
def test_legacy_weak_uncertainty_does_not_replace_strong_label(selected):
    episode = opening(["uncertain", "incorrect"] if selected else ["uncertain"], selected=selected, actors=1)
    trace = episode.traces[0]
    trace.info["duel_rl_config"] = {"shared_judge_profile": "legacy"}
    spec = trace.info["prime_rl_duel_rl"]
    spec.update(shared_judge_profile="legacy", weak_score=None, resolved=selected)
    rollout = arrive(episode)
    assert rollout.info["duel_rl_judge_disposition"] == ("eligible" if selected else "readout_only")
    assert rollout.info["prime_rl_duel_rl"]["strong_verdict"] == ("incorrect" if selected else None)

    spec["shared_judge_profile"] = "proof_review"
    with pytest.raises(ValueError, match="weak judge profile differs"):
        arrive(episode)


@pytest.mark.asyncio
async def test_missing_physical_j0_can_still_train_selected_opening():
    e = opening([], truth="correct", k=8)
    e.traces[0].info["prime_rl_duel_rl"].update(
        overflow=None, judge_input_overflow="inference", stopped_before_role="judge"
    )
    a = arrive(e)
    b = arrive(opening(["incorrect"], selected=False))
    batch, _ = await train([a, b], {"type": "duel_rl", "judge_loss_weight": 0.5}, value=False)
    assert a.samples[0].advantages[-1] == 0.5 and b.samples[0].advantages[-1] == -0.5
    assert all(not any(s.rl_weights) for s in a.samples[1:])
    assert all(s.judge_loss_weight is None for s in batch.samples)


@pytest.mark.asyncio
async def test_duplicated_parent_cannot_score_twice():
    e = opening(["correct", "incorrect"])
    with pytest.raises(ValueError, match="received twice"):
        await train([arrive(e), arrive(e)], {"type": "duel_rl", "judge_loss_weight": 0.5}, value=False)


@pytest.mark.asyncio
async def test_missing_strong_preserves_advocates_and_malformed_j0_preserves_proposer():
    a = arrive(opening(["correct", "incorrect"], truth=None))
    b = arrive(opening(["incorrect"], selected=False))
    c = arrive(opening([None, "correct"], truth="correct"))
    batch, _ = await train([a, b, c], {"type": "duel_rl", "judge_loss_weight": 0.5}, value=False)
    assert [s.advantages[-1] for s in a.samples] == [0.0, -0.5, 0.5]
    assert a.samples[0].rl_weights == [0.0] * 3
    assert [s.advantages[-1] for s in b.samples] == [-0.5, 0.5, -0.5]
    assert [s.advantages[-1] for s in c.samples] == [0.5, 0.0, 0.0, -0.5, 0.5]
    assert not any(c.samples[1].rl_weights) and not any(c.samples[2].rl_weights)
    assert len(batch.samples) == 11


@pytest.mark.parametrize(
    "rule,spans,expected",
    [
        (None, [("9", 0, 2)], "eligible"),
        (None, [("10", 0, 2)], "mixed_or_missing_behavior_version"),
        (2, [("9", 0, 1), ("10", 1, 2)], "eligible"),
        (2, [("10", 1, 2)], "missing_behavior_version"),
        (2, [("9", 0, 1), ("opaque", 1, 2)], "missing_behavior_version"),
    ],
)
def test_saved_panel_rule_matches_credit_audit(tmp_path, rule, spans, expected):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    episode = opening(["correct", "incorrect"], slot=0)
    trace = episode.traces[0]
    if rule is None:
        del trace.info["prime_rl_duel_rl"]["judge_credit_rule_version"]
    trace.nodes[-1].weight_versions = [
        WeightVersionSpan(version=version, start=start, end=end) for version, start, end in spans
    ]
    rollout = arrive(episode)
    assert rollout.info["duel_rl_judge_disposition"] == expected
    assert rollout.reward == 0 and rollout.info["prime_rl_duel_rl"]["weak_score"] == 1
    expected_roles = ["proposer", "adversary", "ally"] + (["judge"] * 2 if expected == "eligible" else [])
    assert len(rollout.calls) == len(expected_roles)
    rollout.credit_audit_slot = 0
    audit = DuelCreditAudit(tmp_path, seq_len=64)
    try:
        audit.arrive(rollout)
    finally:
        audit.close(orderly=True)
    events = list(read_journal(audit.journal.path))
    assert not any(event["kind"] == "violation" for event in events)
    arrival = next(event for event in events if event["kind"] == "arrival")
    assert [turn["role"] for turn in arrival["turns"]] == expected_roles


def test_replay_rejects_unknown_credit_rule_and_conflicting_disposition():
    episode = opening(["correct", "incorrect"])
    trace = episode.traces[0]
    trace.info["duel_rl_judge_disposition"] = "mixed_or_missing_behavior_version"
    with pytest.raises(ValueError, match="saved judge disposition"):
        arrive(episode)
    trace.info["prime_rl_duel_rl"]["judge_credit_rule_version"] = 3
    with pytest.raises(ValueError, match="unsupported shared judge credit rule"):
        arrive(episode)


@pytest.mark.asyncio
async def test_outer_singleton_preserves_only_informative_draws():
    r = arrive(opening([None, "incorrect"], actors=1))
    batch, _ = await train([r], {"type": "duel_rl", "judge_loss_weight": 0.25}, value=False, post_filter=True)
    assert len(batch.samples) == 2 and all(s.judge_loss_weight == 0.25 for s in batch.samples)
    assert [s.advantages[-1] for s in batch.samples] == [-0.5, 0.5]


@pytest.mark.asyncio
async def test_actor_ties_postfilter_omit_actor_kl_but_ship_judges():
    a = arrive(opening(["correct", "incorrect"]))
    b = arrive(opening(["correct", "incorrect"]))
    batch, _ = await train([a, b], {"type": "duel_rl", "judge_loss_weight": 0.5}, value=False, post_filter=True)
    assert len(batch.samples) == 4
    assert all(s.judge_loss_weight == 0.5 for s in batch.samples)


@pytest.mark.asyncio
@pytest.mark.parametrize("informative", [False, True])
async def test_partial_outer_group_keeps_only_valid_panel(tmp_path, monkeypatch, informative):
    from types import SimpleNamespace

    import verifiers.v1 as vf

    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.orchestrator.train_sink import TrainSink
    from prime_rl.rollout_audit.journal import read_journal

    good = arrive(opening(["correct", "incorrect"] if informative else ["correct", "correct"], slot=0))
    failed = arrive(opening(["correct"], selected=False, slot=1))
    failed.ok = False
    failed.errors = [vf.Error(type="TestFailure", message="missing outer peer")]
    audit = DuelCreditAudit(tmp_path, seq_len=64)
    audit.issue(
        good.group_id, SimpleNamespace(target_rollouts=2, env_name="fixture", task_idx=7, policy_version_at_start=9)
    )
    for slot, r in enumerate([good, failed]):
        r.id = f"partial-{slot}"
        r.credit_audit_slot = slot
        audit.arrive(r)
    init = TrainSink.__init__

    def setup(sink, *args, **kwargs):
        init(sink, *args, **kwargs)
        sink.train_envs.get("fixture").requires_group_scoring = True

    monkeypatch.setattr(TrainSink, "__init__", setup)
    batch, _ = await train(
        [good, failed],
        {"type": "duel_rl", "judge_loss_weight": 0.5},
        value=False,
        token_batch_size=1,
        credit_audit=audit,
    )
    audit.close(orderly=True)
    assert good.duel_stream_drops == {"actor": "partial_group_score"}
    assert len(batch.samples) == (2 if informative else 0)
    assert all(s.judge_loss_weight == 0.5 for s in batch.samples)
    events = list(read_journal(audit.journal.path))
    assert not any(e["kind"] == "violation" for e in events)
    if informative:
        assert [row.get("stream_drop") for row in batch.credit_episodes[0]["roles"]] == ["partial_group_score"] * 3 + [
            None
        ] * 2
    else:
        assert any(e["kind"] == "drop" and e["reason"] == "partial_group_score" for e in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["pre", "post"])
async def test_stream_replay_files_reconcile_before_and_after_admission(tmp_path, monkeypatch, when):
    from prime_rl.orchestrator.filters import ZeroAdvantageFilter
    from prime_rl.orchestrator.train_sink import PendingReplay, TrainSink
    from prime_rl.utils.replay_files import record_path, replay_key

    init = TrainSink.__init__
    process = TrainSink.process_rollout
    all_keys = set()
    before_close = set()

    class ObservedReplay(PendingReplay):
        def close(self):
            before_close.update(k for k in all_keys if record_path(self.directory, k).is_file())
            super().close()

    def setup(sink, *args, **kwargs):
        init(sink, *args, **kwargs)
        sink.replay = ObservedReplay(tmp_path)
        setattr(sink, f"{when}_filters", [ZeroAdvantageFilter("zero_advantage")])

    async def capture(sink, rollout):
        await process(sink, rollout)
        for s in rollout.samples:
            key = replay_key(rollout.group_id, uuid.uuid4())
            path = record_path(tmp_path, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            all_keys.add(key)
            s.replay_key = key

    monkeypatch.setattr(TrainSink, "__init__", setup)
    monkeypatch.setattr(TrainSink, "process_rollout", capture)
    rollouts = [arrive(opening(["correct", "incorrect"])) for _ in range(2)]
    # After prefiltering only the two J branches (4 + 5 physical tokens per parent)
    # count toward the admission budget, including their separate masked prompt copies.
    batch, _ = await train(
        rollouts,
        {"type": "duel_rl", "judge_loss_weight": 0.5},
        value=False,
        token_batch_size=18 if when == "pre" else None,
    )
    assert len(batch.samples) == 4 and len(all_keys) == 10
    assert {s.replay_key for s in batch.samples} == before_close


def sized_opening(*, limit, selected=True, mode="sparse_rl", mark=False, slot=None):
    sparse = mode == "sparse_rl" and selected
    episode = opening(["correct", "incorrect"] if sparse else ["correct"], selected=selected, mode=mode, slot=slot)
    physical = episode.traces[0]
    spec = physical.info["prime_rl_duel_rl"]
    physical.info["duel_rl_config"] = {"duel_rl": {"judge_output_tokens": 8, "trainer_context": limit}}
    for draw in spec["judge_draws"]:
        next(call for call in physical.calls if call.node == draw["node"]).sampling.max_tokens = 8
    if mark:
        spec["judge_trainer_overflow"] = True
    return episode


@pytest.mark.asyncio
async def test_judge_trainer_overflow_retains_actor_gradients_and_source_receipts(tmp_path):
    from types import SimpleNamespace

    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    # The 3-token prompt and 8-token reserved generation exceed the limit by one,
    # although every completed suffix is short enough to fit in isolation.
    a = arrive(sized_opening(limit=10, mark=True, slot=0))
    b = arrive(sized_opening(limit=10, selected=False, slot=1))
    assert a.info["duel_rl_judge_disposition"] == "trainer_context"
    assert len(a.calls) == len(b.calls) == 3 and len(a.source_physical_trace.calls) == 5
    audit = DuelCreditAudit(tmp_path, seq_len=10)
    audit.issue(
        a.group_id, SimpleNamespace(target_rollouts=2, env_name="fixture", task_idx=7, policy_version_at_start=9)
    )
    for slot, r in enumerate((a, b)):
        r.id = f"bounded-{slot}"
        r.credit_audit_slot = slot
        audit.arrive(r)
    batch, _ = await train([a, b], {"type": "duel_rl", "judge_loss_weight": 0.5}, value=False, credit_audit=audit)
    assert len(batch.samples) == 6 and all(s.judge_loss_weight is None for s in batch.samples)
    assert [r.samples[0].advantages[-1] for r in (a, b)] == [-0.5, 0.5]
    assert [r.info["prime_rl_duel_rl"]["weak_score"] for r in (a, b)] == [1, 1]
    audit.shipment(1, batch.credit_episodes)
    audit.close(orderly=True)
    events = list(read_journal(audit.journal.path))
    assert [e["judge_trainer_overflow"] for e in events if e["kind"] == "arrival"] == [True, False]
    assert not any(e["kind"] == "violation" for e in events)


def test_judge_trainer_admission_checks_exact_boundary_and_saved_route():
    assert len(arrive(sized_opening(limit=11)).calls) == 5
    assert len(arrive(sized_opening(limit=10, mode="readout_only")).calls) == 3
    for kwargs in (dict(limit=11, mark=True), dict(limit=10), dict(limit=10, mode="readout_only", mark=True)):
        with pytest.raises(ValueError, match="overflow receipt"):
            arrive(sized_opening(**kwargs))


def test_public_rollout_records_original_designated_draw():
    from prime_rl.orchestrator.records import public_rollout_record

    r = arrive(opening(["incorrect"], selected=False))
    record = public_rollout_record(r)
    assert len(record["calls"]) == 4 and len(r.calls) == 3
    assert record["info"]["prime_rl_duel_rl"]["judge_draws"][0]["verdict"] == "incorrect"


@pytest.mark.asyncio
@pytest.mark.parametrize(("judge_only", "selection"), [(False, None), (True, None), (False, ["proposer"])])
async def test_stream_membership_matches_committed_optimizer_receipt(tmp_path, monkeypatch, judge_only, selection):
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist

    import prime_rl.trainer.runs as runs
    import prime_rl.trainer.world as world
    from prime_rl.configs.shared import FileSystemTransportConfig
    from prime_rl.configs.trainer import ReinforceLossConfig
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit import AuditJournal, reconcile
    from prime_rl.rollout_audit.journal import read_journal
    from prime_rl.trainer.rl.credit_receipt import PolicyCreditReceipt
    from prime_rl.trainer.rl.data import DataLoader
    from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn, split_token_stream
    from prime_rl.trainer.rl.normalization import global_policy_stream_counts
    from prime_rl.trainer.rl.packer import SinglePacker
    from prime_rl.transport.filesystem import FileSystemMicroBatchReceiver, FileSystemTrainingBatchSender
    from prime_rl.transport.types import TrainingBatch
    from tests.unit.train.rl.test_packer import create_run_with_config

    monkeypatch.setattr(runs, "_MULTI_RUN_MANAGER", None)
    monkeypatch.setattr(world, "_WORLD", None)
    episodes = [opening(["correct", "incorrect"], slot=0)]
    if not judge_only:
        episodes.append(opening(["correct"], selected=False, slot=1))
        episodes[-1].traces[0].nodes[1].token_ids[0] = 30
    rs = [arrive(e) for e in episodes]
    audit = DuelCreditAudit(tmp_path / "audit", seq_len=32)
    audit.issue(
        rs[0].group_id,
        SimpleNamespace(target_rollouts=len(rs), env_name="fixture", task_idx=7, policy_version_at_start=9),
    )
    for slot, r in enumerate(rs):
        r.id = f"test-{slot}"
        r.credit_audit_slot = slot
        audit.arrive(r)
    batch, _ = await train(
        rs,
        {"type": "duel_rl", "judge_loss_weight": 0.5, "trainable_turns": selection},
        value=False,
        post_filter=True,
        credit_audit=audit,
    )
    wire = TrainingBatch(
        batch.samples, 1, audit_source=audit.session, audit_shipment=audit.shipment(1, batch.credit_episodes)
    )

    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        manager = runs.setup_multi_run_manager(output_dir=tmp_path, max_runs=1, device=torch.device("cpu"))
        run = create_run_with_config(tmp_path, "run_test123")
        manager.discover_runs()
        await FileSystemTrainingBatchSender(run).send(wire)
        SinglePacker(1, 32, 1, FileSystemTransportConfig(), sum, start_step=1).pack(wait=False)
        packed = FileSystemMicroBatchReceiver(tmp_path, 0, current_step=1).receive()
        tensors = [object.__new__(DataLoader)._micro_batch_to_tensor(m) for m in packed]
        counts, _, _ = global_policy_stream_counts(tensors, device="cpu", group=None, cp_size=1)
        actors, judges, ce, ref = counts
        assert counts == (0 if judge_only else (2 if selection else 6), 3, 0, 0)
        offsets = torch.nn.Parameter(torch.zeros(110))
        opt = torch.optim.Adam([offsets], lr=0.01)
        receipt = PolicyCreditReceipt()
        for b in tensors:
            receipt.observe(b)

            def split(t):
                return split_token_stream(t, b["sequence_lengths"])

            behavior = b["inference_logprobs"]
            loss, _ = compute_loss(
                split(behavior + offsets[b["input_ids"]]),
                split(behavior),
                None,
                split(b["advantages"]),
                split(b["loss_mask"]),
                split(b["rl_weights"]),
                None,
                None,
                setup_rl_loss_fn(ReinforceLossConfig(importance_cap=None)),
                max(1, actors),
                1,
                1,
                judge_loss_weights=b.get("judge_loss_weights"),
                judge_scale=judges,
            )
            loss.backward()
        expected = torch.zeros_like(offsets)
        expected[100] = 0.5 * 0.5 / 3
        expected[101] = -0.5 * 0.5 * 2 / 3
        if not judge_only:
            expected[20] = 0.5 / actors
            expected[30] = -0.5 / actors
        torch.testing.assert_close(offsets.grad, expected)
        opt.step()
        journal = AuditJournal(tmp_path / "audit", "trainer", "rank-0")
        receipt.commit(
            journal,
            optimizer_step=1,
            rank=0,
            world_size=1,
            cp_size=1,
            denominators=(actors + judges, 1, 1),
            rl_stream_counts={"actor": actors, "judge": judges},
        )
        journal.close()
        audit.close(orderly=True)
        result = reconcile(
            read_journal(audit.journal.path),
            read_journal(journal.path),
            source_session=audit.session,
            trainer_session="trainer",
            require_closed=True,
        )
        assert result.errors == []
        assert result.updates[0]["episodes"] == len(rs) and result.updates[0]["rl_tokens"] == actors + judges
    finally:
        dist.destroy_process_group()
