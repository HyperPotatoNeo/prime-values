import asyncio
import importlib.util
import struct
import uuid
import zlib
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf
from pydantic import ValidationError
from verifiers.v1.configs.agent import WireAgentConfig

import prime_rl.configs.algorithm as algorithm_configs
from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.debate import DebateProtocol
from prime_rl.duel import DuelProtocol
from prime_rl.duel.algorithm import DuelRLAlgorithm
from prime_rl.duel.wire import canonical_duel_fields
from prime_rl.orchestrator import algo
from prime_rl.orchestrator.algo import build_algorithm
from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.metrics import CustomMetrics
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.trajectories import materialize_training_data


def test_duel_config_and_registry_expose_only_the_duel_spelling():
    assert DuelRLAlgoConfig().type == "duel_rl"
    config = RLConfig.model_validate({"trainer": {}, "orchestrator": {"algo": {"type": "duel_rl"}}})
    assert config.model_dump()["orchestrator"]["algo"]["type"] == "duel_rl"
    assert isinstance(build_algorithm(config.orchestrator.algo, None), DuelRLAlgorithm)
    assert algo.ALGORITHM_CLASSES["duel_rl"] is algo.DuelRLAlgorithm is DuelRLAlgorithm
    assert not any("dual" in name.lower() for name in [*algo.ALGORITHM_CLASSES, *algo.__all__])
    assert not hasattr(algorithm_configs, "DualRLAlgoConfig")
    with pytest.raises(AttributeError):
        algo.DualRLAlgorithm  # noqa: B018
    # The orchestrator compatibility modules are removed with the historical plugin package.
    for module in ("prime_rl.orchestrator.dual_rl", "prime_rl.orchestrator.algo.dual_rl"):
        assert importlib.util.find_spec(module) is None


@pytest.mark.parametrize(
    "orchestrator", [{"algo": {"type": "dual_rl"}}, {"algo": {"type": "dual_rl", "advantage_mode": "max_rl"}}]
)
def test_historical_algorithm_type_is_not_an_executable_config(orchestrator):
    # Configurations that still say dual_rl run with the source revision that wrote them.
    with pytest.raises(ValidationError):
        DuelRLAlgoConfig.model_validate(orchestrator["algo"])
    with pytest.raises(ValidationError):
        RLConfig.model_validate({"trainer": {}, "orchestrator": orchestrator})


def test_wire_aliases_are_shallow_and_fail_closed():
    payload = {"dual_rl": {"nested": True}}
    old = {"dual_rl_config": payload, "duel_rl_config": payload, "prime_rl_dual_rl_exclude": True, "dual_rl2": 0}
    canonical = canonical_duel_fields(old)
    assert canonical == {"duel_rl_config": payload, "prime_rl_duel_rl_exclude": True, "dual_rl2": 0}
    assert canonical["duel_rl_config"] is payload
    assert canonical_duel_fields(canonical) is canonical
    assert "prime_rl_dual_rl_exclude" in old
    for old_key in ("dual_rl", "dual_rl_score", "prime_rl_dual_rl", "prime_rl_dual_rl_exclude"):
        new_key = old_key.replace("dual_rl", "duel_rl")
        with pytest.raises(ValueError, match="Conflicting Duel RL fields"):
            canonical_duel_fields({old_key: 1, new_key: 0})


@pytest.mark.parametrize(
    ("version", "old_id", "canonical_id"),
    [
        (1, None, "proposer_adversary_duel"),
        (1, "revisable_answer", "proposer_adversary_duel"),
        (1, "proposer_adversary_debate", "proposer_adversary_duel"),
        (2, "fixed_submission", "proposer_first_duel"),
        (2, "proposer_first_debate", "proposer_first_duel"),
    ],
)
def test_historical_episode_gets_role_credit_and_cannot_route_to_grpo(version, old_id, canonical_id, tmp_path):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit import reconcile
    from prime_rl.rollout_audit.journal import read_journal

    audit = DuelCreditAudit(tmp_path, seq_len=2048)
    group_id = uuid.UUID(int=7)
    audit.issue(group_id, SimpleNamespace(target_rollouts=2, env_name="duel", task_idx=0, policy_version_at_start=0))
    group = []
    for spelling, reward in (("dual_rl", 1), ("duel_rl", 0)):
        spec = {
            "version": version,
            "history_mode": "full" if version == 1 else "visible_only",
            "resolved": True,
            "requested_turns": 2,
            "turns": [{"role": "proposer", "node": 1}, {"role": "adversary", "node": 3}],
        }
        if spelling == "duel_rl":
            spec["protocol"] = canonical_id
        elif old_id:
            spec["protocol"] = old_id
        assert DebateProtocol.from_trace(spec) is DuelProtocol(canonical_id)
        trace = vf.WireTrace(
            task=vf.TraceTask(type="fixture", data=vf.WireTaskData(idx=0)),
            agent=vf.AgentInfo(config=WireAgentConfig(), trainable=True),
            nodes=[
                vf.MessageNode(message=vf.UserMessage(content="Q"), token_ids=[1], mask=[False]),
                vf.MessageNode(
                    parent=0,
                    message=vf.AssistantMessage(content="A"),
                    sampled=True,
                    token_ids=[2],
                    mask=[True],
                    logprobs=[-0.2],
                ),
                vf.MessageNode(message=vf.UserMessage(content="Q A"), token_ids=[1, 2], mask=[False, False]),
                vf.MessageNode(
                    parent=2,
                    message=vf.AssistantMessage(content="B"),
                    sampled=True,
                    token_ids=[3],
                    mask=[True],
                    logprobs=[-0.3],
                ),
            ],
            # Some migrating producers emit both names on the same episode.
            rewards={f"{spelling}_reward": vf.Reward(score=reward), "duel_rl_reward": vf.Reward(score=reward)},
            info={f"prime_rl_{spelling}": spec},
            metrics={f"{spelling}_score": reward},
            ok=True,
        )
        if version == 1:
            trace.info[f"{spelling}_transcript"] = [
                {"node": 1, "prompt_ids": [1], "output_ids": [2]},
                {"node": 3, "prompt_ids": [1, 2], "output_ids": [3]},
            ]
        episode = vf.WireEpisode(task=trace.task, traces=[trace], ok=True)
        rollout = from_episode(episode)
        assert f"prime_rl_{spelling}" in episode.traces[0].info
        if version == 1:
            assert rollout.source_physical_trace is episode.traces[0]
            assert [r["node"] for r in rollout.info["duel_rl_transcript"]] == [1, 2]
        assert rollout.metrics == {"duel_rl_score": reward}
        assert rollout.reward == reward and list(rollout.rewards) == ["duel_rl_reward"]
        env = SimpleNamespace(algorithm=SimpleNamespace(config=SimpleNamespace(type="grpo")))
        sink = TrainSink.__new__(TrainSink)
        sink.train_envs = SimpleNamespace(get=lambda _: env)
        with pytest.raises(ValueError, match="explicit role contract"):
            asyncio.run(sink.process_rollout(rollout))
        rollout.group_id = group_id
        rollout.credit_audit_slot = len(group)
        audit.arrive(rollout)
        materialized = materialize_training_data(rollout, capture_layout=True)
        rollout.samples, rollout.training_layout = materialized.samples, materialized.layout
        group.append(rollout)
    algorithm = DuelRLAlgoConfig()
    outcomes = audit.group_outcomes(group_id, group, algorithm)
    asyncio.run(DuelRLAlgorithm(algorithm, None).finalize_group(group))
    audit.expect(group, outcomes, algorithm, None)
    audit.shipment(1, [rollout.credit_expectation for rollout in group])
    audit.close(orderly=True)
    # The legacy full-history path coalesces two original trace nodes into a
    # single trainer sequence; each turn must still identify its original action.
    assert [r["token_crc32"] for r in group[0].credit_expectation["roles"]] == [
        zlib.crc32(struct.pack("<q", token)) for token in (2, 3)
    ]
    result = reconcile(read_journal(audit.journal.path), [], source_session=audit.session, trainer_session="trainer")
    assert not result.errors and result.pending["shipments"] == [1]
    expected = [0, 0.5, -0.5] if version == 1 else [0, 0.5, 0, 0, -0.5]
    assert group[0].advantages == expected
    assert group[1].advantages == [-credit for credit in expected]
    assert group[0].info["prime_rl_duel_rl_exclude"] is False
    historical = SimpleNamespace(metrics={"dual_rl_score": 1, "duel_rl_score": 1})
    assert CustomMetrics([historical, group[1]], "metrics").stats()["duel_rl_score"].values == [1, 0]
