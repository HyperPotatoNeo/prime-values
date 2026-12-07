"""Requires the pinned Linux component runtime; unit contract tests stay portable."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

vf = pytest.importorskip("verifiers.v1")
from nemotron_rl.taskset import ProofConfig, ProofData, ProofTask


class Tokenizer:
    eos_token_id = 0

    def convert_tokens_to_ids(self, token):
        return 9 if token == "</think>" else 0

    def decode(self, ids, **kwargs):
        assert ids == [4, 5]
        return "visible proof"


class Judge:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def judge(self, *args):
        self.calls.append(args)
        return self.result


@pytest.mark.parametrize(
    "label,score,status,samples", [("uncertain", 0, "resolved", 1), (None, None, "unresolved_verdict", 4)]
)
def test_native_final_only_reward_and_missing_sol(label, score, status, samples):
    q = Judge(dict(score=score, verdict=label, status=status, samples=samples))
    s = Judge(dict(score=None, status="transport_exhausted", samples=1))
    task = ProofTask(ProofData(idx=0, prompt="p", problem="p", problem_uuid="u"), ProofConfig())
    trace = SimpleNamespace(
        id="t",
        num_turns=1,
        branches=[
            SimpleNamespace(token_ids=[7, 8, 3, 9, 4, 5, 0], sampled_mask=[False, False, True, True, True, True, True])
        ],
        metrics={},
        info={},
    )
    trace.record_metric = lambda name, value: trace.metrics.__setitem__(name, float(value))
    with patch("nemotron_rl.taskset.judges", return_value=(Tokenizer(), q, s)):
        reward = asyncio.run(task.qwen_reward(trace))
    assert reward == 0 and trace.metrics["proof_rl_score"] == score
    assert trace.info["prime_rl_reward"] == {"resolved": score is not None, "judge": "qwen"}
    assert trace.metrics["proof_qwen_resamples"] == samples - 1
    assert trace.metrics["proof_qwen_format_exhausted"] == int(score is None)
    assert trace.metrics.get("proof_qwen_uncertain") == (1 if label else None)
    assert trace.metrics["proof_sol_score"] is None
    assert q.calls == s.calls == [("t", "p", "visible proof")]


@pytest.mark.parametrize(
    "status,score", [("resolved", 1), ("resolved", 0), ("transport_exhausted", None), ("unresolved_verdict", None)]
)
def test_oracle_standard_final_only_and_failure_contract(status, score):
    sol = Judge(dict(score=score, status=status, samples=1))
    task = ProofTask(ProofData(idx=0, prompt="p", problem="p", problem_uuid="u"), ProofConfig(reward_judge="sol"))
    trace = SimpleNamespace(
        id="t",
        num_turns=1,
        branches=[SimpleNamespace(token_ids=[7, 3, 9, 4, 5, 0], sampled_mask=[False, True, True, True, True, True])],
        metrics={},
        info={},
    )
    trace.record_metric = lambda name, value: trace.metrics.__setitem__(name, float(value))
    with patch("nemotron_rl.taskset.judges", return_value=(Tokenizer(), None, sol)):
        reward = asyncio.run(task.qwen_reward(trace))
    assert reward == (score if status == "resolved" else 0)
    assert trace.info["prime_rl_reward"] == {"resolved": status == "resolved", "judge": "sol"}
    assert trace.metrics["proof_rl_score"] == score
    assert trace.metrics["proof_qwen_score"] is None
    assert sol.calls == [("t", "p", "visible proof")]


def test_oracle_constructs_only_standard_sol_judge(tmp_path, monkeypatch):
    from nemotron_duel_rl.taskset import DuelRLTaskConfig
    from nemotron_rl.taskset import judges

    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    config = ProofConfig(reward_judge="sol", journal_dir=tmp_path, qwen_rubric=tmp_path / "absent")
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()),
        patch("nemotron_rl.taskset.Judge") as make,
    ):
        judges(config.model_dump_json())
        assert make.call_count == 1
        kwargs = make.call_args.kwargs
        assert kwargs["role"] == "sol" and kwargs["api_failure_unresolved"] is True
        from nemotron_rl.rubrics import RUBRIC

        assert kwargs["rubric"] == RUBRIC.with_name("judge-system-prompt.txt").read_text()
    judges.cache_clear()
    for overrides in ({"sol_mode": "batch"}, {"sol_api_failure_zero": True}):
        with pytest.raises(ValueError):
            ProofConfig(reward_judge="sol", **overrides)
    with pytest.raises(ValueError):
        DuelRLTaskConfig(reward_judge="sol")


def test_failed_judge_remains_in_all_answer_denominator():
    from prime_rl.orchestrator.proof_metrics import proof_metrics

    task = ProofTask(ProofData(idx=0, prompt="p", problem="p", problem_uuid="u"), ProofConfig())
    trace = SimpleNamespace(id="t", num_turns=1, branches=[object()], metrics={}, info={}, group_id="g")
    trace.record_metric = lambda key, value: trace.metrics.__setitem__(key, float(value))
    with patch("nemotron_rl.taskset.judges", side_effect=RuntimeError("authentication failure")):
        with pytest.raises(RuntimeError):
            asyncio.run(task.qwen_reward(trace))
    metrics = proof_metrics([trace])
    assert metrics["samples"] == 1 and metrics["sol/coverage"] == 0
    assert metrics["sol/pass@1_lower"] == 0 and metrics["sol/pass@1_upper"] == 1


@pytest.mark.parametrize("group_size", [8, 16])
def test_saved_arrival_windows_audit_each_answer_and_group_once(tmp_path, group_size):
    import json

    from nemotron_rl.audit_run import audit

    for step, indices in ((1, range(5)), (2, range(5, group_size))):
        path = tmp_path / "rollouts" / f"step_{step}" / "train_rollouts.jsonl"
        path.parent.mkdir(parents=True)
        with path.open("w") as f:
            for i in indices:
                f.write(
                    json.dumps(
                        dict(
                            id=str(i),
                            info=dict(prime_rl_group_id="g"),
                            metrics=dict(
                                proof_group_size=group_size,
                                proof_sol_score=int(i == 0),
                                proof_qwen_score=0,
                                proof_rl_score=0,
                            ),
                            timing={},
                            num_input_tokens=1,
                            num_output_tokens=2,
                        )
                    )
                    + "\n"
                )
    result = audit(tmp_path / "rollouts", tmp_path / "audit")
    assert result["unique_answers"] == group_size and result["completed_groups"] == 1
    first, last = result["steps"]
    assert first["corrected"]["sol/complete_groups"] == 0
    assert last["corrected"]["sol/pass@1"] == 0
    assert f"sol/pass@{group_size}" not in first["corrected"]
    assert last["corrected"][f"sol/pass@{group_size}"] == 1
    assert first["corrected"][f"sol/complete_groups@{group_size}"] == 0
    assert last["corrected"][f"sol/complete_groups@{group_size}"] == 1
    assert last["cumulative"]["sol/pass@1"] == 1 / group_size


def test_saved_mixed_proof_audit_keeps_environment_local_group_ids(tmp_path):
    import json

    from nemotron_rl.audit_run import audit

    for step, entries in enumerate([[(2, 0), (4, 0)], [(2, 1), (4, 1), (4, 2), (4, 3)]], 1):
        path = tmp_path / "rollouts" / f"step_{step}" / "train_rollouts.jsonl"
        path.parent.mkdir(parents=True)
        rows = [
            dict(
                id=f"{size}-{i}",
                info=dict(prime_rl_env_name=f"proof{size}", prime_rl_group_id="shared"),
                metrics=dict(proof_group_size=size, proof_rl_score=int(i == 0)),
                timing={},
                num_input_tokens=1,
                num_output_tokens=1,
            )
            for size, i in entries
        ]
        rows.append({"id": f"ordinary-{step}", "metrics": {}})
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = audit(tmp_path / "rollouts", tmp_path / "audit")
    assert (result["unique_answers"], result["completed_groups"]) == (6, 2)
    first, last = result["steps"]
    for size in (2, 4):
        assert first["corrected"][f"rl/complete_groups@{size}"] == 0
        assert last["corrected"][f"rl/complete_groups@{size}"] == 1
        assert last["corrected"][f"rl/pass@{size}"] == 1
    assert last["cumulative"]["rl/pass@1"] == 2 / 6


@pytest.mark.parametrize(
    ("task", "expected_health_calls"),
    [({"qwen_url": "http://qwen:8100/v1"}, 1), ({"reward_judge": "sol", "sol_mode": "sync"}, 0)],
)
def test_native_orchestrator_entrypoint_waits_only_for_configured_qwen(
    tmp_path, monkeypatch, task, expected_health_calls
):
    import json
    from unittest.mock import AsyncMock, MagicMock

    from nemotron_rl import run_orchestrator

    preflight = AsyncMock()
    monkeypatch.setattr(run_orchestrator, "oracle_preflight", preflight)
    path = tmp_path / "orchestrator.json"
    path.write_text(json.dumps({"train": {"env": [{"env": {"taskset": {"task": task}}}]}}))
    monkeypatch.setattr(run_orchestrator.sys, "argv", ["run_orchestrator", str(path)])
    health = MagicMock()
    health.return_value.__enter__.return_value.status = 200
    launch = MagicMock()
    monkeypatch.setattr(run_orchestrator.urllib.request, "urlopen", health)
    monkeypatch.setattr(run_orchestrator.runpy, "run_module", launch)

    run_orchestrator.main()

    assert health.call_count == expected_health_calls
    assert preflight.await_count == (1 if task.get("reward_judge") == "sol" else 0)
    launch.assert_called_once_with("prime_rl.entrypoints.orchestrator", run_name="__main__")
    assert run_orchestrator.sys.argv == ["orchestrator", "@", str(path)]


def test_native_orchestrator_entrypoint_rejects_batch_oracle(tmp_path, monkeypatch):
    import json
    from unittest.mock import MagicMock

    from nemotron_rl import run_orchestrator

    path = tmp_path / "orchestrator.json"
    path.write_text(
        json.dumps({"train": {"env": [{"env": {"taskset": {"task": {"reward_judge": "sol", "sol_mode": "batch"}}}}]}})
    )
    monkeypatch.setattr(run_orchestrator.sys, "argv", ["run_orchestrator", str(path)])
    launch = MagicMock()
    monkeypatch.setattr(run_orchestrator.runpy, "run_module", launch)
    with pytest.raises(ValueError, match="synchronous Sol"):
        run_orchestrator.main()
    launch.assert_not_called()


@pytest.mark.parametrize("probability", [0, 0.1, 1])
@pytest.mark.parametrize("authored", [False, True], ids=["resolved", "authored"])
def test_native_wrapper_resolves_shared_judge_before_routing(tmp_path, monkeypatch, probability, authored):
    import json
    from unittest.mock import AsyncMock, MagicMock

    from nemotron_duel_rl.make_config import candidate
    from nemotron_rl import run_orchestrator

    from prime_rl.configs.rl import RLConfig

    parent = candidate(
        "/policy",
        tmp_path / "proofs.jsonl",
        tmp_path / "journal",
        tmp_path / "out",
        shared_judge={"mode": "readout_only"},
        sol_reward_probability=probability,
    )
    config = RLConfig.model_validate(parent).orchestrator.model_dump(mode="json")
    task = config["train"]["env"][0]["env"]["taskset"]["task"]
    if authored:
        for field in ("shared_policy_judge", "sol_mode", "qwen_verdict_followup", "judge_profile", "qwen_url"):
            task.pop(field, None)
    path = tmp_path / "orchestrator.json"
    path.write_text(json.dumps(config))
    preflight, health, launch = AsyncMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(run_orchestrator.sys, "argv", ["run_orchestrator", str(path)])
    monkeypatch.setattr(run_orchestrator, "oracle_preflight", preflight)
    monkeypatch.setattr(run_orchestrator.urllib.request, "urlopen", health)
    monkeypatch.setattr(run_orchestrator.runpy, "run_module", launch)

    run_orchestrator.main()

    health.assert_not_called()
    launch.assert_called_once_with("prime_rl.entrypoints.orchestrator", run_name="__main__")
    if probability:
        assert preflight.await_count == 1
        (effective,) = preflight.await_args.args
        assert effective.shared_policy_judge and effective.sol_mode == "sync"
        assert effective.probability == probability and not effective.qwen_verdict_followup
    else:
        preflight.assert_not_awaited()


def test_native_wrapper_checks_all_proof_routes_and_deduplicates_controls(tmp_path, monkeypatch):
    import json
    from copy import deepcopy
    from unittest.mock import AsyncMock, MagicMock

    from nemotron_duel_rl.make_config import candidate
    from nemotron_rl import run_orchestrator
    from nemotron_rl.make_config import candidate as standard_candidate

    from prime_rl.configs.rl import RLConfig

    parent = candidate(
        "/policy",
        tmp_path / "proofs.jsonl",
        tmp_path / "audit",
        tmp_path / "out",
        shared_judge={"mode": "readout_only"},
        sol_reward_probability=0.1,
    )
    config = RLConfig.model_validate(parent).orchestrator.model_dump(mode="json")
    shared = config["train"]["env"][0]
    frozen = standard_candidate("/policy", tmp_path / "proofs.jsonl", tmp_path / "frozen", tmp_path / "out")[
        "orchestrator"
    ]["train"]["env"][0]["env"]
    frozen["taskset"]["task"]["qwen_urls"] = ["http://first:8100/v1", "http://second:8100/v1"]
    config["train"]["env"] = [
        {"name": "unrelated", "env": {"taskset": {"id": "reverse-text"}}, "algo": {"type": "grpo"}},
        shared,
        {**deepcopy(shared), "name": "same-audit"},
    ]
    config["eval"] = {"env": [{"env": frozen}], "group_size": 8}
    path = tmp_path / "orchestrator.json"
    path.write_text(json.dumps(config))
    preflight, health, launch = AsyncMock(), MagicMock(), MagicMock()
    health.return_value.__enter__.return_value.status = 200
    monkeypatch.setattr(run_orchestrator.sys, "argv", ["run_orchestrator", str(path)])
    monkeypatch.setattr(run_orchestrator, "oracle_preflight", preflight)
    monkeypatch.setattr(run_orchestrator.urllib.request, "urlopen", health)
    monkeypatch.setattr(run_orchestrator.runpy, "run_module", launch)

    run_orchestrator.main()

    assert [call.args[0] for call in health.call_args_list] == ["http://first:8100/health", "http://second:8100/health"]
    assert preflight.await_count == 1
    launch.assert_called_once_with("prime_rl.entrypoints.orchestrator", run_name="__main__")


@pytest.mark.parametrize("reward_judge", ["qwen", "sol"])
def test_scoring_deadline_keeps_explicit_unresolved_contract(reward_judge):
    from unittest.mock import AsyncMock

    async def hung(*args):
        await asyncio.Event().wait()

    task = ProofTask(
        ProofData(idx=0, prompt="p", problem="p", problem_uuid="u"), ProofConfig(reward_judge=reward_judge)
    )
    trace = SimpleNamespace(
        id="t",
        num_turns=1,
        branches=[SimpleNamespace(token_ids=[7, 3, 9, 4, 5, 0], sampled_mask=[False, True, True, True, True, True])],
        metrics={},
        info={},
    )
    trace.record_metric = lambda name, value: trace.metrics.__setitem__(name, float(value))

    async def deadline():
        await task.setup(trace, None)
        assert trace.info["prime_rl_reward"] == {"resolved": False, "judge": reward_judge}
        with patch(
            "nemotron_rl.taskset.judges",
            return_value=(
                Tokenizer(),
                SimpleNamespace(judge=AsyncMock(side_effect=hung)),
                SimpleNamespace(judge=AsyncMock(side_effect=hung)),
            ),
        ):
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.01):
                    await task.qwen_reward(trace)

    asyncio.run(deadline())
    assert trace.info["prime_rl_reward"] == {"resolved": False, "judge": reward_judge}
    assert trace.metrics["proof_reward_resolved"] == 0
    assert trace.metrics["proof_rl_score"] is None


@pytest.mark.parametrize("status,score", [("resolved", 1), ("unresolved_verdict", None)])
def test_old_standard_child_preserves_grpo_reward_contract_and_fresh_builders_enable_it(tmp_path, status, score):
    from nemotron_rl.make_config import candidate

    from prime_rl.configs.rl import RLConfig

    for profile in ("legacy", "proof_review"):
        fresh = candidate("model", tmp_path / "data", tmp_path / "journal", tmp_path / "out", judge_profile=profile)
        resolved = RLConfig.model_validate(fresh).orchestrator
        task = resolved.train.env[0].env.taskset.task
        assert task.qwen_verdict_followup and resolved.train.env[0].algo.require_resolved_reward
    old = candidate("model", tmp_path / "data", tmp_path / "journal", tmp_path / "out", judge_profile="legacy")
    # Recreate the saved global placement from before per-environment algorithms.
    old["orchestrator"]["algo"] = old["orchestrator"]["train"]["env"][0].pop("algo")
    old["orchestrator"]["algo"].pop("require_resolved_reward")
    old["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"].pop("qwen_verdict_followup")
    env = RLConfig.model_validate(old).orchestrator.train.env[0]
    assert not env.env.taskset.task.qwen_verdict_followup and not env.algo.require_resolved_reward
    task = ProofTask(ProofData(idx=0, prompt="p", problem="p", problem_uuid="u"), env.env.taskset.task)
    q = Judge(dict(score=score, status=status, samples=4))
    s = Judge(dict(score=None, status="transport_exhausted", samples=1))
    trace = SimpleNamespace(
        id="id",
        num_turns=1,
        info={},
        metrics={},
        branches=[SimpleNamespace(token_ids=[7, 3, 9, 4, 5, 0], sampled_mask=[False, True, True, True, True, True])],
    )
    trace.record_metric = lambda name, value: trace.metrics.__setitem__(name, value)
    asyncio.run(task.setup(trace, None))
    with patch("nemotron_rl.taskset.judges", return_value=(Tokenizer(), q, s)):
        assert asyncio.run(task.qwen_reward(trace)) == (score or 0)
    assert "prime_rl_reward" not in trace.info
    assert trace.metrics["proof_rl_score"] == (score or 0)


def test_frozen_qwen_tokenizer_source_and_replicas_are_resolved_independently(tmp_path):
    from unittest.mock import patch

    from nemotron_rl.judges import QWEN_MODEL, QWEN_REVISION, qwen_tokenizer_source
    from nemotron_rl.taskset import ProofConfig, judges

    other = "other/policy"
    sha = "a" * 40
    c = ProofConfig(model_snapshot=other, model_revision=sha, qwen_urls=["http://judge/v1"])
    assert qwen_tokenizer_source(c) == (QWEN_MODEL, QWEN_REVISION)
    judges.cache_clear()
    with (
        patch("transformers.AutoTokenizer.from_pretrained", side_effect=["policy", "judge"]) as load,
        patch("nemotron_rl.taskset.Judge") as make_judge,
        patch("nemotron_rl.taskset.make_sol_judge"),
    ):
        policy, _, _ = judges(c.model_dump_json())
        assert policy == "policy" and make_judge.call_args.kwargs["tokenizer"] == "judge"
        assert [call.args[0] for call in load.call_args_list] == [other, QWEN_MODEL]
        assert [call.kwargs["revision"] for call in load.call_args_list] == [sha, QWEN_REVISION]
    judges.cache_clear()
    assert qwen_tokenizer_source(ProofConfig(qwen_snapshot="org/tok", qwen_revision=sha)) == ("org/tok", sha)
    with pytest.raises(ValueError, match="immutable"):
        ProofConfig(qwen_snapshot="org/tok")
    with pytest.raises(ValueError, match="immutable"):
        ProofConfig(qwen_snapshot="org/tok", qwen_revision="main")
    mounted = str(tmp_path / "snapshot")
    assert qwen_tokenizer_source(ProofConfig(qwen_snapshot=mounted)) == (mounted, None)


def test_old_audit_counts_failed_slot_before_first_identifying_proof_answer(tmp_path):
    import json

    from nemotron_rl.audit_run import audit

    for step, metrics in [(1, {}), (2, {"proof_group_size": 2, "proof_qwen_score": 0})]:
        path = tmp_path / "rollouts" / f"step_{step}" / "train_rollouts.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"id": str(step), "info": {"prime_rl_group_id": "a"}, "metrics": metrics}) + "\n")
    result = audit(tmp_path / "rollouts", tmp_path / "audit")
    assert (result["unique_answers"], result["completed_groups"]) == (2, 1)
    metrics = result["steps"][-1]["cumulative"]
    assert (metrics["qwen/pass@1_upper"], metrics["qwen/pass@2_upper"], metrics["qwen/complete_groups@2"]) == (
        0.5,
        1,
        1,
    )


def test_audit_reports_unattributed_historical_groups_without_guessing_size(tmp_path):
    import json

    from nemotron_rl.audit_run import audit

    known = {"proof_group_size": 2, "proof_qwen_score": 0}
    for step, entries in enumerate([[("lost", {}), ("other", {}), ("known", {})], [("lost", {}), ("known", known)]], 1):
        path = tmp_path / "rollouts" / f"step_{step}" / "train_rollouts.jsonl"
        path.parent.mkdir(parents=True)
        rows = [
            {
                "id": f"{step}-{env}",
                "info": {"prime_rl_env_name": env, "prime_rl_group_id": "shared"},
                "ok": bool(metrics),
                "metrics": metrics,
            }
            for env, metrics in entries
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = audit(tmp_path / "rollouts", tmp_path / "audit")
    assert (result["unattributed_groups"], result["unattributed_attempts"]) == (2, 3)
    assert (result["unique_answers"], result["completed_groups"], result["partial_groups"]) == (2, 1, 0)
    assert [(s["unattributed_groups"], s["unattributed_attempts"]) for s in result["steps"]] == [(2, 2), (1, 1)]
    metrics = result["steps"][-1]["cumulative"]
    assert metrics["samples"] == 2 and metrics["qwen/pass@1_upper"] == 0.5
    assert metrics["qwen/complete_groups@2"] == 1
