import asyncio
import itertools
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import verifiers.v1 as vf
from nemotron_duel_rl.bucket_taskset import DuelBucketConfig, DuelBucketTaskset
from nemotron_duel_rl.make_config import bucket_candidate
from nemotron_duel_rl.protocol import DuelRLSettings
from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask, DuelRLTaskConfig, judges
from nemotron_rl.buckets import BUCKETS


def test_bucket_draws_keep_duel_protocol_and_distinct_repeat_identity():
    row = dict(problem_uuid="same", problem="p", prompt="original proof instructions")
    config = DuelBucketConfig(
        id="nemotron_duel_buckets",
        dataset_path="/d",
        membership_path="/m",
        membership_sha256="hash",
        seed=42,
        task=DuelRLTaskConfig(duel_rl=DuelRLSettings(proposer_turns=2)),
    )
    with (
        patch("nemotron_duel_rl.bucket_taskset.load_full_dataset", return_value=[row]),
        patch("nemotron_duel_rl.bucket_taskset.membership", return_value={b: [row] for b in BUCKETS}),
    ):
        tasks = list(itertools.islice(DuelBucketTaskset(config).load(), 100))
    assert len({t.data.id for t in tasks}) == 100
    assert {t.data.problem_uuid for t in tasks} == {"same"}
    assert {t.data.difficulty_bucket for t in tasks} == set(BUCKETS)
    assert all(isinstance(t, DuelRLTask) and t.data.prompt == row["prompt"] for t in tasks)
    assert tasks[0].config.duel_rl.roles == ["proposer", "adversary", "proposer"]
    assert config.weights == (0.2, 0.3, 0.2, 0.2, 0.1)


@pytest.mark.parametrize(
    "adversary,plugin,algo", [(0, "nemotron_buckets", "grpo"), (1, "nemotron_duel_buckets", "duel_rl")]
)
def test_bucket_preset_keeps_explicit_no_duel_fallback(adversary, plugin, algo):
    raw = bucket_candidate(
        "/m",
        "/d",
        "/j",
        "/o",
        membership="/members",
        membership_sha256="hash",
        seed=42,
        qwen_url="http://q/v1",
        settings=DuelRLSettings(adversary_turns=adversary),
    )
    orch = raw["orchestrator"]
    assert orch["train"]["env"][0]["algo"]["type"] == algo
    taskset = orch["train"]["env"][0]["env"]["taskset"]
    assert taskset["id"] == plugin
    assert taskset["weights"] == [0.2, 0.3, 0.2, 0.2, 0.1]
    assert taskset["task"]["sol_api_failure_zero"]


@pytest.mark.parametrize(
    "qscore,sscore,sstatus,has_adversary,empty_critic",
    [
        (1, 0, "resolved", True, False),
        (0, 1, "resolved", True, False),
        (1, 0, "transport_exhausted", True, False),
        (1, 1, "resolved", False, False),
        (0, 0, "resolved", True, True),
    ],
)
def test_role_wins_exclude_api_zero_and_absent_adversary(qscore, sscore, sstatus, has_adversary, empty_critic):
    data = DuelRLData(idx=0, problem="p", problem_uuid="id", prompt="p", difficulty_bucket="1-4/16")
    task = DuelRLTask(data, DuelRLTaskConfig(duel_rl=DuelRLSettings(protocol="proposer_adversary_duel")))
    trace = vf.Trace(
        task=vf.TraceTask(type="DuelRLTask", data=data), agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True)
    )
    trace.info["prime_rl_duel_rl"] = {"version": 1}
    roles = ["proposer", "adversary"] if has_adversary else ["proposer"]
    trace.info["duel_rl_transcript"] = [
        dict(
            role=role,
            prompt_ids=[1],
            output_ids=[2],
            visible_ids=[] if empty_critic and role == "adversary" else [2],
            node=i,
        )
        for i, role in enumerate(roles)
    ]
    q = SimpleNamespace(judge=AsyncMock(return_value=dict(score=qscore, status="resolved", samples=1)))
    s = SimpleNamespace(judge=AsyncMock(return_value=dict(score=sscore, status=sstatus, samples=1)))
    with (
        patch("nemotron_duel_rl.taskset.validate_judged_turns"),
        patch("nemotron_duel_rl.taskset.judges", return_value=(None, q, s)),
        patch("nemotron_duel_rl.protocol.NemotronProposerAdversaryDuel.transcript", return_value="visible"),
        patch("nemotron_duel_rl.capacity.judge_input_sizes", return_value={"qwen": 5, "sol": 5}),
    ):
        assert asyncio.run(task.duel_rl_reward(trace)) == qscore
    assert trace.metrics["duel_rl_qwen_proposer_win"] == qscore
    assert trace.metrics["duel_rl_qwen_adversary_win"] == (1 - qscore if has_adversary else None)
    assert trace.metrics["duel_rl_sol_proposer_win"] == (sscore if sstatus == "resolved" else None)
    assert trace.metrics["duel_rl_sol_adversary_win"] == (
        1 - sscore if has_adversary and sstatus == "resolved" else None
    )
    assert trace.metrics["duel_rl_sol_verdict_valid"] == float(sstatus == "resolved")
    assert trace.metrics["duel_rl_empty_visible_turns"] == int(empty_critic)
    assert trace.metrics["duel_rl_adversary_visible_turns"] == int(has_adversary and not empty_critic)
    assert trace.info["difficulty_bucket"] == "1-4/16"
    assert q.judge.call_args.args[1:] == s.judge.call_args.args[1:]


def test_dual_judges_honor_replica_and_failure_configuration(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    judges.cache_clear()
    config = DuelRLTaskConfig(qwen_urls=["http://a/v1", "http://b/v1"], sol_concurrency=7, sol_api_failure_zero=True)
    with (
        patch("transformers.AutoTokenizer.from_pretrained"),
        patch("nemotron_duel_rl.taskset.ReplicaClient") as replicas,
        patch("nemotron_duel_rl.taskset.Judge") as factory,
    ):
        judges(config.model_dump_json())
    replicas.assert_called_once_with(["http://a/v1", "http://b/v1"])
    assert factory.call_args_list[1].kwargs["concurrency"] == 7
    assert factory.call_args_list[1].kwargs["api_failure_zero"] is True
    judges.cache_clear()


def fresh_children(**options):
    return bucket_candidate(
        "/m",
        "/d",
        "/j",
        "/o",
        membership="/members",
        membership_sha256="hash",
        seed=42,
        qwen_url="http://q/v1",
        **options,
    )


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, {"sol_mode": "batch_only", "sol_model": "fixture-judge"}),
        ({"sol_model": "fixture-judge"}, {"sol_mode": "batch_only", "sol_model": "fixture-judge"}),
        # Explicit legacy modes keep their original delivery and fixture-judge model.
        ({"sol_mode": "batch"}, {"sol_mode": "batch"}),
        ({"sol_mode": "sync"}, {"sol_mode": "sync"}),
        ({"sol_mode": "off"}, {"sol_mode": "off"}),
    ],
)
def test_fresh_duel_children_select_the_sol_evaluator(options, expected):
    from prime_rl.configs.rl import RLConfig

    raw = fresh_children(**options)
    written = raw["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]
    assert {k: written[k] for k in ("sol_mode", "sol_model") if k in written} == expected
    task = RLConfig.model_validate(raw).orchestrator.train.env[0].env.taskset.task
    assert task.sol_mode == expected["sol_mode"]
    assert task.sol_model == (None if task.sol_mode == "off" else "fixture-judge")
    assert ("sol_model" in task.model_dump(mode="json")) == (task.sol_mode != "off")


def test_disabled_evaluators_for_duel_and_standard_runs():
    with pytest.raises(ValueError, match="cannot select a model"):
        fresh_children(sol_mode="off", sol_model="fixture-judge")
    with pytest.raises(ValueError, match="cannot select a model"):
        DuelRLTaskConfig(sol_mode="off", sol_model="fixture-judge")
    standard = DuelRLSettings(adversary_turns=0)
    disabled = fresh_children(settings=standard, sol_mode="off")
    assert disabled["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["sol_mode"] == "off"
    task = fresh_children(settings=standard)["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]
    assert "sol_mode" not in task and "sol_model" not in task  # Standard 1-0 keeps its default observer.


def test_saved_children_keep_their_observer_and_disabled_builds_no_sol(monkeypatch):
    from nemotron_rl.judges import Judge
    from nemotron_rl.sol_batch import SolBatchJudge

    # A historical Batch child: no sol_model, so fixture-judge and the legacy expiry route.
    saved = DuelRLTaskConfig.model_validate({"journal_dir": "/j", "sol_mode": "batch"})
    assert saved.sol_model == saved.model_dump(mode="json")["sol_model"] == "fixture-judge"
    fresh = DuelRLTaskConfig(journal_dir="/j", sol_mode="batch_only", sol_model="fixture-judge")
    judges.cache_clear()
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    with (
        patch("transformers.AutoTokenizer.from_pretrained"),
        patch("nemotron_duel_rl.taskset.ReplicaClient"),
        patch("nemotron_duel_rl.taskset.AsyncOpenAI") as openai,
    ):
        _, _, old = judges(saved.model_dump_json())
        _, _, sync = judges(DuelRLTaskConfig().model_dump_json())
        assert openai.call_count == 2
        # The CPU worker owns the credential: fresh Batch-only and disabled trainers never read it.
        monkeypatch.delenv("OPENAI_API_KEY")
        _, _, new = judges(fresh.model_dump_json())
        _, qwen, off = judges(DuelRLTaskConfig(sol_mode="off").model_dump_json())
        assert openai.call_count == 2
    judges.cache_clear()
    assert off is None and qwen is not None
    assert type(old) is SolBatchJudge and (old.model, old.batch_only) == ("fixture-judge", False)
    assert type(new) is SolBatchJudge and (new.model, new.batch_only) == ("fixture-judge", True)
    assert type(sync) is Judge and sync.model == "fixture-judge"


def test_fresh_batch_ticket_reaches_worker_batch_only_without_cache_writes(tmp_path, monkeypatch):
    import json
    import time

    from nemotron_rl.sol_batch_worker import Worker

    from prime_rl.configs.rl import RLConfig

    # The real default fresh child, exactly as launched: no Sol options passed.
    raw = bucket_candidate(
        "/m",
        "/d",
        str(tmp_path),
        "/o",
        membership="/members",
        membership_sha256="hash",
        seed=42,
        qwen_url="http://q/v1",
    )
    config = RLConfig.model_validate(raw).orchestrator.train.env[0].env.taskset.task
    assert isinstance(config, DuelRLTaskConfig)
    assert (config.sol_mode, config.sol_model, config.sol_api_failure_zero) == ("batch_only", "fixture-judge", True)
    judges.cache_clear()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # No producer-side Sol network access.
    with patch("transformers.AutoTokenizer.from_pretrained"), patch("nemotron_duel_rl.taskset.ReplicaClient"):
        _, _, sol = judges(config.model_dump_json())
    judges.cache_clear()
    transcript = json.dumps({"original_submission": "proof", "debate": []})
    key, directory, ticket = sol._ticket("episode", "problem", transcript)
    sol._capture(directory, ticket, {"id": "episode"})
    assert asyncio.run(sol.judge("episode", "problem", transcript))["status"] == "pending"
    assert ticket["batch_only"] is True and ticket["request"]["model"] == "fixture-judge"
    assert (ticket["verdict_format"], ticket["api_failure_zero"]) == ("json", True)
    assert ticket["request"]["prompt_cache_options"] == {"mode": "explicit"}  # No write breakpoints.
    # The existing terminal worker accepts it; no API call is needed to build the Batch file.
    worker = Worker(tmp_path, client=None, flush_seconds=0)
    worker.tick()
    (folder,) = (tmp_path / "sol-batch/batches").iterdir()
    assert json.loads((folder / "input.jsonl").read_text())["body"] == ticket["request"]
    # The whole Batch expired before this member ran: no output/error row, zero completed.
    expired = SimpleNamespace(
        status="expired", output_file_id=None, error_file_id=None, request_counts=SimpleNamespace(completed=0)
    )
    worker.finish(folder, expired)
    assert json.loads((folder / "finished.json").read_text()) == {"status": "expired"}
    assert (folder / "input.jsonl").exists()  # Raw Batch archive retained.
    # Unexecuted: no online marker, no fabricated zero, no consumed inference attempt.
    assert not (directory / "fast-api.json").exists()
    assert not (directory / "result.json").exists()
    assert not (directory / "batch-attempts").exists()
    assert asyncio.run(sol.judge("episode", "problem", transcript))["status"] == "pending"
    # Requeued through the Batch retry path with backoff; the ticket stays pending.
    retry = tmp_path / "sol-batch/retry" / f"{key}.json"
    assert json.loads(retry.read_text())["after"] > time.time()
    assert (tmp_path / "sol-batch/pending" / f"{key}.json").exists()
    worker.tick()  # Backoff respected: no immediate resubmission.
    assert len(list((tmp_path / "sol-batch/batches").iterdir())) == 1
    retry.write_text(json.dumps({"after": 0}))
    worker.tick()  # After backoff the same ticket is dispatched in a fresh Batch.
    (again,) = [f for f in (tmp_path / "sol-batch/batches").iterdir() if f != folder]
    assert json.loads((again / "members.json").read_text())["keys"] == [key]
