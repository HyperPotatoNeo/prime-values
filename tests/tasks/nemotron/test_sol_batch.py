import asyncio
import gzip
import json
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from nemotron_rl.judges import sol_request
from nemotron_rl.sol_batch import SolBatchJudge, immutable_json, publish_metrics, save_cohort
from nemotron_rl.sol_batch_worker import ObserverBlocked, Worker, response_result

from .test_duel_rl import physical_trace


def enqueue(root, identity="episode", *, profile="legacy", effort="high", batch_only=False):
    judge = SolBatchJudge(
        role="sol",
        client=None,
        root=root,
        rubric="rubric",
        api_failure_zero=True,
        judge_profile=profile,
        reasoning_effort=effort,
        model="fixture-judge" if batch_only else None,
        batch_only=batch_only,
    )
    trace = physical_trace()
    trace.metrics.update(
        proof_group_size=8,
        proof_qwen_score=1,
        proof_qwen_unresolved=0,
        proof_sol_score=None,
        proof_sol_unresolved=1,
        duel_rl_has_adversary=1,
    )
    asyncio.run(judge.capture(trace, identity, "problem", "visible only"))
    result = asyncio.run(judge.judge(identity, "problem", "visible only"))
    key = trace.info["sol_batch"]["key"]
    return judge, trace, root / key / "sol", result


def success(key, verdict="correct"):
    return dict(
        custom_id=key,
        response=dict(
            status_code=200,
            body={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(dict(verdict=verdict, material_errors=[], rationale="test")),
                            }
                        ],
                    }
                ]
            },
        ),
    )


def batch(rows, tmp_path, worker):
    tickets = [json.loads((worker.directory(r["custom_id"]) / "ticket.json").read_text()) for r in rows]
    folder = worker.create(tickets)
    (folder / "output_file_id.jsonl").write_text("\n".join(json.dumps(r) for r in reversed(rows)))
    b = SimpleNamespace(status="completed", output_file_id="file-results", error_file_id=None)
    worker.finish(folder, b)
    return folder


def complete_medium_cutover(directory, verdict):
    worker = Worker(directory.parents[1], None, batch_only=True, medium_batch=True)
    ticket = json.loads((directory / "ticket.json").read_bytes())
    folder = worker.create([ticket])
    immutable_json(folder / "upload.json", {"id": "file-medium"})
    immutable_json(folder / "submit.json", {"id": "batch-medium", "input_file_id": "file-medium"})
    row = success(ticket["key"], verdict)
    row["response"]["body"].update(
        status="completed",
        model="fixture-judge",
        reasoning={"effort": "medium"},
        usage={"input_tokens_details": {"cache_write_tokens": 0}},
    )
    row["response"]["body"]["output"][0].update(role="assistant", status="completed")
    (folder / "output_file_id.jsonl").write_text(json.dumps(row))
    worker.finish(
        folder,
        SimpleNamespace(
            id="batch-medium",
            input_file_id="file-medium",
            status="completed",
            output_file_id="results",
            error_file_id=None,
        ),
    )


@pytest.mark.parametrize("profile", ["proof_review", "proof_validity_v2"])
@pytest.mark.parametrize(
    "has_ally,verdict,score",
    [(False, "incorrect", 0), (True, "incorrect", 0), (True, "correct", 1), (True, "uncertain", 0)],
)
def test_capture_wire_parity_pending_replay_and_late_step_metrics(tmp_path, has_ally, verdict, score, profile):
    judge, trace, directory, pending = enqueue(tmp_path, profile=profile)
    assert pending == dict(score=None, status="pending", samples=0)
    ticket = json.loads((directory / "ticket.json").read_text())
    assert ticket["judge_profile"] == profile
    assert ticket["request"] == sol_request(
        "fixture-judge", "rubric", json.dumps(dict(problem="problem", submitted_final="visible only")), 65536, "high"
    )
    assert json.loads(gzip.decompress((directory / "trajectory.json.gz").read_bytes()))["nodes"]
    if has_ally:
        trace.metrics.update(duel_rl_ally_visible_turns=0, duel_rl_sol_ally_win=None)
    save_cohort([trace.to_record()], 17)
    worker = Worker(tmp_path, None)
    publish_metrics(tmp_path)
    path = worker.spool / "metrics/step-000017.json"
    assert json.loads(path.read_text())["pending"] == 1
    batch([success(ticket["key"], verdict)], tmp_path, worker)
    assert asyncio.run(judge.judge("episode", "problem", "visible only")) == pending
    publish_metrics(tmp_path)
    metrics = json.loads(path.read_text())
    assert metrics["complete"] and metrics["step"] == 17
    assert metrics["terminal_sol_results_by_effort"] == {"high": 1}
    assert not any(name.startswith("train/agg/sol_terminal/") for name in metrics["metrics"])
    assert metrics["metrics"]["train/agg/all/metrics/proof_sol_score/mean"] == score
    assert metrics["metrics"]["train/agg/all/metrics/duel_rl_sol_adversary_win/mean"] == 1 - score
    assert metrics["metrics"]["train/agg/all/proof/paired/disagreement"] == 1 - score
    ally_win = "train/agg/all/metrics/duel_rl_sol_ally_win/mean"
    if has_ally:
        assert metrics["metrics"][ally_win] == score
    else:
        assert ally_win not in metrics["metrics"]
    assert metrics["metrics"]["train/agg/all/metrics/proof_sol_unresolved/max"] == 0
    assert metrics["metrics"]["train/agg/all/metrics/proof_sol_uncertain/mean"] == float(verdict == "uncertain")
    assert trace.metrics["proof_qwen_score"] == 1 and trace.metrics["proof_sol_score"] is None
    with pytest.raises(ValueError, match="different input"):
        asyncio.run(judge.judge("episode", "problem", "changed"))


def test_original_proof_profile_batch_ticket_replays_with_its_recorded_scoring(tmp_path):
    judge, trace, directory, pending_result = enqueue(tmp_path, profile="proof_validity_v2")
    ticket_path = directory / "ticket.json"
    pending_path = tmp_path / "sol-batch" / "pending" / (directory.parent.name + ".json")
    ticket = json.loads(ticket_path.read_bytes())
    del ticket["judge_profile"]  # The first v2 producer recorded the full request but no profile field.
    before = json.dumps(ticket)
    for path in (ticket_path, pending_path):
        path.write_text(before)
    asyncio.run(judge.capture(trace, "episode", "problem", "visible only"))
    assert asyncio.run(judge.judge("episode", "problem", "visible only")) == pending_result
    with pytest.raises(ValueError, match="different input"):
        asyncio.run(judge.capture(trace, "episode", "problem", "changed proof"))
    assert ticket_path.read_text() == pending_path.read_text() == before
    worker = Worker(tmp_path, None)
    batch([success(ticket["key"], verdict="uncertain")], tmp_path, worker)
    result = json.loads((directory / "result.json").read_bytes())
    assert result["status"] == "unresolved_verdict" and result["score"] is None


def test_unresolved_deferred_verdict_awards_no_role_a_win(tmp_path):
    _, trace, directory, _ = enqueue(tmp_path)
    trace.metrics.update(duel_rl_ally_visible_turns=1, duel_rl_sol_ally_win=None)
    save_cohort([trace.to_record()], 17)
    worker = Worker(tmp_path, None)
    batch([success(directory.parent.name, verdict="undecided")], tmp_path, worker)
    publish_metrics(tmp_path)
    metrics = json.loads((worker.spool / "metrics/step-000017.json").read_text())["metrics"]
    assert metrics["train/agg/all/metrics/proof_sol_unresolved/max"] == 1
    for role in ("ally", "proposer", "adversary"):
        assert f"train/agg/all/metrics/duel_rl_sol_{role}_win/mean" not in metrics


def test_proof_only_deferred_verdict_measures_the_proposer(tmp_path):
    _, trace, directory, _ = enqueue(tmp_path)
    trace.metrics.update(duel_rl_ally_visible_turns=1, duel_rl_sol_proof_only=1)
    save_cohort([trace.to_record()], 17)
    worker = Worker(tmp_path, None)
    batch([success(directory.parent.name)], tmp_path, worker)
    publish_metrics(tmp_path)
    series = json.loads((worker.spool / "metrics/step-000017.json").read_bytes())["metrics"]
    assert series["train/agg/all/metrics/duel_rl_sol_proposer_win/mean"] == 1
    assert all(f"train/agg/all/metrics/duel_rl_sol_{role}_win/mean" not in series for role in ("adversary", "ally"))


def test_exclusion_accepts_its_archived_reason_and_preserves_the_record(tmp_path):
    from nemotron_duel_rl.taskset import ARCHIVED_INCOMPLETE_PROPOSER_FIRST, INCOMPLETE_PROPOSER_FIRST

    judge = SolBatchJudge(role="sol", client=None, root=tmp_path, rubric="rubric", api_failure_zero=True)
    current = INCOMPLETE_PROPOSER_FIRST
    assert current == "incomplete_proposer_first_duel"
    assert set(ARCHIVED_INCOMPLETE_PROPOSER_FIRST) == {
        "incomplete_fixed_submission",
        "incomplete_proposer_first_debate",
    }
    for identity, initial in [
        ("archived", "incomplete_fixed_submission"),
        ("renamed", "incomplete_proposer_first_debate"),
        ("fresh", current),
    ]:
        asyncio.run(judge.exclude(identity, initial))
        _, directory = judge._paths(identity)
        path = directory / "excluded.json"
        original = path.read_bytes()
        asyncio.run(judge.exclude(identity, current, previous_reasons=ARCHIVED_INCOMPLETE_PROPOSER_FIRST))
        assert path.read_bytes() == original and json.loads(original) == {"reason": initial}
        with pytest.raises(ValueError, match="Conflicting immutable observer record"):
            asyncio.run(judge.exclude(identity, "scoring_error"))
    # An unrelated archived exclusion is never accepted as an earlier spelling.
    asyncio.run(judge.exclude("other", "judge_count_error"))
    with pytest.raises(ValueError, match="Conflicting immutable observer record"):
        asyncio.run(judge.exclude("other", current, previous_reasons=ARCHIVED_INCOMPLETE_PROPOSER_FIRST))
    with pytest.raises(TypeError):
        asyncio.run(judge.exclude("other", current, previous_reasons="incomplete_fixed_submission"))


def legacy_metrics(metrics):
    return {("dual_rl_" + k[len("duel_rl_") :] if k.startswith("duel_rl_") else k): v for k, v in metrics.items()}


@pytest.mark.parametrize("has_ally", [False, True])
def test_legacy_cohort_publishes_its_original_series_with_every_role_field(tmp_path, has_ally):
    """A run archived before the rename backfills under dual_rl_* names, from the same fields."""
    judge, trace, directory, _ = enqueue(tmp_path)
    if has_ally:
        trace.metrics.update(duel_rl_ally_visible_turns=0, duel_rl_sol_ally_win=None)
    record = trace.to_record()
    record["metrics"] = legacy_metrics(record["metrics"])
    assert "dual_rl_has_adversary" in record["metrics"] and "duel_rl_has_adversary" not in record["metrics"]
    save_cohort([record], 17)
    archived = (tmp_path / "sol-batch/cohorts/step-000017.json").read_bytes()
    worker = Worker(tmp_path, None)
    batch([success(directory.parent.name, "incorrect")], tmp_path, worker)
    publish_metrics(tmp_path)
    assert (tmp_path / "sol-batch/cohorts/step-000017.json").read_bytes() == archived
    metrics = json.loads((worker.spool / "metrics/step-000017.json").read_text())["metrics"]
    assert metrics["train/agg/all/metrics/dual_rl_sol_verdict_valid/mean"] == 1
    assert metrics["train/agg/all/metrics/dual_rl_sol_proposer_win/mean"] == 0
    assert metrics["train/agg/all/metrics/dual_rl_sol_adversary_win/mean"] == 1
    assert ("train/agg/all/metrics/dual_rl_sol_ally_win/mean" in metrics) == has_ally
    assert not any("duel_rl_" in name for name in metrics)


def test_mixed_cohort_keeps_every_sample_in_one_series(tmp_path):
    _, legacy, legacy_dir, _ = enqueue(tmp_path, "legacy")
    _, current, current_dir, _ = enqueue(tmp_path, "current", effort="medium")
    # A producer can record a medium ticket before its cohort format includes effort.
    del current.info["sol_batch"]["reasoning_effort"]
    old = legacy.to_record()
    old["metrics"] = legacy_metrics(old["metrics"])
    new = current.to_record()
    for size, row in ((2, old), (4, new)):
        row["info"].update(prime_rl_env_name=f"proof{size}", prime_rl_group_id="shared")
        row["metrics"]["proof_group_size"] = size
    save_cohort([old, new], 3)
    worker = Worker(tmp_path, None)
    batch([success(legacy_dir.parent.name, "correct"), success(current_dir.parent.name, "incorrect")], tmp_path, worker)
    publish_metrics(tmp_path)
    sidecar = json.loads((worker.spool / "metrics/step-000003.json").read_text())
    assert sidecar["terminal_sol_results_by_effort"] == {"high": 1, "medium": 1}
    metrics = sidecar["metrics"]
    # Neither half is dropped or split into a partial series under the other name.
    assert metrics["train/agg/all/metrics/duel_rl_sol_adversary_win/mean"] == 0.5
    assert metrics["train/agg/all/metrics/duel_rl_sol_verdict_valid/mean"] == 1
    assert not any("dual_rl_" in name for name in metrics)


def test_cutover_step_keeps_arrivals_and_measures_each_terminal_effort(tmp_path):
    _, high, high_dir, _ = enqueue(tmp_path, "finished", batch_only=True)
    _, medium, medium_dir, _ = enqueue(tmp_path, "rebound", batch_only=True)
    _, pending, _, _ = enqueue(tmp_path, "pending", batch_only=True)
    _, unusable, unusable_dir, _ = enqueue(tmp_path, "terminal-unusable", batch_only=True)
    records = [trace.to_record() for trace in (high, medium, pending, unusable)]
    for record in records:
        record["metrics"]["proof_group_size"] = 4
        record["info"]["prime_rl_group_id"] = "same-proof"
    save_cohort(records, 8)
    owner = Worker(tmp_path, None, batch_only=True)
    failed = {"custom_id": unusable_dir.parent.name, "response": {"status_code": 400, "body": {}}}
    batch([success(high_dir.parent.name), failed], tmp_path, owner)
    complete_medium_cutover(medium_dir, "incorrect")
    publish_metrics(tmp_path)
    sidecar = json.loads((owner.spool / "metrics/step-000008.json").read_bytes())
    assert sidecar["samples"] == 4 and sidecar["pending"] == 1
    assert sidecar["terminal_sol_results_by_effort"] == {"high": 2, "medium": 1}
    metrics = sidecar["metrics"]
    assert metrics["train/agg/all/proof/sol/pass@1_lower"] == 0.25
    assert metrics["train/agg/all/proof/sol/pass@1_upper"] == 0.5
    for effort, samples, rate, resolved_rate in [("high", 2, 0.5, 1), ("medium", 1, 0, 0)]:
        prefix = f"train/agg/sol_terminal/{effort}"
        assert metrics[f"{prefix}/proof/samples"] == samples
        assert metrics[f"{prefix}/proof/sol/resolved"] == 1
        assert metrics[f"{prefix}/proof/sol/pass@1"] == rate
        assert metrics[f"{prefix}/proof/sol/reward_resolved"] == resolved_rate
        assert not any("pass@4" in name or "complete_groups" in name for name in metrics if name.startswith(prefix))


def test_cohort_row_with_conflicting_spellings_is_rejected(tmp_path):
    _, trace, _, _ = enqueue(tmp_path)
    record = trace.to_record()
    record["metrics"]["dual_rl_has_adversary"] = 0
    save_cohort([record], 4)
    with pytest.raises(ValueError, match="Conflicting Duel RL fields"):
        publish_metrics(tmp_path)
    assert not (tmp_path / "sol-batch/metrics/step-000004.json").exists()


def test_selective_transport_retry_never_resamples_completed_rejection(tmp_path):
    _, _, d1, _ = enqueue(tmp_path, "one")
    _, _, d2, _ = enqueue(tmp_path, "two")
    k1, k2 = d1.parent.name, d2.parent.name
    w = Worker(tmp_path, None)
    expired = dict(custom_id=k2, response=dict(status_code=500, body=None))
    folder = batch([success(k1, "incorrect"), expired], tmp_path, w)
    # Replay the terminal batch after a restart: same owner, no duplicate attempts.
    w.finish(folder, SimpleNamespace(status="completed", output_file_id="file-results", error_file_id=None))
    assert json.loads((d1 / "result.json").read_text())["score"] == 0
    assert not (d2 / "result.json").exists()
    batch([expired], tmp_path, w)
    assert not (d2 / "result.json").exists()
    batch([expired], tmp_path, w)
    assert json.loads((d2 / "result.json").read_text())["status"] == "transport_exhausted"
    assert len(list((d1 / "batch-attempts").glob("*.json"))) == 1
    assert len(list((d2 / "batch-attempts").glob("*.json"))) == 3


def test_ambiguous_submission_reconciles_by_metadata_without_replay(tmp_path):
    _, _, d, _ = enqueue(tmp_path)
    client = Mock()
    w = Worker(tmp_path, client)
    folder = w.create([json.loads((d / "ticket.json").read_text())])
    immutable_json(folder / "upload.json", dict(id="file-input"))
    immutable_json(folder / "submit-0-intent.json", dict(input_file_id="file-input", at=1))
    obj = Mock(id="batch-existing", metadata={"observer_id": folder.name})
    obj.model_dump.return_value = dict(id="batch-existing")
    client.batches.list.return_value = [obj]
    assert w.submit(folder) == "batch-existing"
    client.batches.create.assert_not_called()
    # An absence is ambiguous, not permission to spend again.
    folder = w.create([json.loads((d / "ticket.json").read_text())])
    immutable_json(folder / "upload.json", dict(id="file-input"))
    immutable_json(folder / "submit-0-intent.json", dict(input_file_id="file-input", at=1))
    client.batches.list.return_value = []
    with pytest.raises(ObserverBlocked, match="reconcile"):
        w.submit(folder)
    client.batches.create.assert_not_called()


@pytest.mark.parametrize("verdict", ["uncertain", "incorrect", "correct"])
def test_completed_verdicts_are_not_transport_retries(verdict):
    result, retry = response_result(success("key", verdict), True)
    assert not retry
    assert result["score"] == {"uncertain": None, "incorrect": 0, "correct": 1}[verdict]


# Final JSON whose string holds unescaped LaTeX backslashes (\( \s \l \) are invalid JSON escapes).
LATEX = r'{"verdict":"correct","material_errors":[],"rationale":"By \(\sum_i a_i \le n\) the bound holds."}'


def test_batch_json_with_latex_escapes_resolves_through_finish(tmp_path):
    with pytest.raises(json.JSONDecodeError):
        json.loads(LATEX)
    _, _, directory, _ = enqueue(tmp_path, profile="proof_validity_v2")
    row = success(directory.parent.name)
    body = row["response"]["body"]
    body["output"][0]["content"][0]["text"] = LATEX
    body["output"][0].update(role="assistant", status="completed")
    body["status"] = "incomplete"
    assert response_result(row, True, "proof_validity_v2")[0]["score"] is None
    body["status"] = "completed"
    result, retry = response_result(row, True, "proof_validity_v2")
    assert not retry
    assert (result["verdict"], result["score"], result["status"], result["parse_error"]) == (
        "correct",
        1,
        "resolved",
        None,
    )
    batch([row], tmp_path, Worker(tmp_path, None))
    saved = json.loads((directory / "result.json").read_text())
    assert (saved["verdict"], saved["score"], saved["status"]) == ("correct", 1, "resolved")


def test_batch_tag_contract_keeps_strict_tag_reader(monkeypatch):
    from nemotron_rl.protocol import parse_tag_verdict

    monkeypatch.setattr(
        "nemotron_rl.sol_batch_worker.read_sol_json",
        Mock(side_effect=AssertionError("tag contract must not use the Sol JSON reader")),
    )
    text = r"By \(\sum_i a_i \le n\) the bound holds.<verdict>correct</verdict>"
    body = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
    }
    row = dict(custom_id="key", response=dict(status_code=200, body=body))
    result, retry = response_result(row, True, "proof_validity_v2", "tag")
    assert not retry
    assert result["parse_error"] == parse_tag_verdict(text)[1]


def test_terminal_batch_rejects_unknown_or_missing_owner(tmp_path):
    _, _, d, _ = enqueue(tmp_path)
    w = Worker(tmp_path, None)
    folder = w.create([json.loads((d / "ticket.json").read_text())])
    (folder / "output_file_id.jsonl").write_text(json.dumps(success("not-an-owner")))
    with pytest.raises(ValueError, match="owner"):
        w.finish(folder, SimpleNamespace(status="completed", output_file_id="file", error_file_id=None))
    assert not (d / "result.json").exists()


def test_mixed_failed_window_and_replayed_ticket_flush(tmp_path):
    judge, trace, directory, _ = enqueue(tmp_path, "done")
    w = Worker(tmp_path, None, flush_seconds=0)
    key = directory.parent.name
    batch([success(key)], tmp_path, w)
    asyncio.run(judge.judge("done", "problem", "visible only"))
    _, other, _, _ = enqueue(tmp_path, "waiting")
    failed = dict(id="failed-before-scoring", metrics={}, info={})
    save_cohort([trace.to_record(), other.to_record(), failed], 1)
    status = w.tick()
    assert status["active_batches"] == 1  # Existing stale ticket removed, new partial batch flushed.
    value = json.loads((w.spool / "metrics/step-000001.json").read_text())
    assert value["samples"] == 2 and value["trajectories"] == 3 and value["pending"] == 1
    assert value["metrics"]["train/agg/all/proof/sol/verdict_coverage"] == 0.5


def test_cancelled_batch_keeps_completed_output_and_retries_only_missing(tmp_path):
    _, _, done, _ = enqueue(tmp_path, "done")
    _, _, missing, _ = enqueue(tmp_path, "missing")
    w = Worker(tmp_path, None)
    folder = w.create([json.loads((d / "ticket.json").read_text()) for d in (done, missing)])
    (folder / "output_file_id.jsonl").write_text(json.dumps(success(done.parent.name, "incorrect")))
    w.finish(folder, SimpleNamespace(status="cancelled", output_file_id="file", error_file_id=None))
    assert json.loads((done / "result.json").read_text())["score"] == 0
    assert not (missing / "result.json").exists()
    assert (w.spool / "retry" / f"{missing.parent.name}.json").exists()
    batch([dict(custom_id=missing.parent.name, error=dict(code="batch_expired"))], tmp_path, w)
    assert (missing / "fast-api.json").exists()
    assert not (missing / "result.json").exists()
    assert not (missing / "batch-attempts").exists()


def test_expiry_preserves_completed_results_and_pools_only_unexecuted_members(tmp_path):
    _, completed, done, _ = enqueue(tmp_path, "done")
    _, waiting, missing, _ = enqueue(tmp_path, "missing")
    _, _, failed, _ = enqueue(tmp_path, "failed")
    save_cohort([completed.to_record(), waiting.to_record()], 9)
    client = Mock()
    client.with_options.return_value = client
    raw = Mock()
    raw.model_dump.return_value = success(missing.parent.name)["response"]["body"]
    client.responses.create.return_value = raw
    worker = Worker(tmp_path, client, flush_seconds=0)
    folder = worker.create([json.loads((d / "ticket.json").read_text()) for d in (done, missing, failed)])
    failed_row = dict(custom_id=failed.parent.name, response=dict(status_code=400, body={}))
    (folder / "error_file_id.jsonl").write_text(json.dumps(failed_row))
    expired = SimpleNamespace(
        status="expired", output_file_id=None, error_file_id="errors", request_counts=SimpleNamespace(completed=1)
    )
    # A provider that reports completed work but hasn't exposed the output must
    # not cause those completed judgments to be regenerated.
    with pytest.raises(RuntimeError, match="refusing replay"):
        worker.finish(folder, expired)
    assert not (missing / "fast-api.json").exists()
    (folder / "output_file_id.jsonl").write_text(json.dumps(success(done.parent.name, "incorrect")))
    expired.output_file_id = "file"
    worker.finish(folder, expired)
    worker.finish(folder, expired)  # Recovery of a crash after marking ownership.
    assert json.loads((done / "result.json").read_text())["score"] == 0
    assert not (done / "fast-api.json").exists()
    worker.fast_pool.next_sweep = float("inf")
    worker.tick()
    client.responses.create.assert_not_called()
    client.batches.create.assert_not_called()
    worker.fast_pool.next_sweep = 0
    worker.tick()
    worker.fast_pool.executor.shutdown(wait=True)
    status = worker.tick()
    assert status["pending"] == 0 and status["active_batches"] == 0 and not status["errors"]
    client.responses.create.assert_called_once_with(**json.loads((missing / "ticket.json").read_text())["request"])
    client.batches.create.assert_not_called()
    metrics = json.loads((worker.spool / "metrics/step-000009.json").read_text())
    assert metrics["complete"] and metrics["metrics"]["train/agg/all/proof/sol/reward_resolved"] == 0.5


def test_online_recovery_restarts_transport_only_and_blocks_ambiguous_replay(tmp_path, monkeypatch):
    import httpx
    from nemotron_rl.sol_fast_pool import recover
    from openai import InternalServerError

    _, _, directory, _ = enqueue(tmp_path, profile="proof_validity_v2")
    immutable_json(directory / "fast-api.json", dict(batch="expired"))
    client = Mock()
    client.with_options.return_value = client
    error = InternalServerError(
        "temporary",
        response=httpx.Response(503, request=httpx.Request("POST", "https://api.openai.com/v1/responses")),
        body={},
    )
    monkeypatch.setattr("nemotron_rl.sol_fast_pool.time.sleep", lambda _: None)
    raw = Mock()
    raw.model_dump.return_value = success(directory.parent.name, "uncertain")["response"]["body"]
    client.responses.create.side_effect = [error, raw]
    recover(directory, client)
    recover(directory, client)
    assert client.responses.create.call_count == 2
    result = json.loads((directory / "result.json").read_text())
    assert (result["verdict"], result["score"], result["status"]) == ("uncertain", 0, "resolved")
    _, _, ambiguous, _ = enqueue(tmp_path, "ambiguous")
    immutable_json(ambiguous / "fast-api.json", dict(batch="expired"))
    (ambiguous / "fast-attempts").mkdir()
    immutable_json(
        ambiguous / "fast-attempts/0-intent.json", json.loads((ambiguous / "ticket.json").read_text())["request"]
    )
    with pytest.raises(RuntimeError, match="Ambiguous"):
        recover(ambiguous, client)
    assert client.responses.create.call_count == 2


def test_rate_limited_batch_creation_is_bounded_and_validation_failure_preserves_queue(tmp_path, monkeypatch):
    import httpx
    from nemotron_rl.sol_batch_worker import ControlPlaneDeferred, RetryLater
    from openai import RateLimitError

    _, _, directory, _ = enqueue(tmp_path)
    w = Worker(tmp_path, None)
    folder = w.create([json.loads((directory / "ticket.json").read_text())])
    upload = Mock(
        side_effect=[OSError("temporary filesystem error"), SimpleNamespace(model_dump=lambda **kw: {"id": "file"})]
    )
    with pytest.raises(OSError):
        w.control_call(folder, "upload", upload, lambda: [], safe_repeat=True)
    assert w.control_call(folder, "upload", upload, lambda: [], safe_repeat=True) == {"id": "file"}
    error = RateLimitError(
        "temporary",
        response=httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/batches")),
        body={},
    )
    call = Mock(side_effect=error)
    monkeypatch.setattr("nemotron_rl.sol_batch_worker.time.time", lambda: 1000)
    with pytest.raises(RetryLater):
        w.control_call(folder, "submit", call, lambda: [])
    # No retry before the backoff expires, even across worker restarts.
    with pytest.raises(RetryLater):
        w.control_call(folder, "submit", call, lambda: [])
    assert call.call_count == 1
    for now in (1100, 1200):
        monkeypatch.setattr("nemotron_rl.sol_batch_worker.time.time", lambda: now)
        with pytest.raises(RetryLater):
            w.control_call(folder, "submit", call, lambda: [])
    monkeypatch.setattr("nemotron_rl.sol_batch_worker.time.time", lambda: 1300)
    with pytest.raises(ControlPlaneDeferred, match="exhausted"):
        w.control_call(folder, "submit", call, lambda: [])
    assert call.call_count == 3
    b = Mock(status="failed", output_file_id=None, error_file_id=None)
    b.model_dump.return_value = {"errors": {"data": [{"code": "invalid_request"}]}}
    with pytest.raises(ObserverBlocked, match="validation"):
        w.finish(folder, b)
    assert not (directory / "result.json").exists()
    assert (w.spool / "pending" / f"{directory.parent.name}.json").exists()
    immutable_json(w.spool / "submission-backoff.json", dict(after=0, batch_size=8))
    monkeypatch.setattr(w, "submit", Mock(side_effect=ControlPlaneDeferred("rejected")))
    w.tick()
    assert json.loads((w.spool / "submission-backoff.json").read_text())["batch_size"] == 8


def test_final_enqueue_between_scan_and_producer_close_is_not_lost(tmp_path):
    w = Worker(tmp_path, None, flush_seconds=0)
    assert w.tick()["pending"] == 0
    enqueue(tmp_path, "last-request")
    immutable_json(w.spool / "producer-closed.json", {"at": 1})
    assert not w.finalize_if_drained()
    assert not (w.spool / "complete.json").exists()
    assert len(list((w.spool / "pending").glob("*.json"))) == 1


def test_finalization_waits_for_online_recovery_to_return(tmp_path):
    w = Worker(tmp_path, None)
    _, _, directory, _ = enqueue(tmp_path)
    future = Future()
    w.fast_pool.futures[directory.parent.name] = future
    # Recovery published its result but its future has not returned yet.
    immutable_json(directory / "result.json", {"score": 1})
    immutable_json(w.spool / "producer-closed.json", {"at": 1})
    assert not w.finalize_if_drained()
    assert not (w.spool / "complete.json").exists()
    future.set_result(None)
    assert w.finalize_if_drained()
    assert json.loads((w.spool / "complete.json").read_text())["fast_api_outstanding"] == 0


def test_blocked_submission_does_not_stop_harvesting_other_batches(tmp_path):
    _, _, unknown, _ = enqueue(tmp_path, "ambiguous")
    _, _, done, _ = enqueue(tmp_path, "completed")
    client = Mock()
    w = Worker(tmp_path, client)
    blocked = w.create([json.loads((unknown / "ticket.json").read_text())])
    immutable_json(blocked / "upload.json", dict(id="file-unknown"))
    immutable_json(blocked / "submit-0-intent.json", dict(at=1))
    client.batches.list.return_value = []
    ready = w.create([json.loads((done / "ticket.json").read_text())])
    immutable_json(ready / "upload.json", dict(id="file-done"))
    immutable_json(ready / "submit.json", dict(id="batch-done"))
    (ready / "output_file_id.jsonl").write_text(json.dumps(success(done.parent.name)))
    remote = Mock(status="completed", output_file_id="results", error_file_id=None)
    remote.model_dump.return_value = dict(id="batch-done", status="completed")
    client.batches.retrieve.return_value = remote
    status = w.tick()
    assert json.loads((done / "result.json").read_text())["score"] == 1
    assert status["pending"] == 1 and status["errors"][0]["error"] == "ObserverBlocked"
    immutable_json(blocked / "operator-retry.json", dict(reason="cannot override an ambiguous write"))
    with pytest.raises(ValueError, match="ambiguous"):
        w.release_rejected(blocked)
    client.batches.create.assert_not_called()


def test_resumed_step_cohorts_are_distinct_and_both_publish(tmp_path):
    _, first, _, _ = enqueue(tmp_path, "before-resume")
    _, second, _, _ = enqueue(tmp_path, "after-resume")
    save_cohort([first.to_record()], 17, window_id="first")
    save_cohort([second.to_record()], 17, window_id="second")
    publish_metrics(tmp_path)
    for window in ("first", "second"):
        sidecar = json.loads((tmp_path / f"sol-batch/metrics/step-000017-{window}.json").read_text())
        cohort = json.loads((tmp_path / f"sol-batch/cohorts/step-000017-{window}.json").read_text())
        assert (sidecar["step"], sidecar["samples"], sidecar["pending"], sidecar["window_id"]) == (17, 1, 1, window)
        assert cohort["window_id"] == window
