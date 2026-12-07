"""Light regressions for the inference-only tag study on the durable Sol Batch observer."""

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
from nemotron_rl import rubrics, sol_batch
from nemotron_rl import sol_batch_worker as worker_module

KEY, OTHER = "a" * 64, "b" * 64
UNRESOLVED = dict(score=None, status="unresolved_verdict", samples=1)


class NoProvider:
    """Any provider call made by these tests is a failure, including online recovery."""

    def __getattr__(self, name):
        raise AssertionError(f"Unexpected provider call: {name}")


def response_row(text, *, status="completed", message_status="completed", usage=None, key=KEY):
    hidden = "<verdict>incorrect</verdict>"
    content = [dict(type="output_text", text=text)]
    body = dict(
        status=status,
        output=[
            dict(type="reasoning", summary=[dict(type="summary_text", text=hidden)]),
            dict(type="message", role="assistant", status=message_status, content=content),
        ],
        usage=usage or {},
    )
    return dict(custom_id=key, response=dict(status_code=200, body=body))


def tag_result(row):
    return worker_module.response_result(row, False, "proof_review", "tag")


def test_tag_verdict_reads_only_visible_completed_text():
    resolved = dict(verdict="uncertain", score=0, status="resolved", samples=1, parse_error=None)
    assert tag_result(response_row("Gap in step 2.\n<verdict>uncertain</verdict>\n")) == (resolved, False)
    assert tag_result(response_row("<verdict>correct</verdict>"))[0]["score"] == 1
    # The hidden reasoning item carries a tag of its own; it must never be read.
    for text in ("No tag.", "<verdict>correct</verdict><verdict>incorrect</verdict>", "<verdict>correct</verdict> x"):
        unresolved = dict(UNRESOLVED, parse_error="missing_or_ambiguous_terminal_verdict")
        assert tag_result(response_row(text)) == (unresolved, False)


@pytest.mark.parametrize(
    ("status", "message_status"), [("incomplete", "completed"), ("failed", "completed"), ("completed", "incomplete")]
)
def test_tag_verdict_from_unfinished_response_is_unresolved(status, message_status):
    row = response_row("<verdict>correct</verdict>", status=status, message_status=message_status)
    assert tag_result(row) == (dict(UNRESOLVED, parse_error="response_not_completed"), False)


def test_json_contract_keeps_ignoring_response_status():
    text = json.dumps(dict(verdict="correct", material_errors=[], rationale="ok"))
    expected = dict(score=1, status="resolved", samples=1, parse_error=None)
    assert worker_module.response_result(response_row(text, status="incomplete"), False) == (expected, False)


def publish(worker, key=KEY, **fields):
    request = dict(model="sol-test", input=f"visible request {key}")
    ticket = dict(
        schema_version=1,
        identity=f"study/{key}",
        key=key,
        request=request,
        request_sha256=sol_batch.digest(request),
        api_failure_zero=False,
        verdict_format="tag",
        judge_profile="proof_review",
    )
    ticket.update(fields)
    directory = worker.directory(key)
    directory.mkdir(parents=True)
    sol_batch.immutable_json(directory / "ticket.json", ticket)
    sol_batch.immutable_json(worker.spool / "pending" / f"{key}.json", ticket)
    return ticket, directory


def expired_batch():
    counts = SimpleNamespace(completed=0)
    return SimpleNamespace(status="expired", output_file_id=None, error_file_id=None, request_counts=counts)


def completed_batch(folder, row):
    (folder / "output_file_id.jsonl").write_text(json.dumps(row) + "\n")
    return SimpleNamespace(status="completed", output_file_id="file-output", error_file_id=None)


def test_standalone_worker_drains_without_the_learner(tmp_path, monkeypatch):
    for module in ("prime_rl.orchestrator.metrics", "prime_rl.orchestrator.proof_metrics"):
        monkeypatch.setitem(sys.modules, module, None)
    worker = worker_module.Worker(tmp_path, NoProvider(), batch_only=True)
    (worker.spool / "producer-closed.json").write_text("{}")
    assert worker.finalize_if_drained()
    assert (worker.spool / "metrics").is_dir()
    assert worker_module.read(worker.spool / "complete.json")["errors"] == []


def test_batch_only_expiry_retries_through_batch_without_online_fallback(tmp_path):
    worker = worker_module.Worker(tmp_path, NoProvider())
    ticket, directory = publish(worker, batch_only=True)
    pending = worker.spool / "pending" / f"{KEY}.json"
    for attempt in (1, 2, 3):
        worker.finish(worker.create([ticket]), expired_batch())
        assert not (directory / "fast-api.json").exists()
        assert len(list((directory / "batch-attempts").glob("*.json"))) == attempt
        assert pending.exists() == (attempt < 3)
        assert (directory / "result.json").exists() == (attempt == 3)
        worker.fast_pool.next_sweep = 0
        assert worker.fast_pool.tick() == [] and not worker.fast_pool.futures
    exhausted = dict(score=None, status="transport_exhausted", samples=1, request_sha256=ticket["request_sha256"])
    assert worker_module.read(directory / "result.json") == exhausted


def test_default_ticket_keeps_expired_online_fallback(tmp_path):
    worker = worker_module.Worker(tmp_path, NoProvider())
    ticket, directory = publish(worker, verdict_format="json")
    folder = worker.create([ticket])
    worker.finish(folder, expired_batch())
    assert worker_module.read(directory / "fast-api.json") == dict(batch=folder.name)
    assert not (directory / "batch-attempts").exists() and not (directory / "result.json").exists()


def test_provider_cache_writes_block_the_tag_study(tmp_path):
    worker = worker_module.Worker(tmp_path, NoProvider())
    ticket, directory = publish(worker, batch_only=True)
    wrote = dict(input_tokens=4096, input_tokens_details=dict(cached_tokens=0, cache_write_tokens=2048))
    folder = worker.create([ticket])
    with pytest.raises(worker_module.ObserverBlocked):
        worker.finish(folder, completed_batch(folder, response_row("<verdict>correct</verdict>", usage=wrote)))
    assert worker_module.read(folder / "cache-writes.json") == {KEY: 2048}
    assert not (directory / "result.json").exists() and not (folder / "finished.json").exists()
    assert (worker.spool / "pending" / f"{KEY}.json").exists()

    # Cache reads alone are not writes: the same contract resolves normally.
    other, other_directory = publish(worker, OTHER, batch_only=True)
    read_only = dict(input_tokens=4096, input_tokens_details=dict(cached_tokens=2048))
    assert worker_module.cache_write_tokens(response_row("x", usage=read_only)) == 0
    assert worker_module.cache_write_tokens(response_row("x", usage=dict(cache_creation_input_tokens=7))) == 7
    folder = worker.create([other])
    row = response_row("<verdict>incorrect</verdict>", usage=read_only, key=OTHER)
    worker.finish(folder, completed_batch(folder, row))
    assert worker_module.read(other_directory / "result.json") == dict(
        verdict="incorrect",
        score=0,
        status="resolved",
        samples=1,
        parse_error=None,
        request_sha256=other["request_sha256"],
    )
    assert not (worker.spool / "pending" / f"{OTHER}.json").exists()


def study_judge(root, **overrides):
    settings = dict(model="sol-test", output_budget=64, verdict_format="tag", batch_only=True)
    return sol_batch.SolBatchJudge(
        role="sol",
        client=None,
        root=root,
        rubric="RUBRIC",
        judge_profile=rubrics.JudgeProfile.PROOF_REVIEW,
        render_payload=rubrics.proof_payload,
        **(settings | overrides),
    )


def test_enqueue_archives_metadata_and_publishes_an_identical_ticket(tmp_path):
    record = dict(split="control", index=3, tags=["qwen-xml"])
    arguments = ("study/control/3", "Prove 1 = 1.", "Trivial.")
    pending = asyncio.run(study_judge(tmp_path).enqueue(*arguments, record))
    directory = tmp_path / pending["key"] / "sol"
    ticket = json.loads((directory / "ticket.json").read_text())
    research = json.loads((directory / "research.json").read_text())
    published = tmp_path / "sol-batch" / "pending" / f"{pending['key']}.json"
    assert pending == dict(
        score=None, status="pending", samples=0, key=ticket["key"], request_sha256=ticket["request_sha256"]
    )
    assert ticket["batch_only"] is True and ticket["verdict_format"] == "tag"
    assert ticket["request"] == sol_batch.sol_request(
        "sol-test", "RUBRIC", rubrics.proof_payload(*arguments[1:]), 64, "medium"
    )
    assert ticket["request_sha256"] == sol_batch.digest(ticket["request"]) == research["request_sha256"]
    assert research["record"] == record and research["record_sha256"] == sol_batch.digest(record)
    assert json.loads(published.read_text()) == ticket

    # A restart with the identical request and metadata is accepted without rewriting anything.
    assert asyncio.run(study_judge(tmp_path).enqueue(*arguments, record)) == pending
    # A changed request or changed metadata under the same identity is a conflict.
    with pytest.raises(Exception):  # noqa: B017 - matching_judge_spec owns the exception type
        asyncio.run(study_judge(tmp_path).enqueue(arguments[0], arguments[1], "Changed.", record))
    with pytest.raises(ValueError, match="Conflicting immutable"):
        asyncio.run(study_judge(tmp_path).enqueue(*arguments, dict(record, index=4)))
    assert json.loads((directory / "ticket.json").read_text()) == ticket
    assert json.loads((directory / "research.json").read_text()) == research


def test_enqueue_rejects_unsafe_study_configuration(tmp_path):
    arguments = ("study/x", "P", "F")
    with pytest.raises(ValueError, match="batch_only"):
        asyncio.run(study_judge(tmp_path, batch_only=False).enqueue(*arguments, {}))
    with pytest.raises(ValueError, match="api_failure_zero"):
        asyncio.run(study_judge(tmp_path, api_failure_zero=True).enqueue(*arguments, {}))
    with pytest.raises(TypeError):
        asyncio.run(study_judge(tmp_path).enqueue(*arguments, dict(span=(1, 2))))
    # The default delivery option leaves legacy ticket bytes untouched.
    assert "batch_only" not in study_judge(tmp_path, verdict_format="json", batch_only=False)._ticket(*arguments)[2]
    assert not (tmp_path / "sol-batch").exists()


def test_all_batch_producers_and_worker_reject_tags_on_the_online_route(tmp_path):
    with pytest.raises(ValueError, match="batch_only"):
        study_judge(tmp_path, batch_only=False)._ticket("train", "P", "F")
    worker = worker_module.Worker(tmp_path, None)
    ticket, _ = publish(worker, batch_only=False)
    with pytest.raises(ValueError, match="batch_only"):
        worker.create([ticket])
    assert not list((worker.spool / "batches").iterdir())
