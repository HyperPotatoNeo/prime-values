import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from nemotron_rl.judges import sol_request
from nemotron_rl.sol_batch import digest, immutable_json, observer_result
from nemotron_rl.sol_batch_worker import ObserverBlocked, Worker

from .test_sol_batch_study import KEY, completed_batch, publish, response_row


def pending(worker, key=KEY, **fields):
    body = sol_request("fixture-judge", "rubric", f"proof {key}", 65536)
    return publish(worker, key=key, request=body, request_sha256=digest(body), batch_only=True, **fields)


def test_medium_rebind_recovery_and_evidence(tmp_path):
    old = Worker(tmp_path, None, batch_only=True)
    ticket, directory = pending(old)
    unsent = old.create([ticket])
    client = Mock()
    worker = Worker(tmp_path, client, batch_only=True, medium_batch=True)
    assert worker.release_unsent_legacy(unsent)
    with pytest.raises(ObserverBlocked, match="Legacy input"):
        worker.submit(unsent)
    folder = worker.create([ticket])
    bindings = worker.verify_medium_input(folder)
    line = json.loads((folder / "input.jsonl").read_bytes())
    assert line["body"] == {**ticket["request"], "reasoning": {"effort": "medium"}}
    assert bindings[ticket["key"]]["effective_request_sha256"] == digest(line["body"])
    assert bindings[ticket["key"]]["request_sha256"] == digest(ticket["request"])
    with pytest.raises(ObserverBlocked, match="Duplicate"):
        worker.create([ticket, ticket])
    immutable_json(folder / "upload.json", dict(id="file-a"))
    immutable_json(folder / "submit.json", dict(id="batch-a", input_file_id="file-a"))
    row = response_row("<verdict>correct</verdict>", key=ticket["key"])
    row["response"]["body"]["model"] = "fixture-judge"
    row["response"]["body"]["reasoning"] = {"effort": "high"}
    batch = completed_batch(folder, row)
    batch.id, batch.input_file_id = "batch-a", "file-a"
    with pytest.raises(ObserverBlocked, match="unexpected reasoning"):
        worker.finish(folder, batch)
    assert not (directory / "result.json").exists()
    row["response"]["body"]["reasoning"]["effort"] = "medium"
    row["response"]["body"]["usage"] = {"input_tokens_details": {"cache_write_tokens": 12}}
    completed_batch(folder, row)
    with pytest.raises(ObserverBlocked, match="cache writes"):
        worker.finish(folder, batch)
    row["response"]["body"]["usage"]["input_tokens_details"]["cache_write_tokens"] = 0
    completed_batch(folder, row)
    worker.finish(folder, batch)
    recovered = Worker(tmp_path, client, batch_only=True)
    assert recovered.medium_batch
    recovered.finish(folder, batch)
    assert json.loads((directory / "ticket.json").read_bytes()) == ticket
    result = json.loads((directory / "result.json").read_bytes())
    assert json.loads((worker.spool / "medium-confirmed.json").read_bytes())["batch_id"] == "batch-a"
    assert result["score"] == 1
    assert result["batch_folder"] == folder.name
    for key, value in bindings[ticket["key"]].items():
        assert result[key] == value
    marker = {"key": ticket["key"], "request_sha256": ticket["request_sha256"]}
    assert observer_result(directory, marker)["effective_reasoning_effort"] == "medium"
    (directory / "result.json").write_text(json.dumps({**result, "effective_request_sha256": "wrong"}))
    with pytest.raises(ValueError, match="recorded dispatch"):
        observer_result(directory, marker)
    (directory / "result.json").write_text(json.dumps(result))
    with pytest.raises(ObserverBlocked, match="fallback"):
        Worker(tmp_path, client)
    (folder / "input.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ObserverBlocked, match="SHA-256"):
        recovered.finish(folder, batch)


def test_high_intent_never_replayed(tmp_path):
    old = Worker(tmp_path, None, batch_only=True)
    ticket, _ = pending(old)
    folder = old.create([ticket])
    immutable_json(folder / "upload.json", {"id": "file-old"})
    immutable_json(folder / "submit-0-intent.json", {"at": 1})
    client = Mock()
    worker = Worker(tmp_path, client, batch_only=True, medium_batch=True)
    for observed in ([], [SimpleNamespace(metadata={"observer_id": folder.name}, input_file_id="wrong")]):
        client.batches.list.return_value = observed
        with pytest.raises(ObserverBlocked, match="Ambiguous"):
            worker.release_unsent_legacy(folder)
    response = dict(input_file_id="file-old", id="batch-old")
    client.batches.list.return_value = [
        SimpleNamespace(
            metadata={"observer_id": folder.name}, input_file_id="file-old", model_dump=lambda **kw: response
        )
    ]
    assert not worker.release_unsent_legacy(folder)
    assert worker.submit(folder) == "batch-old"
    client.batches.create.assert_not_called()
    client.files.create.assert_not_called()


def test_first_queued_proof_verifies_dispatch_before_releasing_the_rest(tmp_path):
    client = Mock()
    worker = Worker(tmp_path, client, batch_only=True, medium_batch=True, batch_size=4, flush_seconds=0)
    for key in ("a" * 64, "b" * 64, "c" * 64):
        pending(worker, key)
    batches = worker.spool / "batches"
    assert worker.tick()["batch_size"] == 1
    (first,) = batches.iterdir()
    (first_key,) = json.loads((first / "members.json").read_bytes())["keys"]
    client.files.create.return_value.model_dump.return_value = {"id": "file-1"}
    client.batches.create.return_value.model_dump.return_value = {"id": "batch-1", "input_file_id": "file-1"}
    remote = client.batches.retrieve.return_value
    remote.id, remote.input_file_id, remote.status = "batch-1", "file-1", "in_progress"
    remote.model_dump.return_value = {"id": "batch-1", "status": "in_progress"}
    assert worker.tick()["active_batches"] == 1
    assert set(batches.iterdir()) == {first}
    row = response_row(
        "<verdict>correct</verdict>", key=first_key, usage={"input_tokens_details": {"cache_write_tokens": 0}}
    )
    row["response"]["body"].update(model="fixture-judge", reasoning={"effort": "medium"})
    client.files.content.return_value.content = json.dumps(row).encode()
    remote.output_file_id, remote.error_file_id, remote.status = "results-1", None, "completed"
    remote.model_dump.return_value["status"] = "completed"
    restarted = Worker(tmp_path, client, batch_only=True, batch_size=4, flush_seconds=0)
    status = restarted.tick()
    assert status["errors"] == [] and status["batch_size"] == 4
    (next_folder,) = set(batches.iterdir()) - {first}
    assert len(restarted.verify_medium_input(next_folder)) == 2
    assert json.loads((worker.spool / "medium-confirmed.json").read_bytes())["key"] == first_key
    assert client.batches.create.call_count == 1


def returned_batch(ticket, folder, batch_id, *, effort="medium", model="fixture-judge", writes=0):
    file_id = f"file-{batch_id}"
    immutable_json(folder / "upload.json", {"id": file_id})
    immutable_json(folder / "submit.json", {"id": batch_id, "input_file_id": file_id})
    row = response_row(
        "<verdict>correct</verdict>", key=ticket["key"], usage={"input_tokens_details": {"cache_write_tokens": writes}}
    )
    row["response"]["body"].update(model=model, reasoning={"effort": effort})
    batch = completed_batch(folder, row)
    batch.id, batch.input_file_id = batch_id, file_id
    batch.model_dump = lambda **kwargs: {"id": batch_id, "status": "completed"}
    return batch


@pytest.mark.parametrize("rejection", ["http", "row_error", "failed_envelope", "completed_with_error"])
@pytest.mark.parametrize("already_confirmed", [False, True])
def test_first_medium_proof_holds_permanent_rejections_across_restart(tmp_path, rejection, already_confirmed):
    client = Mock()
    worker = Worker(tmp_path, client, batch_only=True, medium_batch=True)
    if already_confirmed:
        previous, _ = pending(worker, "c" * 64)
        folder = worker.create([previous])
        worker.finish(folder, returned_batch(previous, folder, "confirmed"))

    first, directory = pending(worker, KEY, verdict_format="json", api_failure_zero=True)
    other, other_directory = pending(worker, "b" * 64)
    folder = worker.create([first])
    batch = returned_batch(first, folder, "test")
    path = folder / "output_file_id.jsonl"
    row = json.loads(path.read_bytes())
    error = {"code": "unsupported_value", "message": "unsupported effort"}
    if rejection == "http":
        row["response"] = {"status_code": 422, "body": {"error": error}}
    elif rejection == "row_error":
        row.update(response=None, error=error)
    else:
        row["response"]["body"].update(status="failed" if rejection == "failed_envelope" else "completed", error=error)
    path.write_text(json.dumps(row))
    client.batches.retrieve.return_value = batch
    if already_confirmed:
        worker.tick()
        assert (folder / "finished.json").exists()
        assert (directory / "result.json").exists()
        assert not (worker.spool / "pending" / f"{KEY}.json").exists()
    else:
        for instance in (worker, Worker(tmp_path, client, batch_only=True)):
            status = instance.tick()
            assert status["errors"][0]["error"] == "ObserverBlocked"
            assert status["pending"] == 2 and status["active_batches"] == 1
            assert (folder / "blocked.json").exists() and not (folder / "finished.json").exists()
            assert not (instance.spool / "medium-confirmed.json").exists()
            for ticket, owned in ((first, directory), (other, other_directory)):
                assert not (owned / "result.json").exists() and not (owned / "batch-attempts").exists()
                assert json.loads((owned / "ticket.json").read_bytes()) == ticket
                assert json.loads((instance.spool / "pending" / (ticket["key"] + ".json")).read_bytes()) == ticket
        client.batches.create.assert_not_called()
        client.files.create.assert_not_called()


def test_output_capped_first_proof_confirms_dispatch_without_a_verdict(tmp_path):
    worker = Worker(tmp_path, Mock(), batch_only=True, medium_batch=True)
    ticket, directory = pending(worker, KEY)
    folder = worker.create([ticket])
    batch = returned_batch(ticket, folder, "capped")
    path = folder / "output_file_id.jsonl"
    row = json.loads(path.read_bytes())
    row["response"]["body"].update(status="incomplete", incomplete_details={"reason": "max_output_tokens"}, output=[])
    path.write_text(json.dumps(row))
    worker.finish(folder, batch)
    assert (worker.spool / "medium-confirmed.json").exists()
    result = json.loads((directory / "result.json").read_bytes())
    assert result["status"] == "unresolved_verdict" and result["score"] is None


def test_incompatible_ticket_holds_mixed_queue_and_reports_its_key(tmp_path):
    client = Mock()
    worker = Worker(tmp_path, client, batch_only=True, medium_batch=True, flush_seconds=0)
    proof, _ = pending(worker, "c" * 64)
    folder = worker.create([proof])
    worker.finish(folder, returned_batch(proof, folder, "confirmed"))
    good, _ = pending(worker, KEY)
    key = "b" * 64
    request = sol_request("fixture-judge", "rubric", "proof", 100, "low")
    incompatible, _ = publish(worker, key, request=request, request_sha256=digest(request), batch_only=True)
    for instance in (worker, Worker(tmp_path, client, batch_only=True, flush_seconds=0)):
        status = instance.tick()
        assert status["pending"] == 2 and status["active_batches"] == 0
        assert status["errors"][0]["error"] == "ObserverBlocked" and key in status["errors"][0]["message"]
        assert list((instance.spool / "batches").iterdir()) == [folder]
        for ticket in (good, incompatible):
            assert json.loads((instance.spool / "pending" / (ticket["key"] + ".json")).read_bytes()) == ticket
    client.batches.create.assert_not_called()
    client.files.create.assert_not_called()


@pytest.mark.parametrize("provider_result", [{"writes": 5}, {"effort": "high"}, {"model": "unexpected-model"}])
@pytest.mark.parametrize("prepared_first", [True, False])
def test_reported_provider_mismatch_holds_prepared_remote_create(tmp_path, provider_result, prepared_first):
    client = Mock()
    worker = Worker(tmp_path, client, batch_only=True, medium_batch=True)
    proof, _ = pending(worker, "c" * 64)
    first = worker.create([proof])
    worker.finish(first, returned_batch(proof, first, "first"))
    accepted, _ = pending(worker, "a" * 64)
    waiting, _ = pending(worker, "b" * 64)
    order = [waiting, accepted] if prepared_first else [accepted, waiting]
    folders = {ticket["key"]: worker.create([ticket]) for ticket in order}
    submitted, prepared = folders[accepted["key"]], folders[waiting["key"]]
    client.batches.retrieve.return_value = returned_batch(accepted, submitted, "accepted", **provider_result)

    status = worker.tick()
    assert status["errors"][0]["error"] == "ObserverBlocked"
    assert (submitted / "blocked.json").is_file()
    assert not (prepared / "submit.json").exists()
    client.batches.create.assert_not_called()
    client.files.create.assert_not_called()

    # A transient failure polling the same provider Batch on restart keeps its recorded block in force.
    if "writes" in provider_result:
        # A process can stop between committing the positive cache-write receipt and recording the exception.
        (submitted / "blocked.json").unlink()
    client.batches.retrieve.side_effect = OSError("temporarily unreadable")
    restarted = Worker(tmp_path, client, batch_only=True)
    restarted.tick()
    client.batches.create.assert_not_called()
    client.files.create.assert_not_called()


@pytest.mark.parametrize("already_confirmed", [False, True])
def test_ambiguous_submission_reconciles_before_any_prepared_create(tmp_path, already_confirmed):
    client = Mock()
    worker = Worker(tmp_path, client, batch_only=True, medium_batch=True)
    if already_confirmed:
        proof, _ = pending(worker, "c" * 64)
        folder = worker.create([proof])
        worker.finish(folder, returned_batch(proof, folder, "confirmed"))
    waiting, _ = pending(worker, "a" * 64)
    prepared = worker.create([waiting])
    first, _ = pending(worker, "b" * 64)
    submitted = worker.create([first])
    immutable_json(submitted / "upload.json", {"id": "file-first"})
    immutable_json(submitted / "submit-0-intent.json", {"at": 1})
    client.batches.list.return_value = []
    assert worker.tick()["errors"][0]["error"] == "ObserverBlocked"
    client.batches.create.assert_not_called()

    batch = Mock(status="in_progress", metadata={"observer_id": submitted.name}, input_file_id="file-first")
    batch.model_dump.return_value = {"id": "batch-first", "input_file_id": "file-first"}
    client.batches.list.return_value = [batch]
    next_batch = Mock(status="in_progress")
    next_batch.model_dump.return_value = {"id": "batch-next", "input_file_id": "file-next"}
    client.files.create.return_value.model_dump.return_value = {"id": "file-next"}
    client.batches.create.return_value = next_batch
    client.batches.retrieve.side_effect = {"batch-first": batch, "batch-next": next_batch}.__getitem__
    assert worker.tick()["errors"] == []
    client.batches.retrieve.assert_any_call("batch-first")
    assert (submitted / "submit.json").exists()
    assert (prepared / "submit.json").exists() == already_confirmed
    assert client.batches.create.call_count == client.files.create.call_count == int(already_confirmed)
