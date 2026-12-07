import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from nemotron_rl import secondary_judge as sj
from nemotron_rl.judges import Judge, request_seed
from nemotron_rl.rubrics import payload_renderer, proof_payload, system_prompt
from nemotron_rl.sol_batch import SolBatchJudge, mark_online, publish_metrics, save_cohort
from nemotron_rl.sol_batch_worker import Worker as SolBatchWorker

QWEN = "Qwen/Qwen3.5-4B"
RUBRIC = Path(sj.__file__).with_name("qwen-judge-system-prompt.txt")
SOL_TEXT = '{"verdict":"correct","material_errors":[],"rationale":"ok"}'
QWEN_TEXT = "checked every step</think>\n<verdict>incorrect</verdict>"


def config(root, **changes):
    return SimpleNamespace(
        **{
            **dict(
                reward_judge="sol",
                journal_dir=root,
                qwen_model=QWEN,
                model_snapshot=QWEN,
                model_revision="a" * 40,
                qwen_url="http://q0/v1",
                qwen_urls=[],
                qwen_rubric=RUBRIC,
                judge_profile="proof_review",
                qwen_context=262144,
                qwen_verdict_followup=True,
                qwen_output_tokens=65536,
            ),
            **changes,
        }
    )


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Raw:
    def __init__(self, text):
        self.choices = [SimpleNamespace(text=text, finish_reason="stop")]
        self.output_text = text

    def model_dump(self, mode):
        return {"choices": [vars(c) for c in self.choices], "output_text": self.output_text}


class Client:
    def __init__(self, answer=lambda request: QWEN_TEXT):
        self.answer, self.calls = answer, []
        self.completions = self.responses = self

    async def create(self, **request):
        self.calls.append(request)
        result = self.answer(request)
        if isinstance(result, Exception):
            raise result
        return Raw(result)


class Tokenizer:
    def __init__(self, prefill=sj.NATIVE_PREFILL):
        self.prefill = prefill

    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages) + self.prefill


class Rejected(Exception):
    status_code = 400  # non-transient: the native Judge records it and raises


def primary(cfg, identity, problem, final):
    """The Oracle producer's synchronous Sol judgment, which records <key>/sol/input.json."""
    sol = Judge(
        role="sol",
        client=Client(lambda request: SOL_TEXT),
        root=cfg.journal_dir,
        rubric=system_prompt(cfg.judge_profile, "sol", cfg.qwen_rubric),
        render_payload=payload_renderer(cfg.judge_profile),
        judge_profile=cfg.judge_profile,
        api_failure_unresolved=True,
    )
    return asyncio.run(sol.judge(identity, problem, final))


def serving(url, model):
    """GET /models fake: every replica serves the configured Qwen model."""
    assert model == QWEN


def worker(root, client, *, concurrency=2, tokenizer=None, fetch=serving):
    built, loads = [], []

    def client_factory(urls):
        built.append(urls)
        return client

    def tokenizer_factory(snapshot, revision):
        loads.append((snapshot, revision))
        return tokenizer or Tokenizer()

    w = sj.Worker(root, concurrency, client_factory=client_factory, tokenizer_factory=tokenizer_factory, fetch=fetch)
    w.built, w.loads = built, loads
    return w


def drain(w):
    return asyncio.run(w.run(once=True, poll_seconds=0.01))


def pending(root):
    return sorted(p.stem for p in (root / sj.SPOOL / "pending").glob("*.json"))


@pytest.mark.parametrize("batch_http_status", [200, 400])
def test_join_online_batch_and_secondary_grades_in_the_same_arrival_window(tmp_path, batch_http_status):
    class Trace:
        def __init__(self, identity, **metrics):
            self.id, self.info = identity, {}
            self.metrics = dict(proof_group_size=2, **metrics)

        def to_record(self, **_options):
            return dict(id=self.id, info=self.info, metrics=self.metrics)

    body = dict(
        status="completed",
        output=[
            dict(
                type="message", role="assistant", status="completed", content=[dict(type="output_text", text=SOL_TEXT)]
            )
        ],
    )
    wire = Client(lambda _: SOL_TEXT)
    cfg = config(tmp_path, reward_judge="qwen", sol_reward_probability=0.1)
    settings = dict(
        role="sol",
        root=tmp_path,
        model="fixture-judge",
        completed_only=True,
        rubric=system_prompt(cfg.judge_profile, "sol", cfg.qwen_rubric),
        render_payload=payload_renderer(cfg.judge_profile),
        judge_profile=cfg.judge_profile,
        api_failure_unresolved=True,
    )
    online_judge = Judge(client=wire, **settings)
    batch_judge = SolBatchJudge(client=None, batch_only=True, **settings)
    online, batch = Trace("online", proof_sol_pending=0), Trace("batch", proof_qwen_score=1, proof_sol_pending=1)
    sol_worker = SolBatchWorker(tmp_path, None, batch_only=True)

    async def dispatch():
        await mark_online(online, online_judge, online.id, "P", "visible")
        sj.enqueue_secondary(cfg, online.id, "P", "visible")
        online.info["proof_secondary_judge"] = dict(journal_id=online.id, judge="qwen", status="enqueued")
        assert (await online_judge.judge(online.id, "P", "visible"))["score"] == 1
        assert (await online_judge.judge(online.id, "P", "visible"))["score"] == 1  # completed durable replay
        await batch_judge.capture(batch, batch.id, "P", "visible")
        await batch_judge.judge(batch.id, "P", "visible")
        with pytest.raises(ValueError, match="online Sol"):
            await batch_judge.capture(online, online.id, "P", "visible")
        with pytest.raises(ValueError, match="belongs to Batch"):
            await mark_online(batch, online_judge, batch.id, "P", "visible")

    async def create(**request):
        wire.calls.append(request)
        return SimpleNamespace(output_text=SOL_TEXT, model_dump=lambda **_: body)

    wire.create = create
    asyncio.run(dispatch())
    [ticket_path] = sol_worker.spool.joinpath("pending").glob("*.json")
    ticket = sj.read(ticket_path)
    assert wire.calls == [ticket["request"]]  # same model, rubric, payload, cap and no-cache wire settings
    assert ticket["key"] == batch.info["sol_batch"]["key"] and ticket["completed_only"] is True
    training = dict(sol=dict(counted=1, resolved=1, shipped=1, resolved_shipped=1))
    save_cohort(
        [online.to_record(), batch.to_record(), Trace("unrouted").to_record()], 17, training_reward_sources=training
    )
    receipt = sol_worker.spool / "metrics" / "step-000017.json"
    assert publish_metrics(tmp_path) == 1
    assert sj.read(receipt)["pending"] == 1
    assert sj.read(receipt)["metrics"]["train/agg/all/metrics/proof_sol_pending/max"] == 1

    folder = sol_worker.create([ticket])
    (folder / "output_file_id.jsonl").write_text(
        json.dumps(
            dict(
                custom_id=ticket["key"],
                response=dict(
                    status_code=batch_http_status,
                    body=body if batch_http_status == 200 else {"error": {"code": "invalid_request"}},
                ),
            )
        )
    )
    sol_worker.finish(folder, SimpleNamespace(status="completed", output_file_id="batch-file", error_file_id=None))
    assert publish_metrics(tmp_path) == 1
    assert sj.read(receipt)["pending"] == 0 and not sj.read(receipt)["complete"]
    drain(worker(tmp_path, Client()))
    assert publish_metrics(tmp_path) == 0
    result = sj.read(receipt)
    assert result["complete"] and result["terminal"] == 2 and result["unrouted"] == 1
    batch_valid = int(batch_http_status == 200)
    assert result["sources"]["online"]["resolved"] == 1
    assert result["sources"]["batch"]["resolved"] == batch_valid
    assert result["sources"]["online"]["accepted"] == 1
    assert result["sources"]["batch"]["accepted"] == batch_valid
    assert result["metrics"]["train/agg/all/metrics/proof_sol_pending/max"] == 0
    assert result["sources"]["online"]["terminal_unusable"] == result["sources"]["online"]["api_failures"] == 0
    assert (
        result["sources"]["batch"]["terminal_unusable"] == result["sources"]["batch"]["api_failures"] == 1 - batch_valid
    )
    assert result["secondary_qwen"] == dict(trajectories=1, terminal=1, resolved=1, pending=0, failed=0)
    assert result["training_reward_sources"] == training
    assert result["metrics"]["train/agg/all/proof/sol/coverage"] == (1 + batch_valid) / 3
    assert result["metrics"]["train/agg/all/proof/paired/resolved"] == 1 + batch_valid
    assert result["metrics"]["train/agg/all/proof/paired/disagreement"] == 1 / (1 + batch_valid)


def test_enqueue_is_durable_idempotent_and_publishes_settings_once(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    writes, real = [], sj.immutable_json
    monkeypatch.setattr(sj, "immutable_json", lambda path, value: (writes.append(path.name), real(path, value)))
    first = sj.enqueue_secondary(cfg, "trace-a", "P", "proof")
    key = first["key"]
    assert first["queued"] and key == sha("trace-a")
    ticket = json.loads((tmp_path / key / "qwen" / sj.TICKET).read_text())
    assert ticket == json.loads((tmp_path / sj.SPOOL / "pending" / f"{key}.json").read_text())
    assert ticket["identity"] == "trace-a" and ticket["payload_sha256"] == sha(proof_payload("P", "proof"))
    settings = json.loads((tmp_path / sj.SPOOL / "settings" / f"{ticket['settings_sha256']}.json").read_text())
    assert (settings["model"], settings["snapshot"], settings["revision"]) == (QWEN, QWEN, "a" * 40)
    assert settings["rubric"] == system_prompt("proof_review", "qwen", RUBRIC)
    assert json.loads((tmp_path / sj.SPOOL / "endpoints.json").read_text()) == {"urls": ["http://q0/v1"]}

    writes.clear()
    assert sj.enqueue_secondary(cfg, "trace-a", "P", "proof") == first
    second = sj.enqueue_secondary(cfg, "trace-b", "P", "other")["key"]
    # Replays and new tickets touch only their own records, never the shared settings.
    assert writes == [sj.TICKET, f"{key}.json", sj.TICKET, f"{second}.json"]
    with pytest.raises(ValueError, match="Conflicting"):
        sj.enqueue_secondary(cfg, "trace-a", "P", "changed proof")
    assert pending(tmp_path) == sorted([key, second])
    assert len(list((tmp_path / sj.SPOOL / "settings").glob("*.json"))) == 1


def test_moved_replicas_are_not_judgment_identity(tmp_path):
    first = sj.enqueue_secondary(config(tmp_path), "trace", "P", "proof")
    moved = config(tmp_path, qwen_urls=["http://q1/v1", "http://q2/v1"])
    assert sj.enqueue_secondary(moved, "trace", "P", "proof") == first
    assert json.loads((tmp_path / sj.SPOOL / "endpoints.json").read_text()) == {"urls": moved.qwen_urls}


def test_qwen_tokenizer_selection_requires_a_compatible_snapshot(tmp_path):
    def chosen(**changes):
        s = sj.secondary_settings(config(tmp_path, **changes))
        return s["snapshot"], s["revision"]

    assert chosen() == (QWEN, "a" * 40)
    assert chosen(model_snapshot="/snap/nemotron", qwen_snapshot="/snap/qwen") == ("/snap/qwen", None)
    assert chosen(qwen_snapshot="/snap/qwen", qwen_revision="abc") == ("/snap/qwen", "abc")
    with pytest.raises(ValueError, match="qwen_snapshot"):
        sj.secondary_settings(config(tmp_path, model_snapshot="nvidia/Nemotron-policy"))
    with pytest.raises(ValueError, match="Sol-reward"):
        sj.secondary_settings(config(tmp_path, reward_judge="qwen"))
    debate = sj.secondary_settings(config(tmp_path), debate_instructions="Judge the debate.")
    assert debate["debate"] is True
    assert debate["rubric"] == system_prompt("proof_review", "qwen", RUBRIC, debate_instructions="Judge the debate.")


def test_worker_waits_for_primary_then_writes_native_qwen_journal(tmp_path):
    cfg = config(tmp_path)
    key = sj.enqueue_secondary(cfg, "trace", "P", "proof")["key"]
    client = Client()
    status = drain(worker(tmp_path, client))
    assert (status["pending"], status["waiting_primary"], status["idle"]) == (1, 1, False)
    assert client.calls == [] and pending(tmp_path) == [key]

    sol_result = primary(cfg, "trace", "P", "proof")
    w = worker(tmp_path, client)
    status = drain(w)
    assert (status["pending"], status["completed"], status["failed"], status["idle"]) == (0, 1, 0, True)
    assert w.built == [["http://q0/v1"]] and w.loads == [(QWEN, "a" * 40)]
    qwen, sol = tmp_path / key / "qwen", tmp_path / key / "sol"
    spec = json.loads((qwen / "input.json").read_text())
    assert spec["payload"] == json.loads((sol / "input.json").read_text())["payload"] == proof_payload("P", "proof")
    assert (spec["role"], spec["model"], spec["judge_profile"]) == ("qwen", QWEN, "proof_review")
    assert spec["rubric"] == system_prompt("proof_review", "qwen", RUBRIC) and "final_turn" in spec
    result = json.loads((qwen / "result.json").read_text())
    assert (result["status"], result["score"], result["verdict"]) == ("resolved", 0, "incorrect")
    [call] = client.calls
    assert call["model"] == QWEN and call["seed"] == request_seed("trace", 0)
    assert call["prompt"].endswith(sj.NATIVE_PREFILL)
    assert json.loads(call["prompt"][: -len(sj.NATIVE_PREFILL)])[1]["content"] == proof_payload("P", "proof")
    # The primary's own record is untouched: the secondary never feeds the trainer.
    assert json.loads((sol / "result.json").read_text()) == sol_result

    # Replays after completion: the producer re-enqueues nothing, and a queue entry that
    # survived a crash after result.json is settled without another request.
    assert sj.enqueue_secondary(cfg, "trace", "P", "proof")["queued"] is False
    assert pending(tmp_path) == []
    (tmp_path / sj.SPOOL / "pending" / f"{key}.json").write_text((qwen / sj.TICKET).read_text())
    status = drain(worker(tmp_path, client))
    assert (status["pending"], status["completed"], status["idle"]) == (0, 0, True)
    assert len(client.calls) == 1 and pending(tmp_path) == []


def test_unready_primary_does_not_starve_later_tickets(tmp_path):
    cfg = config(tmp_path)
    late = sj.enqueue_secondary(cfg, "late", "P", "late proof")["key"]
    for name in ("a", "b", "c"):
        sj.enqueue_secondary(cfg, name, "P", f"proof {name}")
        primary(cfg, name, "P", f"proof {name}")
    client = Client()
    status = drain(worker(tmp_path, client, concurrency=1))
    assert (status["completed"], status["pending"], status["waiting_primary"], status["idle"]) == (3, 1, 1, False)
    assert len(client.calls) == 3 and pending(tmp_path) == [late]
    assert not (tmp_path / late / "qwen" / "result.json").exists()


def test_rejected_request_is_an_independent_terminal_failure_without_score(tmp_path):
    cfg = config(tmp_path)
    bad = sj.enqueue_secondary(cfg, "bad", "P", "BROKEN proof")["key"]
    good = sj.enqueue_secondary(cfg, "good", "P", "fine proof")["key"]
    for identity, final in (("bad", "BROKEN proof"), ("good", "fine proof")):
        primary(cfg, identity, "P", final)
    client = Client(lambda request: Rejected("too long") if "BROKEN" in request["prompt"] else QWEN_TEXT)
    status = drain(worker(tmp_path, client))
    assert (status["completed"], status["failed"], status["pending"], status["idle"]) == (1, 1, 0, True)
    failure = json.loads((tmp_path / bad / "qwen" / sj.FAILURE).read_text())
    assert (failure["key"], failure["error"]) == (bad, "Rejected") and "score" not in failure
    assert not (tmp_path / bad / "qwen" / "result.json").exists()
    assert json.loads((tmp_path / good / "qwen" / "result.json").read_text())["status"] == "resolved"
    assert sj.enqueue_secondary(cfg, "bad", "P", "BROKEN proof")["queued"] is False
    assert pending(tmp_path) == []


def test_primary_payload_mismatch_fails_before_any_request(tmp_path):
    cfg = config(tmp_path)
    key = sj.enqueue_secondary(cfg, "trace", "P", "proof")["key"]
    primary(cfg, "trace", "P", "a different proof")
    client = Client()
    status = drain(worker(tmp_path, client))
    assert (status["failed"], status["pending"]) == (1, 0)
    assert json.loads((tmp_path / key / "qwen" / sj.FAILURE).read_text())["error"] == "TicketError"
    assert client.calls == [] and not (tmp_path / key / "qwen" / "input.json").exists()


def test_unsupported_tokenizer_template_blocks_without_consuming_tickets(tmp_path):
    cfg = config(tmp_path)
    key = sj.enqueue_secondary(cfg, "trace", "P", "proof")["key"]
    primary(cfg, "trace", "P", "proof")
    client = Client()
    status = drain(worker(tmp_path, client, tokenizer=Tokenizer(prefill="<|im_start|>assistant\n")))
    assert (status["blocked"], status["pending"], status["failed"]) == (1, 1, 0)
    assert status["errors"][0]["error"] == "Blocked" and "prefill" in status["errors"][0]["message"]
    assert client.calls == [] and not (tmp_path / key / "qwen" / sj.FAILURE).exists()
    assert drain(worker(tmp_path, client))["completed"] == 1


def test_foreign_lock_is_retried_and_ambiguous_intent_fails_without_replay(tmp_path):
    cfg = config(tmp_path)
    key = sj.enqueue_secondary(cfg, "trace", "P", "proof")["key"]
    primary(cfg, "trace", "P", "proof")
    qwen, client = tmp_path / key / "qwen", Client()
    with (qwen / "lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        status = drain(worker(tmp_path, client))  # --once tries the ticket once, then exits
    assert (status["pending"], status["failed"], status["errors"][0]["error"]) == (1, 0, "BlockingIOError")
    assert client.calls == []

    # A crash between a journaled intent and its outcome is never silently re-sent.
    (qwen / "sample-0-attempt-0-intent.json").write_text("{}")
    status = drain(worker(tmp_path, client))
    assert (status["failed"], status["pending"]) == (1, 0)
    assert json.loads((qwen / sj.FAILURE).read_text())["error"] == "RuntimeError"
    assert client.calls == [] and not (qwen / "result.json").exists()


def test_cli_singleton_and_once_on_an_empty_queue(tmp_path, capsys):
    assert sj.main([str(tmp_path), "--once", "--poll-seconds", "0.01", "--concurrency", "3"]) == 0
    status = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (status["idle"], status["pending"]) == (True, 0)
    assert json.loads((tmp_path / sj.SPOOL / "status.json").read_text())["idle"] is True
    with (tmp_path / sj.SPOOL / "worker.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit):
            sj.main([str(tmp_path), "--once"])
    for argv in ([str(tmp_path / "missing"), "--once"], [str(tmp_path), "--concurrency", "0"]):
        with pytest.raises(SystemExit):
            sj.main(argv)
