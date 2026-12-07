"""Secondary Qwen availability, crash restart and native lifecycle closure (no network, no Sol calls)."""

import asyncio
import json
import signal

import pytest
from nemotron_rl import native_sol_lifecycle as lifecycle
from nemotron_rl import secondary_judge as sj

from .test_native_sol_lifecycle import QWEN as SECONDARY_LANE
from .test_native_sol_lifecycle import STATUS, run, standard  # noqa: F401 (run is a fixture)
from .test_secondary_judge import QWEN, QWEN_TEXT, Client, Raw, Rejected, Tokenizer, config, pending, primary

URLS = ["http://q0/v1", "http://q1/v1"]


class ConnectError(Exception):  # the httpx cause of an openai APIConnectionError that never connected
    pass


class APIConnectionError(Exception):
    pass


class ReadTimeout(Exception):
    pass


class APITimeoutError(Exception):
    pass


class Unavailable(Exception):
    status_code = 503


class NotFoundError(Exception):  # openai.NotFoundError shape: status_code, body, code
    status_code = 404

    def __init__(self, message, body=None):
        super().__init__(message)
        self.body = body
        self.code = (body or {}).get("error", {}).get("code")


def sdk_error(kind, cause):
    error = kind("transport")
    error.__cause__ = cause("x")
    return error


@pytest.fixture(autouse=True)
def immediate_retry(monkeypatch):
    monkeypatch.setattr(sj, "BACKOFF_SECONDS", (0.0, 0.0))


class Fleet:
    """Per-replica fakes. `down`: GET /models fails. `fail`: url -> error factory for completions."""

    def __init__(self, fail=None):
        self.down, self.fail, self.calls = set(), dict(fail or {}), []

    def fetch(self, url, model):
        if url in self.down:
            raise ConnectionRefusedError(url)

    def factory(self, urls):
        [url] = urls

        def answer(request):
            self.calls.append(url)
            if url in self.fail:
                self.down.add(url)  # the replica disappeared: its probes fail too
                return self.fail[url]()
            return QWEN_TEXT

        return Client(answer)


def make(root, fleet):
    return sj.Worker(root, 4, client_factory=fleet.factory, tokenizer_factory=lambda *_: Tokenizer(), fetch=fleet.fetch)


def ticks(w, n=1):
    async def go():
        for _ in range(n):
            status = await w.tick()
            await asyncio.gather(*list(w.inflight.values()))
        return status

    return asyncio.run(go())


def judged(root, identity, final="proof", **changes):
    cfg = config(root, **{"qwen_urls": URLS, **changes})
    key = sj.enqueue_secondary(cfg, identity, "P", final)["key"]
    primary(cfg, identity, "P", final)
    return key, root / key / "qwen"


def read(path):
    return json.loads(path.read_text())


def test_partial_outage_defers_and_restart_resumes_at_the_next_attempt_on_a_live_replica(tmp_path):
    key, qwen = judged(tmp_path, "trace")
    fleet = Fleet({URLS[0]: lambda: sdk_error(APIConnectionError, ConnectError)})
    w = make(tmp_path, fleet)
    ticks(w)
    unsent = read(qwen / "sample-0-attempt-0-outcome.json")
    assert (unsent["unsent"], unsent["error"]) == (True, "APIConnectionError")
    assert fleet.calls == [URLS[0]] and w.deferrals == 1 and pending(tmp_path) == [key]
    assert not (qwen / "result.json").exists() and not (qwen / sj.FAILURE).exists()

    status = ticks(make(tmp_path, fleet), 2)  # crash restart after the known-unsent outcome
    assert fleet.calls == [URLS[0], URLS[1]]  # q0 now fails GET /models: nothing is routed to it
    assert read(qwen / "result.json")["status"] == "resolved" and pending(tmp_path) == []
    assert read(qwen / "sample-0-attempt-1-outcome.json")["verdict"]
    assert read(qwen / "sample-0-attempt-0-intent.json") == read(qwen / "sample-0-attempt-1-intent.json")
    assert [s["ready"] for s in status["endpoints"][QWEN].values()] == [False, True]


def test_full_outage_dispatches_nothing_and_consumes_no_ticket_until_recovery(tmp_path):
    key, qwen = judged(tmp_path, "trace")
    fleet = Fleet()
    fleet.down = set(URLS)
    w = make(tmp_path, fleet)
    status = ticks(w)
    assert (status["unavailable"], status["pending"], status["failed"]) == (1, 1, 0)
    assert fleet.calls == [] and not list(qwen.glob("sample-*")) and pending(tmp_path) == [key]
    fleet.down.clear()  # the service recovers; the next pass re-probes it
    ticks(w, 2)
    assert fleet.calls == [URLS[0]] and read(qwen / "result.json")["status"] == "resolved"


def test_crash_after_an_unrecorded_send_is_never_replayed(tmp_path):
    key, qwen = judged(tmp_path, "trace")
    fleet = Fleet({URLS[0]: lambda: sdk_error(APIConnectionError, ConnectError)})
    ticks(make(tmp_path, fleet))  # attempt-0: known unsent
    # A crash after attempt-1 was journaled but before its outcome: it may have been sent.
    (qwen / "sample-0-attempt-1-intent.json").write_text((qwen / "sample-0-attempt-0-intent.json").read_text())
    status = ticks(make(tmp_path, fleet), 2)
    failure = read(qwen / sj.FAILURE)
    assert failure["error"] == "RuntimeError" and "Ambiguous" in failure["message"] and "score" not in failure
    assert fleet.calls == [URLS[0]] and status["failed"] == 1 and pending(tmp_path) == []
    assert not (qwen / "result.json").exists() and (qwen / "sample-0-attempt-0-outcome.json").exists()


@pytest.mark.parametrize(
    "error, failure, status_code",
    [
        (lambda: sdk_error(APITimeoutError, ReadTimeout), "RuntimeError", None),  # may have been processed
        (lambda: Rejected("context too long"), "Rejected", 400),  # a true 4xx
        (lambda: Unavailable("loading"), None, 503),  # an explicit retryable refusal: deferred
        # The replica unloaded the model inside the readiness TTL: explicitly not processed.
        (lambda: NotFoundError("Not Found", {"error": {"code": "model_not_found"}}), None, 404),
        (lambda: NotFoundError("Error code: 404 - The model `Qwen` does not exist."), None, 404),  # vLLM text
        (lambda: NotFoundError("Not Found"), "NotFoundError", 404),  # unidentified 404: terminal config failure
    ],
    ids=["read_timeout", "4xx", "503", "404_model_not_found_code", "404_vllm_model_missing", "404_unidentified"],
)
def test_only_confirmed_unsent_failures_stay_pending(tmp_path, error, failure, status_code):
    key, qwen = judged(tmp_path, "trace", qwen_urls=URLS[:1])
    fleet = Fleet({URLS[0]: error})
    ticks(make(tmp_path, fleet), 2)
    assert fleet.calls == [URLS[0]] and not (qwen / "result.json").exists()  # never re-sent, never scored
    if failure is None:
        assert read(qwen / "sample-0-attempt-0-outcome.json")["status_code"] == status_code
        assert pending(tmp_path) == [key] and not (qwen / sj.FAILURE).exists()
    else:
        record = read(qwen / sj.FAILURE)
        assert (record["error"], record["status_code"]) == (failure, status_code) and "score" not in record
        assert pending(tmp_path) == [] and "unsent" not in read(qwen / "sample-0-attempt-0-outcome.json")


def test_a_ticket_write_in_progress_is_skipped_while_another_ticket_drains(tmp_path):
    key, qwen = judged(tmp_path, "trace")
    queue = tmp_path / sj.SPOOL / "pending"
    temp = queue / f"{sj.sha256('being-enqueued')}.tmp"  # immutable_json mid-write, or a crash leftover
    temp.write_text('{"schema_version": 1, "ke')
    fleet = Fleet()
    status = ticks(make(tmp_path, fleet), 2)
    assert read(qwen / "result.json")["status"] == "resolved" and fleet.calls == [URLS[0]]
    assert pending(tmp_path) == [] and status["errors"] == [] and status["pending"] == 0
    assert temp.read_text() == '{"schema_version": 1, "ke'  # never removed by the worker
    for name in ("notes.tmp", f"{key}.json.tmp", f"{'G' * 64}.tmp", f"{key}.bak"):  # foreign guards hold
        (queue / name).write_text("{}")
        with pytest.raises(ValueError, match="Foreign"):
            ticks(make(tmp_path, fleet))
        (queue / name).unlink()


class Gate:
    """A replica holding its completion until released: a judgment genuinely in flight."""

    def __init__(self):
        self.started, self.release, self.completions = asyncio.Event(), asyncio.Event(), self

    async def create(self, **request):
        self.started.set()
        await self.release.wait()
        return Raw(QWEN_TEXT)


@pytest.mark.parametrize("inflight", [True, False], ids=["in_flight", "idle"])
def test_sigterm_finishes_in_flight_judgments_then_exits_143_unless_complete(tmp_path, monkeypatch, inflight):
    qwen = judged(tmp_path, "trace", qwen_urls=URLS[:1])[1] if inflight else None

    async def go():
        loop, handlers, gate, ticked = asyncio.get_running_loop(), {}, Gate(), asyncio.Event()
        monkeypatch.setattr(loop, "add_signal_handler", lambda sig, callback: handlers.setdefault(sig, callback))
        monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: handlers.pop(sig))
        w = sj.Worker(
            tmp_path, 4, client_factory=lambda urls: gate, tokenizer_factory=lambda *_: Tokenizer(), fetch=Fleet().fetch
        )
        tick = w.tick

        async def observed(**options):
            status = await tick(**options)
            ticked.set()
            return status

        w.tick = observed
        served = asyncio.create_task(sj.serve(w, poll_seconds=0.01))
        await (gate.started.wait() if inflight else ticked.wait())
        handlers[signal.SIGTERM]()  # the handler serve installed
        assert w.stopping and len(w.inflight) == int(inflight)
        gate.release.set()
        return await served, w

    code, w = asyncio.run(go())
    assert code == 143 and not w.inflight and not (tmp_path / sj.SPOOL / sj.COMPLETE).exists()
    if inflight:  # the in-flight judgment finished and recorded its outcome before the exit
        assert w.completed == 1 and read(qwen / "result.json")["status"] == "resolved" and pending(tmp_path) == []
    assert sj.exit_code(w, {"complete": True}) == 0  # only a true closure+drain succeeds after SIGTERM


@pytest.mark.parametrize("retire", [False, True], ids=["complete", "retired"])
def test_native_lifecycle_closure_records_missing_primary_and_drains(run, retire):  # noqa: F811
    journal = run / "att-2"
    launch = run / "logical" / "attempts" / "att-2" / "launch" / "native-original.json"
    launch.write_text(json.dumps(standard(journal, **SECONDARY_LANE)))
    done, done_qwen = judged(journal, "done")
    hole = sj.enqueue_secondary(config(journal, qwen_urls=URLS), "hole", "P", "never judged")["key"]
    fleet, spool = Fleet(), journal / sj.SPOOL
    status = ticks(make(journal, fleet), 2)
    assert (status["completed"], status["waiting_primary"], status["closed"]) == (1, 1, False)
    with pytest.raises((OSError, ValueError)):
        lifecycle.drained(str(journal), lane="secondary")

    (spool / sj.CLOSED).write_text(json.dumps({"schema_version": 1, "primary_final": True}))  # not canonical
    status = ticks(make(journal, fleet))
    assert status["errors"][0]["file"] == sj.CLOSED and status["waiting_primary"] == 1 and not status["complete"]
    (spool / sj.CLOSED).unlink()

    outcome = {"status": "RUN_CANCELLED", "reason": "USER_PAUSE"} if retire else STATUS["outcome"]
    closed = lifecycle.close({**STATUS, "outcome": outcome}, str(run / "logical"), str(journal), retire, "secondary")
    assert closed["result"] == "CLOSED"
    with pytest.raises(RuntimeError, match="closed"):
        sj.enqueue_secondary(config(journal, qwen_urls=URLS), "late", "P", "late proof")

    status = asyncio.run(make(journal, fleet).run(poll_seconds=0.01))  # a restarted worker finishes
    assert status["complete"] and (status["pending"], status["inflight"], status["errors"]) == (0, 0, [])
    missing = read(journal / hole / "qwen" / sj.FAILURE)
    assert missing["error"] == sj.MISSING_PRIMARY and not (journal / hole / "qwen" / "result.json").exists()
    complete = read(spool / sj.COMPLETE)
    assert (complete["results"], complete["failures"], complete["closure"]) == (1, 1, read(spool / sj.CLOSED))
    assert lifecycle.drained(str(journal), lane="secondary") == {"result": "DRAINED"}
    assert fleet.calls == [URLS[0]] and read(done_qwen / "result.json")["status"] == "resolved"
