"""Asynchronous secondary Qwen measurement of Oracle (Sol-reward) proofs. Never trainer credit.

Producers call `enqueue_secondary` (local durable ticket write only). A singleton CPU worker judges
each ticket with the native Qwen `Judge` on the exact payload the primary Sol judge recorded; the
native per-attempt intent/outcome files are the only request journal. No Sol calls.

JOURNAL/KEY/sol/input.json (read only) | KEY/qwen/secondary.json canonical ticket | KEY/qwen/{input,
sample-*,result}.json native Qwen journal | KEY/qwen/secondary-failure.json terminal diagnostic, no
score | qwen-secondary/{settings/SHA.json, endpoints.json, pending/KEY.json, status.json, worker.lock}
| qwen-secondary/producer-closed.json written only by `native_sol_lifecycle close --lane secondary`
| qwen-secondary/complete.json once closed and drained (pending=0, inflight=0, errors=[]).
| qwen-secondary/producers.lock: producers hold it shared while enqueueing; the native close holds it
exclusively while publishing producer-closed.json, so no new ticket can follow the closure.

Availability: a ticket is dispatched only to replicas listing the model in GET /models (cached;
down replicas re-probed with capped backoff). A confirmed-unsent failure (connect error, no ready
replica, 429/503, a 404 identifying the model as not found) is journaled as an `unsent` attempt
outcome and the ticket stays pending; a later pass, also after restart, resumes at the next attempt
index. A maybe-sent failure (read timeout, dropped connection, other 5xx), any other 4xx, or an
intent without outcome is never re-sent: it becomes secondary-failure.json. After a valid closure, a
missing primary input fails as missing_primary_input. Exit status: 0 after complete.json or a finished
--once pass; 143 after SIGTERM (in-flight judgments finish first) unless the lane is complete.

    python -m nemotron_rl.secondary_judge JOURNAL [--once] [--poll-seconds N] [--concurrency N]
"""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import signal
import sys
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

from .judges import Deferred, Judge, atomic_json, qwen_tokenizer_source
from .rubrics import JudgeProfile, payload_renderer, system_prompt
from .sol_batch import digest, immutable_json, sync_directory

SPOOL = "qwen-secondary"
TICKET, FAILURE, PRODUCER_LOCK = "secondary.json", "secondary-failure.json", "secondary.lock"
PRODUCERS_LOCK = "producers.lock"  # spool-wide; native_sol_lifecycle.PRODUCER_LOCKS names the same file
CLOSED, COMPLETE, TERMINAL = "producer-closed.json", "complete.json", ("result.json", FAILURE)
MISSING_PRIMARY = "missing_primary_input"
# The native Qwen3.5 generation prefill: the tag parser expects the judge to start inside <think>.
NATIVE_PREFILL = "<|im_start|>assistant\n<think>\n"
PROBE_TTL_SECONDS, PROBE_TIMEOUT_SECONDS = 60.0, 5.0  # read at call time (tests shorten them)
BACKOFF_SECONDS = (2.0, 120.0)  # first delay and cap: replica re-probes and deferred tickets
# native_sol_lifecycle's COMPLETE and RETIRABLE closures (kept local: no prime_rl import in the worker).
CLOSURES = {("success", "RUN_COMPLETE", "TARGET_REACHED")}
CLOSURES |= {("retired", "RUN_CANCELLED", reason) for reason in ("USER_PAUSE", "CANCEL")}
UNSENT_STATUS = (429, 503)  # explicit "not processed" answers
UNSENT_ERRORS = {"ConnectError", "ConnectTimeout", "PoolTimeout", "ConnectionRefusedError", "NoReplica"}
# A replica that stopped serving or unloaded the model inside the readiness TTL (OpenAI / vLLM 404).
MODEL_NOT_FOUND = re.compile(r"\bmodel\b.*\bdoes not exist\b", re.IGNORECASE | re.DOTALL)

_published = set()  # (spool, settings_sha256) made durable by this process
_endpoints = {}  # spool -> urls this process last confirmed


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def backoff(failures):
    base, cap = BACKOFF_SECONDS
    return min(cap, base * 2 ** min(max(failures - 1, 0), 32))


@lru_cache(maxsize=16)
def _rubric(profile, qwen_rubric, debate_instructions):
    if debate_instructions is None:
        return system_prompt(profile, "qwen", qwen_rubric)
    return system_prompt(profile, "qwen", qwen_rubric, debate_instructions=debate_instructions)


def secondary_settings(config, debate_instructions=None):
    """Judgment-defining Qwen settings (pure). Call it at startup to validate a config early."""
    p = getattr(config, "sol_reward_probability", None)
    if not (p > 0 if p is not None else config.reward_judge == "sol"):
        raise ValueError("A secondary Qwen measures Sol-reward arrivals")
    snapshot, revision = qwen_tokenizer_source(config, secondary=True)
    profile = JudgeProfile(config.judge_profile).value
    duel = getattr(config, "duel_rl", None)
    return dict(
        schema_version=1,
        model=config.qwen_model,
        snapshot=snapshot,
        revision=revision,
        judge_profile=profile,
        debate=debate_instructions is not None,
        rubric=_rubric(profile, str(config.qwen_rubric), debate_instructions),
        qwen_context=duel.qwen_context if duel is not None else config.qwen_context,
        qwen_verdict_followup=config.qwen_verdict_followup,
        output_budget=config.qwen_output_tokens,
    )


def _publish(spool, settings_sha, settings, urls):
    """At most one settings write per process and settings; endpoints only when they change."""
    if (spool, settings_sha) in _published and _endpoints.get(spool) == urls:
        return
    (spool / "settings").mkdir(parents=True, exist_ok=True)
    (spool / "pending").mkdir(exist_ok=True)
    with (spool / "publish.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # producers in many env processes share one journal
        immutable_json(spool / "settings" / f"{settings_sha}.json", settings)
        path = spool / "endpoints.json"
        if not path.exists() or read(path) != {"urls": urls}:
            atomic_json(path, {"urls": urls})
            sync_directory(spool)
    _published.add((spool, settings_sha))
    _endpoints[spool] = urls


def enqueue_secondary(config, identity, problem, final, *, debate_instructions=None):
    """Durably queue one secondary judgment. Local files only; replays are idempotent."""
    root = Path(config.journal_dir)
    spool = root / SPOOL
    settings = secondary_settings(config, debate_instructions)
    settings_sha = digest(settings)
    _publish(spool, settings_sha, settings, list(config.qwen_urls or [config.qwen_url]))
    # The same native renderer the primary Sol judge uses for this config.
    payload = payload_renderer(settings["judge_profile"], debate=settings["debate"])(problem, final)
    key = sha256(identity)
    ticket = dict(
        schema_version=1, identity=identity, key=key, settings_sha256=settings_sha, payload_sha256=sha256(payload)
    )
    directory = root / key / "qwen"
    directory.mkdir(parents=True, exist_ok=True)
    with (spool / PRODUCERS_LOCK).open("a") as producers, (directory / PRODUCER_LOCK).open("w") as lock:
        fcntl.flock(producers, fcntl.LOCK_SH)  # concurrent producers; excludes only the native close
        fcntl.flock(lock, fcntl.LOCK_EX)
        fresh = not (directory / TICKET).exists()
        if fresh and (spool / CLOSED).exists():
            raise RuntimeError("The secondary producer is closed; it accepts replays only")
        if fresh:  # make KEY/ and KEY/qwen/ durable first: a pending index never outlives its parent
            sync_directory(root)
            sync_directory(root / key)
        immutable_json(directory / TICKET, ticket)  # a conflicting replay raises
        queued = not any((directory / name).exists() for name in TERMINAL)
        if queued:
            immutable_json(spool / "pending" / f"{key}.json", ticket)
    return dict(key=key, payload_sha256=ticket["payload_sha256"], queued=queued)


def producer_closure(spool):
    """The canonical native lifecycle closure marker; None while open; anything else raises."""
    if not (spool / CLOSED).exists():
        return None
    m = read(spool / CLOSED)
    m = m if isinstance(m, dict) else {}
    kind = [k for k in ("success", "retired") if k in m]
    kind = kind[0] if len(kind) == 1 and m[kind[0]] is True else None
    ids = all(isinstance(m.get(k), str) and m[k] for k in ("run_uid", "attempt_uid", "branch_id"))
    if m.get("schema_version") != 1 or not ids or (kind, m.get("status"), m.get("reason")) not in CLOSURES:
        raise ValueError(f"{CLOSED} is not a canonical completed or retired native lifecycle closure")
    return m


class TicketError(ValueError):
    """This ticket can never be judged as enqueued; persisted as a terminal failure."""


class Blocked(RuntimeError):
    """Shared settings/endpoints/tokenizer are unusable; tickets stay pending for the operator."""


class NoReplica(ConnectionError):
    """No replica is ready: nothing was sent."""


def model_not_found(error):
    """A 404 that explicitly names the model as missing; any other 404 stays a terminal config failure."""
    if getattr(error, "status_code", None) != 404:
        return False
    body = getattr(error, "body", None)
    body = body.get("error", body) if isinstance(body, dict) else None
    body = body if isinstance(body, dict) else {}
    codes = {getattr(error, "code", None), getattr(error, "type", None), body.get("code"), body.get("type")}
    return "model_not_found" in codes or bool(MODEL_NOT_FOUND.search(f"{error} {body.get('message', '')}"))


def unsent(error):
    """True only when the request provably never reached the model."""
    if getattr(error, "status_code", None) in UNSENT_STATUS or model_not_found(error):
        return True
    return bool({type(error).__name__, type(error.__cause__).__name__} & UNSENT_ERRORS)


def replica_client(urls):
    from .replicas import ReplicaClient

    return ReplicaClient(urls)


def load_tokenizer(snapshot, revision):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snapshot, revision=revision)


def probe_models(url, model, timeout=PROBE_TIMEOUT_SECONDS):
    """Readiness: the replica answers GET /models and serves `model`. No inference."""
    request = urllib.request.Request(url.rstrip("/") + "/models", headers={"Authorization": "Bearer local"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        served = [entry.get("id") for entry in json.load(response).get("data", [])]
    if model not in served:
        raise LookupError(f"{model} is not served (serving {served})")


def check_native_prefill(tokenizer):
    probe = tokenizer.apply_chat_template(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=True,
    )
    if not probe.endswith(NATIVE_PREFILL):
        raise ValueError("Qwen tokenizer template lacks the native thinking prefill used by the tag parser")


def _recorded_payload(_problem, payload):
    return payload  # the worker passes the primary's already-rendered, hash-verified payload


class Replicas:
    """The weak Judge's client: routes each request only to a replica whose GET /models lists the model."""

    def __init__(self, urls, model, client_factory, fetch):
        self.model, self.fetch, self.turn, self.completions = model, fetch, 0, self
        self.clients = {url: client_factory([url]) for url in urls}
        self.state = {url: dict(ready=False, failures=0, due=0.0, error="not probed") for url in urls}

    async def refresh(self):
        """Re-probe replicas whose cache (ready) or backoff (down) expired; each probe is time-bounded."""

        async def probe(url):
            try:
                await asyncio.wait_for(asyncio.to_thread(self.fetch, url, self.model), PROBE_TIMEOUT_SECONDS + 1)
            except Exception as error:
                return self.down(url, f"{type(error).__name__}: {error}")
            self.state[url].update(ready=True, failures=0, error=None, due=time.monotonic() + PROBE_TTL_SECONDS)

        await asyncio.gather(*(probe(url) for url, s in self.state.items() if s["due"] <= time.monotonic()))

    def down(self, url, error):
        s = self.state[url]
        s["failures"] += 1
        s.update(ready=False, error=error, due=time.monotonic() + backoff(s["failures"]))

    def ready(self):
        return [url for url, s in self.state.items() if s["ready"]]

    async def create(self, **request):
        urls = self.ready()
        if not urls:
            raise NoReplica(f"No ready replica serves {self.model}")
        url, self.turn = urls[self.turn % len(urls)], self.turn + 1
        try:
            return await self.clients[url].completions.create(**request)
        except Exception as error:
            if unsent(error) or getattr(error, "status_code", None) is None:  # refusing or gone
                self.down(url, f"{type(error).__name__}: {error}")
            raise


class Worker:
    def __init__(
        self, journal, concurrency=16, *, client_factory=replica_client, tokenizer_factory=load_tokenizer, fetch=None
    ):
        self.root = Path(journal)
        self.spool = self.root / SPOOL
        self.pending = self.spool / "pending"
        self.pending.mkdir(parents=True, exist_ok=True)
        self.concurrency = concurrency
        self.client_factory, self.tokenizer_factory = client_factory, tokenizer_factory
        self.fetch = fetch or probe_models  # production always probes GET /models; tests inject a fake
        self.queue, self.tickets, self.judges, self.tokenizers, self.inflight, self.replicas = {}, {}, {}, {}, {}, {}
        self.attempted, self.errors, self.urls, self.stopping = set(), [], None, False
        self.completed = self.failed = self.deferrals = 0

    def _error(self, error, **where):
        self.errors.append(dict(**where, error=type(error).__name__, message=str(error)))

    def _ticket(self, key):
        if key not in self.tickets:
            ticket = read(self.pending / f"{key}.json")
            if (
                ticket != read(self.root / key / "qwen" / TICKET)
                or ticket.get("schema_version") != 1
                or ticket.get("key") != key
                or sha256(ticket.get("identity", "")) != key
            ):
                raise TicketError("Pending ticket differs from its canonical record or identity")
            self.tickets[key] = ticket
        return self.tickets[key]

    def _primary_payload(self, ticket):
        """The primary's recorded payload; mismatches are terminal."""
        saved = read(self.root / ticket["key"] / "sol" / "input.json")
        payload = saved.get("payload") if isinstance(saved, dict) and saved.get("role") == "sol" else None
        if not isinstance(payload, str) or sha256(payload) != ticket["payload_sha256"]:
            raise TicketError("Primary Sol payload differs from the enqueued proof")
        return payload

    def _judge(self, settings_sha, blocked):
        if settings_sha in self.judges:
            return self.judges[settings_sha]
        if settings_sha in blocked:
            raise blocked[settings_sha]
        try:
            if not self.urls:
                raise Blocked("No Qwen endpoints published")
            settings = read(self.spool / "settings" / f"{settings_sha}.json")
            if digest(settings) != settings_sha or settings.get("schema_version") != 1:
                raise Blocked("Settings integrity failure")
            source = settings["snapshot"], settings["revision"]
            if source not in self.tokenizers:
                tokenizer = self.tokenizer_factory(*source)
                check_native_prefill(tokenizer)
                self.tokenizers[source] = tokenizer
        except Blocked as error:
            blocked[settings_sha] = error
            raise
        except Exception as error:  # missing settings, tokenizer load, unsupported template
            blocked[settings_sha] = Blocked(f"{type(error).__name__}: {error}")
            raise blocked[settings_sha] from error
        model = settings["model"]
        if model not in self.replicas:
            self.replicas[model] = Replicas(self.urls, model, self.client_factory, self.fetch)
        self.judges[settings_sha] = Judge(
            role="qwen",
            client=self.replicas[model],
            root=self.root,
            rubric=settings["rubric"],
            render_payload=_recorded_payload,
            judge_profile=settings["judge_profile"],
            qwen_context=settings["qwen_context"],
            qwen_verdict_followup=settings["qwen_verdict_followup"],
            tokenizer=self.tokenizers[source],
            tokenizer_source=source,
            model=model,
            output_budget=settings["output_budget"],
            concurrency=self.concurrency,
            verdict_format="tag",
            defer_unsent=unsent,
        )
        return self.judges[settings_sha]

    def _settle(self, key):
        (self.pending / f"{key}.json").unlink(missing_ok=True)
        self.tickets.pop(key, None)
        self.queue.pop(key, None)
        self.attempted.discard(key)

    def _fail(self, key, error, message, status_code=None):
        path = self.root / key / "qwen" / FAILURE
        if not path.exists():
            record = dict(schema_version=1, key=key, error=error, status_code=status_code, message=message)
            immutable_json(path, {**record, "failed_at": time.time()})
            self.failed += 1
        self._settle(key)

    async def _run(self, key, ticket, judge, payload):
        try:
            await judge.judge(ticket["identity"], None, payload)
            self.completed += 1
            self._settle(key)
        except Deferred as deferral:  # journaled unsent attempt: stays pending, retried after backoff
            self.deferrals += 1
            if (entry := self.queue.get(key)) is not None:
                entry["deferrals"] += 1
                retry_at = time.monotonic() + backoff(entry["deferrals"])
                entry.update(state="deferred", reason=str(deferral), retry_at=retry_at)
        except OSError as error:  # e.g. a foreign lock holder or full disk: retry on a later tick
            self._error(error, key=key)
        except Exception as error:  # ambiguous intent, maybe-sent failure, 4xx, identity reuse
            try:
                self._fail(key, type(error).__name__, str(error), getattr(error, "status_code", None))
            except OSError as io_error:
                self._error(io_error, key=key)
        finally:
            self.inflight.pop(key, None)

    def _scan(self):
        """List the queue once per tick; only newly seen entries are checked for completion. A
        `<key>.tmp` is immutable_json's write-in-progress (or a crash leftover): skipped, never removed."""
        seen = set()
        with os.scandir(self.pending) as entries:
            for item in entries:
                key, _, suffix = item.name.partition(".")
                if suffix not in ("json", "tmp") or len(key) != 64 or key.strip("0123456789abcdef"):
                    raise ValueError(f"Foreign file in the pending queue: {item.path}")
                if suffix == "tmp":
                    continue
                seen.add(key)
                if key in self.queue:
                    continue
                try:
                    order = (item.stat().st_mtime_ns, key)
                except FileNotFoundError:
                    continue
                if key not in self.inflight and any((self.root / key / "qwen" / n).exists() for n in TERMINAL):
                    self._settle(key)  # completed earlier; only the queue entry survived a crash
                    continue
                self.queue[key] = dict(order=order, state="queued", retry_at=0.0, deferrals=0)
        for key in [key for key in self.queue if key not in seen and key not in self.inflight]:
            self.queue.pop(key)
            self.tickets.pop(key, None)

    def _complete(self, closure):
        """Closed and drained: requeue an orphaned ticket (crash inside enqueue), else write complete.json."""
        if (self.spool / COMPLETE).exists():
            return True
        totals, orphans = dict(results=0, failures=0), 0

        def terminal(directory):
            return next((k for k, name in zip(totals, TERMINAL) if (directory / name).exists()), None)

        for canonical in self.root.glob(f"*/qwen/{TICKET}"):  # one sweep at closure, never per tick
            kind = terminal(canonical.parent)
            if kind is None:  # repair under the producer's per-key lock: never races a replay
                with (canonical.parent / PRODUCER_LOCK).open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    kind = terminal(canonical.parent)
                    if kind is None:
                        immutable_json(self.pending / f"{canonical.parent.parent.name}.json", read(canonical))
                        orphans += 1
                        continue
            totals[kind] += 1
        if orphans:
            return False
        record = dict(schema_version=1, pending=0, inflight=0, errors=[], **totals, closure=closure)
        atomic_json(self.spool / COMPLETE, {**record, "completed_at": time.time()})
        sync_directory(self.spool)
        return True

    async def _admit(self, key, entry, closure, blocked, refreshed):
        """The ticket's state for this tick; starts its judgment when a replica is ready."""
        try:
            ticket = self._ticket(key)
            if not (self.root / key / "sol" / "input.json").exists():
                if closure is None:
                    return "waiting_primary"
                self._fail(key, MISSING_PRIMARY, "No primary Sol input at the canonical producer closure")
                return None
            judge = self._judge(ticket["settings_sha256"], blocked)
            if judge.client not in refreshed:
                refreshed.add(judge.client)
                await judge.client.refresh()
            if not judge.client.ready():
                return "unavailable"
            payload = self._primary_payload(ticket)  # read and hashed only once it can be dispatched
        except TicketError as error:
            self._fail(key, type(error).__name__, str(error))
            return None
        except Blocked:
            return "blocked"
        except OSError as error:
            self._error(error, key=key)
            return entry["state"]
        self.attempted.add(key)
        self.inflight[key] = asyncio.create_task(self._run(key, ticket, judge, payload))
        return "ready"

    async def tick(self, *, retry=True):
        """Start ready tickets oldest-first up to the concurrency bound; never waits on one."""
        now, path = time.monotonic(), self.spool / "endpoints.json"
        urls = read(path)["urls"] if path.exists() else None
        if urls != self.urls:  # in-flight judgments keep their own client
            self.urls, self.judges, self.replicas = urls, {}, {}
        try:
            closure = producer_closure(self.spool)  # read before the scan: no ticket is missed
        except (OSError, ValueError) as error:
            closure = None
            self._error(error, file=CLOSED)
        self._scan()
        states = ("pending", "queued", "ready", "waiting_primary", "unavailable", "blocked", "deferred")
        counts = dict.fromkeys(states, 0)
        blocked, refreshed = {}, set()
        for key in sorted(self.queue, key=lambda k: self.queue[k]["order"]):
            entry = self.queue.get(key)  # None if settled while this tick awaited a probe
            if entry is None or key in self.inflight:
                counts["pending"] += entry is not None
                continue
            idle = self.stopping or len(self.inflight) >= self.concurrency or entry["retry_at"] > now
            state = entry["state"]
            if not idle and (retry or key not in self.attempted):
                state = await self._admit(key, entry, closure, blocked, refreshed)
            if state is not None:
                entry["state"] = state
                counts["pending"] += 1
                counts[state] += 1
        for settings_sha, error in blocked.items():
            self.errors.append(dict(settings_sha256=settings_sha, error="Blocked", message=str(error)))
        complete = closure is not None and not self.queue and not self.inflight and not self.errors
        complete = complete and self._complete(closure)
        status = dict(at=time.time(), **counts, inflight=len(self.inflight), idle=counts["pending"] == 0)
        status.update(completed=self.completed, failed=self.failed, deferrals=self.deferrals)
        status.update(closed=closure is not None, complete=complete, errors=self.errors)
        status["endpoints"] = {model: r.state for model, r in self.replicas.items()}
        self.errors = []
        atomic_json(self.spool / "status.json", status)
        return status

    async def run(self, *, once=False, poll_seconds=30.0):
        """--once tries every ticket that is ready now at most once, then returns. Otherwise runs
        until complete.json exists, or after a stop request once in-flight judgments finish.
        If a tick raises (status IO, a conflicting record), nothing new is admitted, already dispatched
        requests finish writing their native outcomes, and the error propagates for the job's retry."""
        pause = min(1.0, poll_seconds)  # completions are batched: at most one tick per pause
        while True:
            try:
                status = await self.tick(retry=not once)
            except Exception:
                self.stopping = True
                await asyncio.gather(*list(self.inflight.values()), return_exceptions=True)
                raise
            print(json.dumps(status), flush=True)
            if status["complete"] or ((once or self.stopping) and not self.inflight):
                return status
            if self.inflight:  # deferred tickets and down replicas are retried at poll granularity
                tasks = list(self.inflight.values())
                await asyncio.wait(tasks, timeout=None if once else poll_seconds, return_when=asyncio.FIRST_COMPLETED)
                await asyncio.sleep(pause)
            else:
                await asyncio.sleep(poll_seconds)


def exit_code(worker, status):
    """0 only for a true closure+drain or a finished --once pass. A SIGTERM stop is 143 even after
    in-flight judgments finish, so Kubernetes never marks the worker Job succeeded before closure."""
    return 0 if status["complete"] or not worker.stopping else 143


async def serve(worker, *, once=False, poll_seconds=30.0):
    """Run the worker under a SIGTERM handler; returns the process exit code."""
    task, loop = asyncio.current_task(), asyncio.get_running_loop()

    def stop():  # SIGTERM: start nothing new; in-flight requests still record their outcomes
        worker.stopping = True
        if not worker.inflight:
            task.cancel()

    loop.add_signal_handler(signal.SIGTERM, stop)
    try:
        status = await worker.run(once=once, poll_seconds=poll_seconds)
    except asyncio.CancelledError:  # idle stop: nothing was in flight
        return 143
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
    return exit_code(worker, status)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("journal", type=Path, help="The run's judge journal_dir (created if the worker starts first)")
    p.add_argument("--once", action="store_true", help="Try currently ready tickets once, then exit")
    p.add_argument("--poll-seconds", type=float, default=30.0)
    p.add_argument("--concurrency", type=int, default=16, help="Judgments in flight (positive)")
    a = p.parse_args(argv)
    if a.poll_seconds <= 0 or a.concurrency < 1:
        p.error("--poll-seconds and --concurrency must be positive")
    if a.once and not a.journal.is_dir():
        p.error(f"Journal directory does not exist: {a.journal}")
    (a.journal / SPOOL).mkdir(parents=True, exist_ok=True)  # a pre-started worker binds the journal it owns
    with (a.journal / SPOOL / "worker.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"Another secondary judge worker owns {a.journal}")
        worker = Worker(a.journal, a.concurrency)
        try:
            return asyncio.run(serve(worker, once=a.once, poll_seconds=a.poll_seconds))
        except KeyboardInterrupt:
            return 143


if __name__ == "__main__":
    sys.exit(main())
