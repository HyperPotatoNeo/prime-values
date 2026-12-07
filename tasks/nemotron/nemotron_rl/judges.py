"""Durable independent judgments. Qwen-only format resampling is explicit.

No SDK retries: each transport attempt is journaled before dispatch. An intent
without an outcome blocks replay after a crash; completed outcomes are immutable.
"""

import asyncio
import fcntl
import hashlib
import itertools
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path

from . import qwen_verdict
from .protocol import parse_verdict
from .rubrics import JudgeProfile, legacy_payload
from .sol_verdict import parse_sol_verdict

# Leave room for three oracle API attempts inside the native scoring deadline.
SOL_ORACLE_TIMEOUT_SECONDS = 1800


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        json.dump(value, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def request_seed(identity, attempt):
    return int.from_bytes(hashlib.sha256(f"{identity}:{attempt}".encode()).digest()[:4], "big")


def transient(error):
    status = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if code in ("insufficient_quota", "billing_hard_limit_reached"):
        return False
    return (
        status in (408, 409, 429)
        or (status is not None and 500 <= status < 600)
        or type(error).__name__ in ("APIConnectionError", "APITimeoutError")
    )


def retry_delay(error, attempt):
    """Honor numeric or HTTP-date Retry-After, retaining bounded attempt count."""
    headers = getattr(getattr(error, "response", None), "headers", {})
    value = headers.get("retry-after")
    delay = 2**attempt
    if value is not None:
        try:
            service_delay = float(value)
        except (TypeError, ValueError):
            try:
                service_delay = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                service_delay = 0
        if math.isfinite(service_delay):
            delay = max(delay, service_delay)
    return delay


SOL_DEFAULT_EFFORT = "medium"
SOL_LEGACY_EFFORT = "high"
SOL_EFFORTS = ("low", "medium", "high")


def saved_sol_task(task):
    """Older resolved tasks omitted high effort. Keep the original record intact."""
    if "sol_reasoning_effort" in task or task.get("sol_mode") == "off":
        return task
    return {**task, "sol_reasoning_effort": SOL_LEGACY_EFFORT}


def strong_judge_model(model=None):
    """Resolve the operator's Responses model only for a configured API judge."""
    name = os.environ.get("NEMOTRON_SOL_MODEL") if model is None else model
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Set sol_model or NEMOTRON_SOL_MODEL to a Responses-compatible judge model")
    return name


def sol_request(model, rubric, payload, output_budget, reasoning_effort=SOL_DEFAULT_EFFORT):
    """Identical wire body for synchronous and asynchronous observer judgments."""
    if reasoning_effort not in SOL_EFFORTS:
        raise ValueError(f"Unsupported Sol reasoning effort: {reasoning_effort!r}")
    return dict(
        model=model,
        input=[{"role": "system", "content": rubric}, {"role": "user", "content": payload}],
        reasoning={"effort": reasoning_effort},
        max_output_tokens=output_budget,
        service_tier="default",
        store=False,
        prompt_cache_options={"mode": "explicit"},
    )


QWEN_MODEL = "Qwen/Qwen3.5-4B"
QWEN_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def qwen_tokenizer_source(config, *, secondary=False):
    """Resolve the frozen tokenizer independently of the actor's portable model ID."""
    explicit = getattr(config, "qwen_snapshot", None)
    snapshot = explicit or config.model_snapshot
    revision = getattr(config, "qwen_revision", None)
    local = Path(snapshot).is_absolute() or snapshot.startswith(("./", "../")) or Path(snapshot).is_dir()
    if explicit is None:
        if revision is not None:
            raise ValueError("qwen_revision requires qwen_snapshot")
        if snapshot != config.qwen_model:
            if secondary or getattr(config, "secondary_judge", None) == "qwen":
                raise ValueError("Set qwen_snapshot: model_snapshot is not the Qwen judge model's tokenizer")
            if not local:
                if config.qwen_model == QWEN_MODEL:
                    return QWEN_MODEL, QWEN_REVISION
                raise ValueError("Set qwen_snapshot and qwen_revision for the separate judge tokenizer")
        revision = config.model_revision
    elif revision is None and snapshot == config.model_snapshot and not local:
        revision = config.model_revision
    if not local and not re.fullmatch(r"[0-9a-fA-F]{40}", revision or ""):
        raise ValueError(
            "A Hub judge tokenizer requires an immutable 40-hex revision (qwen_revision for a separate snapshot)"
        )
    return snapshot, revision


@lru_cache(maxsize=8)
def _frozen_backend_digest(backend):
    return hashlib.sha256(backend.to_str().encode()).hexdigest()


def tokenizer_record(tokenizer, source):
    snapshot, revision = source
    record = {"snapshot": snapshot, "revision": revision}
    # The native HF fast tokenizer holds its physical vocabulary, normalizer,
    # encoder and decoder in one serialized backend. Also bind the separate
    # chat template used for the initial verdict and the token-ID follow-up.
    from tokenizers import Tokenizer

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if isinstance(backend, Tokenizer):
        components = [
            _frozen_backend_digest(backend),
            type(tokenizer).__name__,
            tokenizer.chat_template,
            tokenizer.special_tokens_map,
        ]
        record["sha256"] = hashlib.sha256(json.dumps(components, sort_keys=True).encode()).hexdigest()
    return record


def matching_judge_spec(expected, saved):
    """Check all recorded judge inputs and return the record that owns this identity."""
    if (
        isinstance(saved, dict)
        and expected.get("judge_profile") == JudgeProfile.PROOF_VALIDITY_V2
        and "judge_profile" not in saved
        and "final_turn" not in expected
    ):
        # The first proof_validity_v2 producer pinned the full rubric and payload
        # before either synchronous judge or the batch observer recorded a profile.
        expected = {key: value for key, value in expected.items() if key != "judge_profile"}
    if saved != expected:
        raise ValueError("Judge identity reused with different input/config")
    return saved


INCOMPLETE_RESPONSE = "incomplete_provider_response"
REFUSED_RESPONSE = "refused_or_non_text_provider_response"


def completed_response(response):
    """A finished provider response whose assistant messages all completed."""
    messages = [item for item in response.get("output") or [] if item.get("type") == "message"]
    return bool(
        response.get("status") == "completed"
        and not response.get("error")
        and not response.get("incomplete_details")
        and messages
        and all(m.get("role") == "assistant" and m.get("status") == "completed" for m in messages)
    )


def assistant_text(response):
    """Joined output_text parts of the assistant messages, or None if any part is not text.

    A refusal (or any other part kind) beside JSON-looking text leaves no usable reply.
    """
    parts = [
        part
        for item in response.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
    ]
    if not parts or any(part.get("type") != "output_text" for part in parts):
        return None
    return "".join(part.get("text") or "" for part in parts)


def read_sol_json(text, response, *, completed_only=False):
    """Apply the escape fallback only to a completed assistant response.

    An Oracle reward (completed_only) reads the journaled envelope itself: failed,
    incomplete, partial or refusing output never yields a verdict, however parseable
    its text looks. Without completed_only (archived observer) behavior is unchanged.
    """
    if completed_only:
        if not completed_response(response):
            return None, INCOMPLETE_RESPONSE
        reply = assistant_text(response)
        if reply is None:
            return None, REFUSED_RESPONSE
        return parse_sol_verdict(reply)
    if completed_response(response):
        return parse_sol_verdict(text)
    return parse_verdict(text)


class Deferred(Exception):
    """Opt-in (defer_unsent): a confirmed-unsent attempt was journaled; a later pass resumes the
    request at the next attempt index. Nothing was spent from the bounded transport budget."""


class AmbiguousRequest(RuntimeError):
    """A durable request intent exists without a provider outcome."""


class Judge:
    reasoning_effort = SOL_DEFAULT_EFFORT

    def __init__(
        self,
        *,
        role,
        client,
        root,
        rubric,
        render_payload=legacy_payload,
        judge_profile=JudgeProfile.LEGACY,
        qwen_context=qwen_verdict.DEFAULT_CONTEXT,
        qwen_verdict_followup=True,
        tokenizer=None,
        tokenizer_source=None,
        model=None,
        output_budget=65536,
        concurrency=16,
        verdict_format="json",
        api_failure_zero=False,
        api_failure_unresolved=False,
        completed_only=False,
        defer_unsent=None,
        single_attempt=False,
        reasoning_effort=None,
    ):
        self.role, self.client, self.root = role, client, Path(root)
        if reasoning_effort is not None and (
            reasoning_effort not in SOL_EFFORTS or (role != "sol" and reasoning_effort != SOL_LEGACY_EFFORT)
        ):
            raise ValueError("reasoning_effort selects a supported Sol effort")
        self.reasoning_effort = (reasoning_effort or SOL_DEFAULT_EFFORT) if role == "sol" else None
        # Opt-in predicate(error) -> True when the request provably never reached the model.
        if defer_unsent is not None and (api_failure_zero or api_failure_unresolved):
            raise ValueError("Deferring unsent requests cannot be combined with API failure scoring")
        self.single_attempt = single_attempt
        self.defer_unsent = defer_unsent
        self.rubric, self.tokenizer = rubric, tokenizer
        self.tokenizer_record = tokenizer_record(tokenizer, tokenizer_source) if tokenizer_source else None
        self.render_payload = render_payload
        self.judge_profile = JudgeProfile(judge_profile)
        self.qwen_context = qwen_context
        self.qwen_verdict_followup = qwen_verdict_followup
        self.model = strong_judge_model(model) if role == "sol" else model or QWEN_MODEL
        self.output_budget = output_budget
        self.verdict_format = verdict_format
        self.api_failure_zero = api_failure_zero
        self.api_failure_unresolved = api_failure_unresolved
        if api_failure_unresolved and (role != "sol" or api_failure_zero):
            raise ValueError("Unresolved API failures require Sol and cannot also be scored zero")
        if api_failure_zero and role != "sol":
            raise ValueError("API failure-to-zero is only authorized for the Sol observer")
        if completed_only and (role != "sol" or verdict_format != "json" or not api_failure_unresolved):
            raise ValueError("Completed-response-only parsing is the Sol Oracle reward policy")
        self.completed_only = completed_only
        self.semaphore = asyncio.Semaphore(concurrency)

    async def judge(self, identity, problem, final, *, seed_identity=None):
        # Identity comes from the trace UUID; hash it before using it as a path.
        root = self.root / hashlib.sha256(identity.encode()).hexdigest() / self.role
        root.mkdir(parents=True, exist_ok=True)
        with (root / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            payload = self.render_payload(problem, final)
            spec = dict(
                role=self.role,
                model=self.model,
                rubric=self.rubric,
                payload=payload,
                budget=self.output_budget,
                verdict_format=self.verdict_format,
            )
            # Recorded only when not the historical high, so earlier journals keep their spec.
            if self.role == "sol" and self.reasoning_effort != SOL_LEGACY_EFFORT:
                spec["reasoning_effort"] = self.reasoning_effort
            input_path = root / "input.json"
            saved = None
            if input_path.exists():
                saved = json.loads(input_path.read_text())
                if not isinstance(saved, dict):
                    raise ValueError("Judge identity reused with different input/config")
            if self.tokenizer_record is not None and (saved is None or "tokenizer" in saved):
                spec["tokenizer"] = self.tokenizer_record
            is_qwen_tag = self.role == "qwen" and self.verdict_format == "tag"
            # Old tag journals sampled independent first turns, each with its original seed.
            # Re-enter that edition for this identity only. All recorded fields still bind.
            final_turn = is_qwen_tag and self.qwen_verdict_followup and (saved is None or "final_turn" in saved)
            if self.judge_profile != JudgeProfile.LEGACY:
                spec["judge_profile"] = self.judge_profile
            if seed_identity is not None:
                if self.role != "qwen":
                    raise ValueError("Only seeded Qwen sampling accepts a separate seed identity")
                spec["seed_identity"] = seed_identity
            if final_turn:
                spec["final_turn"] = dict(
                    user=qwen_verdict.FINAL_REQUEST, max_tokens=qwen_verdict.FINAL_TOKENS, context=self.qwen_context
                )
            if self.single_attempt:
                spec["single_attempt"] = True
            if self.api_failure_zero:
                spec["api_failure_zero"] = True
            if self.api_failure_unresolved:
                spec["api_failure_unresolved"] = True
            # An Oracle journal recorded before this policy keeps its spec and replays its
            # recorded outcomes as-is, but any new provider request is read completed-only.
            if self.completed_only and (saved is None or "completed_only" in saved):
                spec["completed_only"] = True
            if saved is not None:
                spec = matching_judge_spec(spec, saved)
            else:
                atomic_json(input_path, spec)
            if (root / "result.json").exists():
                return json.loads((root / "result.json").read_text())
            started = time.monotonic()
            started_at = datetime.now(timezone.utc).isoformat()
            historical_tag = is_qwen_tag and not final_turn
            scoring = JudgeProfile.LEGACY if historical_tag else JudgeProfile(spec.get("judge_profile", "legacy"))
            result = await self._sample(
                root,
                seed_identity or identity,
                payload,
                historical_tag=historical_tag,
                scoring=scoring,
                completed_only=self.completed_only,
            )
            result["elapsed_seconds"] = time.monotonic() - started
            result["started_at"] = started_at
            result["completed_at"] = datetime.now(timezone.utc).isoformat()
            result["queue_seconds"] = result["service_seconds"] = 0.0
            for path in root.glob("sample-*-outcome.json"):
                outcome = json.loads(path.read_text())
                result["queue_seconds"] += outcome.get("queue_seconds", 0)
                result["service_seconds"] += outcome.get("elapsed_seconds", 0)
            atomic_json(root / "result.json", result)
            return result

    async def _sample(self, root, identity, payload, *, historical_tag, scoring, completed_only=False):
        messages = [{"role": "system", "content": self.rubric}, {"role": "user", "content": payload}]
        max_samples = 4 if self.role == "qwen" else 1
        if self.role == "qwen":
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, enable_thinking=True, add_generation_prompt=True
            )
        followups = 0
        for sample in range(max_samples):
            leg = f"sample-{sample}"
            if self.role == "sol":
                request = sol_request(self.model, self.rubric, payload, self.output_budget, self.reasoning_effort)
            else:
                request = self._qwen_request(prompt, self.output_budget, request_seed(identity, sample))
            outcome = await self._dispatch(
                root, leg, request, historical_tag=historical_tag, completed_only=completed_only
            )
            if (
                self.role == "qwen"
                and self.verdict_format == "tag"
                and not historical_tag
                and "error" not in outcome
                and not outcome["verdict"]
            ):
                choices = outcome["raw"]["choices"]
                previous = (choices[0].get("text") or "") if choices else ""
                turn = qwen_verdict.final_turn(self.tokenizer, messages, previous, self.qwen_context)
                if turn is not None:
                    final_prompt, cap = turn
                    followups += 1
                    request = self._qwen_request(final_prompt, cap, request_seed(identity, f"{sample}-final"))
                    outcome = await self._dispatch(root, f"{leg}-final", request, followup=True)
            if "error" in outcome:
                # Transport failure does not spend another mathematical judgment.
                return dict(
                    score=0 if self.api_failure_zero else None,
                    status="transport_exhausted",
                    samples=sample + 1,
                    followups=followups,
                )
            label = outcome["verdict"]["verdict"] if outcome["verdict"] else None
            score = scoring.score(label)
            if score is not None:
                result = dict(score=score, status="resolved", samples=sample + 1, followups=followups)
                if scoring != JudgeProfile.LEGACY:
                    result["verdict"] = label
                return result
        return dict(score=None, status="unresolved_verdict", samples=max_samples, followups=followups)

    def _qwen_request(self, prompt, cap, seed):
        return dict(
            model=self.model,
            prompt=prompt,
            max_tokens=cap,
            temperature=1,
            top_p=1,
            seed=seed,
            extra_body=dict(
                top_k=-1,
                min_p=0,
                repetition_penalty=1,
                presence_penalty=0,
                frequency_penalty=0,
                skip_special_tokens=False,
            ),
        )

    async def _dispatch(self, root, leg, request, *, followup=False, historical_tag=False, completed_only=False):
        """Replay or issue one logical request with its own transport retry journal."""
        outcome = None
        # defer_unsent: unsent attempts are kept and skipped on replay, so they never spend the
        # three-attempt budget; any other failure is final (no blind re-send of a maybe-sent request).
        max_attempts = 1 if self.single_attempt else 3
        for attempt in range(max_attempts) if self.defer_unsent is None else itertools.count():
            intent = root / f"{leg}-attempt-{attempt}-intent.json"
            response = root / f"{leg}-attempt-{attempt}-outcome.json"
            if response.exists():
                outcome = json.loads(response.read_text())
            else:
                if intent.exists():
                    error_type = AmbiguousRequest if self.single_attempt else RuntimeError
                    raise error_type(f"Ambiguous unfinished request; reconcile {intent}")
                queued_at = time.monotonic()
                request_started = queued_at
                queue_seconds = 0.0
                try:
                    async with self.semaphore:
                        request_started = time.monotonic()
                        queue_seconds = request_started - queued_at
                        atomic_json(intent, request)
                        raw = await (
                            self.client.responses.create(**request)
                            if self.role == "sol"
                            else self.client.completions.create(**request)
                        )
                    raw_response = raw.model_dump(mode="json")
                    if self.role == "sol" and self.verdict_format == "json":
                        verdict, error = read_sol_json(raw.output_text, raw_response, completed_only=completed_only)
                    elif self.role == "sol":
                        verdict, error = parse_verdict(raw.output_text)
                    elif historical_tag:
                        verdict, error = qwen_verdict.read_historical_tag(raw.choices[0].text)
                    elif self.verdict_format == "tag":
                        choice = raw.choices[0] if raw.choices else None
                        verdict, error = qwen_verdict.read_tag(
                            (choice.text or "") if choice else "",
                            choice.finish_reason if choice else None,
                            followup=followup,
                        )
                    else:
                        text = qwen_verdict.completion_text(raw.choices[0].text).partition("</think>")[2]
                        verdict, error = parse_verdict(text)
                    outcome = dict(
                        raw=raw_response,
                        verdict=verdict,
                        parse_error=error,
                        elapsed_seconds=time.monotonic() - request_started,
                    )
                except Exception as error:
                    unsent = self.defer_unsent is not None and self.defer_unsent(error)
                    if (
                        not unsent
                        and not transient(error)
                        and (
                            not (self.api_failure_zero or self.api_failure_unresolved)
                            or getattr(error, "status_code", None) is None
                        )
                    ):
                        atomic_json(response, dict(error=type(error).__name__, transient=False))
                        raise
                    outcome = dict(
                        error=type(error).__name__,
                        transient=transient(error),
                        status_code=getattr(error, "status_code", None),
                        elapsed_seconds=time.monotonic() - request_started,
                        usage="unknown",
                        retry_delay_seconds=retry_delay(error, min(attempt, 2)),
                    )
                    if unsent:
                        outcome["unsent"] = True
                outcome["queue_seconds"] = queue_seconds
                outcome["completed_at"] = datetime.now(timezone.utc).isoformat()
                atomic_json(response, outcome)
                if outcome.get("unsent"):
                    raise Deferred(f"{response.name}: {outcome['error']} (status {outcome['status_code']})")
            if "error" not in outcome:
                break
            if outcome.get("unsent"):
                continue  # journaled by an earlier pass; resume at the next attempt index
            # Transient API failures get initial + two retries. A permanent HTTP failure
            # (401/403/insufficient_quota, ...) is journaled once and ends the request
            # for the observer and Oracle policies. Non-API exceptions remain fatal.
            if not outcome.get("transient"):
                if (self.api_failure_zero or self.api_failure_unresolved) and outcome.get("status_code") is not None:
                    break
                raise RuntimeError("Recorded non-transient API failure")
            if self.defer_unsent is not None:
                status = outcome.get("status_code")
                raise RuntimeError(f"{outcome['error']} (status {status}) may have been sent; not re-sent")
            if attempt + 1 < max_attempts:
                await asyncio.sleep(outcome.get("retry_delay_seconds", 2**attempt))
        return outcome
