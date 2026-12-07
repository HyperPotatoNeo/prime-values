"""Restartable CPU-only Batch observer, independent of the GPU campaign lifetime."""

import argparse
import fcntl
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

from openai import OpenAI

from .judges import atomic_json, read_sol_json, retry_delay, strong_judge_model, transient
from .protocol import parse_tag_verdict
from .rubrics import JudgeProfile
from .sol_batch import digest, immutable_json, publish_metrics, sync_directory, validate_delivery
from .sol_fast_pool import FastPool

TERMINAL = {"completed", "failed", "expired", "cancelled"}


def read(path):
    return json.loads(path.read_text())


def cache_write_tokens(row):
    """Provider-reported prompt-cache write tokens in one result row; cache reads do not count."""
    body = (row.get("response") or {}).get("body")
    usage = body.get("usage") if isinstance(body, dict) else None

    def total(value, counted=False):
        if isinstance(value, dict):
            return sum(
                total(v, counted or ("cache" in k.lower() and ("write" in k.lower() or "creation" in k.lower())))
                for k, v in value.items()
            )
        positive = counted and isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
        return value if positive else 0

    return total(usage)


def tag_result(body, judge_profile):
    """Qwen-identical tag contract: only visible output_text of completed assistant messages."""
    messages = [m for m in (body.get("output") or []) if m.get("type") == "message"]
    if body.get("status") != "completed" or any(
        m.get("role") != "assistant" or m.get("status") != "completed" for m in messages
    ):
        # A truncated or failed generation is unresolved even if it emitted a tag.
        return dict(score=None, status="unresolved_verdict", samples=1, parse_error="response_not_completed")
    text = "".join(c["text"] for m in messages for c in (m.get("content") or []) if c.get("type") == "output_text")
    verdict, error = parse_tag_verdict(text)
    label = verdict["verdict"] if verdict else None
    score = JudgeProfile(judge_profile).score(label)
    return dict(
        **({"verdict": label} if judge_profile != JudgeProfile.LEGACY and score is not None else {}),
        score=score,
        status="resolved" if score is not None else "unresolved_verdict",
        samples=1,
        parse_error=error,
    )


def response_result(
    row, failure_zero, judge_profile=JudgeProfile.LEGACY, verdict_format="json", *, completed_only=False
):
    response = row.get("response") or {}
    status = response.get("status_code")
    if status == 200:
        body = response["body"]
        if verdict_format == "tag":
            return tag_result(body, judge_profile), False
        text = (
            ""
            if completed_only
            else "".join(
                c["text"]
                for m in body.get("output", [])
                if m.get("type") == "message"
                for c in m.get("content", [])
                if c.get("type") == "output_text"
            )
        )
        verdict, error = read_sol_json(text, body, completed_only=completed_only)
        label = verdict["verdict"] if verdict else None
        score = JudgeProfile(judge_profile).score(label)
        return dict(
            **({"verdict": label} if judge_profile != JudgeProfile.LEGACY and score is not None else {}),
            score=score,
            status="resolved" if score is not None else "unresolved_verdict",
            samples=1,
            parse_error=error,
        ), False
    code = (row.get("error") or {}).get("code") or ((response.get("body") or {}).get("error") or {}).get("code")
    retry = (
        status in (408, 409, 429)
        or isinstance(status, int)
        and status >= 500
        or code in ("batch_expired", "batch_cancelled")
    ) and code not in ("insufficient_quota", "billing_hard_limit_reached")
    return dict(score=0 if failure_zero else None, status="transport_exhausted", samples=1), retry


class ObserverBlocked(RuntimeError):
    """Requires operator repair; durable pending requests must not become zeros."""


class ControlPlaneDeferred(Exception):
    """A bounded burst of explicitly rejected writes can safely be deferred."""


class RetryLater(Exception):
    pass


class Worker:
    def __init__(
        self,
        root,
        client,
        batch_size=256,
        max_active=256,
        flush_seconds=60,
        *,
        batch_only=False,
        medium_batch=False,
        model=None,
    ):
        self.root, self.client = Path(root), client
        self.spool = self.root / "sol-batch"
        self.batch_size, self.max_active, self.flush_seconds = batch_size, max_active, flush_seconds
        for name in ("pending", "batches", "cohorts", "retry"):
            (self.spool / name).mkdir(parents=True, exist_ok=True)
        policy = self.spool / "dispatch-policy.json"
        if medium_batch:
            if not batch_only:
                raise ObserverBlocked("Medium cutover requires Batch-only delivery")
            immutable_json(policy, {"schema_version": 1, "model": strong_judge_model(model), "effort": "medium"})
        self.medium_batch = policy.exists()
        self.medium_policy = read(policy) if self.medium_batch else {}
        if self.medium_batch and (
            not batch_only
            or set(self.medium_policy) != {"schema_version", "model", "effort"}
            or self.medium_policy.get("schema_version") != 1
            or self.medium_policy.get("effort") != "medium"
            or not isinstance(self.medium_policy.get("model"), str)
            or not self.medium_policy["model"]
            or (model is not None and model != self.medium_policy["model"])
        ):
            raise ObserverBlocked("Unsupported Batch dispatch policy or online fallback")
        self.fast_pool = None if batch_only else FastPool(self.root, client)

    def directory(self, key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid request identifier")
        return self.root / key / "sol"

    def check_ticket(self, ticket):
        if (self.directory(ticket["key"]) / "route.json").exists():
            raise ObserverBlocked("An online Sol judgment cannot be submitted through Batch")
        if self.fast_pool is None and (
            ticket.get("batch_only") is not True
            or ticket["request"].get("prompt_cache_options") != {"mode": "explicit"}
        ):
            raise ObserverBlocked("Batch-only worker requires an explicit no-cache Batch-only ticket")

    def medium_request(self, ticket):
        self.check_ticket(ticket)
        body = ticket["request"]
        if (
            digest(body) != ticket["request_sha256"]
            or body.get("model") != self.medium_policy["model"]
            or body.get("reasoning") not in ({"effort": "high"}, {"effort": "medium"})
            or body.get("store") is not False
            or set(body)
            != {"model", "input", "reasoning", "max_output_tokens", "service_tier", "store", "prompt_cache_options"}
            or not all(set(m) == {"role", "content"} and isinstance(m["content"], str) for m in body["input"])
        ):
            raise ObserverBlocked(f"Ticket {ticket['key']} is incompatible with the medium Sol dispatch policy")
        return {**body, "reasoning": {"effort": "medium"}}

    def verify_medium_input(self, folder):
        members = read(folder / "members.json")
        bindings = read(folder / "effective-requests.json")
        payload = (folder / "input.jsonl").read_bytes()
        if hashlib.sha256(payload).hexdigest() != members["sha256"] or bindings["sha256"] != members["sha256"]:
            raise ObserverBlocked("Effective Batch payload SHA-256 mismatch")
        lines = [json.loads(line) for line in payload.splitlines()]
        keys = [line["custom_id"] for line in lines]
        if keys != members["keys"] or len(set(keys)) != len(keys) or set(keys) != set(bindings["requests"]):
            raise ObserverBlocked("Invalid effective Batch membership")
        for line in lines:
            key = line["custom_id"]
            ticket = read(self.directory(key) / "ticket.json")
            body = self.medium_request(ticket)
            if (
                ticket["key"] != key
                or line != dict(custom_id=key, method="POST", url="/v1/responses", body=body)
                or bindings["requests"][key] != self.binding(ticket, body)
            ):
                raise ObserverBlocked("Effective input does not match the original ticket and dispatch receipt")
        return bindings["requests"]

    @staticmethod
    def binding(ticket, body):
        return dict(
            request_sha256=ticket["request_sha256"],
            effective_request_sha256=digest(body),
            effective_reasoning_effort=body["reasoning"]["effort"],
        )

    def create(self, tickets):
        for ticket in tickets:
            self.check_ticket(ticket)
            validate_delivery(ticket["verdict_format"], ticket.get("batch_only", False), ticket["api_failure_zero"])
        keys = [t["key"] for t in tickets]
        if len(set(keys)) != len(keys):
            raise ObserverBlocked("Duplicate Batch custom_id before dispatch")
        bodies = [self.medium_request(t) if self.medium_batch else t["request"] for t in tickets]
        folder = self.spool / "batches" / f"{time.time_ns()}-{uuid.uuid4().hex}"
        folder.mkdir()
        lines = [
            dict(custom_id=key, method="POST", url="/v1/responses", body=body)
            for key, body in zip(keys, bodies, strict=True)
        ]
        payload = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode()
        path = folder / "input.jsonl"
        with path.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        sha256 = hashlib.sha256(payload).hexdigest()
        if self.medium_batch:
            immutable_json(
                folder / "effective-requests.json",
                dict(
                    sha256=sha256, requests={t["key"]: self.binding(t, b) for t, b in zip(tickets, bodies, strict=True)}
                ),
            )
        # This is the commit marker for a prepared folder. A partial create owns no tickets.
        immutable_json(folder / "members.json", dict(keys=keys, sha256=sha256, created_at=time.time()))
        return folder

    def control_call(self, folder, label, call, reconcile, safe_repeat=False):
        receipt = folder / f"{label}.json"
        if receipt.exists():
            return read(receipt)
        for attempt in range(3):
            intent = folder / f"{label}-{attempt}-intent.json"
            outcome = folder / f"{label}-{attempt}-outcome.json"
            if outcome.exists():
                saved = read(outcome)
                if "result" in saved:
                    immutable_json(receipt, saved["result"])
                    return saved["result"]
                if not saved["retry"]:
                    raise ObserverBlocked(f"Control-plane rejection: {outcome}")
                if time.time() < saved["retry_at"]:
                    raise RetryLater()
                continue
            if intent.exists():
                matches = reconcile()
                if len(matches) == 1 or (safe_repeat and matches):
                    # Duplicate uploads consume no inference. Bind a single file;
                    # all uploads expire, including ambiguous unused copies.
                    result = matches[0].model_dump(mode="json")
                    immutable_json(outcome, dict(result=result))
                    immutable_json(receipt, result)
                    return result
                if not safe_repeat:
                    raise ObserverBlocked(f"Ambiguous submission; reconcile before replay: {intent}")
                immutable_json(outcome, dict(retry=True, retry_at=time.time(), reason="unconfirmed upload"))
                continue
            immutable_json(intent, dict(at=time.time()))
            try:
                result = call().model_dump(mode="json")
            except Exception as error:
                if safe_repeat and isinstance(error, OSError):
                    # Local file access can recover on the next poll. Keep the
                    # intent for reconciliation, not a permanent API rejection.
                    raise
                status = getattr(error, "status_code", None)
                # HTTP429 is an explicit rejected submission. 5xx and
                # connection failures may have created a batch: reconcile, never
                # assume that an HTTP error proves no billable work started.
                if safe_repeat or status in (400, 401, 403, 404, 422, 429):
                    immutable_json(
                        outcome,
                        dict(
                            retry=transient(error),
                            status=status,
                            code=getattr(error, "code", None),
                            retry_at=time.time() + max(60, retry_delay(error, attempt)),
                        ),
                    )
                    if transient(error):
                        raise RetryLater() from error
                raise ObserverBlocked(f"Control-plane failure; inspect {intent}") from error
            immutable_json(outcome, dict(result=result))
            immutable_json(receipt, result)
            return result
        raise ControlPlaneDeferred(f"Control-plane retry burst exhausted: {folder}/{label}")

    def existing_submission(self, folder):
        """Recover a provider Batch without uploading or issuing a create request."""
        receipt = folder / "submit.json"
        if receipt.exists():
            return read(receipt)["id"]
        for intent in sorted(folder.glob("submit-*-intent.json")):
            outcome = intent.with_name(intent.name.replace("-intent.json", "-outcome.json"))
            if outcome.exists():
                saved = read(outcome)
                if "result" in saved:
                    immutable_json(receipt, saved["result"])
                    return saved["result"]["id"]
                if saved.get("status") in (400, 401, 403, 404, 422, 429):
                    continue
                raise ObserverBlocked(f"Unproven submission outcome: {outcome}")
            file_id = read(folder / "upload.json")["id"]
            matches = [
                b for b in self.client.batches.list(limit=100) if (b.metadata or {}).get("observer_id") == folder.name
            ]
            if len(matches) != 1 or matches[0].input_file_id != file_id:
                raise ObserverBlocked(f"Ambiguous submission; reconcile before replay: {intent}")
            result = matches[0].model_dump(mode="json")
            immutable_json(outcome, dict(result=result))
            immutable_json(receipt, result)
            return result["id"]
        return None

    def release_unsent_legacy(self, folder):
        """A legacy create intent can only be reconciled, never replayed at high effort."""
        if not self.medium_batch or (folder / "effective-requests.json").exists() or self.existing_submission(folder):
            return False
        immutable_json(folder / "finished.json", dict(status="unsubmitted_released_for_medium_dispatch"))
        return True

    def submit(self, folder):
        if self.medium_batch and not (folder / "submit.json").exists():
            if not (folder / "effective-requests.json").exists():
                raise ObserverBlocked("Legacy input cannot create a new provider Batch")
            self.verify_medium_input(folder)
        name = f"sol-{folder.name}.jsonl"

        def upload():
            if self.fast_pool is None:
                for key in read(folder / "members.json")["keys"]:
                    self.check_ticket(read(self.directory(key) / "ticket.json"))
            if (
                hashlib.sha256((folder / "input.jsonl").read_bytes()).hexdigest()
                != read(folder / "members.json")["sha256"]
            ):
                raise ValueError("Batch input file integrity failure")
            with (folder / "input.jsonl").open("rb") as f:
                return self.client.files.create(
                    file=(name, f), purpose="batch", expires_after={"anchor": "created_at", "seconds": 7 * 86400}
                )

        file = self.control_call(
            folder,
            "upload",
            upload,
            lambda: [f for f in self.client.files.list(purpose="batch") if f.filename == name],
            safe_repeat=True,
        )
        batch = self.control_call(
            folder,
            "submit",
            lambda: self.client.batches.create(
                input_file_id=file["id"],
                endpoint="/v1/responses",
                completion_window="24h",
                metadata={"observer_id": folder.name},
                output_expires_after={"anchor": "created_at", "seconds": 30 * 86400},
            ),
            lambda: [
                b for b in self.client.batches.list(limit=100) if (b.metadata or {}).get("observer_id") == folder.name
            ],
        )
        return batch["id"]

    def finish(self, folder, batch):
        members = read(folder / "members.json")["keys"]
        rows = {}
        for field in ("output_file_id", "error_file_id"):
            file_id = getattr(batch, field)
            if not file_id:
                continue
            path = folder / f"{field}.jsonl"
            if not path.exists():
                data = self.client.files.content(file_id).content
                temp = path.with_suffix(".tmp")
                with temp.open("wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temp, path)
                sync_directory(folder)
            for line in path.read_bytes().split(b"\n"):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["custom_id"]
                if key not in members or key in rows:
                    raise ValueError("Unknown/duplicate Batch result owner")
                rows[key] = row
        if batch.status in ("cancelled", "expired"):
            counts = getattr(batch, "request_counts", None)
            successful = sum((r.get("response") or {}).get("status_code") == 200 for r in rows.values())
            if counts is not None and successful < counts.completed:
                raise RuntimeError("Terminal Batch completed responses are not yet available; refusing replay")
            # The API cancels unfinished members; completed responses remain immutable.
            code = "batch_cancelled" if batch.status == "cancelled" else "batch_expired"
            for key in set(members) - set(rows):
                rows[key] = dict(custom_id=key, error=dict(code=code))
        if set(rows) != set(members):
            # Whole-file validation failures execute no requests. A terminal
            # completed batch missing an owner is corruption, not a rejection.
            if batch.status != "failed" or rows:
                raise RuntimeError(f"Terminal batch lacks results: {folder}")
            errors = batch.model_dump(mode="json").get("errors") or {}
            codes = {e.get("code") for e in errors.get("data", [])}
            if codes and codes <= {"token_limit_exceeded"}:
                backoff = self.spool / "submission-backoff.json"
                previous = read(backoff) if backoff.exists() else {}
                atomic_json(
                    backoff,
                    dict(
                        after=max(previous.get("after", 0), time.time() + 300),
                        batch_size=max(1, min(previous.get("batch_size", self.batch_size), len(members) // 2)),
                    ),
                )
                for key in members:
                    atomic_json(self.spool / "retry" / f"{key}.json", dict(after=time.time() + 300))
                immutable_json(folder / "finished.json", dict(status="deferred_token_limit"))
                return
            atomic_json(folder / "blocked.json", dict(reason="batch_validation_failed", errors=errors))
            raise ObserverBlocked(f"Batch validation failed without executing requests: {folder}")
        failures = [r for r in rows.values() if (r.get("response") or {}).get("status_code") != 200]
        systemic = any((r.get("response") or {}).get("status_code") in (401, 403, 404) for r in failures)
        if systemic or (
            len(rows) >= 8 and len(failures) == len(rows) and all(not response_result(r, False)[1] for r in failures)
        ):
            atomic_json(folder / "blocked.json", dict(reason="all_requests_failed_permanently"))
            raise ObserverBlocked(f"Systemic request failure: {folder}")
        cache_writes = {
            key: written
            for key, row in rows.items()
            if (written := cache_write_tokens(row))
            and (
                (ticket := read(self.directory(key) / "ticket.json"))["verdict_format"] == "tag"
                or ticket.get("batch_only") is True
            )
        }
        if cache_writes:
            # Tag and batch_only (including JSON) tickets must not create provider cache
            # entries. Only known-positive reported writes block; absent usage fields are
            # not evidence of zero, merely nothing to enforce. Keep the downloaded
            # evidence, resolve nothing from this batch and stop further submission.
            immutable_json(folder / "cache-writes.json", cache_writes)
            raise ObserverBlocked(f"Provider cache writes reported for {len(cache_writes)} request(s): {folder}")

        bindings = {}
        if (folder / "effective-requests.json").exists():
            bindings = self.verify_medium_input(folder)
            uploaded = read(folder / "upload.json")["id"]
            submitted = read(folder / "submit.json")
            if submitted["id"] != batch.id or submitted["input_file_id"] != uploaded or batch.input_file_id != uploaded:
                raise ObserverBlocked("Provider Batch does not own the verified medium input")
            confirmation = self.spool / "medium-confirmed.json"
            checking_first = not confirmation.exists()
            confirmed = None
            for key, row in rows.items():
                response = row.get("response") or {}
                if response.get("status_code") != 200:
                    if checking_first and not response_result(row, False)[1]:
                        raise ObserverBlocked(f"Provider permanently rejected the first medium proof: {folder}/{key}")
                    continue
                body = response["body"]
                if checking_first:
                    # Hitting the authored output cap proves execution even when it yields no usable verdict.
                    ran = body.get("status") == "completed" or (
                        body.get("status") == "incomplete"
                        and (body.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
                    )
                    if not ran or body.get("error") is not None or row.get("error") is not None:
                        raise ObserverBlocked(f"Provider did not execute the first medium proof: {folder}/{key}")
                effort = (body.get("reasoning") or {}).get("effort")
                if effort != "medium" or body.get("model") != self.medium_policy["model"]:
                    raise ObserverBlocked("Provider returned an unexpected reasoning effort or model")
                details = (body.get("usage") or {}).get("input_tokens_details") or {}
                if type(details.get("cache_write_tokens")) is not int or details["cache_write_tokens"] != 0:
                    raise ObserverBlocked("Provider did not certify zero cache-write tokens")
                confirmed = dict(batch_id=batch.id, batch_folder=folder.name, key=key, **bindings[key])
            if confirmed and checking_first:
                immutable_json(confirmation, confirmed)

        for key, row in rows.items():
            unexecuted = (row.get("error") or {}).get("code") if not row.get("response") else None
            online = unexecuted == "batch_expired"
            if online and (expired := read(self.directory(key) / "ticket.json")).get("batch_only") is True:
                # A Batch-only ticket never enters the online pool. The tag study keeps
                # its bounded policy: expiry falls through and is archived below as one
                # of at most three Batch attempts. A JSON Batch-only member (fresh
                # Nemotron, api_failure_zero=True) was never executed, so it is
                # requeued through Batch like a cancellation: no attempt is consumed
                # and no zero is fabricated for queue delay.
                online = False
                if expired["verdict_format"] == "tag":
                    unexecuted = None
            if unexecuted in ("batch_expired", "batch_cancelled"):
                # Service scheduling did not produce a model response. Retain
                # the row in this batch's archive without consuming an API
                # inference retry or fabricating a rejection for queue delay.
                if online:
                    # Finished Batch files were downloaded/validated above. Only
                    # unexecuted expired members enter the periodic online pool.
                    immutable_json(self.directory(key) / "fast-api.json", dict(batch=folder.name))
                else:
                    atomic_json(self.spool / "retry" / f"{key}.json", dict(after=time.time() + 300))
                continue
            directory = self.directory(key)
            ticket = read(directory / "ticket.json")
            self.check_ticket(ticket)
            attempts = directory / "batch-attempts"
            attempts.mkdir(exist_ok=True)
            immutable_json(attempts / f"{folder.name}.json", row)
            if ticket["verdict_format"] not in ("json", "tag"):
                raise ValueError("Sol Batch requires the JSON or terminal tag verdict contract")
            result, retry = response_result(
                row,
                ticket["api_failure_zero"],
                ticket.get("judge_profile", "legacy"),
                ticket["verdict_format"],
                completed_only=ticket.get("completed_only", False),
            )
            result["request_sha256"] = ticket["request_sha256"]
            if bindings:
                result.update(bindings[key], batch_folder=folder.name)
            if retry and len(list(attempts.glob("*.json"))) < 3:
                atomic_json(self.spool / "retry" / f"{key}.json", dict(after=time.time() + 60))
            else:
                immutable_json(directory / "result.json", result)
                (self.spool / "pending" / f"{key}.json").unlink(missing_ok=True)
        immutable_json(folder / "finished.json", dict(status=batch.status))
        backoff = self.spool / "submission-backoff.json"
        if backoff.exists() and batch.status == "completed":
            previous = read(backoff)
            atomic_json(
                backoff,
                dict(
                    after=previous["after"],
                    batch_size=min(self.batch_size, 2 * previous.get("batch_size", self.batch_size)),
                ),
            )

    def release_rejected(self, folder):
        if not (folder / "operator-retry.json").exists():
            return False
        if (folder / "submit.json").exists():
            raise ValueError("Cannot release a submitted batch")
        intents = list(folder.glob("submit-*-intent.json"))
        for intent in intents:
            outcome = intent.with_name(intent.name.replace("-intent.json", "-outcome.json"))
            if not outcome.exists() or read(outcome).get("status") not in (400, 401, 403, 404, 422, 429):
                raise ValueError("Cannot release an ambiguous or successful submission")
        immutable_json(folder / "finished.json", dict(status="operator_released_rejected_submission"))
        return True

    def advance_batch(self, folder, errors, *, dispatch=False):
        try:
            if dispatch:
                batch_id = self.submit(folder)
            else:
                if self.release_unsent_legacy(folder):
                    return "finished"
                batch_id = self.existing_submission(folder)
                if batch_id is None:
                    return "finished" if self.release_rejected(folder) else "prepared"
            batch = self.client.batches.retrieve(batch_id)
            atomic_json(folder / "status.json", batch.model_dump(mode="json"))
            if batch.status in TERMINAL:
                self.finish(folder, batch)
                return "finished"
            return "submitted"
        except RetryLater:
            pass
        except ControlPlaneDeferred:
            # No batch was created: retain evidence, release members, and retry a fresh burst after cooldown.
            backoff = self.spool / "submission-backoff.json"
            previous = read(backoff) if backoff.exists() else {}
            atomic_json(backoff, {**previous, "after": max(previous.get("after", 0), time.time() + 600)})
            sync_directory(self.spool)
            immutable_json(folder / "finished.json", dict(status="deferred_control_plane"))
            return "finished"
        except ObserverBlocked as error:
            atomic_json(folder / "blocked.json", dict(at=time.time(), reason=str(error)))
            errors.append(dict(batch=folder.name, error="ObserverBlocked", message=str(error)))
        except Exception as error:
            if not transient(error) and not isinstance(error, OSError):
                atomic_json(folder / "blocked.json", dict(at=time.time(), reason=type(error).__name__))
                errors.append(dict(batch=folder.name, error="ObserverBlocked", message=type(error).__name__))
            else:
                errors.append(
                    dict(batch=folder.name, error=type(error).__name__, status=getattr(error, "status_code", None))
                )
        return "active"

    def tick(self):
        owned, errors, prepared = set(), [], []
        active, medium_pending, blocked = 0, False, False
        # First reconcile every known or ambiguous submission. A later folder may contain
        # the provider result that stops dispatch of an earlier, still-unsent folder.
        for folder in sorted((self.spool / "batches").iterdir()):
            if not (folder / "members.json").exists() or (folder / "finished.json").exists():
                continue
            keys = read(folder / "members.json")["keys"]
            owned.update(keys)
            state = self.advance_batch(folder, errors)
            if state == "finished":
                continue
            active += 1
            # A successful provider poll supersedes an earlier ambiguous-submit diagnostic.
            # Downloaded terminal results and positive cache-write evidence still gate dispatch.
            if (folder / "blocked.json").exists():
                blocked = blocked or state != "submitted" or any(folder.glob("*_file_id.jsonl"))
            blocked = blocked or (folder / "cache-writes.json").exists()
            if state == "prepared":
                prepared.append((folder, len(keys)))
            elif self.medium_batch and (folder / "effective-requests.json").exists():
                medium_pending = True

        confirmation = self.spool / "medium-confirmed.json"
        for folder, count in prepared:
            if blocked:
                break
            if self.medium_batch and not confirmation.exists():
                if count != 1:
                    # No provider create was accepted or left ambiguous for this folder.
                    # Regroup its tickets under the single-proof limit on the next tick.
                    immutable_json(folder / "finished.json", dict(status="unsubmitted_released_for_first_confirmation"))
                    active -= 1
                    continue
                if medium_pending:
                    continue
                medium_pending = True
            state = self.advance_batch(folder, errors, dispatch=True)
            if state == "finished":
                active -= 1
            else:
                blocked = blocked or (folder / "blocked.json").exists()
        pending = sorted(set((self.spool / "pending").glob("*.json")), key=lambda p: p.stat().st_mtime)
        backoff = self.spool / "submission-backoff.json"
        limits = read(backoff) if backoff.exists() else {}
        limit = min(self.batch_size, limits.get("batch_size", self.batch_size))
        awaiting_confirmation = self.medium_batch and not confirmation.exists()
        if awaiting_confirmation:
            # The first normal queued proof verifies model, effort and reported cache writes.
            limit = 1
        eligible, size, oldest = [], 0, None
        for path in pending:
            key = path.stem
            if key in owned:
                continue
            if (self.directory(key) / "result.json").exists():
                path.unlink()
                continue
            if (self.directory(key) / "fast-api.json").exists():
                continue  # Expired stragglers belong exclusively to the online pool.
            retry = self.spool / "retry" / path.name
            if retry.exists() and read(retry)["after"] > time.time():
                continue
            ticket = read(path)
            if (
                ticket != read(self.directory(key) / "ticket.json")
                or digest(ticket["request"]) != ticket["request_sha256"]
            ):
                raise ValueError("Outbox request integrity failure")
            line_size = len(json.dumps(ticket, ensure_ascii=False).encode()) + 1024
            if line_size > 100_000_000:
                raise ValueError("Single request exceeds safe Batch file capacity")
            if size + line_size > 100_000_000 or len(eligible) >= limit:
                break
            oldest = path.stat().st_mtime if oldest is None else oldest
            eligible.append(ticket)
            size += line_size
        backoff = self.spool / "submission-backoff.json"
        can_submit = not blocked and (not backoff.exists() or read(backoff)["after"] <= time.time())
        if (
            can_submit
            and not (awaiting_confirmation and medium_pending)
            and eligible
            and active < self.max_active
            and (len(eligible) >= limit or time.time() - oldest >= self.flush_seconds)
        ):
            try:
                self.create(eligible)
            except ObserverBlocked as error:
                # All delivery checks precede creation of the folder. Keep the queue intact for repair.
                errors.append(dict(component="batch_preparation", error="ObserverBlocked", message=str(error)))
            else:
                active += 1
        if self.fast_pool is not None:
            errors.extend(self.fast_pool.tick())
        secondary_pending = 0
        try:
            secondary_pending = publish_metrics(self.root)
        except Exception as error:
            errors.append(dict(component="metrics", error=type(error).__name__))
        remaining = [p for p in pending if p.exists()]
        oldest_age = max((time.time() - p.stat().st_mtime for p in remaining), default=0)
        status = dict(
            at=time.time(),
            pending=len(remaining),
            oldest_pending_seconds=oldest_age,
            batch_size=limit,
            active_batches=active,
            fast_api_outstanding=len(self.fast_pool.futures) if self.fast_pool is not None else 0,
            secondary_pending=secondary_pending,
            errors=errors,
        )
        atomic_json(self.spool / "status.json", status)
        return status

    def finalize_if_drained(self):
        # Observe closure BEFORE the final scan. A producer can publish its last
        # tickets between a previous tick's scan and writing the close marker.
        if not (self.spool / "producer-closed.json").exists():
            return False
        status = self.tick()
        if any(status[k] for k in ("pending", "active_batches", "fast_api_outstanding", "secondary_pending", "errors")):
            return False
        atomic_json(self.spool / "complete.json", status)
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="The campaign's judge journal directory")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-active", type=int, default=256)
    p.add_argument("--poll-seconds", type=float, default=30)
    p.add_argument("--once", action="store_true")
    p.add_argument("--batch-only", action="store_true", help="Require Batch-only tickets and disable online recovery")
    p.add_argument(
        "--medium-batch",
        action="store_true",
        help="Bind unsent Batch-only tickets for the selected model to medium effort",
    )
    p.add_argument("--sol-model", help="Responses judge model for --medium-batch (or set NEMOTRON_SOL_MODEL)")
    p.add_argument("--wait-for", type=Path, help="Wait for campaign preparation without creating its output root")
    args = p.parse_args()
    if args.batch_size < 1 or args.max_active < 1 or args.poll_seconds <= 0:
        p.error("Batch, active and poll limits must be positive")
    if args.wait_for is not None and not args.wait_for.exists():
        print(json.dumps(dict(event="waiting_for_producer", ready=str(args.wait_for))), flush=True)
    while args.wait_for is not None and not args.wait_for.exists():
        time.sleep(args.poll_seconds)
    spool = args.root / "sol-batch"
    spool.mkdir(exist_ok=True, parents=True)
    with (spool / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker = Worker(
            args.root,
            OpenAI(max_retries=0, timeout=120),
            args.batch_size,
            args.max_active,
            batch_only=args.batch_only,
            medium_batch=args.medium_batch,
            model=args.sol_model,
        )
        while True:
            try:
                status = worker.tick()
                print(json.dumps(status), flush=True)
                if args.once:
                    return
                # Explicit operator close marker only after GPU producers stop;
                # never infer closure from an idle period between training steps.
                if not status["pending"] and not status["active_batches"] and worker.finalize_if_drained():
                    return
            except Exception as error:
                # Read/poll failures are safe to retry. Write intents above own
                # reconciliation; SDK retries are disabled for all writes.
                atomic_json(worker.spool / "worker-error.json", dict(at=time.time(), error=type(error).__name__))
                if args.once or not (transient(error) or isinstance(error, OSError)):
                    raise
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
