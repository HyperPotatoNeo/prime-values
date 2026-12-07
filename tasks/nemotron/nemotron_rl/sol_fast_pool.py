"""Periodic online recovery of unexecuted, expired Sol Batch members only."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .judges import retry_delay, transient
from .sol_batch import digest, immutable_json

# Online long-form judgments need the same 30-minute timeout as oracle scoring.
# Keep the observer deployable over older producer packages without that constant.
ONLINE_TIMEOUT_SECONDS = 1800


def recover(directory, client):
    # Imported lazily because the Batch worker also owns this pool.
    from .sol_batch_worker import response_result

    result_path = directory / "result.json"
    if result_path.exists():
        return
    if not (directory / "fast-api.json").exists():
        raise ValueError("Online recovery requires an expired Batch receipt")
    ticket = json.loads((directory / "ticket.json").read_text())
    if ticket["key"] != directory.parent.name or digest(ticket["request"]) != ticket["request_sha256"]:
        raise ValueError("Expired request identity mismatch")
    if ticket.get("batch_only"):
        raise ValueError("Batch-only tickets never use online recovery")
    if ticket["verdict_format"] != "json":
        raise ValueError("Online recovery requires the native JSON verdict contract")
    attempts = directory / "fast-attempts"
    attempts.mkdir(exist_ok=True)
    # Expiry is not an inference attempt; genuine earlier Batch API failures are.
    used = len(list((directory / "batch-attempts").glob("*.json")))
    for attempt in range(max(0, 3 - used)):
        intent = attempts / f"{attempt}-intent.json"
        outcome = attempts / f"{attempt}-outcome.json"
        if intent.exists() and json.loads(intent.read_text()) != ticket["request"]:
            raise ValueError("Online attempt request changed")
        if not outcome.exists():
            if intent.exists():
                raise RuntimeError(f"Ambiguous online request; reconcile before replay: {intent}")
            immutable_json(intent, ticket["request"])
            try:
                raw = client.with_options(timeout=ONLINE_TIMEOUT_SECONDS, max_retries=0).responses.create(
                    **ticket["request"]
                )
                saved = dict(row=dict(response=dict(status_code=200, body=raw.model_dump(mode="json"))))
            except Exception as error:
                saved = dict(
                    error=type(error).__name__,
                    retry=transient(error),
                    status=getattr(error, "status_code", None),
                    code=getattr(error, "code", None),
                    retry_at=time.time() + retry_delay(error, attempt),
                    usage="unknown",
                )
            immutable_json(outcome, saved)
        saved = json.loads(outcome.read_text())
        if "row" in saved:
            result, _ = response_result(saved["row"], ticket["api_failure_zero"], ticket.get("judge_profile", "legacy"))
            result["request_sha256"] = ticket["request_sha256"]
            immutable_json(result_path, result)
            return  # Rejections, uncertain and malformed verdicts are final too.
        if not saved["retry"]:
            raise RuntimeError(f"Online recovery needs attention: {outcome}")
        if attempt + 1 < 3 - used:
            time.sleep(max(0, saved["retry_at"] - time.time()))
    immutable_json(
        result_path,
        dict(
            score=0 if ticket["api_failure_zero"] else None,
            status="transport_exhausted",
            samples=1,
            request_sha256=ticket["request_sha256"],
        ),
    )


class FastPool:
    """Hourly pooled sweep; Batch polling and metric publication stay responsive.

    The parent holds the existing lifetime worker lock. Only these tasks write
    expired requests; the Batch dispatcher excludes their durable markers.
    """

    def __init__(self, root, client, *, interval=3600, concurrency=16):
        self.root, self.client = Path(root), client
        self.interval, self.next_sweep = interval, 0
        self.executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="sol-expired")
        self.futures, self.errors = {}, {}

    def tick(self):
        for key, future in list(self.futures.items()):
            if future.done():
                error = future.exception()
                if error is not None:
                    self.errors[key] = dict(component="fast_api", key=key, error=type(error).__name__)
                del self.futures[key]
        if time.time() >= self.next_sweep:
            self.next_sweep = time.time() + self.interval
            for path in sorted((self.root / "sol-batch/pending").glob("*.json")):
                key = path.stem
                directory = self.root / key / "sol"
                if (directory / "result.json").exists():
                    self.errors.pop(key, None)
                    continue
                if (directory / "fast-api.json").exists() and key not in self.futures and key not in self.errors:
                    self.futures[key] = self.executor.submit(recover, directory, self.client)
        return list(self.errors.values())
