"""Close and observe the Sol Batch journal of one completed native Nemotron logical run.

close: stdin is the top-level ``manage status`` JSON of the submission that owns the run. Publishes the
immutable <journal>/sol-batch/producer-closed.json only for a released RUN_COMPLETE/TARGET_REACHED owned
by the logical-run.json active physical attempt, and only if <journal> is one of the batch_only journals
that native_sol_observer.journals() resolves from that attempt's launch/native-original.json. Equal
retries return CLOSED and keep the published bytes; a different existing marker is refused.
--retire (operator assertion that the run will have no future producers) instead accepts only a released
RUN_CANCELLED with reason USER_PAUSE or CANCEL and records it as retired=True with that native outcome.
Close must be coordinated with the logical run's operators: it cannot run while anyone plans or starts a
resume. Re-reading logical-run.json just before publication narrows, but does not remove, that race.
drained: exit 0 only if the worker finished a closed journal with nothing outstanding.
Artifacts are read without following a final symlink, and the sol-batch directory may not be a symlink.
--lane secondary applies the same gate to the worker-owned <journal>/qwen-secondary spool of a
native_sol_observer secondary_journals() journal; drained requires its complete.json to have int
pending == 0, int inflight == 0 and errors == [], and no committed pending/*.json ticket. Its close
publishes the marker while holding the spool's producers.lock exclusively (producers hold it shared),
so no new ticket can be committed after the closure.
"""

import argparse
import fcntl
import json
import os
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

from prime_rl.utils.elastic_execution.context import is_identity_token
from prime_rl.utils.elastic_execution.storage import atomic_json, decode_json, read_json

from .native_sol_observer import journals, secondary_journals

MARKER = "producer-closed.json"
COMPLETE = {"status": "RUN_COMPLETE", "reason": "TARGET_REACHED"}
RETIRABLE = [{"status": "RUN_CANCELLED", "reason": reason} for reason in ("USER_PAUSE", "CANCEL")]
LARGE_JSON_BYTES = 4 << 20  # full archived native-original.json and a growing logical-run.json
LANES = {  # lane: (spool, selected-journal label, drained files, drained int counters)
    "sol": (
        "sol-batch",
        "batch_only",
        ("status.json", "complete.json"),
        ("pending", "active_batches", "fast_api_outstanding"),
    ),
    "secondary": ("qwen-secondary", "secondary_judge", ("complete.json",), ("pending", "inflight")),
}
# secondary_judge's spool-wide producer lock and ticket queue (kept local: no worker import here).
PRODUCER_LOCKS = {"secondary": "producers.lock"}
QUEUES = {"secondary": "pending"}


def _spool(journal, lane="sol"):
    spool = Path(journal).resolve(strict=True) / LANES[lane][0]
    if spool.is_symlink() or not spool.is_dir():
        raise ValueError(f"journal has no {LANES[lane][0]} directory")
    return spool


@contextmanager
def _exclusive(path):
    """Holds the lane's stable producer lock exclusively: waits for in-flight producers, blocks new ones."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def close(status, logical_root, journal, retire=False, lane="sol"):
    logical = Path(logical_root).resolve(strict=True)
    descriptor = read_json(logical / "logical-run.json", LARGE_JSON_BYTES)
    run, key = descriptor["run_uid"], descriptor["active_attempt"]
    row = descriptor["attempts"][key]
    attempt = row.get("attempt_uid", key)  # a derived branch "<uid>.b<n>" names its physical attempt
    if row.get("branch_id") != key or not is_identity_token(attempt):
        raise ValueError("active row has no safe physical attempt")
    if (status.get("run_uid"), status.get("attempt_uid")) != (run, attempt) or status.get("owns_attempt") is not True:
        raise ValueError("status does not own the active physical attempt")
    if (
        status.get("outcome") not in (RETIRABLE if retire is True else [COMPLETE])
        or status.get("cleanup") != "RELEASED"
        or status.get("attempt_cleanup") != "RELEASED"
        or status.get("outcome_pending") is not False
        or status.get("evidence_pending") is not False
    ):
        raise ValueError(
            "run is not a released accepted outcome (complete, or cancelled with --retire) with settled evidence"
        )
    config = read_json(logical / "attempts" / attempt / "launch" / "native-original.json", LARGE_JSON_BYTES)
    spool, select = _spool(journal, lane), journals if lane == "sol" else secondary_journals
    if spool.parent not in {Path(bound).resolve() for bound in select(config)}:
        raise ValueError(f"journal is not a {LANES[lane][1]} journal of the active attempt")
    marker = dict(schema_version=1, run_uid=run, attempt_uid=attempt, branch_id=key)
    marker.update(dict(retired=True, **status["outcome"]) if retire is True else dict(success=True, **COMPLETE))
    lock = PRODUCER_LOCKS.get(lane)
    with _exclusive(spool / lock) if lock else nullcontext():
        if read_json(logical / "logical-run.json", LARGE_JSON_BYTES) != descriptor:
            raise ValueError("logical-run.json changed during close")
        atomic_json(spool / MARKER, marker, immutable=True)
    return dict(result="CLOSED", run_uid=run, attempt_uid=attempt)


def drained(journal, lane="sol"):
    spool, (_, _, files, counters) = _spool(journal, lane), LANES[lane]
    marker = read_json(spool / MARKER)
    outcome = {"status": marker.get("status"), "reason": marker.get("reason")}
    if marker.get("retired") is True:
        closed = outcome in RETIRABLE and "success" not in marker
    else:
        closed = marker.get("success") is True and outcome == COMPLETE and "retired" not in marker
    if not closed:
        raise ValueError("producer-closed marker is not a completed or explicitly retired closure")
    for name in files:
        state = read_json(spool / name)
        counts = (state.get(k) for k in counters)
        if state.get("errors") != [] or any(type(n) is not int or n != 0 for n in counts):
            raise ValueError(f"{name} is not drained")
        if lane == "sol" and "secondary_pending" in state:
            pending = state["secondary_pending"]
            if type(pending) is not int or pending != 0:
                raise ValueError(f"{name} still awaits secondary Qwen grades")
    queue = QUEUES.get(lane)
    if queue and any((spool / queue).glob("*.json")):  # e.g. a ticket committed after a stale complete.json
        raise ValueError(f"{queue}/ still holds committed tickets")
    return dict(result="DRAINED")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("close", "drained"))
    parser.add_argument("--journal", required=True)
    parser.add_argument("--logical-root")
    parser.add_argument("--retire", action="store_true", help="close: retire an explicitly stopped run")
    parser.add_argument("--lane", choices=tuple(LANES), default="sol", help="secondary: the qwen-secondary spool")
    args = parser.parse_args(argv)
    if (args.action == "close") != (args.logical_root is not None):
        parser.error("--logical-root is required by close and only valid with it")
    if args.retire and args.action != "close":
        parser.error("--retire is only valid with close")
    try:
        if args.action == "close":
            summary = close(decode_json(sys.stdin.read()), args.logical_root, args.journal, args.retire, args.lane)
        else:
            summary = drained(args.journal, args.lane)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(json.dumps(dict(result="REFUSED", reason=f"{type(error).__name__}: {error}"[:300])))
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
