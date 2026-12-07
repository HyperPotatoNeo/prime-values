"""Pinned categorical bucket, then uniform question sampling with replacement."""

import csv
import hashlib
import io
import math
import random

BUCKETS = ("0/16", "1-4/16", "5-9/16", "10-12/16", "13-16/16")
WEIGHTS = (0.2, 0.3, 0.2, 0.2, 0.1)


def membership(path, sha256, rows):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Bucket membership checksum mismatch")
    entries = list(csv.DictReader(io.StringIO(raw.decode())))
    by_id = {r["problem_uuid"]: r for r in rows}
    if len(entries) != len(by_id) or {e["problem_uuid"] for e in entries} != set(by_id):
        raise ValueError("Membership must cover the entire pinned dataset exactly once")
    pools = {b: [] for b in BUCKETS}
    for entry in entries:
        bucket = entry["bucket"]
        if bucket == "unresolved":
            continue
        accepted = int(entry["accepted"])
        expected = BUCKETS[
            0 if accepted == 0 else 1 if accepted <= 4 else 2 if accepted <= 9 else 3 if accepted <= 12 else 4
        ]
        if not 0 <= accepted <= 16 or int(entry["binary_judgments"]) != 16 or bucket != expected:
            raise ValueError("Invalid resolved bucket membership")
        pools[bucket].append(by_id[entry["problem_uuid"]])
    if any(not pool for pool in pools.values()):
        raise ValueError("A positive-weight bucket is empty")
    return pools


def draws(pools, seed, weights=WEIGHTS):
    if len(weights) != len(BUCKETS) or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Five finite nonnegative bucket probabilities required")
    if not math.isclose(sum(weights), 1.0, abs_tol=1e-12):
        raise ValueError("Bucket probabilities must sum to one")
    rng = random.Random(seed)
    while True:
        bucket = rng.choices(BUCKETS, weights=weights, k=1)[0]
        yield bucket, rng.choice(pools[bucket])
