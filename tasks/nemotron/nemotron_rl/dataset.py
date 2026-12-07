"""Read proof problems from JSONL, exposing only the problem text to the policy."""

import hashlib
import json
from pathlib import Path

# NVIDIA Nemotron-Math-Proofs-v3-RL, data/train.jsonl.
SHA256 = "00052bf67b9ca39c862a35c08e2f65c1a2f4f6f006656f91fd6668669b330f06"
SUFFIX = "\n\nProvide a rigorous mathematical proof or solution. Put the complete proof in your final response."


def load_full_dataset(path, sha256=None):
    raw = Path(path).read_bytes()
    expected = SHA256 if sha256 is None else sha256
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Proof dataset checksum mismatch")
    rows = []
    seen = set()
    for line_number, line in enumerate(raw.splitlines(), start=1):
        record = json.loads(line)
        uid, problem = record.get("uuid"), record.get("problem")
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError(f"Missing or duplicate problem UUID on line {line_number}")
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError(f"Missing problem on line {line_number}")
        seen.add(uid)
        rows.append(dict(problem_uuid=uid, problem=problem, prompt=problem + SUFFIX))
    if expected == SHA256 and len(rows) != 9597:
        raise ValueError("Expected 9597 distinct problems in the canonical NVIDIA training split")
    if not rows:
        raise ValueError("Empty proof dataset")
    return rows
