"""Offline update-cadence evidence for RL allocation sizing, from canonical trainer metric streams.

capture() reads one warm window of a trainer incarnation's canonical JSONL (the rows that
elastic_run/allocation_policy.py `_samples` reads) and returns a compact record. save_record()
stores it once under its content ID. load_studies() groups stored records into blocks of comparable
runs for recommendation.py.

Block IDs, warm boundaries, evidence links and admitted node widths come from the operator: widths
are the geometry the admission receipt verified, not the requested configuration. A block is one
matched comparison: every arm is a different run measured over exactly the same completed updates
(the same checkpoint stage) with the same profile, reserved services and node budget. A run is one
arm of one block. Each arm keeps its own evidence link (a URL or repository path) for traceability.

GPUs per node come from the profile: an explicit `gpus_per_node` field, or the leading count of a
node class such as "8xH200". When both are present they must agree. When neither is present the
trainer's reported world size is only checked for consistency and divisibility, and the node counts
rest on the admission receipt cited as evidence.
"""

import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

from recommendation import trains_shared_judge, valid_judge_exposure, validate_profile

SCHEMA = "pipeline_sizing.feedback/1"
MIN_UPDATES = 3
IDENTITY = ("run_uid", "attempt_uid", "branch_id", "incarnation", "generation")
KEYS = {
    "schema",
    "record_id",
    "block_id",
    "replicate",
    "evidence",
    "profile",
    "service_nodes",
    "trainer_nodes",
    "inference_nodes",
    "source",
    "first_step",
    "last_step",
    "updates",
    "seconds",
}
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_EVIDENCE = re.compile(r"[!-~]{1,2048}")  # Printable ASCII without spaces: a URL or repository path.
_NODE_CLASS = re.compile(r"([1-9][0-9]*)[xX](?=\S)")  # "8xH200" -> 8


def _count(value, name, low):
    if type(value) is not int or value < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}")
    return value


def _label(value, name):
    if not isinstance(value, str) or not _LABEL.fullmatch(value):
        raise ValueError(f"{name} must be a short identifier, got {value!r}")
    return value


def _evidence(value):
    if not isinstance(value, str) or not _EVIDENCE.fullmatch(value):
        raise ValueError(f"evidence must be a URL or repository path without whitespace, got {value!r}")
    return value


def gpus_per_node(profile):
    """GPUs per node stated by the profile, or None when the profile does not say."""
    named = _NODE_CLASS.match(profile["hardware"])
    named = int(named.group(1)) if named else None
    stated = profile.get("gpus_per_node")
    if stated is None:
        return named
    _count(stated, "profile.gpus_per_node", 1)
    if named not in (None, stated):
        raise ValueError(f"profile.gpus_per_node {stated} contradicts hardware {profile['hardware']!r}")
    return stated


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(record):
    body = {key: value for key, value in record.items() if key != "record_id"}
    return hashlib.sha256(_canonical(body).encode()).hexdigest()[:32]


def _check_width(step, scope, trainer_nodes, width, seen):
    """Check a mixed_native row's trainer world size; return it."""
    size = scope.get("world_size")
    if type(size) is not int or size < 1 or size % trainer_nodes:
        raise ValueError(
            f"Update {step} reports trainer world_size {size!r}, not a positive multiple of {trainer_nodes} nodes"
        )
    if width is not None and size != width * trainer_nodes:
        raise ValueError(f"Update {step} ran on {size} trainer GPUs, not {trainer_nodes} nodes of {width}")
    if seen not in (None, size):
        raise ValueError(f"Update {step} changes trainer world_size from {seen} to {size}")
    return size


def _logical_judge_tokens(row):
    comparable = row.get("comparable", {})
    missing = row.get("missing", {})
    logical, raw = "loss/logical_judge_rl_tokens", "loss/judge_rl_tokens"
    if not isinstance(comparable, dict) or not isinstance(missing, dict):
        return None
    if "*" in missing or f"comparable/{logical}" in missing:
        return None
    count, cp = comparable.get(raw), row["metric_scope"].get("cp")
    has_cp = type(cp) is int and cp > 0 and row["metric_scope"]["world_size"] % cp == 0
    if logical in comparable:
        tokens = comparable[logical]
        if type(tokens) is not int or tokens < 0:
            return None
        if raw in comparable and has_cp and (type(count) is not int or count != tokens * cp):
            return None
        return tokens
    # Older producers emitted the CP-replicated count only for a positive judge stream.
    if has_cp and type(count) is int and count > 0 and count % cp == 0 and f"comparable/{raw}" not in missing:
        return count // cp
    return None


def capture(
    trace_path: Path,
    *,
    block_id: str,
    replicate: str | None = None,
    evidence: str,
    profile: dict,
    trainer_nodes: int,
    inference_nodes: int,
    service_nodes: int,
    first_step: int,
    last_step: int,
) -> dict:
    """Summarize completed updates first_step..last_step: seconds = observed_at(last) - observed_at(first)."""
    profile = json.loads(_canonical(validate_profile(profile)))
    if trains_shared_judge(profile) and "judge_credit_rule_version" not in profile:
        raise ValueError(
            "Recording sparse judge training needs the deployed rule from its journal spec: "
            "pass --judge-credit-rule-version or supply it in the measured --profile"
        )
    width = gpus_per_node(profile)
    _count(trainer_nodes, "trainer_nodes", 1)
    _count(inference_nodes, "inference_nodes", 1)
    _count(service_nodes, "service_nodes", 0)
    _count(first_step, "first_step", 0)
    _count(last_step, "last_step", first_step + MIN_UPDATES)
    identity = previous = start = world = None
    shared = profile["reward_path"].startswith("shared-policy:")
    covered = positive = tokens = 0
    with Path(trace_path).open("rb") as stream:  # One line at a time; streams can be large.
        for line in stream:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue  # A torn or foreign line; a lost update shows up as a step gap below.
            if (
                not isinstance(row, dict)
                or row.get("event_kind") != "update"
                or row.get("step_axis") != "policy_update"
            ):
                continue
            if row.get("role") != "trainer":
                raise ValueError(f"Update row from role {row.get('role')!r}, not trainer")
            step, when = row.get("step"), row.get("observed_at")
            if type(step) is not int:
                raise ValueError(f"Update row without an integer step: {step!r}")
            if not first_step <= step <= last_step:
                continue
            if type(when) not in (int, float) or not math.isfinite(when):
                raise ValueError(f"Update {step} has no finite observed_at")
            key = tuple(row.get(name) for name in IDENTITY)
            if not all(isinstance(part, str) and part for part in key[:4]) or type(key[4]) is not int or key[4] < 0:
                raise ValueError(f"Update {step} has an incomplete identity")
            if identity not in (None, key):
                raise ValueError(f"Update {step} comes from another run, attempt, branch, incarnation or generation")
            expected = first_step if previous is None else previous[0] + 1
            if step != expected or (previous is not None and when <= previous[1]):
                raise ValueError(
                    f"Update {step} is missing, duplicated, replayed or out of time order (expected {expected})"
                )
            scope = row.get("metric_scope")
            if not isinstance(scope, dict) or scope.get("population") != "mixed_native" or scope.get("rank") != 0:
                raise ValueError(f"Update {step} lacks the native rank-zero trainer scope")
            world = _check_width(step, scope, trainer_nodes, width, world)
            if shared and step > first_step:
                count = _logical_judge_tokens(row)
                if count is not None:
                    covered += 1
                    positive += count > 0
                    tokens += count
            identity, previous = key, (step, when)
            start = when if start is None else start
    if previous is None or previous[0] != last_step:
        raise ValueError(f"Trace does not cover updates {first_step}..{last_step}")
    record = {
        "schema": SCHEMA,
        "block_id": block_id,
        "replicate": replicate,
        "evidence": evidence,
        "profile": profile,
        "service_nodes": service_nodes,
        "trainer_nodes": trainer_nodes,
        "inference_nodes": inference_nodes,
        "source": dict(zip(IDENTITY, identity)),
        "first_step": first_step,
        "last_step": last_step,
        "updates": last_step - first_step,
        "seconds": float(previous[1] - start),
    }
    if covered:
        record["judge_exposure"] = dict(covered_updates=covered, positive_updates=positive, logical_tokens=tokens)
    record["record_id"] = _digest(record)
    return _validate(record)


def _validate(record):
    if not isinstance(record, dict) or set(record) - {"judge_exposure"} != KEYS or record["schema"] != SCHEMA:
        raise ValueError("Not a pipeline-sizing feedback record")
    _label(record["block_id"], "block_id")
    if record["replicate"] is not None:
        _label(record["replicate"], "replicate")
    _evidence(record["evidence"])
    validate_profile(record["profile"])
    gpus_per_node(record["profile"])
    for name, low in (("service_nodes", 0), ("trainer_nodes", 1), ("inference_nodes", 1), ("first_step", 0)):
        _count(record[name], name, low)
    if (
        record["trainer_nodes"] % record["profile"]["trainer_unit"]
        or record["inference_nodes"] % record["profile"]["inference_unit"]
    ):
        raise ValueError("Recorded split is incompatible with the per-role node increments")
    _count(record["last_step"], "last_step", record["first_step"] + MIN_UPDATES)
    _count(record["updates"], "updates", MIN_UPDATES)
    if "judge_exposure" in record:
        if not record["profile"]["reward_path"].startswith("shared-policy:") or not valid_judge_exposure(
            record["judge_exposure"], record["updates"]
        ):
            raise ValueError("Invalid shared-judge exposure record")
    source = record["source"]
    if not isinstance(source, dict) or set(source) != set(IDENTITY):
        raise ValueError("Record source must hold the canonical run identity")
    _count(source["generation"], "source.generation", 0)
    for name in IDENTITY[:4]:
        if not isinstance(source[name], str) or not source[name]:
            raise ValueError(f"Record source lacks {name}")
    seconds = record["seconds"]
    if record["updates"] != record["last_step"] - record["first_step"] or not (
        type(seconds) is float and math.isfinite(seconds) and seconds > 0
    ):
        raise ValueError("Record updates or seconds are inconsistent")
    if record["record_id"] != _digest(record):
        raise ValueError("Record ID does not match its contents")
    return record


def _read(directory, warnings=None):
    records = {}
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else ():
        if path.is_symlink() or not path.is_file():
            continue
        try:
            record = _validate(json.loads(path.read_text()))
            if path.stem != record["record_id"]:
                raise ValueError(f"{path.name} is not named by its record ID")
        except (TypeError, ValueError, KeyError) as exc:
            if warnings is None:
                raise
            warnings.append(f"Ignored {path.name}: {exc}")
            continue
        records[record["record_id"]] = record
    return records


def _protocol(record):
    """What every arm of one block must share."""
    return (
        _canonical(record["profile"]),
        record["replicate"],
        record["service_nodes"],
        record["first_step"],
        record["last_step"],
        record["trainer_nodes"] + record["inference_nodes"],
    )


def _study(block, arms):
    """Keep shared-judge exposure on each timed arm. The recommender pools qualified rates per split."""
    head = arms[0]
    shared_judge = head["profile"]["reward_path"].startswith("shared-policy:")
    sources, measurements, totals = [], [], {}
    for arm in sorted(arms, key=lambda a: (a["trainer_nodes"], a["inference_nodes"], a["source"]["run_uid"])):
        split = arm["trainer_nodes"], arm["inference_nodes"]
        source = {
            "trainer_nodes": arm["trainer_nodes"],
            "inference_nodes": arm["inference_nodes"],
            "run_uid": arm["source"]["run_uid"],
            "record_id": arm["record_id"],
            "evidence": arm["evidence"],
        }
        sources.append(source)
        if shared_judge:
            measurement = {**source, "updates": arm["updates"], "seconds": arm["seconds"]}
            if "judge_exposure" in arm:
                measurement["judge_exposure"] = arm["judge_exposure"]
            measurements.append(measurement)
        else:
            updates, seconds = totals.get(split, (0, 0.0))
            totals[split] = updates + arm["updates"], seconds + arm["seconds"]
    if not shared_judge:
        measurements = [
            {"trainer_nodes": t, "inference_nodes": i, "updates": u, "seconds": s}
            for (t, i), (u, s) in sorted(totals.items())
        ]
    return {
        "study_id": block,
        "replicate": head["replicate"],
        "evidence": " + ".join(sorted({arm["evidence"] for arm in arms})),
        "profile": head["profile"],
        "service_nodes": head["service_nodes"],
        "first_step": head["first_step"],
        "last_step": head["last_step"],
        "measurements": measurements,
        "arms": sources,
    }


def _studies(records):
    """Check that the records form valid blocks and return one study per block."""
    blocks, runs = {}, {}
    for record in sorted(records, key=lambda r: r["record_id"]):
        block, run = record["block_id"], record["source"]["run_uid"]
        if run in runs:
            raise ValueError(f"Run {run} already has record {runs[run]}; a run is one arm of one block")
        runs[run] = record["record_id"]
        arms = blocks.setdefault(block, [])
        if arms and _protocol(arms[0]) != _protocol(record):
            raise ValueError(f"Block {block} mixes profiles, service nodes, step windows or node budgets")
        arms.append(record)
    return [_study(block, arms) for block, arms in sorted(blocks.items())]


def _publish(directory, path, data):
    """Write data to a new file at path, fully or not at all, never replacing an existing file."""
    descriptor, temporary = tempfile.mkstemp(dir=directory, prefix=".pending-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:  # Only a name _read skipped (a symlink or non-file) can be in the way.
            raise ValueError(f"{path} exists but is not a stored record") from None
    finally:
        os.unlink(temporary)


def save_record(directory, record) -> Path:
    """Store a record as <record_id>.json. Saving it again is a no-op; a conflicting record is refused.

    The catalog check and the write happen under an exclusive flock on the directory's own file
    descriptor (no lock file), so concurrent writers on one host cannot each pass the check against
    the same old catalog. flock works on local Linux and macOS filesystems; it is not a lock across
    hosts on network filesystems. A refused or failed save leaves the stored records unchanged.
    """
    _validate(record)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record['record_id']}.json"
    handle = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)  # Released when the descriptor is closed, also on error.
        records = _read(directory)
        stored = record["record_id"] in records  # Same ID means same contents: _read checked the digests.
        records[record["record_id"]] = record
        _studies(records.values())
        if not stored:
            _publish(directory, path, (_canonical(record) + "\n").encode())
            os.fsync(handle)
    finally:
        os.close(handle)
    return path


def load_studies(directory, warnings=None) -> list:
    records = _read(Path(directory), warnings).values()
    if warnings is None:
        return _studies(records)
    # Two independently published collections can conflict. Quarantine both
    # affected blocks so a recommendation never depends on filesystem order.
    by_block, owners, conflicts = {}, {}, set()
    for row in records:
        block = row["block_id"]
        by_block.setdefault(block, []).append(row)
        run = row["source"]["run_uid"]
        if run in owners:
            conflicts.update((owners[run], block))
        owners[run] = block
    result = []
    for block, arms in sorted(by_block.items()):
        if block in conflicts or len({_protocol(arm) for arm in arms}) != 1:
            warnings.append(f"Ignored conflicting feedback block {block}; check run identities and matched windows.")
            continue
        result.append(_study(block, arms))
    return result
