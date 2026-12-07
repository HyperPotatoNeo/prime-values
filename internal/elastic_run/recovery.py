"""Validate stopped-run recovery bundles and offline ordinary-layout exports.

No GPU, scheduler or process-liveness inference lives here. The allocation owner
supplies validated closure receipts and the ordinary consumer supplies its state
compatibility check. Missing evidence never establishes a stopped source.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from prime_rl.utils.elastic_execution.context import same_branch
from prime_rl.utils.elastic_execution.storage import (
    MAX_JSON_BYTES,
    _read_fresh_bytes,
    artifact_manifest,
    atomic_json,
    cold_artifact_io,
    copy_cold_file,
    decode_json,
    read_json,
    read_verified_json,
    sha256_file,
    verify_artifact_manifest,
)
from prime_rl.utils.elastic_execution.value import qualified_policy_lower_bound

from . import verified
from .planner import native_science_fingerprint

_UID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}\Z")
_CLOSED = (
    "all_creators_fenced",
    "all_intents_settled",
    "no_live_processes",
    "no_reservations",
    "no_unresolved_resources",
)


class CertificateConflict(FileExistsError):
    """A different immutable certificate holds this step's name and cannot stand for the cut."""


# How and where one save was written. Every other field of a trainer manifest is the cut itself.
_SAVE_FIELDS = ("artifacts", "dcp_subdir")


def _schema(record):
    if not isinstance(record, dict) or type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError("Unsupported recovery schema")
    return record


def _step(value, label="step"):
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid {label}")
    return value


def _uid(value):
    if not isinstance(value, str) or not _UID.fullmatch(value):
        raise ValueError("Invalid recovery owner identity")
    return value


def _copy(record):
    return json.loads(json.dumps(record, allow_nan=False))


def _ref(record):
    if not isinstance(record, dict):
        raise ValueError("Expected an immutable artifact reference")
    for key in ("path", "manifest_path"):
        if not isinstance(record.get(key), str) or not Path(record[key]).is_absolute():
            raise ValueError(f"Artifact {key} must be absolute")
    return _schema(read_verified_json(record["manifest_path"], record.get("sha256")))


def _identity(record, *, run_uid, attempt_uid=None, step=None):
    identity = record.get("identity", {})
    if (
        not isinstance(identity, dict)
        or identity.get("run_uid") != run_uid
        or (attempt_uid is not None and identity.get("attempt_uid") != attempt_uid)
    ):
        raise ValueError("Artifact belongs to another run/attempt")
    if step is not None and (type(identity.get("step")) is not int or identity["step"] != step):
        raise ValueError("Artifact step does not match the resume cut")
    return identity


def _checkpoint_files(directory):
    # Path.walk suppresses OSError from DirEntry.is_dir even with an on_error handler.
    # An unreadable subtree cannot establish that a shard is missing.
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from _checkpoint_files(entry.path)
            elif entry.is_file():
                yield Path(entry.path)


def retained_entries(directory, prefix, suffix=""):
    """An absent directory has no retained checkpoints. A failed listing cannot prove absence."""
    try:
        return [path for path in directory.iterdir() if path.name.startswith(prefix) and path.name.endswith(suffix)]
    except FileNotFoundError:
        return []


def _dcp(root, manifest):
    subdir = manifest.get("dcp_subdir", "dcp")
    if subdir not in (".", "dcp"):
        raise ValueError("Unsupported checkpoint layout")
    path = root / subdir
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Checkpoint lacks a shard inventory")
    verified.verify(path, artifacts)
    for key in ("run_uid", "attempt_uid", "term", "generation"):
        expected = manifest.get("identity", {}).get(key)
        if (
            expected is None
            or type(artifacts["identity"].get(key)) is not type(expected)
            or artifacts["identity"][key] != expected
        ):
            raise ValueError("Checkpoint shard inventory belongs to another writer")
    counter = "version" if manifest.get("owner") == "value_trainer" else "step"
    if type(artifacts["identity"].get(counter)) is not int or artifacts["identity"][counter] != manifest.get(counter):
        raise ValueError("Checkpoint shard inventory counter mismatch")
    expected = {entry["path"] for entry in artifacts["files"]}
    actual = {
        file.relative_to(path).as_posix()
        for file in _checkpoint_files(path)
        if file.name not in ("elastic_manifest.json", "value_manifest.json")
    }
    if expected != actual or ".metadata" not in expected:
        raise ValueError("Incomplete checkpoint shard inventory")
    return path, artifacts


def _inventory(manifest):
    entries = manifest.get("inventory")
    layouts = manifest.get("state_layouts")
    if not isinstance(entries, list) or not isinstance(layouts, dict):
        raise ValueError("Checkpoint lacks a complete extra-state inventory")
    names = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"]:
            raise ValueError("Invalid registered state inventory")
        if (
            type(entry.get("schema_version")) is not int
            or entry["schema_version"] < 1
            or not entry.get("implementation")
        ):
            raise ValueError("Unknown registered state schema")
        names.append(entry["name"])
    if len(names) != len(set(names)) or set(names) != set(layouts):
        raise ValueError("Duplicate/missing registered state inventory")
    return entries


def _value(selection):
    if selection is None:
        selection = {"mode": "fresh"}
    if not isinstance(selection, dict) or selection.get("mode") not in ("fresh", "checkpoint"):
        raise ValueError("An explicit independent value checkpoint/fresh selector is required")
    result = _copy(selection)
    if result["mode"] == "fresh":
        if "ref" in result or "version" in result:
            raise ValueError("Fresh critic cannot name a restored checkpoint")
        result.update(provenance="critic fresh", replay="fresh/reset", source_policy_bounds="unknown")
        return result
    version = _step(result.get("version"), "value version")
    manifest = _ref(result.get("ref"))
    if (
        manifest.get("owner") != "value_trainer"
        or type(manifest.get("version")) is not int
        or manifest["version"] != version
    ):
        raise ValueError("Independent critic checkpoint/version mismatch")
    _dcp(Path(result["ref"]["path"]), manifest)
    identity = manifest.get("identity", {})
    _uid(identity.get("run_uid"))
    _uid(identity.get("attempt_uid"))
    branch = manifest.get("branch_id")
    if result.get("branch_id") != branch or not isinstance(branch, str) or not branch:
        raise ValueError("Independent critic branch mismatch")
    qualified_policy_lower_bound(manifest, branch)
    lower = manifest.get("source_policy_lower_bound")
    witness = manifest.get("source_policy_lower_bound_branch")
    for key, actual in (("source_policy_lower_bound", lower), ("source_policy_lower_bound_branch", witness)):
        if key in result and result[key] != actual:
            raise ValueError("Critic provenance does not match its checkpoint")
    result.update(
        source_policy_lower_bound=lower,
        source_policy_lower_bound_branch=witness,
        source_policy_bounds="unknown",
        replay="fresh/reset",
        provenance="source-policy provenance unknown",
    )
    return result


def validate_value_selection(selection):
    """Resolve the independent ordinary owner choice; never derive it from policy s."""
    return _value(selection)


def _target(request):
    candidates = [request.get("max_steps")]
    candidates += [
        request[role].get("max_steps") for role in ("trainer", "orchestrator") if isinstance(request.get(role), dict)
    ]
    finite = [value for value in candidates if value is not None]
    for value in finite:
        _step(value, "training target")
    if len(set(finite)) > 1:
        raise ValueError("Policy/orchestrator targets disagree")
    return finite[0] if finite else None


def validate_bundle(bundle_or_ref, *, expected_science=None, value_selection=None):
    if not isinstance(bundle_or_ref, dict):
        raise ValueError("Expected a bundle or immutable bundle reference")
    if "trainer" in bundle_or_ref:
        bundle = _copy(bundle_or_ref)
    else:
        if not isinstance(bundle_or_ref.get("path"), (str, Path)):
            raise ValueError("Missing resume bundle reference path")
        bundle = read_verified_json(bundle_or_ref["path"], bundle_or_ref.get("sha256"))
    return _validate_bundle_contents(
        _bundle_header(bundle), expected_science=expected_science, value_selection=value_selection
    )


def _bundle_header(bundle):
    """Require the decoded owner, policy and payload fields before a selector uses them."""
    _schema(bundle)
    for key in ("run_uid", "attempt_uid", "branch_id"):
        _uid(bundle.get(key))
    for key in ("step", "next_step"):
        _step(bundle.get(key), key)
    if "target_steps" not in bundle or not isinstance(bundle.get("science_fingerprint"), str):
        raise ValueError("Resume bundle lacks its frozen target or scientific identity")
    if bundle["target_steps"] is not None:
        _step(bundle["target_steps"], "frozen target")
    if not isinstance(bundle.get("attempt_root"), str) or not Path(bundle["attempt_root"]).is_absolute():
        raise ValueError("Bundle has no absolute owner root")
    if not all(isinstance(bundle.get(key), dict) for key in ("request", "trainer", "policy", "orchestrator")):
        raise ValueError("Resume bundle lacks a scientific request or paired artifact reference")
    if not isinstance(bundle.get("trainer_inventory"), list):
        raise ValueError("Resume bundle lacks its trainer inventory")
    leaves = bundle.setdefault("execution_leaves", [])
    if not isinstance(leaves, list) or not all(isinstance(path, list) for path in leaves):
        raise ValueError("Invalid execution leaf paths in resume bundle")
    return bundle


def _policy_ref_matches_branch(reference, producer):
    """A compact checkpoint pointer takes its producer from the verified policy manifest."""
    return {"run_uid", "attempt_uid", "branch_id"}.isdisjoint(reference) or same_branch(reference, producer)


def _validate_bundle_contents(bundle, *, expected_science, value_selection):
    """Validate the decoded bundle itself, including its artifact and writer bindings."""
    run, attempt, step = bundle["run_uid"], bundle["attempt_uid"], bundle["step"]
    if bundle["next_step"] != step + 1:
        raise ValueError("Resume bundle cursor mismatch")
    leaves = tuple(tuple(path) for path in bundle["execution_leaves"])
    if native_science_fingerprint(bundle["request"], leaves) != bundle.get("science_fingerprint"):
        raise ValueError("Resume bundle scientific configuration fingerprint mismatch")
    if expected_science is not None and bundle["science_fingerprint"] != expected_science:
        raise ValueError("Resume changes protected scientific settings")
    if _target(bundle["request"]) != bundle.get("target_steps"):
        raise ValueError("Resume bundle target mismatch")
    trainer = _ref(bundle.get("trainer"))
    _identity(trainer, run_uid=run, attempt_uid=attempt)
    if trainer.get("step") != step or trainer.get("next_step") != step + 1:
        raise ValueError("Trainer checkpoint cursor mismatch")
    if _inventory(trainer) != bundle.get("trainer_inventory"):
        raise ValueError("Trainer inventory differs from the owner-certified required inventory")
    _dcp(Path(bundle["trainer"]["path"]), trainer)
    orch = _ref(bundle.get("orchestrator"))
    identity = _identity(orch, run_uid=run, attempt_uid=attempt, step=step)
    if identity.get("shipped_step") != step or identity.get("next_step") != step + 1:
        raise ValueError("Orchestrator checkpoint is not the matching shipped cut")
    verified.verify(bundle["orchestrator"]["path"], orch)
    if {entry["path"] for entry in orch["files"]} != {"progress.pt"}:
        raise ValueError("Unsupported orchestrator progress inventory")
    policy_ref = bundle["policy"]
    policy = _ref(policy_ref)
    producer = _identity(policy, run_uid=run, attempt_uid=attempt, step=step)
    if not same_branch(producer, bundle) or not _policy_ref_matches_branch(policy_ref, producer):
        raise ValueError("Resume policy publication belongs to another execution branch")
    if producer.get("kind") not in ("full", "lora"):
        raise ValueError("Resume requires an exact full/adapter serving artifact")
    verified.verify(bundle["policy"]["path"], policy)
    binding = trainer.get("publication")
    if (
        not isinstance(binding, dict)
        or not _policy_ref_matches_branch(binding, producer)
        or any(type(ref.get("step")) is not int or ref["step"] != step for ref in (policy_ref, binding))
        or any(binding.get(key) != policy_ref[key] for key in ("path", "manifest_path", "sha256"))
    ):
        raise ValueError("Trainer checkpoint does not bind this exact policy publication")
    if any(trainer["identity"].get(field) != policy["identity"].get(field) for field in ("term", "generation")):
        raise ValueError("Trainer and serving publication generations disagree")
    bundle["value_selection"] = _value(bundle.get("value_selection") if value_selection is None else value_selection)
    if "asset_bindings" in bundle:
        from .fixed_export import validate_source_assets

        validate_source_assets(bundle, verify=verified.verify)
    if "execution_scheduling" in bundle:
        from . import execution_scheduling

        execution_scheduling.validate(
            bundle["execution_scheduling"], expected_baseline=execution_scheduling.baseline(bundle["request"])
        )
    lower = bundle["value_selection"].get("source_policy_lower_bound")
    if (
        bundle["value_selection"]["mode"] == "checkpoint"
        and lower is not None
        and bundle["value_selection"].get("source_policy_lower_bound_branch") == bundle["branch_id"]
        and lower > step
    ):
        bundle["value_selection"]["provenance"] = (
            f"critic at least {lower - step} policy versions ahead; actual provenance unknown"
        )
    return bundle


def certify_bundle(
    attempt_root,
    *,
    trainer_ref,
    orchestrator_ref,
    policy_ref,
    science_fingerprint,
    request,
    value_selection,
    branch_id,
    expected_inventory,
    execution_leaves=(),
    asset_bindings=None,
    execution_scheduling=None,
):
    trainer = _ref(trainer_ref)
    identity = trainer.get("identity", {})
    step = _step(trainer.get("step"))
    bundle = {
        "schema_version": 1,
        "run_uid": identity.get("run_uid"),
        "attempt_uid": identity.get("attempt_uid"),
        "branch_id": branch_id,
        "step": step,
        "next_step": step + 1,
        "trainer": trainer_ref,
        "orchestrator": orchestrator_ref,
        "policy": policy_ref,
        "value_selection": value_selection,
        "request": request,
        "execution_leaves": [list(path) for path in execution_leaves],
        "science_fingerprint": science_fingerprint,
        "target_steps": _target(request),
    }
    bundle.update(attempt_root=str(Path(attempt_root).resolve()), trainer_inventory=expected_inventory)
    if asset_bindings is not None:
        bundle["asset_bindings"] = _copy(asset_bindings)
    if execution_scheduling is not None:
        # Execution-only and outside the fingerprint: the cap the orchestrator actually ran with.
        bundle["execution_scheduling"] = _copy(execution_scheduling)
    bundle = validate_bundle(bundle)
    destination = Path(attempt_root) / "canonical" / "resume-bundles" / f"step_{step}.json"
    try:
        atomic_json(destination, bundle, immutable=True)
    except FileExistsError:
        return _standing_certificate(destination, bundle, trainer)
    return {"path": str(destination), "sha256": sha256_file(destination), "bundle": bundle}


def _standing_certificate(destination, bundle, trainer):
    """The certificate already published under this step's name, when it certifies this same cut.

    A step has one immutable certificate. One writer can save the same cut twice (a periodic
    save, then a forced park before its next update), and the owner may no longer advertise the
    first certificate when the second save arrives. The first one then stands for both, and it
    is found by its one name: nothing is listed. It is adopted only when every field but the
    trainer's physical save equals what would be certified now (same run, attempt, branch, root,
    request, orchestrator cut and publication), its save is the same writer's at the same cursor
    and state, and every byte it names verifies again here. Another branch's, owner's or writer's
    certificate, or one whose content is no longer there, is a conflict: never adopted, never
    replaced.
    """
    try:
        ref = {"path": str(destination), "sha256": sha256_file(destination)}
        standing = validate_bundle(ref, expected_science=bundle["science_fingerprint"])
        saved = _ref(standing["trainer"])
    except (ValueError, OSError, KeyError, TypeError) as error:
        if verified.transient_storage_error(error):
            raise
        raise CertificateConflict(
            f"The standing certificate of step {bundle['step']} does not verify: {str(error)[:200]}"
        ) from error

    def cut(record, physical):
        return {key: value for key, value in record.items() if key not in physical}

    if cut(standing, ("trainer",)) != cut(bundle, ("trainer",)):
        raise CertificateConflict(f"The standing certificate of step {bundle['step']} is another owner's or cut's")
    if cut(saved, _SAVE_FIELDS) != cut(trainer, _SAVE_FIELDS):
        raise CertificateConflict(f"The standing certificate of step {bundle['step']} is another writer's save")
    return {**ref, "bundle": standing}


def _closure(resolver, run, attempt):
    if not callable(resolver):
        raise ValueError("A validated source-closure resolver is required")
    proof = _schema(resolver(run, attempt))
    if proof.get("run_uid") != run or proof.get("attempt_uid") != attempt:
        raise ValueError("Source closure proof belongs to another attempt")
    cleanup = proof.get("cleanup", {})
    if cleanup.get("status") != "RELEASED" or any(cleanup.get("proof", {}).get(flag) is not True for flag in _CLOSED):
        raise ValueError("Source is not proved fenced/stopped/released")
    if proof.get("outcome", {}).get("status") not in {"RUN_COMPLETE", "RUN_CANCELLED", "RUN_FAILED", "RUN_EXPIRED"}:
        raise ValueError("Source terminal outcome remains unresolved")
    return proof


def export_source_owners(bundle):
    """A selected independent critic never borrows the policy owner's release proof."""
    owners = {(bundle["run_uid"], bundle["attempt_uid"])}
    value = bundle["value_selection"]
    if value["mode"] == "checkpoint":
        identity = _ref(value["ref"])["identity"]
        owners.add((identity["run_uid"], identity["attempt_uid"]))
    return sorted(owners)


def _attempt_root(logical_root, row):
    relative = row.get("root") if isinstance(row, dict) else None
    if not isinstance(relative, str) or PurePosixPath(relative).is_absolute() or ".." in PurePosixPath(relative).parts:
        raise ValueError("Unsafe attempt root")
    root = (logical_root / relative).resolve(strict=True)
    if not root.is_relative_to(logical_root.resolve(strict=True)):
        raise ValueError("Attempt root escapes logical run")
    return root


def _newest_bundle(
    logical_root,
    attempts,
    start,
    selector,
    *,
    run,
    target_steps,
    science_fingerprint,
    value_selection,
    for_replay=False,
    writer_cuts=(),
):
    """Newest verified bundle on the effective lineage from row ``start``: ``(chosen, rejected)``.

    Shared by manual resume (``select_bundle``) and automatic in-attempt recovery
    (``recovery_policy_cut``); neither closure nor disposition is decided here.
    """
    if type(selector) is not int or selector < -1:
        raise ValueError("Checkpoint selector must be -1 or an explicit completed step")
    candidates, seen, current, upper = [], set(), start, None
    while current is not None:
        if current in seen or current not in attempts:
            raise ValueError("Invalid/cyclic effective attempt lineage")
        seen.add(current)
        row = attempts[current]
        root = _attempt_root(logical_root, row)
        files = retained_entries(root / "canonical" / "resume-bundles", "step_", ".json")
        if len(files) > 10000:
            raise ValueError("Resume bundle inventory exceeds the bounded selector window")
        for path in files:
            match = re.fullmatch(r"step_([0-9]+)\.json", path.name)
            if match is None:
                raise ValueError("Invalid resume bundle filename")
            filename_step = int(match[1])
            if (upper is not None and filename_step > upper) or (selector != -1 and filename_step != selector):
                continue
            # A row is one execution branch of a physical attempt (branch 0: keyed by the attempt).
            candidates.append((filename_step, len(seen), path, row, current, None))
        if current == start:
            # The active writer's paired but not yet certified cuts compete with registered
            # bundles in exactly the same order. Only read a candidate if it could win.
            for step, certify in writer_cuts:
                if (selector == -1 or selector == step) and (target_steps is None or step <= target_steps):
                    if not for_replay or target_steps is None or step < target_steps:
                        path = root / "canonical" / "resume-bundles" / f"step_{step}.json"
                        candidates.append((step, len(seen), path, row, current, certify))
        parent = row.get("parent")
        if parent is not None:
            _uid(parent)
            cuts = row.get("parent_role_cuts")
            if not isinstance(cuts, dict):
                raise ValueError("Missing explicit parent policy/orchestrator cuts")
            cut, shipped = cuts.get("trainer"), cuts.get("orchestrator")
            step = _step(row.get("resume_step"), "parent resume cut")
            if cut != {"axis": "policy_update", "step": step} or shipped != {"axis": "shipping_step", "step": step}:
                raise ValueError("Parent policy/orchestrator cuts are not explicit and compatible")
            upper = step if upper is None else min(upper, step)
        current = parent
    rejected, chosen = [], None
    for filename_step, _, path, row, key, certify in sorted(
        candidates, key=lambda item: (item[0], -item[1]), reverse=True
    ):
        attempt, branch = row.get("attempt_uid", key), row.get("branch_id")
        try:
            supplied = None
            if certify is not None:
                supplied = certify(path, run, attempt, branch, science_fingerprint, target_steps)
                if supplied is None:
                    continue  # A writer saved only one side of this cut.
            data = _read_fresh_bytes(path, MAX_JSON_BYTES)
            reference = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}
            if supplied is not None and any(supplied.get(k) != v for k, v in reference.items()):
                raise ValueError("Writer certificate does not belong to the selected branch")
            header = _bundle_header(decode_json(data))
        except (ValueError, FileNotFoundError, CertificateConflict) as error:
            if selector != -1:
                raise
            rejected.append({"path": str(path), "step": filename_step, "reason": str(error)})
            continue
        if (
            header.get("step") != filename_step
            or header.get("run_uid") != run
            or header.get("attempt_uid") != attempt
            or header.get("branch_id") != branch
        ):
            raise ValueError("Resume bundle filename/registered owner mismatch")
        if header.get("science_fingerprint") != science_fingerprint:
            raise ValueError("Resume changes protected scientific settings")
        if header.get("target_steps") != target_steps:
            raise ValueError("Changing the frozen training target across resume is unsupported")
        if for_replay and target_steps is not None and filename_step >= target_steps:
            rejected.append(
                {
                    "path": str(path),
                    "step": filename_step,
                    "reason": "Replay must start strictly before the frozen training target",
                }
            )
            continue
        if (
            isinstance(header.get("request", {}).get("value_function"), dict)
            and value_selection is None
            and header["step"] != target_steps
        ):
            raise ValueError("Resume requires the current explicit independent critic selector/fresh choice")
        try:
            bundle = _validate_bundle_contents(
                header,
                expected_science=science_fingerprint,
                value_selection=value_selection,
            )
        except (ValueError, FileNotFoundError) as error:
            if selector != -1:
                raise
            rejected.append({"path": str(path), "step": filename_step, "reason": str(error)})
            continue
        chosen = reference, bundle
        break
    return chosen, rejected


def select_bundle(
    logical_root,
    selector=-1,
    *,
    target_steps,
    science_fingerprint,
    source_proof_resolver,
    value_selection=None,
    writer_cuts=(),
):
    logical_root = Path(logical_root)
    logical = _schema(read_json(logical_root / "logical-run.json"))
    run, active = _uid(logical.get("run_uid")), _uid(logical.get("active_attempt"))
    attempts = logical.get("attempts")
    if (
        not isinstance(attempts, dict)
        or active not in attempts
        or not all(isinstance(row, dict) for row in attempts.values())
    ):
        raise ValueError("Logical run has no selected active branch")
    chosen, rejected = _newest_bundle(
        logical_root,
        attempts,
        active,
        selector,
        run=run,
        target_steps=target_steps,
        science_fingerprint=science_fingerprint,
        value_selection=value_selection,
        writer_cuts=writer_cuts,
    )
    if chosen is None:
        reasons = "; ".join(f"step {row['step']}: {row['reason'][:200]}" for row in rejected[:5])
        raise ValueError(
            "No complete eligible checkpoint on the selected effective branch"
            + (f" ({len(rejected)} rejected: {reasons})" if rejected else "")
        )
    reference, bundle = chosen
    if bundle["target_steps"] != target_steps:
        raise ValueError("Changing the frozen training target across resume is unsupported")
    if target_steps is not None:
        _step(target_steps, "target")
        if bundle["step"] > target_steps:
            raise ValueError("Checkpoint is beyond the frozen training target")
    disposition = "ALREADY_AT_TARGET" if target_steps is not None and bundle["step"] == target_steps else "RESUME"
    if disposition == "RESUME":
        if isinstance(bundle["request"].get("value_function"), dict) and value_selection is None:
            raise ValueError("Resume requires the current explicit independent critic selector/fresh choice")
        for attempt in dict.fromkeys(row.get("attempt_uid", key) for key, row in attempts.items()):
            _closure(source_proof_resolver, run, _uid(attempt))
    return {
        "bundle_ref": reference,
        "bundle": bundle,
        "disposition": disposition,
        "source_attempt": bundle["attempt_uid"],
        "active_branch": active,
        "rejected_candidates": rejected,
        "rollback_after_step": bundle["step"] if rejected else None,
    }


def recovery_policy_cut(
    logical_root,
    closing,
    *,
    target_steps,
    science_fingerprint,
    branch_certified=False,
    final_drain=False,
    writer_cuts=(),
):
    """Policy/orchestrator cut for automatic in-attempt recovery, frozen in the SWITCH CAS.

    The newest verified bundle on the closing branch's lineage: the tip just certified, else an
    older certified bundle, else the bundle the branch started from. None when no bundle exists
    (the new branch starts from the initial policy). The critic is chosen independently
    (``native.recovery_critic_selection``), so bundles are verified without their recorded critic.
    No closure proof: the physical attempt is live; the execution-quiescence receipts gate the switch.
    """
    logical_root = Path(logical_root)
    logical = _schema(read_json(logical_root / "logical-run.json"))
    attempts = logical.get("attempts")
    if not isinstance(attempts, dict) or closing not in attempts:
        raise ValueError("Closing branch is absent from the logical lineage")
    chosen, rejected = _newest_bundle(
        logical_root,
        attempts,
        closing,
        -1,
        run=_uid(logical.get("run_uid")),
        target_steps=target_steps,
        science_fingerprint=science_fingerprint,
        value_selection={"mode": "fresh"},
        for_replay=True,
        writer_cuts=writer_cuts,
    )
    if chosen is None:
        if final_drain:
            raise ValueError("Final drain replay requires a verified checkpoint strictly before the training target")
        if rejected:  # Never fall back to the initial policy past certified-but-unverifiable training.
            reasons = "; ".join(f"step {row['step']}: {row['reason'][:200]}" for row in rejected[:5])
            raise ValueError(f"No certified recovery cut verifies ({len(rejected)} rejected: {reasons})")
        if branch_certified or attempts[closing].get("bundles"):
            raise ValueError("The closing branch certified a recovery cut but all eligible bundle headers are missing")
        current = closing
        while current is not None:  # a lineage that resumed from a bundle must still hold it
            if (attempts[current].get("resume_step") or 0) >= 1:
                raise ValueError("The bundle this branch lineage resumed from is missing; refusing a fresh restart")
            current = attempts[current].get("parent")
        return None
    reference, bundle = chosen
    return {
        "bundle_ref": reference,
        "bundle": bundle,
        "disposition": "RESUME",
        "source_attempt": bundle["attempt_uid"],
        "closing_branch": closing,
        "rejected_candidates": rejected,
        "rollback_after_step": bundle["step"] if rejected or final_drain else None,
    }


def replays_manual_reset(record, request, source_attempt, bundle_ref):
    """A foreign cut may replay the one-time resets only at the exact original attempt boundary."""
    if source_attempt in (None, record["attempt_uid"]):
        return False
    trainer = (request.get("trainer") or {}).get("ckpt") or {}
    orchestrator = (request.get("orchestrator") or {}).get("ckpt") or {}
    if not (trainer.get("skip_optimizer") or orchestrator.get("skip_progress")):
        return False
    if not bundle_ref or bundle_ref != (record.get("resume_selection") or {}).get("bundle_ref"):
        raise ValueError("The parent checkpoint differs from the originally selected cut for the manual reset")
    return True


def restore_inputs(resume, value_selection, *, initial_policy):
    """Exact restore bindings for one execution start, shared by launch and recovery.

    ``resume`` is a selected cut (``select_bundle``/import snapshot result) or None for a fresh
    start; ``value_selection`` is the frozen critic choice for this start. Returns the Authority
    record fields and the role path fields. Pure: no reads, no algorithm knowledge.
    """
    record, paths = {"initial_policy": initial_policy}, {}
    if resume is not None:
        bundle = resume["bundle"]
        record.update(
            resume_checkpoint=bundle["trainer"]["path"],
            initial_policy=bundle["policy"],
            parent_bundle=resume["bundle_ref"],
        )
        paths.update(
            orchestrator_resume_checkpoint=bundle["orchestrator"]["path"],
            orchestrator_resume_manifest_sha256=bundle["orchestrator"]["sha256"],
        )
    # The critic is independent of the policy cut: a recovery before the first policy bundle can
    # still restore a verified critic. (A launch never pairs a critic checkpoint with no resume.)
    if value_selection and value_selection["mode"] == "checkpoint":
        paths.update(
            value_resume_checkpoint=value_selection["ref"]["path"],
            value_manifest_sha256=value_selection["ref"]["sha256"],
            value_resume_version=value_selection["version"],
        )
    return record, paths


def _copy_inventory(root, artifacts, destination):
    verify_artifact_manifest(root, artifacts)
    directories = {destination}
    parent = destination
    while not parent.exists():
        parent = parent.parent
        directories.add(parent)
    # Publish DCP metadata after its shards, including when copy2 cannot preserve
    # source mtimes on the destination filesystem.
    for entry in sorted(artifacts["files"], key=lambda entry: Path(entry["path"]).name == ".metadata"):
        target = destination / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_cold_file(Path(root) / entry["path"], target)
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
        directories.update(parent for parent in target.parents if parent.is_relative_to(destination))
    verify_artifact_manifest(destination, artifacts)
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _rename_noreplace(source, destination):
    """Use the filesystem's atomic directory publication when it supports it."""
    library = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        call = library.renamex_np
        call.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        args = (os.fsencode(source), os.fsencode(destination), 0x00000004)  # RENAME_EXCL, sys/stdio.h
    elif sys.platform.startswith("linux") and hasattr(library, "renameat2"):
        call = library.renameat2
        call.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        args = (-100, os.fsencode(source), -100, os.fsencode(destination), 1)  # AT_FDCWD / RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOSYS, "No native no-replace directory rename")
    call.restype = ctypes.c_int
    if call(*args) != 0:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(destination)
        raise OSError(error, os.strerror(error), str(destination))


def _rename_unused(source, destination):
    """Publish without replacing a foreign root, including on FUSE filesystems.

    When no-replace rename is unavailable, mkdir exclusively claims the exact
    destination. An interrupted claim stays visibly incomplete and is never
    reused. Public asset/export headers are moved only after their payloads.
    """
    source, destination = Path(source), Path(destination)
    try:
        _rename_noreplace(source, destination)
    except OSError as error:
        if error.errno not in {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}:
            raise
        marker_name = ".prime-values-elastic.json"
        files = []
        directories = []
        for child in sorted(source.rglob("*")):
            if child.is_symlink() or (not child.is_dir() and not child.is_file()):
                raise ValueError("Publication stage contains a nonregular artifact")
            if child.relative_to(source).as_posix() == marker_name:
                raise ValueError("Staged publication contains a reserved ownership marker")
            (directories if child.is_dir() else files).append(child.relative_to(source).as_posix())
        manifest = artifact_manifest(
            source, files, identity={"kind": "directory_publication"}, required_identity=("kind",)
        )
        destination.mkdir()  # Atomic ownership claim; never adopt an existing directory.
        marker = destination / marker_name
        atomic_json(
            marker,
            {"schema_version": 1, "kind": "publication_in_progress", "publication_uid": uuid.uuid4().hex},
            immutable=True,
        )
        for relative in directories:
            (destination / relative).mkdir()  # No existing child is ever adopted.
        public_headers = (".asset.json", "export-receipt.json", "request.json")
        payload = [entry for entry in manifest["files"] if entry["path"] not in public_headers]
        for entry in payload:
            os.link(source / entry["path"], destination / entry["path"], follow_symlinks=False)
        verify_artifact_manifest(destination, {**manifest, "files": payload}, required_identity=("kind",))
        verify_artifact_manifest(source, manifest, required_identity=("kind",))
        # Hardlinks are between two private owned trees, never into installed
        # model/cache files. They provide no-clobber file publication on FUSE.
        for relative in public_headers:
            if relative in files:
                os.link(source / relative, destination / relative, follow_symlinks=False)
        verify_artifact_manifest(destination, manifest, required_identity=("kind",))
        for directory in [*[destination / relative for relative in reversed(directories)], destination]:
            descriptor = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        marker.unlink()
        descriptor = os.open(destination, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        shutil.rmtree(source)
    descriptor = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def checkpoint_comparison_request(source, fixed, checkpoint_defaults, *, step, value_version=None):
    """Narrow optional-container normalization, using the pinned ordinary schema.

    The owner loader supplies complete typed default dumps from the source runtime,
    never defaults derived from the candidate. Every future default field must
    remain unchanged. Only the enumerated ordinary resume controls differ.
    """
    comparison = _copy(fixed)
    for role in ("shared", "trainer", "orchestrator", "value_function"):
        before = source if role == "shared" else source.get(role)
        after = comparison if role == "shared" else comparison.get(role)
        if (
            not isinstance(before, dict)
            or not isinstance(after, dict)
            or "ckpt" not in before
            or before["ckpt"] is not None
        ):
            continue
        candidate = after.get("ckpt")
        if candidate is None:
            continue
        if (
            not isinstance(candidate, dict)
            or not isinstance(checkpoint_defaults, dict)
            or not isinstance(checkpoint_defaults.get(role), dict)
        ):
            raise ValueError("Optional checkpoint conversion requires complete pinned typed defaults")
        expected = _copy(checkpoint_defaults[role])
        if "resume_step" not in expected:
            raise ValueError("Pinned checkpoint defaults lack the normal resume selector")
        expected["resume_step"] = value_version if role == "value_function" else step
        if "interval" in expected:
            expected["interval"] = None
        if "output_dir" in expected:
            expected["output_dir"] = after.get("output_dir")
        for flag in ("weights_only", "skip_progress", "skip_optimizer", "skip_scheduler", "skip_dataloader"):
            if flag in expected:
                expected[flag] = False
        if json.dumps(candidate, sort_keys=True, allow_nan=False) != json.dumps(
            expected, sort_keys=True, allow_nan=False
        ):
            raise ValueError("Optional checkpoint container differs outside normal full-state resume controls")
        after["ckpt"] = None
    source_ckpt = (source.get("trainer") or {}).get("ckpt") or {}
    fixed_ckpt = (comparison.get("trainer") or {}).get("ckpt") or {}
    for flag in ("skip_scheduler", "skip_progress", "skip_dataloader"):
        if source_ckpt.get(flag) is True and fixed_ckpt.get(flag) is False:
            # Keep the source fingerprint for historical RL flags whose effective value was false.
            fixed_ckpt[flag] = True
    return comparison


def _clean_process_environment(node):
    provider_ids = {"WANDB_RUN_ID", "WANDB_SHARED_RUN_ID", "WANDB_RESUME", "PRIME_RUN_ID", "PRIME_RL_RUN_ID"}
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"env_vars", "prefill_env_vars", "decode_env_vars"}:
                if not isinstance(value, dict) or any(
                    name.startswith("PRIME_ELASTIC_") or name in provider_ids for name in value
                ):
                    raise ValueError("Ordinary export contains an elastic/provider process identity")
            _clean_process_environment(value)
    elif isinstance(node, list):
        for value in node:
            _clean_process_environment(value)


def _export_source_paths(bundle):
    """Every physical source protected when exporting this certified bundle."""
    sources = [Path(bundle["attempt_root"])]
    refs = [bundle[key] for key in ("trainer", "orchestrator", "policy")]
    value = bundle["value_selection"]
    if value["mode"] == "checkpoint":
        refs.append(value["ref"])
    refs.extend(binding["ref"] for binding in bundle.get("asset_bindings", []))
    sources.extend(Path(ref["path"]) for ref in refs)
    policy = _ref(bundle["policy"])
    base = policy.get("identity", {}).get("base_model")
    if isinstance(base, str) and Path(base).is_absolute():
        sources.append(Path(base))
    return [source.resolve() for source in sources]


def _check_export_destination(new_root, bundle):
    _check_export_paths(new_root, _export_source_paths(bundle))


def _check_export_paths(new_root, sources):
    """Read-only isolation across the protected paths and every managed namespace."""
    destination = new_root.resolve()
    for source in sources:
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError("Ordinary export destination overlaps a source attempt/artifact root")
    # Same dependency-free marker contract as ordinary guard_unmanaged_paths;
    # importing pathing here would import the training logger/runtime offline.
    for path in (new_root.absolute(), destination):
        for parent in (path, *path.parents):
            marker = parent / ".prime-values-elastic.json"
            if marker.exists() or marker.is_symlink():
                raise ValueError("Ordinary export destination is inside a managed elastic namespace")


@cold_artifact_io()
def export_fixed(
    bundle_ref, new_root, request, owner_consumer_validator, *, source_proof_resolver, value_selection=None
):
    bundle = validate_bundle(bundle_ref, value_selection=value_selection)
    if "execution_scheduling" in bundle:
        from .execution_scheduling import require_exportable

        require_exportable(bundle)
    policy_mesh_intent = None
    for run, attempt in export_source_owners(bundle):
        source = _closure(source_proof_resolver, run, attempt)
        if (run, attempt) == (bundle["run_uid"], bundle["attempt_uid"]):
            policy_mesh_intent = source.get("mesh_intent")
    new_root = Path(new_root).absolute()
    if new_root.exists() or new_root.is_symlink():
        raise FileExistsError(new_root)
    if not callable(owner_consumer_validator):
        raise ValueError("An ordinary-consumer state compatibility validator is required")
    _check_export_destination(new_root, bundle)
    new_root.parent.mkdir(parents=True, exist_ok=True)
    if preflight := getattr(owner_consumer_validator, "preflight", None):
        preflight(bundle)
    stage = Path(tempfile.mkdtemp(prefix=f".{new_root.name}.export-", dir=new_root.parent))
    try:
        copied = []
        step = bundle["step"]
        trainer = _ref(bundle["trainer"])
        dcp_root, dcp = _dcp(Path(bundle["trainer"]["path"]), trainer)
        trainer_destination = stage / "checkpoints" / f"step_{step}" / "trainer"
        _copy_inventory(dcp_root, dcp, trainer_destination)
        copied.append((trainer_destination, dcp))
        orch = _ref(bundle["orchestrator"])
        orch_destination = stage / "run_default" / "checkpoints" / f"step_{step}" / "orchestrator"
        _copy_inventory(bundle["orchestrator"]["path"], orch, orch_destination)
        copied.append((orch_destination, orch))
        policy = _ref(bundle["policy"])
        policy_destination = stage / "run_default" / "broadcasts" / f"step_{step}"
        _copy_inventory(bundle["policy"]["path"], policy, policy_destination)
        copied.append((policy_destination, policy))
        atomic_json(stage / "run_default" / "broadcasts" / f"step_{step}" / "STABLE", {"step": step}, immutable=True)
        value = bundle["value_selection"]
        if value["mode"] == "checkpoint":
            value_manifest = _ref(value["ref"])
            value_root, value_files = _dcp(Path(value["ref"]["path"]), value_manifest)
            value_step = stage / "value" / "checkpoints" / f"step_{value['version']}"
            _copy_inventory(value_root, value_files, value_step / "trainer")
            copied.append((value_step / "trainer", value_files))
            # The ordinary critic publishes STABLE beside its verified trainer directory.
            atomic_json(value_step / "STABLE", {"step": value["version"]}, immutable=True)
        report = owner_consumer_validator(stage, _copy(request), _copy(bundle))
        if (
            not isinstance(report, dict)
            or report.get("validated") is not True
            or report.get("full_state_verified") is not True
            or report.get("inventory") != trainer["inventory"]
        ):
            raise ValueError("Ordinary consumer did not validate every required registered state")
        fixed = report.get("request")
        if not isinstance(fixed, dict) or report.get("managed_endpoints_rebound") is not True:
            raise ValueError("Ordinary consumer must provide a fixed request with managed endpoints rebound")
        leaves = tuple(tuple(path) for path in bundle["execution_leaves"])
        comparison = checkpoint_comparison_request(
            bundle["request"],
            fixed,
            report.get("checkpoint_defaults", {}),
            step=step,
            value_version=value.get("version"),
        )
        if "asset_bindings" in bundle or "asset_bindings" in report:
            from .fixed_export import normalize_fixed_assets

            comparison = normalize_fixed_assets(bundle, comparison, report.get("asset_bindings"), stage, new_root)
        if (bundle["request"].get("inference") or {}).get("backend") == "sglang":
            from .fixed_export import normalize_fixed_sglang_request

            comparison = normalize_fixed_sglang_request(bundle, comparison, policy_mesh_intent)
        if "comparison_request" in report and report["comparison_request"] != comparison:
            raise ValueError("Ordinary consumer supplied an unapproved scientific normalization")
        if native_science_fingerprint(comparison, leaves) != bundle["science_fingerprint"]:
            raise ValueError("Ordinary export changes protected scientific settings")
        if _target(fixed) != bundle["target_steps"]:
            raise ValueError("Ordinary export changes the frozen training target")
        if fixed.get("elastic_execution", False) is not False:
            raise ValueError("Ordinary export still enables elastic execution")
        if any(
            key in fixed
            for key in ("execution_context", "run_uid", "attempt_uid", "control_dir", "canonical_dir", "scratch_dir")
        ):
            raise ValueError("Ordinary export contains allocation-owned context")
        _clean_process_environment(fixed)
        if (
            fixed.get("output_dir") != str(new_root)
            or fixed.get("trainer", {}).get("output_dir") != str(new_root)
            or fixed.get("orchestrator", {}).get("output_dir") != str(new_root / "run_default")
        ):
            raise ValueError("Ordinary export output paths do not name the isolated destination")
        if (fixed.get("trainer", {}).get("ckpt") or {}).get("resume_step") != step or (
            fixed.get("orchestrator", {}).get("ckpt") or {}
        ).get("resume_step") != step:
            raise ValueError("Ordinary export omitted the matched policy/orchestrator resume selectors")
        value_cfg = fixed.get("value_function")
        if value["mode"] == "checkpoint":
            if not isinstance(value_cfg, dict) or (value_cfg.get("ckpt") or {}).get("resume_step") != value["version"]:
                raise ValueError("Ordinary export omitted the explicit independent critic selector")
            if value_cfg.get("output_dir") != str(new_root / "value"):
                raise ValueError("Ordinary export value checkpoint source path is not the isolated destination")
        elif isinstance(value_cfg, dict):
            if (
                value_cfg.get("output_dir") != str(new_root / "value")
                or (value_cfg.get("ckpt") or {}).get("resume_step") is not None
            ):
                raise ValueError("Fresh critic export must explicitly use the fresh isolated value destination")
        metrics_uid = uuid.uuid4().hex
        artifact_only = bundle["target_steps"] is not None and step == bundle["target_steps"]
        if not artifact_only:
            atomic_json(stage / "request.json", fixed, immutable=True)
        receipt = {
            "schema_version": 1,
            "kind": "ordinary_export",
            "metrics_uid": metrics_uid,
            "parent_run_uid": bundle["run_uid"],
            "parent_attempt_uid": bundle["attempt_uid"],
            "parent_bundle": _copy(bundle_ref),
            "step": step,
            "value_selection": value,
            "disposition": "ARTIFACT_ONLY_AT_TARGET" if artifact_only else "CHECKPOINT_RESUME_READY",
            "consumer_validation": {key: item for key, item in report.items() if key != "request"},
        }
        atomic_json(stage / "export-receipt.json", receipt, immutable=True)
        for copied_root, copied_manifest in copied:
            verify_artifact_manifest(copied_root, copied_manifest)
        validate_bundle(bundle_ref, value_selection=value_selection)
        for run, attempt in export_source_owners(bundle):
            _closure(source_proof_resolver, run, attempt)
        _check_export_destination(new_root, bundle)
        _rename_unused(stage, new_root)
        return {
            **receipt,
            "root": str(new_root),
            "request_path": None if artifact_only else str(new_root / "request.json"),
        }
    finally:
        if stage.exists():
            shutil.rmtree(stage)
