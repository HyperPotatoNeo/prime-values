"""Reconcile one pair of production rollout and trainer journals."""

import argparse
import json
import re
from pathlib import Path

from prime_rl.rollout_audit.journal import read_journal
from prime_rl.rollout_audit.reconcile import reconcile
from prime_rl.utils.elastic_execution.storage import read_verified_json


def _session(directory, owner_glob, selected):
    candidates = sorted(p for p in directory.glob("*") if p.is_dir() and any(p.glob(owner_glob)))
    if selected is not None:
        candidates = [p for p in candidates if p.name == selected]
    if len(candidates) != 1:
        names = [p.name for p in candidates]
        raise ValueError(
            f"Expected one {owner_glob} session in {directory}, found {names}. Select its session explicitly."
        )
    return candidates[0]


def _ranks(directory, torn):
    for path in sorted(directory.glob("rank-*.jsonl")):
        match = re.fullmatch(r"rank-(0|[1-9][0-9]*)", path.stem)
        if match is None:
            raise ValueError(f"Invalid rank journal name: {path}")
        for row in read_journal(path, on_torn_tail=torn.append):
            if type(row.get("rank")) is not int or row["rank"] != int(match[1]):
                raise ValueError(f"Receipt rank differs from its writer in {path}")
            yield row


def _checkpoint(path, digest):
    manifest = read_verified_json(path, digest)
    step = manifest["step"]
    if manifest["schema_version"] != 1 or type(step) is not int or step < 0 or manifest["next_step"] != step + 1:
        raise ValueError("Invalid elastic checkpoint cursor")
    batch = manifest["consumed_batch"]
    if batch["step"] != step or not re.fullmatch("[0-9a-f]{64}", batch["sha256"]):
        raise ValueError("Checkpoint does not identify the selected step's consumed batch")
    # Publication can occur after recovery, so bind the update to the consumed
    # batch's generation. A later checkpoint may retain an older committed cut.
    receipt = {key: batch[key] for key in ("run_uid", "attempt_uid", "term", "generation")}
    if any(manifest["identity"][key] != batch[key] for key in ("run_uid", "attempt_uid")):
        raise ValueError("Checkpoint and its consumed batch identify different runs")
    receipt["batch_sha256"] = batch["sha256"]
    return {"step": step, "receipt": receipt}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Orchestrator rollout_credit_audit directory")
    parser.add_argument("--trainer", type=Path, required=True, help="Trainer rollout_credit_audit directory")
    parser.add_argument("--source-session", help="Select an orchestrator incarnation")
    parser.add_argument("--trainer-session", help="Select a trainer incarnation")
    parser.add_argument(
        "--require-closed", action="store_true", help="Require every issued sibling to have a final disposition"
    )
    parser.add_argument("--attempt", help="Require this elastic attempt UID")
    parser.add_argument("--generation", type=int, help="Require this trainer generation")
    parser.add_argument(
        "--require-step",
        type=int,
        action="append",
        default=[],
        help="Select and require this shipment step (repeatable)",
    )
    parser.add_argument(
        "--checkpoint-manifest", type=Path, help="Cross-check the consumed batch at this elastic checkpoint"
    )
    parser.add_argument(
        "--checkpoint-sha256", help="Expected manifest digest from the selected immutable checkpoint reference"
    )
    args = parser.parse_args(argv)
    if (args.checkpoint_manifest is None) != (args.checkpoint_sha256 is None):
        parser.error("--checkpoint-manifest and --checkpoint-sha256 must be supplied together")
    try:
        source = _session(args.source, "source.jsonl", args.source_session)
        trainer = _session(args.trainer, "rank-*.jsonl", args.trainer_session)
        checkpoint = _checkpoint(args.checkpoint_manifest, args.checkpoint_sha256) if args.checkpoint_manifest else None
        torn = []
        result = reconcile(
            read_journal(source / "source.jsonl", on_torn_tail=torn.append),
            _ranks(trainer, torn),
            source_session=source.name,
            trainer_session=trainer.name,
            require_closed=args.require_closed,
            attempt_uid=args.attempt,
            generation=args.generation,
            require_steps=args.require_step,
            checkpoint=checkpoint,
        )
        report = {**result.as_dict(), "source_session": source.name, "trainer_session": trainer.name}
        if torn:
            report["incomplete_journals"] = torn
            if args.require_closed:
                report["errors"].append({"code": "torn_journal_on_closed_run"})
                report["status"] = "invalid"
            elif not args.require_step and report["status"] == "ok":
                report["status"] = "pending"
        if checkpoint is not None and report["status"] == "ok":
            report["checkpoint"] = {"step": checkpoint["step"], "manifest_sha256": args.checkpoint_sha256}
    except (OSError, KeyError, TypeError, ValueError) as error:
        report = {"status": "invalid", "errors": [{"code": "invalid_evidence", "detail": str(error)}]}
    print(json.dumps(report, allow_nan=False))
    return {"ok": 0, "invalid": 1, "pending": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
