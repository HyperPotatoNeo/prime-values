#!/usr/bin/env python3
"""Preview input files locally or forward the native RL command to its installed runtime."""

import hashlib
import json
import os
import sys
from pathlib import Path

COMPONENT = Path(__file__).resolve().parent
sys.path.insert(0, str(COMPONENT / "src"))

from internal.elastic_run.envelope import resolve_envelope, split_operation_id


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(arg in ("-h", "--help") for arg in argv):
        print("Usage: python rl.py @ run.toml [--elastic-execution] [--dry-run] [--operation-id ID]")
        return 0
    operation_id, argv = split_operation_id(argv)
    envelope = resolve_envelope(argv)
    if operation_id is not None and not envelope["elastic_execution"]:
        raise ValueError("--operation-id requires --elastic-execution")
    if envelope["dry_run"] and envelope["elastic_execution"]:
        result = {
            "schema_version": 1,
            "status": "UNVERIFIED_PREVIEW",
            "submitted": False,
            "elastic_execution": True,
            "execution_time_limit_seconds": envelope["execution_time_limit_seconds"],
            "files": [{key: row[key] for key in ("source", "target", "sha256")} for row in envelope["files"]],
        }
        if operation_id is not None:
            result["operation_id"] = operation_id
            result["submission_id"] = "pv-sub-" + hashlib.sha256(operation_id.encode()).hexdigest()[:32]
        print(json.dumps(result, sort_keys=True))
        return 0
    if sys.platform != "linux":
        raise ValueError("Run the native rl command in its supported Linux environment")
    command = ["uv", "run", "--locked", "--project", str(COMPONENT), "rl", *argv]
    if operation_id is None:
        return os.execvp("uv", command)
    return os.execvpe("uv", command, {**os.environ, "PRIME_RL_ELASTIC_OPERATION_ID": operation_id})


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2) from None
