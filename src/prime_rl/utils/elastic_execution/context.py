"""Dependency-free bindings supplied by the owned node supervisor."""

import math
import os
import re
from pathlib import Path

from prime_rl.utils.elastic_execution.storage import read_json, validate_record

IDENTITY = ("run_uid", "attempt_uid", "term", "generation")
PROCESS_IDENTITY = (*IDENTITY, "slot_uid", "pod_uid", "incarnation", "role")
ONE_TIME_RESTORE_FLAGS = ("skip_optimizer", "skip_scheduler", "skip_progress", "skip_dataloader", "weights_only")
SERVING_CONFIG_FIELDS = ("model", "tokenizer", "dtype", "revision", "tokenizer_revision", "enable_lora")

# The one accepted range of the visible-publication scan bound. Site installation
# (retention max_records), the role frontend that copies it into a context and the
# serving pool that enforces it all validate through publication_scan_limit.
PUBLICATION_SCAN_LIMIT_DEFAULT = 10000
PUBLICATION_SCAN_LIMIT_MAX = 100000


def publication_scan_limit(value: object) -> int:
    if type(value) is not int or not 1 <= value <= PUBLICATION_SCAN_LIMIT_MAX:
        raise ValueError(
            "Publication scan requires its finite installed inventory bound "
            f"(an integer from 1 to {PUBLICATION_SCAN_LIMIT_MAX})"
        )
    return value


def is_identity_token(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value) is not None


def load_context(expected_role: str | None = None) -> dict | None:
    filename = os.environ.get("PRIME_ELASTIC_CONTEXT")
    if filename is None:
        return None
    if "NCCL_COMM_ID" in os.environ:
        # A fixed NCCL_COMM_ID makes the bootstrap session magic a constant, so an old
        # execution's peer could no longer be told apart from a new one at bootstrap.
        raise ValueError("Elastic roles never accept NCCL_COMM_ID; NCCL session identity must stay per communicator")
    if not Path(filename).is_absolute():
        raise ValueError("PRIME_ELASTIC_CONTEXT must be an absolute supervisor binding")
    context = validate_record(read_json(filename), required=("schema_version", *PROCESS_IDENTITY))
    for field in PROCESS_IDENTITY:
        if field not in ("term", "generation") and not is_identity_token(context[field]):
            raise ValueError(f"Invalid elastic {field}")
    if context["schema_version"] != 1:
        raise ValueError("Unsupported elastic role context")
    if expected_role is not None and context["role"] != expected_role:
        raise ValueError(f"Elastic context is not for {expected_role}")
    for key in ("control_dir", "canonical_dir", "scratch_dir", "checkpoint_dir"):
        value = context.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"Missing absolute elastic {key}")
    for key in ("restored_step", "seed"):
        if type(context.get(key)) is not int or context[key] < 0:
            raise ValueError(f"Invalid elastic {key}")
    deadline = context.get("deadline")
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("Missing finite elastic deadline")
    return context


def same_branch(record: dict, identity: dict) -> bool:
    """Compare a record to a known execution, treating an omitted branch as the attempt's first branch."""
    if any(record.get(key) is None or record[key] != identity.get(key) for key in ("run_uid", "attempt_uid")):
        return False
    branch = record.get("branch_id", record["attempt_uid"])
    return is_identity_token(branch) and branch == identity.get("branch_id", identity["attempt_uid"])


def identity(context: dict, *, process: bool = False) -> dict:
    return {key: context[key] for key in (PROCESS_IDENTITY if process else IDENTITY)}
