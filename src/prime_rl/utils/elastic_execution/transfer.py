"""Shared contract of the elastic live (NCCL) policy-transfer channel.

The trainer's producer (prime_rl.trainer.rl.broadcast.live) and the policy pool / serving gate derive
the cohort, ranks, record paths and live artifact identity from this one module, so they cannot
disagree. Dependency-light: torch and vLLM are imported only where a store or communicator is opened.

Channel: <control_dir>/policy-transfer/generation_<G>/, G being the writer (trainer) generation, which
is also the committed membership generation the pool fences publications to.
  epoch_<n>.json          trainer  epoch descriptor: cohort, ranks, store, key namespace
  epoch_<n>.ready.json    trainer  rank zero's communicator is formed
  epoch_<n>.failed.json   trainer  formation failed or was abandoned
  step_<s>.offer.json     trainer  policy v<s> will go live on epoch <n>
  step_<s>.ready.json     pool     every fanout engine is paused for it (status READY), or DECLINED
  step_<s>.decision.json  trainer  SEND or WITHDRAWN; only the trainer decides, exactly once
  step_<s>.result.json    trainer  COMPLETE or ABORTED, after the trainer's last bucket drained
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prime_rl.utils.elastic_execution.context import same_branch
from prime_rl.utils.elastic_execution.storage import read_json

SCHEMA_VERSION = 1
PROTOCOL = 1  # the pool ACK's `transfer_protocol`; anything else keeps every update on file
WIRE = "prime_rl.nccl.layerwise/v1"  # upstream NCCLWeightBroadcastSender/Receiver framing, unchanged
FANOUT_STATES = ("routable", "retiring")
SERVING_DTYPES = ("bfloat16", "float16", "float32")
STEP_RECORDS = ("offer", "ready", "decision", "result")
# The one wire meaning of each answer record: (field, allowed values). Producer and consumers write
# through step_record and read through record_status, so a field rename cannot silently decline.
STEP_STATUS = {
    "ready": ("status", ("READY", "DECLINED")),
    "decision": ("decision", ("SEND", "WITHDRAWN")),
    "result": ("status", ("COMPLETE", "ABORTED")),
}
_WRITER_FIELDS = ("run_uid", "attempt_uid", "term", "generation")
EPOCH_RETENTION = 8  # newest formations whose epoch records the trainer keeps
DEFAULTS: dict[str, Any] = {
    "ready_timeout": 300.0,  # offer -> pool READY (pause/drain of the fanout)
    "op_timeout": 120.0,  # enqueued sends without GPU progress before ncclCommAbort
    "formation_timeout": 300.0,  # arrival of the whole cohort at the store for one epoch
    "abort_grace": 30.0,  # ncclCommAbort -> stream drained, else the trainer process exits
}
RECORD_RETENTION = 64  # offered steps whose records the trainer keeps; older ones are deleted
_BINDING_FIELDS = {"schema_version", "host", "port", "dtype", "quantize_in_weight_transfer", *DEFAULTS}


def transfer_binding(record: dict) -> dict | None:
    """The supervisor's `weight_transfer` binding with defaults, or None when none is bound."""
    binding = record.get("weight_transfer")
    if binding is None:
        return None
    if not isinstance(binding, dict) or binding.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported elastic weight_transfer binding")
    unknown = set(binding) - _BINDING_FIELDS
    if unknown:
        raise ValueError(f"Unknown elastic weight_transfer fields: {sorted(unknown)}")
    if not isinstance(binding.get("host"), str) or not binding["host"]:
        raise ValueError("weight_transfer.host must be a nonempty string")
    if type(binding.get("port")) is not int or not 0 < binding["port"] < 65536:
        raise ValueError("weight_transfer.port must be the supervisor-reserved TCP port")
    if binding.get("dtype") not in SERVING_DTYPES:
        raise ValueError(f"weight_transfer.dtype must be one of {SERVING_DTYPES}")
    if type(binding.get("quantize_in_weight_transfer", False)) is not bool:
        raise ValueError("weight_transfer.quantize_in_weight_transfer must be boolean")
    resolved = {**DEFAULTS, **binding}
    for key in ("ready_timeout", "op_timeout", "formation_timeout", "abort_grace"):
        value = resolved[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"weight_transfer.{key} must be a positive finite number")
    return resolved


def channel_dir(control_dir: str | Path, generation: int) -> Path:
    return Path(control_dir) / "policy-transfer" / f"generation_{generation}"


def epoch_path(channel: Path, epoch: int, status: str | None = None) -> Path:
    if status not in (None, "ready", "failed"):
        raise ValueError(f"Unknown epoch record {status!r}")
    return channel / (f"epoch_{epoch}.json" if status is None else f"epoch_{epoch}.{status}.json")


def step_path(channel: Path, step: int, kind: str) -> Path:
    if kind not in STEP_RECORDS:
        raise ValueError(f"Unknown step record {kind!r}")
    return channel / f"step_{step}.{kind}.json"


def step_record(kind: str, offer: dict, value: str, **fields: Any) -> dict:
    """The `kind` record answering `offer`. Raises on a value the wire does not define, so no writer
    can emit a record its reader would ignore. Trainer records carry the writer identity."""
    field, allowed = STEP_STATUS[kind]
    if value not in allowed:
        raise ValueError(f"Unknown {kind} value {value!r}")
    record = {"schema_version": SCHEMA_VERSION, "step": offer["step"], "transfer_id": offer["transfer_id"]}
    if kind != "ready":
        record.update({key: offer[key] for key in _WRITER_FIELDS})
        if "branch_id" in offer:
            record["branch_id"] = offer["branch_id"]
    return {**fields, **record, field: value}


def record_status(record: Any, offer: dict, kind: str) -> str | None:
    """The value of a `kind` record only if it answers exactly this offer. None (fail closed) for an
    absent, foreign, older or malformed record."""
    field, allowed = STEP_STATUS[kind]
    if (
        not isinstance(record, dict)
        or record.get("schema_version") != SCHEMA_VERSION
        or not isinstance(offer.get("transfer_id"), str)
        or record.get("transfer_id") != offer["transfer_id"]
        or type(record.get("step")) is not int
        or record["step"] != offer.get("step")
        or record.get(field) not in allowed
    ):
        return None
    if kind == "ready":
        if any(record.get(key) != offer.get(key) for key in ("epoch", "membership_revision")):
            return None
    elif any(record.get(key) != offer.get(key) for key in _WRITER_FIELDS) or record.get(
        "branch_id", record.get("attempt_uid")
    ) != offer.get("branch_id", offer.get("attempt_uid")):
        return None
    return record[field]


def last_epoch(channel: Path) -> int:
    numbers = [
        int(match[1])
        for path in channel.glob("epoch_*.json")
        if (match := re.fullmatch(r"epoch_([0-9]+)\.json", path.name)) is not None
    ]
    return max(numbers, default=0)


def branch_identity(record: dict) -> dict:
    """The pool's `_identity()`: run and attempt, plus branch_id only for branch n >= 1."""
    identity = {key: record[key] for key in ("run_uid", "attempt_uid")}
    branch = record.get("branch_id", identity["attempt_uid"])
    if branch != identity["attempt_uid"]:
        identity["branch_id"] = branch
    return identity


def canonical_digest(record: Any) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class Cohort:
    """The committed serving fanout one communicator spans (rank 0 is the trainer)."""

    term: int
    generation: int
    revision: int
    operation_id: str
    members: tuple[tuple[str, str, str, int], ...]  # (unit_uid, pod_uid, incarnation, ranks), by unit_uid
    publication_hold: bool
    closed_step: int | None
    transitional: bool  # a prepared unit is present: growth in progress
    settled_step: int | None = None  # the ACK's settled_policy_step: serving's proof of adoption

    @property
    def world_size(self) -> int:
        return 1 + sum(ranks for *_, ranks in self.members)

    def rank_offsets(self) -> dict[str, int]:
        offsets, offset = {}, 0
        for unit_uid, _, _, ranks in self.members:
            offsets[unit_uid] = offset
            offset += ranks
        return offsets

    @property
    def key(self) -> str:
        """Communicator reuse key. Excludes revision, hold and closed step: only who receives matters."""
        return canonical_digest(
            {"term": self.term, "generation": self.generation, "members": [list(m) for m in self.members]}
        )


def committed_cohort(control_dir: str | Path, identity: dict, *, term: int) -> Cohort | None:
    """The pool's committed, transfer-capable fanout, or None (then the update goes by file).

    Committed means the ACK names exactly the request's term, generation, revision and operation;
    any proposal still in flight yields None. Every fanout member must declare `transfer_ranks`.
    """
    root = Path(control_dir)
    try:
        request = read_json(root / "policy-membership.json")
        ack = read_json(root / "policy-membership-ack.json")
    except FileNotFoundError:
        return None
    if request.get("schema_version") != 1 or ack.get("schema_version") != 1:
        return None
    if not same_branch(request, identity) or not same_branch(ack, identity):
        return None
    if ack.get("status") != "ACK" or ack.get("transfer_protocol") != PROTOCOL:
        return None
    if any(ack.get(key) != request.get(key) for key in ("term", "generation", "revision", "operation_id")):
        return None
    if any(type(request.get(key)) is not int or request[key] < 0 for key in ("term", "generation", "revision")):
        return None
    if request["term"] != term or not isinstance(request.get("members"), list):
        return None
    withdrawn = set(ack.get("withdrawn") or [])
    fanout = [
        member
        for member in request["members"]
        if isinstance(member, dict) and member.get("state") in FANOUT_STATES and member.get("unit_uid") not in withdrawn
    ]
    if set(ack.get("fanout") or []) != {member.get("unit_uid") for member in fanout}:
        return None
    members = []
    for member in fanout:
        ranks = member.get("transfer_ranks")
        if type(ranks) is not int or ranks < 1:
            return None
        if any(
            not isinstance(member.get(key), str) or not member[key] for key in ("unit_uid", "pod_uid", "incarnation")
        ):
            return None
        members.append((member["unit_uid"], member["pod_uid"], member["incarnation"], ranks))
    if not members:
        return None
    return Cohort(
        term=request["term"],
        generation=request["generation"],
        revision=request["revision"],
        operation_id=str(request.get("operation_id")),
        members=tuple(sorted(members)),
        publication_hold=bool(request.get("publication_hold", False)),
        closed_step=request.get("closed_step"),
        transitional=any(isinstance(m, dict) and m.get("state") == "prepared" for m in request["members"]),
        settled_step=ack["settled_policy_step"] if type(ack.get("settled_policy_step")) is int else None,
    )


def epoch_descriptor(
    *, writer: dict, cohort: Cohort, epoch: int, host: str, port: int, binding: dict, nonce: str
) -> dict:
    """The record every receiver joins from. `writer` is the trainer's branch identity, term, generation."""
    offsets = cohort.rank_offsets()
    namespace = "/".join(
        (
            "prime-policy-transfer",
            writer["run_uid"],
            writer["attempt_uid"],
            writer.get("branch_id", writer["attempt_uid"]),
            f"t{writer['term']}",
            f"g{writer['generation']}",
            f"mt{cohort.term}",
            f"r{cohort.revision}",
            f"e{epoch}",
            nonce,
        )
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL,
        "wire": WIRE,
        **writer,
        "epoch": epoch,
        "namespace": namespace,
        "cohort_key": cohort.key,
        "membership_term": cohort.term,
        "membership_generation": cohort.generation,
        "membership_revision": cohort.revision,
        "host": host,
        "port": port,
        "world_size": cohort.world_size,
        "members": [
            {"unit_uid": uid, "pod_uid": pod, "incarnation": inc, "ranks": ranks, "rank_offset": offsets[uid]}
            for uid, pod, inc, ranks in cohort.members
        ],
        "formation_timeout": binding["formation_timeout"],
        "abort_grace": binding.get("abort_grace", DEFAULTS["abort_grace"]),
        "deadline": time.time() + binding["formation_timeout"],
    }


def live_artifact(offer: dict) -> dict:
    """The identity serving attests for a live delivery. Its sha256 is the offer's canonical digest,
    never a content hash; a file publication that `materializes` it names the same digest."""
    artifact = {
        key: offer[key] for key in ("run_uid", "attempt_uid", "term", "generation", "step", "base_model", "transfer_id")
    }
    if "branch_id" in offer:
        artifact["branch_id"] = offer["branch_id"]
    artifact.update(kind="full", transport="nccl", sha256=canonical_digest(offer))
    return artifact


def open_store(host: str, port: int, timeout: float, *, is_master: bool):
    """The generation's rendezvous store: hosted once by the trainer, joined by every receiver."""
    from datetime import timedelta

    from torch.distributed import TCPStore

    return TCPStore(
        host, port, world_size=None, is_master=is_master, timeout=timedelta(seconds=timeout), wait_for_workers=False
    )


def form_communicator(
    store, namespace: str, rank: int, world_size: int, device, timeout: float, *, factory=None, abort_grace=None
):
    """Join one epoch's communicator through `store`, under the epoch's own key namespace.

    Every receiver registers before rank zero mints the NCCL unique id, so rank zero enters the
    native initialization only once the whole cohort reached the store. A rank registered
    twice (a stale or duplicated process) fails the epoch instead of joining it.
    """
    from datetime import timedelta

    from torch.distributed import PrefixStore

    deadline = time.monotonic() + timeout
    if world_size < 2 or not 0 <= rank < world_size:
        raise ValueError(f"Invalid policy-transfer rank {rank} of {world_size}")
    scoped = PrefixStore(f"{namespace}/", store)
    announce = getattr(factory, "announce_bootstrap", None)
    if rank == 0:
        keys = [f"arrived/{peer}" for peer in range(1, world_size)]
        scoped.wait(keys, timedelta(seconds=timeout))
        duplicated = [key for key in keys if scoped.add(key, 0) != 1]
        if duplicated:
            raise RuntimeError(f"Policy-transfer ranks registered twice: {duplicated}")
    else:
        if announce is not None:
            announce(scoped, rank)
        if scoped.add(f"arrived/{rank}", 1) != 1:
            raise RuntimeError(f"Rank {rank} joined policy-transfer epoch {namespace} twice")
    if factory is not None:
        if announce is not None:
            return factory(scoped, rank, world_size, device, timeout=deadline - time.monotonic())
        return factory(scoped, rank, world_size, device)

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

    from prime_rl.utils.nccl import UniqueIdProcessGroup
    from prime_rl.utils.nccl_compat import local_nccl_version

    # Mixed runtime receivers verify the actual NCCL build before entering the collective.
    version = local_nccl_version(NCCLLibrary) if rank == 0 else None
    group = UniqueIdProcessGroup(rank=rank, world_size=world_size, store=scoped, nccl_version=version)
    if rank == 0:
        from prime_rl.utils.policy_nccl import PreparedPolicy, select_sender

        channels = select_sender(scoped, world_size)
        if channels is not None:
            from vllm.distributed.device_communicators import pynccl_wrapper

            prepared = PreparedPolicy(group, device, channels, pynccl_wrapper)
            prepared.abort_grace = DEFAULTS["abort_grace"] if abort_grace is None else abort_grace
            return prepared.activate(deadline - time.monotonic())
    return PyNcclCommunicator(group, device=device)


def join_communicator(
    descriptor: dict, unit_uid: str, local_rank: int, device, *, timeout: float | None = None, factory=None
):
    """Receiver side: worker `local_rank` of `unit_uid` joins the epoch at rank 1 + offset + local_rank."""
    member = next((m for m in descriptor["members"] if m["unit_uid"] == unit_uid), None)
    if member is None:
        raise ValueError(f"Serving unit {unit_uid} is not in policy-transfer epoch {descriptor['epoch']}")
    if not 0 <= local_rank < member["ranks"]:
        raise ValueError(f"Worker {local_rank} is outside unit {unit_uid}'s {member['ranks']} transfer ranks")
    timeout = float(descriptor["formation_timeout"] if timeout is None else timeout)
    deadline = time.monotonic() + timeout
    store = open_store(descriptor["host"], descriptor["port"], timeout, is_master=False)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Policy-transfer epoch expired while connecting to the trainer store")
    rank = 1 + member["rank_offset"] + local_rank
    return form_communicator(
        store, descriptor["namespace"], rank, descriptor["world_size"], device, remaining, factory=factory
    )


def release_communicator(communicator) -> None:
    """Retire the owning native or scoped communicator through its idempotent destroy method."""
    if communicator is None:
        return
    try:
        communicator.destroy()
    except Exception:
        import logging

        logging.getLogger(__name__).exception("Releasing a policy-transfer communicator failed")
