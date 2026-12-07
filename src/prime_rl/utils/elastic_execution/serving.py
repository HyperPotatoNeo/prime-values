"""A connection-independent mutation gate for one elastic policy engine."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from prime_rl.utils.elastic_execution.context import SERVING_CONFIG_FIELDS, is_identity_token
from prime_rl.utils.elastic_execution.pool import (
    ControlSuperseded,
    is_live,
    materializes,
    transfer_status,
    validate_artifact,
)
from prime_rl.utils.elastic_execution.storage import (
    ArtifactCtimeChanged,
    read_json,
    read_verified_json,
    transient_storage_error,
    validate_record,
    verify_weight_manifest,
)
from prime_rl.utils.elastic_execution.transfer import (
    PROTOCOL,
    SCHEMA_VERSION,
    WIRE,
    canonical_digest,
    channel_dir,
    committed_cohort,
    epoch_path,
    live_artifact,
    step_path,
)


class ServingFenceError(ValueError):
    pass


class ServingOwnerSuperseded(ServingFenceError, ControlSuperseded):
    def __init__(self, command, observed_term):
        super().__init__("Serving-control term is not the supervisor's current API owner grant")
        self.detail = _wait_detail(command, "OWNER_GRANT_SUPERSEDED", observed_term)


class ServingMembershipPending(ServingFenceError):
    def __init__(self, command, observed_term, observed_revision):
        super().__init__("Serving membership differs from the addressed control revision")
        advanced = observed_term == command["term"] and observed_revision > command["membership_revision"]
        self.detail = _wait_detail(
            command, "MEMBERSHIP_ADVANCED" if advanced else "MEMBERSHIP_SUPERSEDED", observed_term
        )
        self.detail["observed_revision"] = observed_revision


def artifact_fence(context, artifact, *, verify=True):
    """Fence one policy artifact to the current execution branch.

    A full/adapter artifact must be a publication of exactly this run, attempt and branch. The
    single exception is the policy this execution was explicitly started from: it must equal the
    bound artifact field for field, and (once per caller, `verify`) the immutable bundle named by
    reference must still have its digest, name this artifact as its policy and carry its version.
    A base artifact is the pinned startup model and has no producer branch.
    """
    if artifact.get("kind") == "base":
        return
    current = {key: context[key] for key in ("run_uid", "attempt_uid")}
    current["branch_id"] = context.get("branch_id", context["attempt_uid"])
    produced = {key: artifact.get(key) for key in ("run_uid", "attempt_uid")}
    produced["branch_id"] = artifact.get("branch_id", artifact.get("attempt_uid"))
    if produced == current:
        return
    bound = context.get("parent_policy")
    if not isinstance(bound, dict) or artifact != bound.get("artifact"):
        raise ServingFenceError("Policy artifact belongs to another execution branch")
    if artifact.get("run_uid") != context["run_uid"] or artifact.get("step") != bound.get("step"):
        raise ServingFenceError("Selected parent policy has another run or version")
    if not verify:
        return
    reference = bound.get("bundle") or {}
    try:
        bundle = read_verified_json(reference["path"], reference["sha256"], max_bytes=4 << 20)
    except ValueError as error:
        raise ServingFenceError("Selected parent bundle changed or is invalid") from error
    except (OSError, KeyError, TypeError) as error:
        raise ServingFenceError("Selected parent bundle is unavailable") from error
    if (
        bundle.get("policy") != artifact
        or bundle.get("step") != bound["step"]
        or bundle.get("run_uid") != context["run_uid"]
    ):
        raise ServingFenceError("Selected parent bundle does not name this policy artifact and version")


def key_of(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _wait_detail(command, code, observed_term):
    return {
        "schema_version": 1,
        "code": code,
        **{
            key: command[key]
            for key in (
                "run_uid",
                "attempt_uid",
                "pod_uid",
                "incarnation",
                "generation",
                "unit_uid",
                "operation_id",
                "membership_revision",
                "publication_hold",
                "closed_step",
            )
        },
        "request_term": command["term"],
        "observed_term": observed_term,
    }


def _plain(value):
    """A resolved vLLM sub-config (dict, JSON string or config object) as a plain dict, or None."""
    if value is None or isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    return {
        key: getattr(value, key) for key in dir(value) if not key.startswith("_") and not callable(getattr(value, key))
    }


def _local_kv_connector(connector):
    """Only vLLM's native CPU offloading is listener-free (pinned 0.32.0: no socket in the connector,
    its factory or ``v1/kv_offload``). A disk tier is refused: shared files may outlive a branch and
    serve KV computed with other weights."""
    name = connector.get("kv_connector")
    extra = connector.get("kv_connector_extra_config") or {}
    if name == "MultiConnector":
        return all(_local_kv_connector(child) for child in extra.get("connectors") or [{}])
    return (
        name == "OffloadingConnector"
        and extra.get("spec_name", "CPUOffloadingSpec") == "CPUOffloadingSpec"
        and not extra.get("secondary_tiers")
    )


def unit_listener_contract(args):
    """Refuse resolved vLLM arguments that open a listener the branch table cannot fence.

    Called on the final arguments (after ``vllm_extra``), before vLLM starts any process. With
    these values pinned vLLM 0.32.0 is local-only: the DP handshake and engine-client sockets are
    IPC (``v1/engine/utils.py`` 1114-1153, 1306-1324), no DP coordinator (``config/vllm.py``
    843-862), no headless or multi-node executor, and no KV-transfer or KV-event socket. Only the
    unit's own HTTP port listens, and the builder places that in the branch block.
    """
    reasons = []
    if getattr(args, "data_parallel_size", 1) != 1 or getattr(args, "data_parallel_size_local", None) not in (None, 1):
        reasons.append("data parallelism")
    if getattr(args, "headless", False) or getattr(args, "api_server_count", 1) != 1:
        reasons.append("headless or multiple API servers")
    for flag in ("enable_elastic_ep", "data_parallel_external_lb", "data_parallel_hybrid_lb"):
        if getattr(args, flag, False):
            reasons.append(flag)
    if getattr(args, "nnodes", 1) not in (None, 1) or getattr(args, "node_rank", 0) not in (None, 0):
        reasons.append("multi-node execution")
    if getattr(args, "distributed_executor_backend", None) not in (None, "mp", "uni"):
        reasons.append("distributed_executor_backend")
    transfer = _plain(getattr(args, "kv_transfer_config", None))
    if transfer is not None and not _local_kv_connector(transfer):
        reasons.append("a networked or disk-tier KV connector")
    events = _plain(getattr(args, "kv_events_config", None))
    if events is not None and events.get("enable_kv_cache_events") and events.get("publisher") != "null":
        reasons.append("a KV event publisher")
    if reasons:
        raise ServingFenceError(
            "Elastic serving units must be single-node and listener-free beyond their HTTP port; refused: "
            + ", ".join(reasons)
        )


def validate_serving_config(context, args, model_config):
    """Compare normal vLLM resolution with the supervisor's pinned launch proof."""
    expected = context.get("serving_config")
    if not isinstance(expected, dict) or set(expected) != set(SERVING_CONFIG_FIELDS):
        raise ServingFenceError("Missing complete parsed serving-config proof")
    actual = {key: getattr(args, key, None) for key in SERVING_CONFIG_FIELDS}
    if actual != expected:
        raise ServingFenceError("Parsed vLLM model/tokenizer/dtype differs from the pinned serving config")
    if getattr(args, "headless", False) or getattr(args, "api_server_count", 1) != 1:
        raise ServingFenceError("Owned policy serving initially requires one API process per complete serving unit")
    if model_config is None:
        raise ServingFenceError("Owned serving requires vLLM's actual resolved ModelConfig")
    resolved = {
        "model": getattr(model_config, "model", None),
        "tokenizer": getattr(model_config, "tokenizer", None),
        "dtype": str(getattr(model_config, "dtype", None)).removeprefix("torch."),
    }
    if any(not isinstance(value, str) or not value or value == "None" for value in resolved.values()):
        raise ServingFenceError("vLLM did not resolve a complete model/tokenizer/dtype identity")
    if resolved != context.get("resolved_serving_config"):
        raise ServingFenceError("Resolved vLLM model/tokenizer/dtype differs from the pinned serving config")
    return resolved


def _start_operation(operation):
    task = asyncio.create_task(operation())
    task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    return task


class ServingOperationGate:
    def __init__(self, context: dict, loaded_model_path: str, *, start_operation=_start_operation):
        self.context = context
        self.loaded_model_path = loaded_model_path
        self._start_operation = start_operation
        self.lock = asyncio.Lock()
        self.last_key = None
        self.last_task = None
        # The one orchestrator pool this incarnation obeys and the newest number of that pool's
        # command sequence it accepted (`ordered`). Memory only: a restart is a new incarnation.
        self.source = None
        self.sequence = -1
        self.attestation = {
            key: context[key] for key in ("run_uid", "attempt_uid", "term", "generation", "pod_uid", "incarnation")
        }
        self.attestation["serving_identity"] = context["serving_identity"]
        self.branch = context.get("branch_id", context["attempt_uid"])
        if self.branch != context["attempt_uid"]:
            self.attestation["branch_id"] = self.branch
        self.parent_verified = False
        self.attestation["artifact"] = None
        self.loaded_artifact = None
        self.routable = asyncio.Event()
        self.has_released = False
        self.pending_release: asyncio.Future[bool] | None = None
        # (artifact, load_path, inventory_path) byte-verified by this gate while handling
        # the PAUSE that precedes its adoption; consumed by the next adopt.
        self.verified_pause = None
        # Live (NCCL) transfer. `transfer_protocol` is set by the server when the worker can
        # receive. `transfer` is the joined epoch. A new writer generation restarts epoch numbering.
        # `spent` is the last transfer id a receive was attempted for.
        self.transfer_protocol = None
        self.transfer = None
        self.join_key: tuple[tuple[int, int], str] | None = None  # (generation, epoch), descriptor digest
        self.join_task = None
        self.spent = None

    def _hold_release(self):
        self.routable.clear()
        if self.pending_release is None:
            self.pending_release = asyncio.get_running_loop().create_future()

    def finish_release(self, released):
        if released:
            self.has_released = True
            self.routable.set()
        else:
            self.routable.clear()
        if self.pending_release is not None:
            self.pending_release.set_result(released)
            self.pending_release = None

    def validate(self, command):
        self._validate(command)

    def _validate(self, command):
        """`validate`, returning the membership request it observed so a caller can re-prove on it."""
        validate_record(
            command,
            required=(
                "run_uid",
                "attempt_uid",
                "term",
                "generation",
                "pod_uid",
                "incarnation",
                "operation_id",
                "membership_revision",
            ),
        )
        # Schema 2 is the ordered protocol. A caller that cannot number its commands is refused
        # rather than served unordered, and an engine without this gate refuses schema 2.
        if command.get("schema_version") != 2:
            raise ServingFenceError("Unsupported serving-control schema")
        if (
            not is_identity_token(command.get("source"))
            or type(command.get("sequence")) is not int
            or command["sequence"] < 0
        ):
            raise ServingFenceError("Serving-control lacks its orchestrator source and sequence")
        if (
            "publication_hold" not in command
            or "closed_step" not in command
            or type(command["publication_hold"]) is not bool
            or (
                command["closed_step"] is not None
                and (type(command["closed_step"]) is not int or command["closed_step"] < 0)
            )
        ):
            raise ServingFenceError("Unsupported serving-control publication fence")
        for key in ("run_uid", "attempt_uid", "pod_uid", "incarnation", "serving_identity"):
            if command.get(key) != self.context.get(key):
                raise ServingFenceError(f"Serving-control {key} mismatch")
        # The command, like the membership below and every later publication, is fenced to the
        # current branch. Only the artifact may come from the explicitly selected parent.
        branch = self.context.get("branch_id", self.context.get("attempt_uid"))
        if command.get("branch_id", command["attempt_uid"]) != branch:
            raise ServingFenceError("Serving-control execution branch mismatch")
        artifact = command.get("artifact")
        if not isinstance(artifact, dict):
            raise ServingFenceError("Serving-control lacks its policy artifact")
        parent = artifact == (self.context.get("parent_policy") or {}).get("artifact")
        artifact_fence(self.context, artifact, verify=not self.parent_verified)
        self.parent_verified = self.parent_verified or parent
        authority = read_json(
            Path(self.context.get("authority_path", Path(self.context["control_dir"]) / "authority.json"))
        )
        if (
            authority.get("schema_version") != 1
            or any(authority.get(key) != command[key] for key in ("run_uid", "attempt_uid"))
            or type(authority.get("term")) is not int
            or authority["term"] < command["term"]
        ):
            raise ServingFenceError("Serving-control term is not the supervisor's current API owner grant")
        if command["term"] < authority["term"]:
            raise ServingOwnerSuperseded(command, authority["term"])
        request = read_json(Path(self.context["control_dir"]) / "policy-membership.json")
        if request.get("branch_id", request.get("attempt_uid")) != branch:
            raise ServingFenceError("Serving membership belongs to another execution branch")
        members = [m for m in request.get("members", []) if m.get("unit_uid") == command.get("unit_uid")]
        # A proposal can add unready capacity while existing members keep their
        # committed fence. Only changes affecting this unit/publication supersede
        # its old-revision command; compatible additions must not pause service.
        compatible = (
            request.get("generation") == command["generation"]
            and request.get("publication_hold", False) == command["publication_hold"]
            and request.get("closed_step") == command["closed_step"]
            and len(members) == 1
            and all(members[0].get(key) == command[key] for key in ("pod_uid", "incarnation"))
            and all(members[0].get(key) == value for key, value in command["serving_identity"].items())
            and (request.get("closed_step") is None or command["artifact"]["step"] <= request["closed_step"])
        )
        if (
            request.get("schema_version") == 1
            and all(request.get(key) == command[key] for key in ("run_uid", "attempt_uid"))
            and type(request.get("term")) is int
            and type(request.get("revision")) is int
            and request["revision"] >= 0
            and (
                0 <= request["term"] < command["term"]
                or request["term"] == command["term"]
                and (
                    request["revision"] < command["membership_revision"]
                    or request["revision"] > command["membership_revision"]
                    and not compatible
                )
            )
        ):
            raise ServingMembershipPending(command, request["term"], request["revision"])
        if type(request.get("revision")) is not int or (
            request["revision"] != command["membership_revision"] and not compatible
        ):
            raise ServingFenceError("Serving-control membership revision is not the current committed fence")
        if request["revision"] == command["membership_revision"] and (
            request.get("publication_hold", False) != command["publication_hold"]
            or request.get("closed_step") != command["closed_step"]
        ):
            raise ServingFenceError("Serving-control publication fence differs at the committed revision")
        for key in ("run_uid", "attempt_uid", "term", "generation"):
            if command.get(key) != request.get(key):
                raise ServingFenceError(f"Serving-control {key} is not the current committed fence")
        members = [m for m in request["members"] if m["unit_uid"] == command.get("unit_uid")]
        if len(members) != 1 or any(members[0].get(k) != command[k] for k in ("pod_uid", "incarnation")):
            raise ServingFenceError("Serving process is absent from the committed membership")
        if command.get("action") not in ("pause", "adopt", "resume", "transfer_join") or not isinstance(
            command.get("operation_id"), str
        ):
            raise ServingFenceError("Unsupported serving operation")
        artifact = command["artifact"]
        if artifact["base_model"] != self.context["serving_identity"]["base_model"]:
            raise ServingFenceError("Policy artifact changes the frozen base-model identity")
        closed = request.get("closed_step")
        if closed is not None and artifact["step"] > closed:
            raise ServingFenceError("Policy artifact is above the closed writer range")
        return request

    def _live_fence(self, command, offer):
        """`validate` for a pending new live adoption, before its receive and after COMPLETE.

        The writer must still be the offer's. At the command's own revision nothing more is read.
        A request that has moved on is re-proven by `_grown_past` against the same request that
        `validate` just read, even when this unit itself is unchanged.
        """
        request = self._validate(command)
        try:
            proven = request.get("writer_term", request["term"]) == offer["term"] and (
                request["revision"] == command["membership_revision"]
                or self._grown_past(
                    command, offer, request, channel_dir(Path(self.context["control_dir"]), command["generation"])
                )
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ServingFenceError(f"Live policy offer is no longer provable: {error}") from error
        if not proven:
            raise ServingFenceError("Membership moved past the live offer's joined cohort or writer")

    def _own(self, record):
        return (
            isinstance(record, dict)
            and all(record.get(key) == self.context[key] for key in ("run_uid", "attempt_uid"))
            and record.get("branch_id", record.get("attempt_uid")) == self.branch
        )

    def _epoch(self, command):
        """The epoch descriptor a join names, proven field by field from this branch's own channel."""
        control = Path(self.context["control_dir"])
        channel = channel_dir(control, command["generation"])
        reference = command.get("transfer_epoch")
        try:
            path = Path(reference["path"])
            if path.parent != channel:
                raise ValueError("descriptor lies outside this branch's policy-transfer channel")
            descriptor = read_json(path)
            request = read_json(control / "policy-membership.json")
            identity = {key: self.context[key] for key in ("run_uid", "attempt_uid")}
            if self.branch != identity["attempt_uid"]:
                identity["branch_id"] = self.branch
            cohort = committed_cohort(control, identity, term=command["term"])
            offsets = cohort.rank_offsets()
            proven = (
                canonical_digest(descriptor) == reference["sha256"]
                and path == epoch_path(channel, descriptor["epoch"])
                and (descriptor["schema_version"], descriptor["protocol"], descriptor["wire"])
                == (SCHEMA_VERSION, PROTOCOL, WIRE)
                and self._own(descriptor)
                and descriptor["term"] == request.get("writer_term", request["term"])
                and descriptor["generation"] == descriptor["membership_generation"] == command["generation"]
                and descriptor["membership_term"] == command["term"]
                and descriptor["cohort_key"] == cohort.key
                and descriptor["world_size"] == cohort.world_size
                and descriptor["members"]
                == [
                    {"unit_uid": uid, "pod_uid": pod, "incarnation": inc, "ranks": ranks, "rank_offset": offsets[uid]}
                    for uid, pod, inc, ranks in cohort.members
                ]
                and any(
                    member["unit_uid"] == command["unit_uid"]
                    and member["pod_uid"] == self.context["pod_uid"]
                    and member["incarnation"] == self.context["incarnation"]
                    for member in descriptor["members"]
                )
                and time.time() < descriptor["deadline"]
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ServingFenceError(
                f"Policy-transfer epoch is not provable from this branch's channel: {error}"
            ) from error
        if not proven:
            raise ServingFenceError("Policy-transfer epoch does not match this unit's committed cohort and fence")
        return descriptor

    def _grown_past(self, command, offer, request, channel):
        """A SEND decided for the joined fanout stays valid while that fanout is still the committed one.

        `join_key` holds the descriptor's digest only after `_epoch` proved it, so identical bytes
        need no re-proof. The rest is reread. Offer and READY must name exactly the joined fanout.
        The pool's envelope must still commit that fanout, open, at the offer's revision. The pool
        commits MEMBERSHIP/fanout changes only under its publication lock, which the old transfer
        holds, so ACK and REJECTED both describe the old commit and no unit outside the fanout was
        committed before this read (REJECTED itself may be written outside the lock). The newer request must keep every joined unit routable and unchanged. Every
        other unit may only be prepared (new) or retiring (never committed, so the pool withdraws it
        under that lock), or be absent. Malformed records raise into the caller, which fails closed.
        """
        old = command["membership_revision"]
        position, digest = self.join_key or (None, None)
        if position != (command["generation"], offer["epoch"]) or offer["membership_revision"] != old:
            return False
        descriptor = read_json(epoch_path(channel, offer["epoch"]))
        if canonical_digest(descriptor) != digest:
            return False
        fence = (command["term"], command["generation"])
        joined = {
            m["unit_uid"]: ("routable", m["pod_uid"], m["incarnation"], m["ranks"]) for m in descriptor["members"]
        }
        uids = list(joined)  # sorted and unique, as proven at join
        ready = read_json(step_path(channel, offer["step"], "ready"))
        ack = read_json(Path(self.context["control_dir"]) / "policy-membership-ack.json")
        members = request["members"]
        idents = [(m["unit_uid"], m["pod_uid"], m["incarnation"]) for m in members]
        current = {ident[0]: (m["state"], *ident[1:], m.get("transfer_ranks")) for m, ident in zip(members, idents)}

        def committed(ack):
            if ack.get("status") == "ACK":
                revision = ack.get("revision")
                return type(revision) is int and (ack.get("term"), ack.get("generation"), revision) == (*fence, old)
            # REJECTED keeps the old commit (term/generation/revision) next to the rejected proposal
            # (term/generation/revision/operation_id) and the unit that failed it. That unit was never
            # joined. Either the rejected proposal is this request and the unit is newly prepared, or
            # a later revision from the same owner rolled it back and the unit is retiring or gone.
            keys = ("term", "generation", "revision", "operation_id")
            base = tuple(ack.get(f"committed_{key}") for key in keys[:3])
            proposal = tuple(ack.get(key) for key in keys)
            failed = ack.get("unit_uid")
            if not (
                ack.get("status") == "REJECTED"
                and all(type(value) is int for value in base + proposal[:3])
                and base == (*fence, old)
                and isinstance(proposal[3], str)
                and proposal[3]
                and isinstance(failed, str)
                and failed
                and failed not in joined
            ):
                return False
            state = current.get(failed, (None,))[0]
            if proposal == tuple(request.get(key) for key in keys):
                return state == "prepared"
            return proposal[:2] == fence and old < proposal[2] < request["revision"] and state in (None, "retiring")

        return (
            (offer["membership_term"], offer["cohort_key"], offer["members"])
            == (command["term"], descriptor["cohort_key"], uids)
            and (descriptor["membership_term"], descriptor["membership_generation"]) == fence
            and transfer_status(ready, offer, "ready") == "READY"
            and ready.get("members") == uids
            and (ack.get("schema_version"), ack.get("transfer_protocol")) == (1, PROTOCOL)
            and self._own(ack)
            and committed(ack)
            and ack.get("publication_hold") is False
            and ack.get("closed_step") is None
            and ack.get("prepared") == ack.get("withdrawn") == ack.get("retiring") == []
            and isinstance(ack.get("fanout"), list)
            and ack["fanout"] == ack.get("routable")
            and sorted(ack["fanout"]) == uids
            and request.get("schema_version") == 1
            and self._own(request)
            and type(request["revision"]) is int
            and request["revision"] > old
            and (request["term"], request["generation"]) == fence
            and request.get("publication_hold", False) is False
            and request.get("closed_step") is None
            and all(isinstance(part, str) and part for ident in idents for part in ident)
            and len(current) == len({ident[1:] for ident in idents}) == len(members)
            and all(current.get(uid) == unit and type(current[uid][3]) is int for uid, unit in joined.items())
            and all(current[uid][0] in ("prepared", "retiring") for uid in current.keys() - joined.keys())
        )

    def _live_offer(self, command):
        """The offer behind a live adopt: own branch, committed writer and revision, the joined
        epoch, and the trainer's SEND. Its canonical digest is the artifact being attested.
        Only a revision that has since moved on takes the slower unchanged-fanout proof (`_grown_past`)."""
        artifact = command["artifact"]
        control = Path(self.context["control_dir"])
        channel = channel_dir(control, command["generation"])
        try:
            offer = read_json(step_path(channel, artifact["step"], "offer"))
            decision = read_json(step_path(channel, artifact["step"], "decision"))
            request = read_json(control / "policy-membership.json")
            proven = (
                self._own(offer)
                and live_artifact(offer) == artifact
                and offer["term"] == request.get("writer_term", request["term"])
                and offer["generation"] == command["generation"]
                and offer["membership_revision"] == command["membership_revision"]
                and not command["publication_hold"]
                and command["closed_step"] is None
                and self.transfer is not None
                and (offer["epoch"], offer["namespace"]) == (self.transfer["epoch"], self.transfer["namespace"])
                and transfer_status(decision, offer, "decision") == "SEND"
                and all(
                    type(offer[key]) in (int, float) and 0 < offer[key] < float("inf")
                    for key in ("op_timeout", "abort_grace")
                )
                and (
                    request["revision"] == command["membership_revision"]
                    or self._grown_past(command, offer, request, channel)
                )
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ServingFenceError(f"Live policy offer is not provable from this branch's channel: {error}") from error
        if not proven:
            raise ServingFenceError("Live policy artifact is not this branch's decided offer on the joined epoch")
        return offer

    def _published(self, artifact):
        """A same-step snapshot is equivalent only as the authorized publisher's durable record."""
        try:
            path = Path(self.context["canonical_dir"]) / "policy-publications" / f"step_{artifact['step']}.json"
            record = read_json(path)
        except (OSError, ValueError, KeyError) as error:
            raise ServingFenceError("Materialized policy has no durable publication record") from error
        if record != artifact:
            raise ServingFenceError("Materialized policy differs from its durable publication record")

    async def _transfer_result(self, offer):
        """None once the trainer reported COMPLETE for this transfer; otherwise why it is not attested."""
        path = step_path(channel_dir(self.context["control_dir"], offer["generation"]), offer["step"], "result")
        bound = time.monotonic() + offer["op_timeout"] + offer["abort_grace"]
        while True:
            try:
                status = transfer_status(read_json(path), offer, "result")
            except (OSError, ValueError):
                status = None
            if status == "COMPLETE":
                return None
            if status is not None or time.monotonic() >= bound:
                return f"trainer result {status or 'missing'}"
            await asyncio.sleep(0.05)

    async def join(self, command, form):
        """Fenced transfer_join. It neither pauses, loads nor attests, so it stays outside the
        ordered mutation sequence. Each (writer generation, epoch) may form once. An exact
        redelivery waits for that attempt."""
        self.validate(command)
        if command.get("action") != "transfer_join" or command["source"] != self.source:
            raise ServingFenceError("Policy-transfer join must come from this incarnation's orchestrator pool")
        descriptor = self._epoch(command)
        position = (descriptor["generation"], descriptor["epoch"])
        key = (position, command["transfer_epoch"]["sha256"])
        if key != self.join_key:
            if self.join_key is not None and position <= self.join_key[0]:
                raise ServingFenceError(
                    f"Stale or conflicting policy-transfer join at generation/epoch {position}, latest {self.join_key[0]}"
                )
            self.join_key, self.transfer = key, None

            async def formed():
                await form(descriptor, command["unit_uid"])
                if self.join_key == key:
                    self.transfer = {"epoch": descriptor["epoch"], "namespace": descriptor["namespace"]}

            self.join_task = self._start_operation(formed)
        return await asyncio.shield(self.join_task)

    def ordered(self, command, key):
        """Refuse a command that is not this incarnation's newest one from its one orchestrator pool.

        Two deliveries of one request cannot be ordered by the connection that carried them: the
        original of a resent pause or resume may arrive after the pool has moved on. The pool
        therefore numbers every mutating command in the order it issues them, and this gate
        applies them in that order only. Its newest accepted command may be delivered again and
        joins that operation; anything older is refused before it can pause, resume or attest;
        a reused number with other contents is a conflict, never a second command.

        The first accepted command binds this incarnation to its pool. Two pools cannot be
        ordered against each other without the supervisor, so a second one is refused whatever
        its term: it needs a fresh serving incarnation, as every new execution branch has.
        """
        if self.source is None:
            return
        if command["source"] != self.source:
            raise ServingFenceError("Serving control comes from another orchestrator pool; restart this incarnation")
        if command["sequence"] < self.sequence or (command["sequence"] == self.sequence and key != self.last_key):
            raise ServingFenceError("Serving control is behind its pool's applied command sequence")

    async def run(self, command, adopt):
        # Each accepted operation owns its task and lock until completion. HTTP
        # cancellation cannot release the lock while a GPU mutation is still live.
        key = json.dumps(command, sort_keys=True, separators=(",", ":"), allow_nan=False)
        command = json.loads(key)
        retried = False

        def read_precondition(read, *args):
            # This command may repeat one read before touching the engine. No mutator or
            # post-mutation fence check goes through here: its outcome could already be live.
            nonlocal retried
            try:
                return read(*args)
            except ArtifactCtimeChanged:
                raise  # The blocking hash already retried the unstable file from byte zero.
            except OSError as error:
                if retried or not transient_storage_error(error) or time.time() >= self.context["deadline"]:
                    raise
                retried = True
                return read(*args)

        read_precondition(self.validate, command)
        self.ordered(command, key)  # a late delivery neither waits for nor joins anything
        if key == self.last_key:
            try:
                return await asyncio.shield(self.last_task)
            except ServingMembershipPending:
                pass  # The exact operation can retry after current membership is restored.

        recoverable_fences = (ServingOwnerSuperseded, ServingMembershipPending)
        while self.last_task is not None:
            previous_task = self.last_task
            succeeded = True
            try:
                await asyncio.shield(previous_task)
            except recoverable_fences:
                # The previous task has finished, including any GPU mutation.
                # A current-grant operation must still pause/adopt/attest its
                # exact artifact; no unknown load failure is recoverable here.
                read_precondition(self.validate, command)
                succeeded = False
            except BaseException as error:
                raise ServingFenceError("A previous serving mutation failed; restart this incarnation") from error
            # Another waiter may have installed an intervening mutation. Settle
            # that task too: its failure must fence this request before any resume.
            if self.last_task is not previous_task:
                continue
            if key == self.last_key and succeeded:
                return await asyncio.shield(self.last_task)
            break
        # Nothing below awaits before this command is installed as the newest one, so the order
        # checked here is the order applied. A later command may have been accepted during the
        # waits above; this one is then behind it.
        self.ordered(command, key)
        previous = self.loaded_artifact
        live = is_live(command["artifact"])
        materialized = materializes(command["artifact"], previous)
        unchanged = previous == command["artifact"] or materialized
        if previous is not None and command["artifact"]["step"] < previous["step"]:
            raise ServingFenceError("Policy version rollback requires a fresh serving incarnation")
        if (
            previous is not None
            and command["artifact"]["step"] == previous["step"]
            and previous["sha256"] != command["artifact"]["sha256"]
            and not materialized
        ):
            raise ServingFenceError("Conflicting same-step policy artifacts")
        if command["action"] == "transfer_join":
            raise ServingFenceError("Policy-transfer joins do not enter the ordered mutation sequence")
        if command["action"] == "resume" and self.spent is not None and self.loaded_artifact is None:
            raise ServingFenceError("An unsettled live transfer cannot resume; adopt its file publication first")
        if materialized:
            self._published(command["artifact"])
        offer = None
        if live and not unchanged:
            if command["action"] != "adopt":
                raise ServingFenceError("A live policy artifact is only paused or resumed once loaded")
            if self.spent == command["artifact"].get("transfer_id"):
                raise ServingFenceError(
                    "This live transfer was already attempted; only its file publication can follow"
                )
            offer = self._live_offer(command)

        inventory_artifact = {
            **command["artifact"],
            "manifest_path": command.get("inventory_path", command["artifact"].get("manifest_path")),
        }
        verified_key = (key_of(command["artifact"]), command.get("load_path"), inventory_artifact["manifest_path"])

        async def verify_payload():
            manifest = await asyncio.to_thread(read_precondition, validate_artifact, inventory_artifact)
            await asyncio.to_thread(read_precondition, verify_weight_manifest, Path(command["load_path"]), manifest)

        def fence():
            # Only a pending new live adoption re-proves its offer against what `validate` read.
            if offer is None:
                self.validate(command)
            else:
                self._live_fence(command, offer)

        mutation_started = False

        async def apply():
            nonlocal mutation_started
            async with self.lock:
                read_precondition(fence)
                if command["action"] != "adopt":
                    if command["action"] == "pause" and not unchanged:
                        # One byte pass per adoption on the node that loads it, while the
                        # engine still serves: the pause window never contains the hash.
                        self.verified_pause = None
                        await verify_payload()
                        read_precondition(self.validate, command)  # the fence may have moved during the hash
                        self.verified_pause = verified_key
                    self._hold_release()
                    mutation_started = True
                    await adopt(command)
                    self.validate(command)
                    if command["action"] == "resume":
                        self.finish_release(self.attestation["artifact"] == command["artifact"])
                    return
                verified, self.verified_pause = self.verified_pause == verified_key, None
                if live:
                    pass  # no payload: a new one was proven by its offer above, a held one is only re-fenced
                elif not unchanged and not verified:
                    await verify_payload()  # first/base/re-fenced or not paused by this gate
                else:
                    await asyncio.to_thread(read_precondition, validate_artifact, inventory_artifact)
                if command["artifact"]["kind"] == "base":
                    if (previous is not None and previous != command["artifact"]) or Path(
                        self.loaded_model_path
                    ).resolve() != Path(command["artifact"]["path"]).resolve():
                        raise ServingFenceError("Initial base artifact does not attest the engine's loaded model")
                if not unchanged:
                    if retried:
                        fence()  # recheck the grant after a restarted read
                    # A GPU load can succeed after its owner is superseded.
                    # Its actual state is independent of a routable attestation.
                    self._hold_release()
                    mutation_started = True
                    self.attestation["artifact"] = None
                    self.loaded_artifact = None
                    if offer is None:
                        await adopt(command)
                    else:
                        # Unattested from here until this engine's receives returned and the
                        # trainer reported COMPLETE. A clean failure stays unattested and paused.
                        self.spent = offer["transfer_id"]
                        transfer = {
                            "namespace": offer["namespace"],
                            "bound": offer["op_timeout"] + offer["abort_grace"],
                        }
                        failure = await adopt({**command, "transfer": transfer}) or await self._transfer_result(offer)
                        if failure is not None:
                            self.transfer = None
                            return {"transfer": "FAILED", "reason": failure}
                self.loaded_artifact = command["artifact"]  # also renames a live version to its materialization
                # Fence changes during a slow load leave the engine unattested;
                # a later claim must settle this task before becoming routable.
                fence()
                self.attestation = {
                    key: command[key]
                    for key in (
                        "run_uid",
                        "attempt_uid",
                        "term",
                        "generation",
                        "membership_revision",
                        "pod_uid",
                        "incarnation",
                        "serving_identity",
                        "artifact",
                    )
                }
                if self.branch != command["attempt_uid"]:
                    self.attestation["branch_id"] = self.branch

        async def operation():
            try:
                return await apply()
            except BaseException as error:
                # A terminal installed task also prevents any later resume of an earlier pause.
                if mutation_started or (self.pending_release is not None and not isinstance(error, recoverable_fences)):
                    self.finish_release(False)
                raise

        self.source, self.sequence = command["source"], command["sequence"]
        self.last_key = key
        self.last_task = self._start_operation(operation)
        return await asyncio.shield(self.last_task)
