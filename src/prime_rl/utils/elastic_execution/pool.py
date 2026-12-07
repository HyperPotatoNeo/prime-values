"""Explicit policy membership for allocation-owned execution.

Only the policy factory opts into this pool. Frozen teachers, critics and the
older DNS/LoRA pool never consume this protocol. The watcher owns the publication
lock; assignment files are requests, and the acknowledgement records actual
adoption/routing rather than treating an HTTP health check as readiness.
"""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import shutil
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path

from prime_rl.utils.elastic_execution.context import (
    PUBLICATION_SCAN_LIMIT_DEFAULT,
    publication_scan_limit,
    same_branch,
)
from prime_rl.utils.elastic_execution.storage import (
    atomic_json,
    read_json,
    read_verified_json,
    sha256_file,
    validate_record,
    verify_artifact_inventory,
)
from prime_rl.utils.elastic_execution.transfer import (
    FANOUT_STATES,
    PROTOCOL,
    SCHEMA_VERSION,
    branch_identity,
    canonical_digest,
    channel_dir,
    committed_cohort,
    epoch_path,
    last_epoch,
    live_artifact,
    record_status,
    step_path,
)


class ControlSuperseded(ValueError):
    """The local grant or committed membership has advanced past this operation."""


class TransferFailed(RuntimeError):
    """An engine left a live transfer unattested but loadable; a file adoption can still settle it."""


def is_live(artifact) -> bool:
    return isinstance(artifact, dict) and artifact.get("transport") == "nccl"


def materializes(artifact, live) -> bool:
    """`artifact` is the same writer's file publication of exactly the version `live` delivered.

    Equal step alone never suffices: a recovery, parent or other same-step artifact stays distinct.
    """
    binding = artifact.get("materializes") if isinstance(artifact, dict) else None
    return (
        is_live(live)
        and not is_live(artifact)
        and isinstance(binding, dict)
        and binding.get("transfer_id") == live.get("transfer_id")
        and binding.get("sha256") == live.get("sha256")
        and same_branch(artifact, live)
        and all(artifact.get(key) == live.get(key) for key in ("term", "generation", "step", "base_model", "kind"))
    )


def transfer_status(record, offer, kind):
    """The trainer's decision (SEND/WITHDRAWN) or result (COMPLETE/ABORTED) only if it answers
    exactly this offer; None for anything else. The wire lives in transfer.record_status."""
    return record_status(record, offer, kind)


def execution_context() -> dict | None:
    from prime_rl.utils.elastic_execution.context import load_context

    return load_context(expected_role="orchestrator")


def validate_artifact(artifact: dict) -> dict:
    for key in ("step", "path", "manifest_path", "sha256", "kind", "base_model"):
        if key not in artifact:
            raise ValueError(f"Policy artifact lacks {key}")
    if type(artifact["step"]) is not int or artifact["step"] < 0:
        raise ValueError("Policy artifact step must be nonnegative")
    if artifact["kind"] not in ("base", "full", "lora"):
        raise ValueError("Unknown policy artifact kind")
    manifest_path = Path(artifact["manifest_path"])
    manifest = read_verified_json(manifest_path, artifact["sha256"])
    producer = manifest.get("identity", {})
    # Compact inventories can carry an individual run/attempt label. A reference claiming
    # a branch or a complete producer identity must also match the inventory's branch.
    claims_branch = "branch_id" in artifact or ("run_uid" in artifact and "attempt_uid" in artifact)
    if claims_branch and not same_branch(artifact, producer):
        raise ValueError("Policy artifact inventory disagrees on the producer branch")
    for field in ("run_uid", "attempt_uid", "term", "generation", "step", "kind", "base_model"):
        if field in artifact and producer.get(field) != artifact[field]:
            raise ValueError(f"Policy artifact inventory disagrees on {field}")
    return manifest


class PolicyMembershipPool:
    allocation_owned = True
    frozen_route_guard = None
    frozen_route_claims = None
    control_replays = 2  # immediate exact resends of one request after a lost connection
    # Concurrent first adoptions off the publication lock, pool-wide (one transition at a time):
    # the native receiving-process bound (8 receivers, two verification readers each). Health
    # waits never hold one.
    warm_permits = 8

    def __init__(self, context: dict, model_name: str, endpoint_factory, *, tokenizer_name: str | None = None):
        self.context = context
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name or model_name
        self.endpoint_factory = endpoint_factory
        self.publication_lock = asyncio.Lock()
        self.pin_lock = asyncio.Lock()
        self.members: dict[str, dict] = {}
        # Requested as retiring but never committed to this pool's fanout, decided under the
        # publication lock at the commit of `self.revision`: never routed, never a publication
        # receiver, acknowledged as such. A unit committed only as prepared leaves the same way.
        self.withdrawn: list[str] = []
        self.endpoints: dict[str, object] = {}
        self.adopted: dict[str, dict] = {}
        # Owner (term, generation) each unit's engine last attested an adoption under.
        self.fenced: dict[str, tuple[int, int]] = {}
        self.group_pins: dict[str, str] = {}
        self.pins: dict[str, Path] = {}
        self.loading_pins = Counter()
        self._uncertain_by_reader: dict[tuple[str, str], dict[str, int]] = {}
        self.term = context["term"]
        self.generation = context["generation"]
        self.revision = -1
        self.operation_id = None
        self.publication_hold = False
        self.last_request = None
        self.rejected_request = None
        self.rejection = None
        self.writer_term = self.term
        self.closed_step = None
        self.latest_artifact: dict | None = None
        self.pending_artifact: dict | None = None
        self.settled_policy_step = context.get("restored_step", 0)
        self.membership_path = Path(context["control_dir"]) / "policy-membership.json"
        self.ack_path = Path(context["control_dir"]) / "policy-membership-ack.json"
        self.stopped = False
        self.last_ack = None
        self.last_ack_at = 0.0
        self.ready_timeout = 1800.0
        self.scoring_sequence = 0
        self.eval_cursor = 0
        self.parent_verified = False
        # This pool object's identity and the number of the last engine command it issued. Every
        # pause, adopt and resume carries both; each engine obeys one pool and applies its
        # commands in this order only (serving.py `ordered`). No file or extra request is involved.
        self.control_source = secrets.token_hex(16)
        self.control_sequence = 0
        # Live (NCCL) transfer. Engines advertise support with their adoption attestation; the
        # epoch is joined off the publication lock; a clean live failure waits for file step s.
        self.transfer_capable: dict[str, bool] = {}
        self.transfer_seen = (-1, 0)  # (generation, epoch) of the newest descriptor acted on
        self.transfer_scan_at = 0.0
        self.transfer_task: asyncio.Task | None = None
        self.transfer_epoch: dict | None = None  # joined by every fanout unit
        self.transfer_fallback: int | None = None
        # Live transfer exists only when the supervisor bound it (ctx.transfer_protocol). Without it
        # the pool never scans the channel, polls for offers or advertises the protocol.
        self.transfer_enabled = context.get("transfer_protocol") == PROTOCOL
        # One membership transition (everything past the unchanged-request fast paths: warm,
        # commit, endpoint creation/removal) at a time. Overlapping reconciles queue here, so no
        # engine sees two interleaved command streams, a commit never removes an endpoint another
        # call is still adopting on, and `warm_permits` bounds the whole pool. stop() takes it
        # to await the active transition's drain before closing any endpoint.
        self.transition_lock = asyncio.Lock()
        # The active warm call's halt, or None: stop() releases its health/permit waiters at once.
        self._halt_warm = None

    @classmethod
    def from_config(cls, context, client_config, model_name, **kwargs):
        from prime_rl.utils.client import StaticInferencePool

        if client_config.is_elastic or client_config.router_url is not None:
            raise ValueError(
                "Allocation-owned execution initially requires direct endpoints without DNS/router discovery"
            )

        def factory(member):
            config = client_config.model_copy(
                update={
                    "base_url": [member["base_url"]],
                    "admin_base_url": [member["admin_url"]],
                    "dp_rank_count": member.get("dp_rank_count", 1),
                }
            )
            return StaticInferencePool(config, model_name=model_name, **kwargs)

        pool = cls(context, model_name, factory, tokenizer_name=kwargs.get("tokenizer_name"))
        pool.ready_timeout = client_config.wait_for_ready_timeout
        return pool

    def _identity(self) -> dict:
        return branch_identity(self.context)

    def _require_grant(self, request):
        authority = read_json(
            Path(self.context.get("authority_path", Path(self.context["control_dir"]) / "authority.json"))
        )
        if (
            authority.get("schema_version") != 1
            or any(authority.get(key) != self.context[key] for key in ("run_uid", "attempt_uid"))
            or type(authority.get("term")) is not int
            or authority["term"] < self.term
            or request["term"] > authority["term"]
        ):
            raise ValueError("Membership does not match the supervisor's current owner grant")
        if request["term"] < authority["term"]:
            raise ControlSuperseded("Policy operation belongs to a superseded owner grant")

    def _validate_request(self, request: dict) -> None:
        validate_record(
            request,
            required=("run_uid", "attempt_uid", "term", "generation", "revision", "operation_id"),
            integer_fields=("revision",),
        )
        if request.get("schema_version") != 1 or not same_branch(request, self.context):
            raise ValueError("Policy membership has an incompatible attempt identity or execution branch")
        for key in ("term", "generation", "revision"):
            if type(request.get(key)) is not int or request[key] < 0:
                raise ValueError(f"Invalid membership {key}")
        self._require_grant(request)
        if request["term"] == self.term and request["revision"] < self.revision:
            raise ControlSuperseded("Policy membership delivery predates the committed revision")
        if request["term"] >= self.term and request["generation"] < self.generation:
            raise ValueError("Stale policy membership owner/generation")
        if "publication_hold" in request and type(request["publication_hold"]) is not bool:
            raise ValueError("Invalid membership publication_hold")
        for field in ("closed_step", "writer_term"):
            if request.get(field) is not None and (type(request[field]) is not int or request[field] < 0):
                raise ValueError(f"Invalid membership {field}")
        if request["revision"] < self.revision or not isinstance(request.get("operation_id"), str):
            raise ValueError("Stale or unidentifiable membership operation")
        if request["revision"] == self.revision and self.last_request is not None and request != self.last_request:
            raise ValueError("Conflicting same-revision policy membership")
        seen = set()
        addresses = set()
        processes = set()
        for member in request["members"]:
            for key in (
                "unit_uid",
                "pod_uid",
                "incarnation",
                "base_url",
                "admin_url",
                "base_model",
                "tokenizer",
                "dtype",
                "runtime",
            ):
                if not isinstance(member.get(key), str) or not member[key]:
                    raise ValueError(f"Policy member lacks {key}")
            process = (member["pod_uid"], member["incarnation"])
            if member["unit_uid"] in seen or member["base_url"] in addresses or process in processes:
                raise ValueError("Duplicate policy serving unit or endpoint")
            seen.add(member["unit_uid"])
            addresses.add(member["base_url"])
            processes.add(process)
            if member.get("state") not in ("prepared", "routable", "retiring"):
                raise ValueError("Unknown policy membership state")
            if type(member.get("dp_rank_count", 1)) is not int or member.get("dp_rank_count", 1) < 1:
                raise ValueError("Invalid direct serving-unit DP rank count")
            if "transfer_ranks" in member and (
                type(member["transfer_ranks"]) is not int or member["transfer_ranks"] < 1
            ):
                raise ValueError("Invalid serving-unit transfer rank count")
            if member["artifact"]["base_model"] != member["base_model"]:
                raise ValueError("Adapter/full artifact has a different base model")
            # The same fence every engine applies: this branch's own publication, or exactly the
            # parent policy this execution was started from (its bundle is verified once).
            from prime_rl.utils.elastic_execution.serving import artifact_fence

            parent = member["artifact"] == (self.context.get("parent_policy") or {}).get("artifact")
            artifact_fence(self.context, member["artifact"], verify=not self.parent_verified)
            self.parent_verified = self.parent_verified or parent
            previous = self.members.get(member["unit_uid"])
            if previous and any(
                previous[k] != member[k]
                for k in (
                    "pod_uid",
                    "incarnation",
                    "base_url",
                    "admin_url",
                    "base_model",
                    "tokenizer",
                    "dtype",
                    "runtime",
                )
            ):
                raise ValueError("A restarted endpoint requires a fresh serving unit identity")
            if previous and previous.get("dp_rank_count", 1) != member.get("dp_rank_count", 1):
                raise ValueError("Serving-unit geometry cannot change in place")
            if previous and previous["state"] != "prepared" and member["state"] == "prepared":
                # Leaving without contact is only sound for a unit that never routed here.
                raise ValueError("A routed serving unit cannot return to prepared")

    def _clients(self, attribute: str, states: tuple[str, ...]):
        return [
            client
            for uid, member in self.members.items()
            if member["state"] in states
            for client in getattr(self.endpoints[uid], attribute)
        ]

    @property
    def train_clients(self):
        return self._clients("train_clients", ("routable",))

    @property
    def eval_clients(self):
        return self._clients("eval_clients", ("routable",))

    @property
    def admin_clients(self):
        # Retiring units continue serving pinned groups and receiving updates.
        return self._clients("admin_clients", ("routable", "retiring"))

    @property
    def serving_route_revision(self):
        # Warming endpoints are only added before commit. A removal commits
        # together with a new membership revision before readers can run.
        return self.revision, len(self.endpoints)

    @property
    def serving_route_clients(self):
        # Warming endpoints can already receive policy weights before routing.
        return (
            client
            for endpoint in self.endpoints.values()
            for client in (*endpoint.train_clients, *endpoint.admin_clients)
        )

    def update_model_name(self, model_name):
        self.model_name = model_name
        for endpoint in self.endpoints.values():
            update = getattr(endpoint, "update_model_name", None)
            if update is not None:
                update(model_name)

    def _create_endpoint(self, member):
        endpoint = self.endpoint_factory(member)
        update = getattr(endpoint, "update_model_name", None)
        if update is not None:
            update(self.model_name)
        if self.frozen_route_claims is not None:
            for client in (*endpoint.train_clients, *endpoint.admin_clients):
                self.frozen_route_claims.claim(str(client.base_url))
        return endpoint

    async def select_train_client(self, load):
        from prime_rl.utils.client import client_identity

        if not self.train_clients:
            raise RuntimeError("No attested routable policy endpoint")
        return min(self.train_clients, key=lambda client: load[client_identity(client)])

    async def get_eval_client(self):
        clients = self.eval_clients
        if not clients:
            raise RuntimeError("No attested routable policy evaluation endpoint")
        # A cursor of its own, as in the ordinary pools: the live pin count returns to the same
        # value between sequential groups. The caller pins the chosen client for its group.
        client = clients[self.eval_cursor % len(clients)]
        self.eval_cursor += 1
        return client

    def pin_group(self, group_id, client):
        group_id = str(group_id)
        if group_id in self.group_pins:
            return
        for uid, endpoint in self.endpoints.items():
            if self.members[uid]["state"] == "routable" and any(
                client is c for c in (*endpoint.train_clients, *endpoint.eval_clients)
            ):
                self.group_pins[group_id] = uid
                return
        raise RuntimeError("Cannot pin a new group to an unattested/retiring endpoint")

    def release_group(self, group_id):
        self.group_pins.pop(str(group_id), None)

    def _pin_artifact(self, artifact):
        digest = artifact["sha256"]
        if digest in self.pins:
            return self.pins[digest]
        manifest = validate_artifact(artifact)
        root = Path(artifact["path"])
        container = Path(self.context["scratch_dir"]) / "policy-reader-pins" / digest
        target = container / "payload"
        target.mkdir(parents=True, exist_ok=True)
        try:
            for file in manifest["files"]:
                relative = Path(file["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe policy artifact inventory path")
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    os.link(root / relative, destination)
            # Exact file set and sizes only: the orchestrator host never loads these bytes.
            # Every engine byte-verifies them before it pauses for adoption (serving.py).
            verify_artifact_inventory(target, manifest)
            atomic_json(container / "manifest.json", manifest, immutable=True)
            if sha256_file(container / "manifest.json") != digest:
                raise ValueError("Pinned policy inventory digest mismatch")
        except BaseException:
            shutil.rmtree(container)
            raise
        self.pins[digest] = target
        return target

    async def _get_pin(self, artifact):
        if is_live(artifact):
            return None  # no files: a unit holding it is only re-fenced, never loaded from a pin
        async with self.pin_lock:
            return await asyncio.to_thread(self._pin_artifact, artifact)

    @property
    def uncertain_pins(self):
        return {digest for pins in self._uncertain_by_reader.values() for digest in pins}

    async def _prune_pins(self):
        async with self.pin_lock:
            retained = (
                {artifact["sha256"] for artifact in self.adopted.values()}
                | set(self.loading_pins)
                | self.uncertain_pins
            )
            for digest in self.pins.keys() - retained:
                await asyncio.to_thread(shutil.rmtree, self.pins.pop(digest).parent)

    async def _close_endpoint(self, endpoint):
        await endpoint.stop()
        await asyncio.gather(*(client.aclose() for client in endpoint.admin_clients if hasattr(client, "aclose")))

    @staticmethod
    async def _settle(operations):
        results = await asyncio.gather(*operations, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, ControlSuperseded):
                raise result
        for result in results:
            if isinstance(result, BaseException):
                raise result

    @staticmethod
    async def _drain(tasks):
        """Await every task even if the caller is cancelled meanwhile, then re-raise that.

        An engine command or a pin copy (a thread under the pin lock) already under way is
        never abandoned: its lock is released only when the work it guards has ended.
        """
        cancelled, pending = False, {task for task in tasks if not task.done()}
        while pending:
            try:
                await asyncio.wait(pending)  # cancelling this wait never cancels the tasks
            except asyncio.CancelledError:
                cancelled = True
            pending = {task for task in pending if not task.done()}
        for task in tasks:
            if not task.cancelled():
                task.exception()  # retrieved: a drained late failure is not this request's verdict
        if cancelled:
            raise asyncio.CancelledError

    def _wait_remaining(self, bound):
        remaining = min(bound - time.monotonic(), self.context["deadline"] - time.time())
        if remaining <= 0:
            raise TimeoutError("Policy readiness/projection did not settle within its bounded wait")
        return remaining

    async def _wait_endpoint(self, uid, current):
        """`current` is the batch's shared read-only fence (grant + membership). A new read starts at
        most every 100ms, and waiters that queued behind a read share its result however long it
        took, so the evidence can be older than 100ms. It only ends a health wait early; it never
        authorizes a mutation or a rejection."""
        from httpx import TransportError

        bound = time.monotonic() + self.ready_timeout
        for admin in self.endpoints[uid].admin_clients:
            while True:
                if not await current():
                    return False
                remaining = self._wait_remaining(bound)
                try:
                    response = await admin.get("/health", timeout=min(30.0, remaining))
                except TransportError:
                    pass  # A non-mutating readiness GET can safely be retried.
                else:
                    if not await current():
                        return False
                    if response.status_code != 503:
                        response.raise_for_status()
                        break
                await asyncio.sleep(min(0.1, self._wait_remaining(bound)))
        return True

    @staticmethod
    def _projection_marker(response, command):
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            return None
        if (
            not isinstance(detail, dict)
            or type(detail.get("schema_version")) is not int
            or detail["schema_version"] != 1
            or any(
                type(detail.get(key)) is not type(command[key]) or detail.get(key) != command[key]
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
            )
            or type(detail.get("request_term")) is not int
            or detail["request_term"] != command["term"]
            or type(detail.get("observed_term")) is not int
        ):
            return None
        if detail.get("code") == "OWNER_GRANT_SUPERSEDED" and detail["observed_term"] > command["term"]:
            return detail["code"]
        if type(detail.get("observed_revision")) is int and detail["observed_revision"] >= 0:
            same_term = detail["observed_term"] == command["term"]
            if detail.get("code") == "MEMBERSHIP_SUPERSEDED" and (
                0 <= detail["observed_term"] < command["term"]
                or same_term
                and detail["observed_revision"] < command["membership_revision"]
            ):
                return detail["code"]
            if detail.get("code") == "MEMBERSHIP_ADVANCED" and (
                same_term and detail["observed_revision"] > command["membership_revision"]
            ):
                return detail["code"]
        return None

    async def _wait_projection(self, request, bound, *, marker):
        while True:
            self._require_grant(request)  # Only a positive local advance yields supersession.
            self._wait_remaining(bound)
            if marker != "OWNER_GRANT_SUPERSEDED":
                observed = await asyncio.to_thread(read_json, self.membership_path)
                if (
                    observed.get("schema_version") != 1
                    or any(observed.get(key) != self.context[key] for key in ("run_uid", "attempt_uid"))
                    or type(observed.get("term")) is not int
                    or observed["term"] > request["term"]
                    or type(observed.get("revision")) is not int
                    or observed["revision"] < 0
                ):
                    raise ValueError("Serving membership projection has an incompatible owner identity")
                if observed["term"] == request["term"] and observed["revision"] > request["revision"]:
                    raise ControlSuperseded("Policy control predates the locally observed membership revision")
                if (
                    marker == "MEMBERSHIP_SUPERSEDED"
                    and observed["term"] == request["term"]
                    and observed["revision"] == request["revision"]
                ):
                    # Another pod can still see an older NFS delivery. Bound
                    # repeated precondition-only POSTs to the normal poll rate.
                    await asyncio.sleep(min(0.1, self._wait_remaining(bound)))
                    return  # The serving gate revalidates the complete exact command before retry.
            await asyncio.sleep(min(0.1, self._wait_remaining(bound)))

    async def _send(self, request, method, path, limit, what, **body):
        """One fenced request on one engine client; a connection lost mid-exchange resends exactly it.

        A read, write or protocol loss leaves the engine's outcome unknown, not refused. Its gate
        validates and then joins its shielded exact command, so the same client may repeat the same
        request under the current grant and the absolute deadline. Connect failures and timeouts keep
        their dead-unit meaning, and a loss beyond the bound stays unknown: it raises.

        The loss does not say whether the first copy was delivered, or when it will be: it can
        reach the engine after its resend completed and after this pool sent later commands. What
        makes the resend sound is the command's own sequence number, not the connection. While it
        is the engine's newest command a late copy joins the finished operation; once a later
        command was accepted the gate refuses the copy before it can pause, resume or attest.
        """
        from httpx import ReadError, RemoteProtocolError, WriteError

        replays = self.control_replays
        while True:
            self._require_grant(request)
            remaining = self.context["deadline"] - time.time()
            if remaining <= 0:
                raise TimeoutError(f"Policy {what} reached the absolute attempt deadline")
            try:
                return await method(path, timeout=min(limit, remaining), **body)
            except (ReadError, WriteError, RemoteProtocolError):
                if not replays:
                    raise
                replays -= 1

    async def _control(self, uid, member, artifact, request, action, pin, **extra):
        endpoint = self.endpoints[uid]
        # Numbered here, before this coroutine first awaits: the pool sends one engine its commands
        # one at a time, so issue order is the order that engine must apply. The marker retry and
        # the lost-connection resend below repeat this same command, number included.
        self.control_sequence += 1
        command = {
            "schema_version": 2,
            **self._identity(),
            "source": self.control_source,
            "sequence": self.control_sequence,
            "term": request["term"],
            "generation": request["generation"],
            "membership_revision": request["revision"],
            "publication_hold": request.get("publication_hold", False),
            "closed_step": request.get("closed_step"),
            "operation_id": f"{request['operation_id']}:{artifact['sha256']}:{action}",
            "unit_uid": uid,
            "pod_uid": member["pod_uid"],
            "incarnation": member["incarnation"],
            "action": action,
            "artifact": artifact,
            **({} if pin is None else {"load_path": str(pin), "inventory_path": str(pin.parent / "manifest.json")}),
            **extra,
            "serving_identity": {k: member[k] for k in ("base_model", "tokenizer", "dtype", "runtime")},
            "lora_name": getattr(self, "lora_name", None),
        }
        reader = (member["pod_uid"], member["incarnation"])
        try:
            await self._deliver_control(endpoint, request, command)
        except BaseException:
            # The shielded operation may still read these files after its HTTP caller has gone.
            if pin is not None:
                pins = self._uncertain_by_reader.setdefault(reader, {})
                digest = artifact["sha256"]
                pins[digest] = max(command["sequence"], pins.get(digest, 0))
            raise
        if action == "adopt":
            self.adopted[uid] = artifact
            self.fenced[uid] = (request["term"], request["generation"])
            # Every admin endpoint attested this ordered command. Its gate waited for any older
            # accepted operation and rejects late older deliveries. Other incarnations may still read.
            if pins := self._uncertain_by_reader.get(reader):
                for digest, sequence in list(pins.items()):
                    if sequence < command["sequence"]:
                        del pins[digest]
                if not pins:
                    del self._uncertain_by_reader[reader]

    async def _deliver_control(self, endpoint, request, command):
        capable = True
        for admin in endpoint.admin_clients:
            projection_bound = None
            while True:
                response = await self._send(
                    request, admin.post, "/elastic_control", 720.0, "serving operation", json=command
                )
                marker = self._projection_marker(response, command) if response.status_code == 409 else None
                if marker is not None:
                    if projection_bound is None:
                        projection_bound = time.monotonic() + self.ready_timeout
                    await self._wait_projection(request, projection_bound, marker=marker)
                    continue  # Only a typed, settled serving precondition can retry this exact command.
                try:
                    response.raise_for_status()
                except Exception:
                    if response.status_code == 409:
                        self._require_grant(request)
                    raise
                break
            if command["action"] != "adopt":
                self._require_grant(request)
                continue
            if is_live(command["artifact"]) and response.json().get("transfer") == "FAILED":
                raise TransferFailed(f"{command['unit_uid']}: {response.json().get('reason')}")
            # The attestation is a read: its own loss resends only this GET, never the mutation.
            info_response = await self._send(request, admin.get, "/weight_info", 30.0, "attestation")
            info_response.raise_for_status()
            info = info_response.json().get("elastic_execution", {})
            capable = capable and info_response.json().get("transfer_protocol") == PROTOCOL
            if any(
                info.get(k) != command[k]
                for k in (
                    "run_uid",
                    "attempt_uid",
                    "term",
                    "generation",
                    "membership_revision",
                    "pod_uid",
                    "incarnation",
                    "serving_identity",
                )
            ):
                raise RuntimeError("Policy serving process/fence attestation mismatch")
            if info.get("branch_id", info.get("attempt_uid")) != command.get("branch_id", command["attempt_uid"]):
                raise RuntimeError("Policy serving process attests another execution branch")
            if info.get("artifact") != command["artifact"]:
                raise RuntimeError("Policy serving immutable artifact attestation mismatch")
        if command["action"] == "adopt":
            self.transfer_capable[command["unit_uid"]] = capable

    async def _adopt(self, uid, member, artifact, request, *, resume=True, already_paused=False):
        digest = artifact["sha256"]
        self.loading_pins[digest] += 1
        try:
            pin = await self._get_pin(artifact)
            if not already_paused:
                await self._control(uid, member, artifact, request, "pause", pin)
            await self._control(uid, member, artifact, request, "adopt", pin)
            if resume:
                await self._control(uid, member, artifact, request, "resume", pin)
        finally:
            self.loading_pins[digest] -= 1
            if not self.loading_pins[digest]:
                del self.loading_pins[digest]

    async def _adopt_fanout(self, units, request, *, resume=True):
        """Resume active engines only after every adoption is attested."""
        pinned = [(uid, member, artifact, await self._get_pin(artifact)) for uid, member, artifact in units]
        await self._settle(
            self._control(uid, member, artifact, request, "pause", pin) for uid, member, artifact, pin in pinned
        )
        await self._settle(
            self._adopt(uid, member, artifact, request, resume=False, already_paused=True)
            for uid, member, artifact in units
        )
        if resume:
            await self._settle(
                self._control(uid, member, artifact, request, "resume", pin) for uid, member, artifact, pin in pinned
            )
        self._require_grant(request)

    async def _warm(self, request, proposed):
        """First loads for newcomers: off the publication lock, outside routing, concurrently.

        True when every newcomer holds the current artifact. Each checks /health on its own; only a
        healthy one takes one of `warm_permits` adoption permits, re-reads the latest visible
        artifact and adopts. The first failure (in request order) rejects exactly that candidate;
        a superseded/live-only request, a stop or a failure cancels workers still waiting on health
        or a permit, while any worker holding a permit runs its pin/pause/adopt/resume to the end.
        Runs under `transition_lock`. Supersession is observed by the workers' own membership reads,
        so this monitor adds no polling I/O of its own: health waits share one read-only grant +
        membership read for the whole batch, starting a new one at most every 100ms; waiters queued
        behind a slow read reuse its result rather than repeat it (errors uncached, supersession
        sticky for this batch only). Each permit and the rejection path still read both afresh.
        """
        units = []
        for uid, member in proposed.items():
            if uid in self.members or member["state"] == "retiring":  # a retiring newcomer is withdrawn later
                continue
            if uid not in self.endpoints:
                self.endpoints[uid] = self._create_endpoint(member)
            artifact = self._catchup(uid, member["artifact"])
            if artifact is None:
                return False  # the current policy is live only; the trainer's next update is a file
            if self.adopted.get(uid) != artifact:
                units.append((uid, member))
        if not units:
            return True
        permits, adopting, halted = asyncio.Semaphore(self.warm_permits), set(), False
        # Shared health-wait evidence: once False it stays False for this batch only.
        probe_lock, probed_at, still_current = asyncio.Lock(), None, True

        def read_current():
            self._require_grant(request)  # raises: never cached, every caller sees it afresh
            return read_json(self.membership_path) == request

        async def current():
            nonlocal probed_at, still_current
            # A read that completed while we queued answers this call whatever its duration, so a
            # slow read is not repeated once per waiter; only a raised read leaves probed_at unchanged.
            seen = probed_at
            async with probe_lock:  # cancellable; serializes the cohort's control reads
                if still_current and probed_at == seen and (seen is None or time.monotonic() - seen >= 0.1):
                    at = time.monotonic()  # freshness counted from before the read
                    still_current = await asyncio.to_thread(read_current)
                    probed_at = at
                return still_current

        async def warm(uid, member):
            if uid not in self.adopted and not await self._wait_endpoint(uid, current):
                return False
            async with permits:
                if halted:
                    return False
                adopting.add(uid)  # no await since the permit: from here drained, never cancelled
                if await asyncio.to_thread(read_json, self.membership_path) != request:
                    return False
                self._require_grant(request)
                # Latest visible artifact now, not when health began: no load of a superseded version.
                artifact = self._catchup(uid, member["artifact"])
                if artifact is None or halted:
                    return False
                if self.adopted.get(uid) != artifact:
                    await self._adopt(uid, member, artifact, request)
                return True

        def halt():
            nonlocal halted
            halted = True
            for task, uid in tasks.items():
                if uid not in adopting:
                    task.cancel()  # still waiting on health or a permit: nothing remote under way

        order = {uid: index for index, (uid, _) in enumerate(units)}
        tasks = {asyncio.create_task(warm(uid, member), name=f"policy-warm:{uid}"): uid for uid, member in units}
        self._halt_warm = halt  # installed with no await since the tasks began: stop() cannot miss it
        try:
            if self.stopped:
                return False  # stop() came before this handle existed
            pending = set(tasks)
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                failure, all_current = None, True
                for task in sorted(done, key=lambda task: order[tasks[task]]):
                    if task.cancelled():
                        all_current = False  # halted by stop(): adopters still drain below
                        continue
                    error = task.exception()
                    if isinstance(error, ControlSuperseded) or (error is not None and not isinstance(error, Exception)):
                        raise error
                    if error is not None:
                        failure = failure or (tasks[task], error)
                    elif not task.result():
                        all_current = False
                if failure is not None:
                    halt()  # waiters go now; an unrelated unhealthy candidate never delays the verdict
                    # Never answer a newer request with this one's rejection.
                    if await asyncio.to_thread(read_json, self.membership_path) == request:
                        self._require_grant(request)
                        self._reject(request, *failure)
                    return False
                if not all_current or self.stopped:
                    return False  # superseded, live-only or stopping: the next poll decides
            return True
        finally:
            # Bookkeeping first, synchronously: a cancellation raised out of the drain (it re-raises
            # the caller's, however often repeated) never leaves a stale handle behind.
            self._halt_warm = None
            halt()
            await self._drain(tasks)

    async def reconcile(self):
        if not self.membership_path.exists():
            return
        request = await asyncio.to_thread(read_json, self.membership_path)
        try:
            await self._reconcile(request)
        except ControlSuperseded:
            # The new owner republishes after every supervisor acknowledges its
            # grant. Neither mutate nor ACK the old file in that interval.
            return

    async def _ack_committed(self, request):
        """Unchanged committed membership while a publication holds the lock: wait for it, then
        re-read once under it. Commits happen only under this lock, so no other revision is ACKed."""
        async with self.publication_lock:
            if await asyncio.to_thread(read_json, self.membership_path) != request:
                return  # superseded during the wait; the next poll reconciles the newer request
            self._validate_request(request)
            if request == self.last_request:
                self._write_ack()
            elif request["revision"] == self.revision:
                raise ValueError("Conflicting same-revision policy membership")

    async def _reconcile(self, request):
        self._validate_request(request)
        if request == self.rejected_request:
            self._write_ack()  # the authoritative REJECTED answer, unchanged
            return
        if request == self.last_request:
            if not self.publication_lock.locked():
                # Validated (term still granted), lock free, no await before the ACK.
                self._write_ack()
                return
            await self._ack_committed(request)  # never through transition_lock or _warm
            return
        async with self.transition_lock:
            if self.stopped:
                return
            # Queued behind another transition: the request or the committed state may have moved.
            if await asyncio.to_thread(read_json, self.membership_path) != request:
                return  # superseded while queued; the next poll reconciles the newer request
            self._validate_request(request)
            if request == self.rejected_request:
                self._write_ack()
                return
            if request == self.last_request:
                if not self.publication_lock.locked():
                    self._write_ack()
                else:
                    await self._ack_committed(request)
                return
            await self._transition(request)

    async def _transition(self, request):
        proposed = {member["unit_uid"]: member for member in request["members"]}
        if (
            request["term"] > self.term
            and request["generation"] == self.generation
            and request.get("publication_hold", False) == self.publication_hold
            and request.get("closed_step") == self.closed_step
            and self.members.keys() <= proposed.keys()
        ):
            async with self.publication_lock:
                if await asyncio.to_thread(read_json, self.membership_path) != request:
                    return
                self._validate_request(request)
                # Re-fence the committed fanout before an unready addition can
                # wait. This accepts no new member or candidate revision/ACK.
                active = [
                    (uid, member, self._catchup(uid, self.adopted[uid]))
                    for uid, member in self.members.items()
                    if member["state"] in ("routable", "retiring")
                ]
                if any(artifact is None for _, _, artifact in active):
                    return  # a unit missed a live version: only its file publication can re-fence it
                await self._adopt_fanout(
                    active, {**request, "revision": self.revision}, resume=self.pending_artifact is None
                )
                self.term = request["term"]
                self.writer_term = request.get("writer_term", self.term)
        # Slow first loads are outside the publication lock and outside routing, concurrent per unit.
        # Catch up once under the lock below, rather than chasing every new export.
        if not await self._warm(request, proposed) or self.stopped:
            return
        async with self.publication_lock:
            # Re-read under the same lock used by publication: requests may change
            # while a slow candidate loads, but only this revision gets an ACK.
            current = await asyncio.to_thread(read_json, self.membership_path)
            if current != request:
                return
            self._validate_request(request)
            if request["revision"] == self.revision:
                if request != self.last_request:
                    raise ValueError("Conflicting same-revision policy membership")
                self._write_ack()
                return
            # The pool's own word, fenced by this lock: a unit asked to retire that this pool
            # never committed leaves without loading. Its owner may remove it on this ACK alone.
            # A unit committed only as prepared is the same case: it never routed a group and
            # was never a publication receiver, so it leaves with no engine contact at all. A
            # candidate that died before its owner's commit therefore cannot fail this fanout.
            standby = {uid for uid, member in self.members.items() if member["state"] == "prepared"}
            withdrawn = sorted(
                uid
                for uid, member in proposed.items()
                if member["state"] == "retiring" and (uid not in self.members or uid in standby)
            )
            proposed = {uid: member for uid, member in proposed.items() if uid not in withdrawn}
            counts = Counter(self.group_pins.values())
            for uid in self.members.keys() - proposed.keys() - standby:
                if self.members[uid]["state"] != "retiring" or counts[uid]:
                    raise RuntimeError("Serving removal requires retiring membership and zero pinned groups")
            active, joining, readopt_active = [], [], False
            for uid, member in proposed.items():
                if uid not in self.endpoints:
                    self.endpoints[uid] = self._create_endpoint(member)
                artifact = self._catchup(uid, member["artifact"])
                needs_adoption = (
                    uid not in self.adopted
                    or self.adopted[uid] != artifact
                    or (request["term"], request["generation"]) != (self.term, self.generation)
                )
                if member["state"] in ("routable", "retiring"):
                    active.append((uid, member, artifact))
                if uid in self.members and self.members[uid]["state"] in ("routable", "retiring"):
                    readopt_active = readopt_active or needs_adoption
                else:
                    # A unit outside the committed fanout was not part of a takeover's re-fence.
                    fenced = self.fenced.get(uid) == (request["term"], request["generation"])
                    if member["state"] == "prepared" and fenced:
                        # Staying prepared under this owner's fence needs no catch-up: the unit is
                        # outside routing and every fanout, and it catches up when it is routed.
                        continue
                    if needs_adoption or not fenced:
                        joining.append((uid, member, artifact))
            # Units entering from outside the committed fanout catch up together, each on its own
            # engine. A failure rejects this request and leaves the committed fanout as it was.
            if any(artifact is None for _, _, artifact in joining) or (
                (readopt_active or self.pending_artifact is not None)
                and any(artifact is None for _, _, artifact in active)
            ):
                return  # joiners never load a live artifact: wait, unacknowledged, for a file publication
            results = await asyncio.gather(
                *(self._adopt(uid, member, artifact, request) for uid, member, artifact in joining),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, ControlSuperseded) or (
                    isinstance(result, BaseException) and not isinstance(result, Exception)
                ):
                    raise result
            for (uid, _, _), result in zip(joining, results, strict=True):
                if isinstance(result, Exception):
                    # The joins awaited: never answer a newer request with this one's rejection.
                    if await asyncio.to_thread(read_json, self.membership_path) == request:
                        self._require_grant(request)
                        self._reject(request, uid, result)
                    return
            if readopt_active or self.pending_artifact is not None:
                # A superseded publication can already have resumed some engines.
                # Re-fence the entire proposed fanout, including caught-up joins,
                # but leave pending bytes paused for the watcher's retry to settle.
                await self._adopt_fanout(active, request, resume=self.pending_artifact is None)
            # Catch-up and fanout can outlast the proposal. Finish their commands, then
            # check the owner's current membership again before exposing any new route.
            if await asyncio.to_thread(read_json, self.membership_path) != request or self.stopped:
                return
            self._require_grant(request)
            if not any(member["state"] == "routable" for member in proposed.values()):
                raise RuntimeError("Policy membership cannot retire its final routable unit")
            removed = []
            for uid in self.endpoints.keys() - proposed.keys():
                removed.append(self.endpoints.pop(uid))
                self.adopted.pop(uid, None)
                self.fenced.pop(uid, None)
                self.transfer_capable.pop(uid, None)
            # Readers observe membership/endpoints/revision together. Closing a
            # detached HTTP client can yield to canonical metrics collection.
            self.members, self.withdrawn = proposed, withdrawn
            self.term, self.generation = request["term"], request["generation"]
            self.revision, self.operation_id = request["revision"], request["operation_id"]
            self.publication_hold = request.get("publication_hold", False)
            self.closed_step = request.get("closed_step")
            self.writer_term = request.get("writer_term", self.term)
            self.last_request = request
            self.rejected_request, self.rejection = None, None
            for endpoint in removed:
                await self._close_endpoint(endpoint)
            await self._prune_pins()
            self._write_ack()

    async def run_membership(self):
        while not self.stopped:
            await self.reconcile()
            self._poll_transfer_epoch()
            await asyncio.sleep(0.1)

    def _reject(self, request, uid, error):
        self.rejected_request = request
        self.rejection = {key: request[key] for key in ("term", "generation", "revision", "operation_id")}
        self.rejection.update(status="REJECTED", unit_uid=uid, error=str(error))
        self._write_ack()

    def _write_ack(self):
        try:
            self._require_grant({"term": self.term})
        except ControlSuperseded:
            return
        counts = Counter(self.group_pins.values())
        record = {
            "schema_version": 1,
            **self._identity(),
            "term": self.term,
            "generation": self.generation,
            "revision": self.revision,
            "operation_id": self.operation_id,
            "status": "ACK",
            "publication_hold": self.publication_hold,
            "closed_step": self.closed_step,
            "prepared": [uid for uid, m in self.members.items() if m["state"] == "prepared"],
            "fanout": [uid for uid, m in self.members.items() if m["state"] in ("routable", "retiring")],
            "routable": [uid for uid, m in self.members.items() if m["state"] == "routable"],
            "retiring": [uid for uid, m in self.members.items() if m["state"] == "retiring"],
            "withdrawn": list(self.withdrawn),
            "pins": dict(counts),
            "adopted": dict(self.adopted),
            "reader_pins": {
                digest: {"path": str(path), "manifest_path": str(path.parent / "manifest.json")}
                for digest, path in self.pins.items()
            },
            "uncertain_pins": sorted(self.uncertain_pins),
            "settled_policy_step": self.settled_policy_step,
        }
        fanout = [(uid, m) for uid, m in self.members.items() if m["state"] in FANOUT_STATES]
        if (
            self.transfer_enabled
            and fanout
            and all(self.transfer_capable.get(uid) and type(m.get("transfer_ranks")) is int for uid, m in fanout)
        ):
            record["transfer_protocol"] = PROTOCOL  # every fanout engine attested transfer_join + live adopt
        if self.rejection is not None:
            record.update(
                committed_term=self.term,
                committed_generation=self.generation,
                committed_revision=self.revision,
                **self.rejection,
            )
        now = time.monotonic()
        semantic = {key: value for key, value in record.items() if key != "pins"}
        if semantic != self.last_ack or now - self.last_ack_at >= 5.0:
            atomic_json(self.ack_path, {**record, "observed_at": time.time()})
            self.last_ack, self.last_ack_at = semantic, now

    async def wait_for_ready(self, model_name, timeout=None):
        started = time.monotonic()
        while not self.train_clients:
            await self.reconcile()
            if self.train_clients:
                return
            if time.time() >= self.context["deadline"] or time.monotonic() - started >= (
                self.ready_timeout if timeout is None else timeout
            ):
                raise TimeoutError("No attested elastic policy membership became routable")
            await asyncio.sleep(0.1)

    def publication(self, step):
        authority = read_json(
            Path(self.context.get("authority_path", Path(self.context["control_dir"]) / "authority.json"))
        )
        if authority.get("term") != self.term:
            return None
        path = Path(self.context["canonical_dir"]) / "policy-publications" / f"step_{step}.json"
        if not path.exists():
            return None
        artifact = read_json(path)
        validate_record(artifact, required=("run_uid", "attempt_uid", "term", "generation", "step"))
        if artifact.get("schema_version") != 1 or not same_branch(artifact, self.context):
            raise ValueError("Policy publication belongs to a different attempt or execution branch")
        if artifact.get("term") != self.writer_term or artifact.get("generation") != self.generation:
            raise ValueError("Policy publication is outside the committed writer generation")
        if artifact.get("step") != step or self.closed_step is not None and step > self.closed_step:
            raise ValueError("Policy publication is outside the committed step range")
        return artifact

    def permits_publication(self, step):
        if self.closed_step is not None and step > self.closed_step:
            return False
        return not self.publication_hold or self.closed_step is not None and step <= self.closed_step

    def latest_publication(self, after_step):
        """Preserve ordinary latest-visible adoption within the committed fence."""
        root = Path(self.context["canonical_dir"]) / "policy-publications"
        limit = publication_scan_limit(self.context.get("publication_scan_limit", PUBLICATION_SCAN_LIMIT_DEFAULT))
        latest, count = None, 0
        for path in root.glob("step_*.json"):
            count += 1
            if count > limit:
                raise ValueError("Visible publication inventory exceeds its installed retention bound")
            match = re.fullmatch(r"step_(0|[1-9][0-9]*)\.json", path.name)
            if match is None:
                raise ValueError("Invalid immutable publication filename")
            step = int(match[1])
            if step > after_step and self.permits_publication(step):
                latest = step if latest is None else max(latest, step)
        return None if latest is None else self.publication(latest)

    async def update_weights(self, weight_dir, lora_name=None, step=0):
        try:
            self._require_grant({"term": self.term})
        except ControlSuperseded:
            return False
        artifact = self.publication(step)
        if artifact is None:
            try:
                self._require_grant({"term": self.term})
            except ControlSuperseded:
                return False
            raise RuntimeError("Elastic policy update lacks an immutable publication manifest")
        self.lora_name = lora_name
        if not self.permits_publication(step):
            raise RuntimeError("Policy publication is held/closed")
        request = {
            "term": self.term,
            "generation": self.generation,
            "revision": self.revision,
            "operation_id": f"publication:{step}",
            "publication_hold": self.publication_hold,
            "closed_step": self.closed_step,
        }
        active = [
            (uid, member, artifact)
            for uid, member in self.members.items()
            if member["state"] in ("routable", "retiring")
        ]
        self.pending_artifact = artifact
        try:
            await self._adopt_fanout(active, request)
        except ControlSuperseded:
            return False
        self.latest_artifact = artifact
        self.pending_artifact = None
        self.transfer_fallback = None
        await self._prune_pins()
        return True

    # ---- live (NCCL) policy transfer: contract in prime_rl.utils.elastic_execution.transfer ----

    def _catchup(self, uid, fallback):
        """The artifact `uid` must hold to be current, or None while only a file can provide it.

        A live artifact has no bytes to load. Its same-step file publication is equivalent only
        with the matching `materializes` binding; a unit already holding the live artifact can be
        re-fenced on it; every other unit waits for the next file publication.
        """
        artifact = self.pending_artifact or self.latest_artifact or fallback
        if not is_live(artifact):
            return artifact
        try:
            published = self.publication(artifact["step"])
        except (OSError, ValueError):
            published = None
        if published is not None and materializes(published, artifact):
            if self.latest_artifact == artifact:
                self.latest_artifact = published
            return published
        return artifact if self.adopted.get(uid) == artifact else None

    def _transfer_request(self, operation):
        return {
            "term": self.term,
            "generation": self.generation,
            "revision": self.revision,
            "operation_id": operation,
            "publication_hold": self.publication_hold,
            "closed_step": self.closed_step,
        }

    def _poll_transfer_epoch(self):
        """Recurring epoch discovery, independent of any file publication."""
        if not self.transfer_enabled:
            return  # file-only: no channel scan
        now = time.monotonic()
        if (
            now < self.transfer_scan_at
            or self.publication_lock.locked()
            or (self.transfer_task is not None and not self.transfer_task.done())
        ):
            return
        self.transfer_scan_at = now + 0.5
        channel = channel_dir(self.context["control_dir"], self.generation)
        epoch = last_epoch(channel)
        if (self.generation, epoch) <= self.transfer_seen or epoch_path(channel, epoch, "failed").exists():
            return
        try:
            descriptor = read_json(epoch_path(channel, epoch))
        except (OSError, ValueError):
            return
        self.transfer_seen = (self.generation, epoch)  # one attempt per epoch: a rank registers once
        self.transfer_task = asyncio.create_task(
            self._join_epoch(channel, epoch, descriptor), name="policy-transfer-join"
        )

    async def _join_epoch(self, channel, epoch, descriptor):
        """Fenced transfer_join on every fanout unit, concurrent with the trainer's formation."""
        self.transfer_epoch = None
        try:
            fanout = {uid: m for uid, m in self.members.items() if m["state"] in FANOUT_STATES}
            cohort = committed_cohort(self.context["control_dir"], self._identity(), term=self.term)
            if (
                cohort is None
                or descriptor.get("epoch") != epoch
                or descriptor.get("cohort_key") != cohort.key
                or descriptor.get("generation") != self.generation
                or not isinstance(descriptor.get("namespace"), str)
                or {member[0] for member in cohort.members} != fanout.keys()
            ):
                return
            reference = {"path": str(epoch_path(channel, epoch)), "sha256": canonical_digest(descriptor)}
            request = self._transfer_request(f"transfer-epoch:{epoch}")
            await self._settle(
                [
                    self._control(
                        uid, member, self.adopted[uid], request, "transfer_join", None, transfer_epoch=reference
                    )
                    for uid, member in fanout.items()
                ]
            )
            self.transfer_epoch = {"epoch": epoch, "namespace": descriptor["namespace"], "cohort_key": cohort.key}
        except asyncio.CancelledError:
            raise
        except Exception as error:
            from httpx import HTTPStatusError, ResponseNotRead

            from prime_rl.utils.logger import get_logger

            reason = repr(error)
            if isinstance(error, HTTPStatusError) and error.response.status_code == 409:
                with suppress(ResponseNotRead):
                    detail = error.response.content[:512].decode("utf-8", errors="replace")
                    reason += f" (engine response {detail!r})"
            get_logger().warning(f"Policy-transfer epoch {epoch} was not joined; updates stay on file: {reason}")

    def _offered(self):
        channel = channel_dir(self.context["control_dir"], self.generation)
        steps = [
            int(match[1])
            for path in channel.glob("step_*.offer.json")
            if (match := re.fullmatch(r"step_(0|[1-9][0-9]*)\.offer\.json", path.name)) is not None
        ]
        step = max(steps, default=None)
        if step is None or step_path(channel, step, "ready").exists():
            return None
        return channel, step

    def _transfer_refusal(self, channel, step, offer, *, joining=False):
        """Why this offer cannot go live here, or None. Raises ControlSuperseded without a grant."""
        self._require_grant({"term": self.term})
        if (
            not isinstance(offer, dict)
            or any(offer.get(key) != self.context[key] for key in ("run_uid", "attempt_uid"))
            or offer.get("branch_id", offer.get("attempt_uid"))
            != self.context.get("branch_id", self.context["attempt_uid"])
            or offer.get("term") != self.writer_term
            or offer.get("generation") != self.generation
            or offer.get("step") != step
            or not isinstance(offer.get("transfer_id"), str)
            or any(
                type(offer.get(key)) not in (int, float) or not 0 < offer[key] < float("inf")
                for key in ("decision_deadline", "op_timeout", "abort_grace")
            )
        ):
            return "the offer is not a live transfer of this branch's committed writer generation"
        floor = self.latest_artifact["step"] if self.latest_artifact is not None else self.settled_policy_step
        if step <= floor or self.publication_hold or self.closed_step is not None:
            return "the offered step is held, closed or not above the adopted policy"
        if time.time() >= offer["decision_deadline"] or step_path(channel, step, "decision").exists():
            return "the offer was already decided or has expired"
        if self.pending_artifact is not None or self.transfer_fallback is not None:
            return "a file adoption is still outstanding"
        fanout = {uid: m for uid, m in self.members.items() if m["state"] in FANOUT_STATES}
        cohort = committed_cohort(self.context["control_dir"], self._identity(), term=self.term)
        if (
            cohort is None
            or cohort.transitional
            or cohort.revision != self.revision
            or offer.get("membership_revision") != self.revision
            or {member[0] for member in cohort.members} != fanout.keys()
        ):
            return "the serving fanout is not committed and stable at the offered revision"
        if any(m["base_model"] != offer.get("base_model") or m["dtype"] != offer.get("dtype") for m in fanout.values()):
            return "the offered base model or dtype differs from the serving units"
        joined = self.transfer_epoch
        if joined is None:
            if joining and self.transfer_task is not None and not self.transfer_task.done():
                return None  # its join is still returning; settled under the publication lock
            return "no communicator epoch is joined by the whole fanout"
        if (
            offer.get("epoch") != joined["epoch"]
            or offer.get("namespace") != joined["namespace"]
            or cohort.key != joined["cohort_key"]
        ):
            return "the offer names another communicator epoch or cohort"
        return None

    def _answer(self, channel, step, offer, status, reason=None):
        offer = offer if isinstance(offer, dict) else {}
        record = {
            "schema_version": SCHEMA_VERSION,
            "transfer_id": offer.get("transfer_id"),
            "step": step,
            "epoch": offer.get("epoch"),
            "membership_revision": offer.get("membership_revision"),
            "members": sorted(uid for uid, m in self.members.items() if m["state"] in FANOUT_STATES),
            "status": status,
        }
        if reason is not None:
            record["reason"] = reason
        atomic_json(step_path(channel, step, "ready"), record)

    def transfer_offer(self):
        """The trainer's newest unanswered live offer, or None. Offers are mandatory: one that
        cannot go live is DECLINED at once so the trainer falls back to file without waiting."""
        if not self.transfer_enabled:
            return None  # file-only: no channel scan per watcher poll
        found = self._offered()
        if found is None:
            return None
        channel, step = found
        try:
            offer = read_json(step_path(channel, step, "offer"))
            reason = self._transfer_refusal(channel, step, offer, joining=True)
        except (OSError, ValueError):  # unreadable yet, or this pool's grant is superseded
            return None
        if reason is None:
            return offer
        self._answer(channel, step, offer, "DECLINED", reason)
        return None

    def decline_stale_offer(self, offer):
        """Under the publication lock, before any observer or engine is touched: True (answered
        DECLINED where possible) when this offer can no longer go live under the current grant."""
        channel = channel_dir(self.context["control_dir"], self.generation)
        try:
            reason = self._transfer_refusal(channel, offer.get("step"), offer, joining=True)
        except (OSError, ValueError):  # unreadable, or this pool's grant is superseded
            return True
        if reason is None:
            return False
        try:
            self._answer(channel, offer.get("step"), offer, "DECLINED", reason)
        except OSError:
            return True  # unanswered: the trainer's bounded readiness wait withdraws it
        return True

    async def wait_offer(self, timeout):
        """The watcher's poll sleep; returns early for a live offer or an awaited fallback file."""
        if self.transfer_task is None and self.transfer_fallback is None:
            await asyncio.sleep(timeout)  # no epoch was ever seen: the ordinary cadence
            return
        bound = time.monotonic() + timeout
        publications = Path(self.context["canonical_dir"]) / "policy-publications"
        while not self.stopped and time.monotonic() < bound:
            await asyncio.sleep(min(0.1, max(0.0, bound - time.monotonic())))
            if await asyncio.to_thread(self._offered) is not None:
                return
            if self.transfer_fallback is not None and (publications / f"step_{self.transfer_fallback}.json").exists():
                return

    async def _transfer_record(self, channel, offer, kind, wait):
        bound = time.monotonic() + wait
        while True:
            expired = time.monotonic() >= bound
            try:
                record = await asyncio.to_thread(read_json, step_path(channel, offer["step"], kind))
                status = transfer_status(record, offer, kind)
            except (OSError, ValueError):
                status = None
            if status is not None or expired:
                return status
            await asyncio.sleep(0.02)

    async def adopt_transfer(self, offer):
        """One live offer, under the publication lock. True only when the trainer reported COMPLETE
        and every fanout engine received, attested and resumed. False leaves the step to file."""
        step = offer["step"]
        channel = channel_dir(self.context["control_dir"], self.generation)
        if self.transfer_task is not None and not self.transfer_task.done():
            await asyncio.wait([self.transfer_task], timeout=max(0.0, offer["decision_deadline"] - time.time()))
        fanout = [(uid, m) for uid, m in self.members.items() if m["state"] in FANOUT_STATES]
        request = self._transfer_request(f"transfer:{step}")
        try:
            held = []
            reason = self._transfer_refusal(channel, step, offer)
            if reason is None:
                held = [
                    (uid, member, self.adopted[uid], await self._get_pin(self.adopted[uid])) for uid, member in fanout
                ]
                try:
                    await self._settle(
                        [self._control(uid, m, artifact, request, "pause", pin) for uid, m, artifact, pin in held]
                    )
                except ControlSuperseded:
                    raise
                except Exception:
                    self._answer(channel, step, offer, "DECLINED", "the serving fanout did not pause")
                    raise
                reason = self._transfer_refusal(channel, step, offer)  # the fence may have moved while draining
            if reason is not None:
                self._answer(channel, step, offer, "DECLINED", reason)
                decision = None
            else:
                self._answer(channel, step, offer, "READY")
                decision = await self._transfer_record(
                    channel, offer, "decision", offer["decision_deadline"] - time.time()
                )
            if decision != "SEND":
                # Withdrawn: nothing was received, so the engines resume what they hold.
                await self._settle(
                    [self._control(uid, m, artifact, request, "resume", pin) for uid, m, artifact, pin in held]
                )
                return False
            artifact = live_artifact(offer)
            self.pending_artifact = artifact
            results = await asyncio.gather(
                *(self._control(uid, m, artifact, request, "adopt", None) for uid, m in fanout),
                return_exceptions=True,
            )
            failures = [result for result in results if isinstance(result, BaseException)]
            for failure in failures:
                if isinstance(failure, ControlSuperseded) or not isinstance(failure, Exception):
                    raise failure
            # Every engine has replied, yet the trainer's result may not be visible here: this pool and
            # the trainer are separate NFS clients, and a clean receive failure returns while the trainer
            # may still be draining. An attested engine already read COMPLETE; after clean failures the
            # result separates the same-step file (ABORTED or none) from a partial update (COMPLETE).
            # Wait within the gate's own bound; a visible record returns on the first read. An engine
            # that is no longer loadable is fatal whatever the result, so it is read once.
            unloadable = not all(isinstance(f, TransferFailed) for f in failures)
            wait = 0.0 if unloadable else offer["op_timeout"] + offer["abort_grace"]
            outcome = await self._transfer_record(channel, offer, "result", wait)
            if not failures and outcome == "COMPLETE":
                await self._settle([self._control(uid, m, artifact, request, "resume", None) for uid, m in fanout])
                self._require_grant(request)
                self.latest_artifact, self.pending_artifact = artifact, None
                await self._prune_pins()
                return True
            self.transfer_epoch = None  # spent: later offers on it are declined
            if outcome == "COMPLETE" or not failures or unloadable:
                # No file for this step will follow, or an engine is no longer loadable. The fanout
                # stays paused and unattested where it failed; never resume a partial update.
                raise RuntimeError(
                    f"Live policy transfer of step {step} left the fanout partially updated "
                    f"(trainer result {outcome}): {failures}"
                ) from (failures[0] if failures else None)
            # Aborted or unresolved, every engine still loadable: paused and unattested until the
            # same-step file publication is adopted by the ordinary path.
            self.pending_artifact, self.transfer_fallback = None, step
            return False
        except ControlSuperseded:
            return False

    def publication_settled(self, step):
        if self.latest_artifact is None or self.latest_artifact["step"] != step:
            raise RuntimeError("Cannot settle an unadopted policy publication")
        self.settled_policy_step = step
        self._write_ack()

    async def score(self, token_ids):
        units = [uid for uid, member in self.members.items() if member["state"] == "routable"]
        if not units:
            raise RuntimeError("No attested policy endpoint is available for scoring")
        uid = units[self.scoring_sequence % len(units)]
        endpoint = self.endpoints[uid]
        self.scoring_sequence += 1
        pin = f"score:{self.scoring_sequence}"
        self.pin_group(pin, endpoint.train_clients[0])
        try:
            # Each incarnation owns its scorer's connections. A reused URL never
            # inherits an old process's HTTP client/cache or an in-flight request.
            return await endpoint.score(token_ids)
        finally:
            self.release_group(pin)

    async def stop(self):
        self.stopped = True
        if self._halt_warm is not None:
            self._halt_warm()  # health/permit waiters leave now; engines already adopting finish
        if self.transfer_task is not None:
            self.transfer_task.cancel()
        # The active transition drains its begun engine commands, then releases; queued ones see
        # `stopped` and return at once. Holding the lock, none can create or use an endpoint here.
        async with self.transition_lock:
            await asyncio.gather(*(self._close_endpoint(endpoint) for endpoint in self.endpoints.values()))
