"""Synchronous EMA on a separately launched torchrun group with its own FSDP and expert layout.

The default groups remain private to each role. A fenced TCPStore carries command
headers. Matching ranks use a two-member NCCL group (Gloo on CPU). Different
layouts exchange only intersecting shards over a joint tensor group. An interrupted
command invalidates the entire session.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
import zlib
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.checkpoint.state_dict import _get_fqns, get_model_state_dict, set_model_state_dict
from torch.distributed.tensor import DTensor

from prime_rl.trainer.rl.ema import check_checkpoint_step, copy_or_average_, freeze_reference, score_reference
from prime_rl.trainer.rl.ema_mesh import ShardRoutes, pack_boxes, shard_box
from prime_rl.trainer.serving_weights import serving_dtype
from prime_rl.utils.sequence import model_supports_sequence_packing, prepare_packed_sequence_metadata
from prime_rl.utils.vlm import get_language_model

_CHUNK_BYTES = 16 << 20
_TRAINER, _SCORER = 0, 1
_STARTUP = ("initialize", "prepare_restore")
_WEIGHT_TRANSFERS = (*_STARTUP, "update")
_CHECKPOINT_TRANSFERS = ("download", "download_replicated", "upload")
_OPERATIONS = (*_WEIGHT_TRANSFERS, "score", *_CHECKPOINT_TRANSFERS, "bind_checkpoint", "close")
_SCORE_DTYPES = {str(dtype): dtype for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64)}


def _digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _local(tensor: Tensor) -> Tensor:
    return tensor.to_local().detach() if isinstance(tensor, DTensor) else tensor.detach()


def _scoring_implementation(model):
    """Inspect the constructed policy: serialized trainer configs may still say attn='auto'."""
    config = getattr(model, "config", None)
    model_type = f"{type(model).__module__}.{type(model).__qualname__}"
    if config is None:
        # Standalone numerical tests may use a plain nn.Module without an attention backend.
        return {"model": model_type}
    if callable(getattr(config, "get_text_config", None)):
        text_config = config.get_text_config()
        backbone = get_language_model(model)
    else:
        text_config = getattr(config, "text_config", config)
        backbone = getattr(model, "model", model)
    core_config = getattr(backbone, "config", text_config)
    attention = [getattr(part, "_attn_implementation", None) for part in (config, text_config, core_config)]
    if any(not isinstance(backend, str) or not backend or backend == "auto" for backend in attention):
        raise ValueError(f"Dedicated EMA requires concrete attention implementations on the built model: {attention}")
    return {
        "model": model_type,
        "backbone": f"{type(backbone).__module__}.{type(backbone).__qualname__}",
        "attention": attention,
        "packed_metadata": bool(getattr(model, "supports_packed_sequence_metadata", False)),
        "single_sequence": bool(getattr(model, "requires_single_sequence", False)),
    }


class _WeightLayout:
    def __init__(self):
        self.signature = None
        self.fingerprint = None
        self.dtypes = []
        self.boxes = []
        self.meshes = {}

    def shard(self, tensor):
        if not isinstance(tensor, DTensor):
            return None
        mesh = tensor.device_mesh
        if mesh not in self.meshes:
            # Include the group membership as well as this rank's shard index:
            # separate replica groups can have the same dimensions and coordinates.
            self.meshes[mesh] = _digest([mesh.mesh.tolist(), mesh.mesh_dim_names, mesh.get_coordinate()])
        return self.meshes[mesh], tuple(str(p) for p in tensor.placements)

    def fields(self, model):
        # FSDP can replace the Tensor objects on reshard. Always fetch the current
        # tensors, but resolve canonical names, wire dtypes and SHA only on a change.
        members = [("parameter", name, tensor) for name, tensor in model.named_parameters()]
        # Match named_buffers' first-name order. A tensor with a persistent
        # registration (another buffer alias or a parameter) comes from DCP.
        buffers = {}
        persistent = {id(tensor) for _, _, tensor in members}
        for name, tensor in model.named_buffers(remove_duplicate=False):
            path, _, leaf = name.rpartition(".")
            buffers.setdefault(id(tensor), (name, tensor))
            if leaf not in model.get_submodule(path)._non_persistent_buffers_set:
                persistent.add(id(tensor))
        members.extend(
            ("persistent_buffer" if key in persistent else "nonpersistent_buffer", name, tensor)
            for key, (name, tensor) in buffers.items()
        )
        locals_ = [_local(tensor) for _, _, tensor in members]
        signature = [
            (kind, name, tuple(t.shape), tuple(local.shape), t.dtype, self.shard(t))
            for (kind, name, t), local in zip(members, locals_, strict=True)
        ]
        if signature != self.signature:
            layout, dtypes = [], []
            for kind, raw, shape, local_shape, opt_dtype, shard in signature:
                (name,) = _get_fqns(model, raw)
                dtype = serving_dtype(model, name, torch.bfloat16) if kind == "parameter" else opt_dtype
                layout.append((kind, name, shape, str(opt_dtype), str(dtype)))
                dtypes.append(dtype)
            self.signature, self.fingerprint, self.dtypes = signature, _digest(layout), dtypes
            self.boxes = [shard_box(t) for _, _, t in members]
        return self.fingerprint, [
            (local, dtype, kind) for (kind, _, _), local, dtype in zip(members, locals_, self.dtypes, strict=True)
        ]


def _checkpoint_fields(state: Mapping[str, Tensor]):
    fields = [(name, state[name]) for name in sorted(state)]
    return (
        _digest([(name, list(t.shape), str(t.dtype)) for name, t in fields]),
        [_local(t) for _, t in fields],
        [shard_box(t) for _, t in fields],
    )


def _chunks(tensor, elements):
    # Slice views even for a transposed buffer. flatten()/contiguous() of the whole
    # tensor before chunking could silently allocate another full embedding shard.
    if tensor.numel() <= elements:
        yield tensor
    elif tensor[0].numel() <= elements:
        yield from tensor.split(elements // tensor[0].numel(), dim=0)
    else:
        for row in tensor:
            yield from _chunks(row, elements)


class _Pair:
    def __init__(self, side: int, timeout_seconds: int, cp: int = 1, cp_ranks=None):
        self.side = side
        rank, width = dist.get_rank(), dist.get_world_size()
        endpoint = os.environ["PROXIMAX_EMA_ENDPOINT"]
        host, separator, port = endpoint.rpartition(":")
        session = os.environ["PROXIMAX_EMA_SESSION"]
        if not separator or not host or not session or not 0 < int(port) < 65536:
            raise ValueError("Dedicated EMA requires an endpoint and a unique launch session")
        timeout = timedelta(seconds=timeout_seconds)
        root = dist.TCPStore(
            host.strip("[]"),
            int(port),
            world_size=None,
            is_master=(side == _TRAINER and rank == 0),
            timeout=timeout,
            wait_for_workers=False,
        )
        self.store = dist.PrefixStore(f"ema-v2/{_digest(session)}", root)
        self.timeout = timeout
        self.rank = rank
        self.bridge = None
        self.routes = {}
        nonce = uuid.uuid4().hex.encode()
        if self.store.compare_set(f"owner/{side}/{rank}", b"", nonce) != nonce:
            raise RuntimeError("Another process already owns this EMA session and rank")
        try:
            self._negotiate(side, rank, width, cp, cp_ranks)
        except Exception as exc:
            self.store.compare_set("abort", b"", json.dumps({"error": str(exc)}))
            raise

    def _wait_keys(self, keys):
        """Observe peer failures during one-time topology and layout negotiation."""
        deadline = time.monotonic() + self.timeout.total_seconds()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Dedicated EMA timed out waiting for peer setup or layout")
            try:
                self.store.wait(keys, timedelta(seconds=min(5.0, remaining)))
                return
            except dist.DistStoreError:
                if self.store.check(["abort"]):
                    error = json.loads(self.store.get("abort"))["error"]
                    raise RuntimeError(f"Dedicated EMA peer failed: {error}") from None

    def _negotiate(self, side, rank, width, cp, cp_ranks):
        self.device = (
            torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        )
        capability = list(torch.cuda.get_device_capability(self.device)) if self.device.type == "cuda" else None
        identity = [4, self.device.type, capability, _CHUNK_BYTES]
        if type(cp) is not int or cp <= 0 or width % cp:
            raise ValueError("Dedicated EMA role width must be divisible by its context-parallel degree")
        if cp_ranks is None:
            # Standalone callers may use the ordinary contiguous CP rank order.
            first = rank - rank % cp
            cp_ranks = range(first, first + cp)
        members = tuple(int(member) for member in cp_ranks)
        if len(members) != cp or rank not in members or len(set(members)) != cp:
            raise ValueError("Invalid dedicated EMA context-parallel group membership")
        self.store.set(f"hello/{side}/{rank}", json.dumps([identity, width, cp, members]))
        peer_key = f"hello/{1 - side}/0"
        self._wait_keys([peer_key])
        _, remote_width, remote_cp, _ = json.loads(self.store.get(peer_key))
        self.widths = (width, remote_width) if side == _TRAINER else (remote_width, width)
        self.cps = (cp, remote_cp) if side == _TRAINER else (remote_cp, cp)
        self.cp_groups = []
        for role, (role_width, role_cp) in enumerate(zip(self.widths, self.cps, strict=True)):
            keys = [f"hello/{role}/{i}" for i in range(role_width)]
            groups = set()
            self._wait_keys(keys)
            for i, hello in enumerate(self.store.multi_get(keys)):
                actual, w, c, ranks = json.loads(hello)
                if (actual, w, c) != (identity, role_width, role_cp) or len(ranks) != c or i not in ranks:
                    raise ValueError("Dedicated EMA device, wire protocol or CP layout differs across ranks")
                groups.add(tuple(ranks))
            if sorted(r for group in groups for r in group) != list(range(role_width)):
                raise ValueError("Dedicated EMA CP groups must partition the role")
            self.cp_groups.append(sorted(groups))
        self.group = self._group(f"pair/{rank}", side, 2) if width == remote_width else None

    @property
    def groups_match(self):
        return self.cp_groups[0] == self.cp_groups[1]

    def _group(self, name, rank, size):
        store = dist.PrefixStore(name, self.store)
        if self.device.type == "cuda":
            options = dist.ProcessGroupNCCL.Options()
            options._timeout = self.timeout
            return dist.ProcessGroupNCCL(store, rank, size, options)
        return dist.ProcessGroupGloo(store, rank, size, self.timeout)

    def _bridge(self):
        if self.bridge is None:
            wire_rank = self.rank + (self.widths[0] if self.side == _SCORER else 0)
            self.bridge = self._group("mesh", wire_rank, sum(self.widths))
            self.bridge.allreduce([torch.zeros(1, device=self.device)]).wait()
        return self.bridge

    def shutdown(self):
        if self.bridge is not None:
            self.bridge.shutdown()
        if self.group is not None:
            self.group.shutdown()

    def write(self, key, value):
        # Fan control messages out to larger peers. Every destination consumes a
        # private key so a fast reader cannot remove another rank's command.
        for peer in range(self.rank, self.widths[1 - self.side], self.widths[self.side]):
            self.store.set(f"control/{self.side}/{peer}/{key}", json.dumps(value, allow_nan=False))

    def read(self, key):
        key = f"control/{1 - self.side}/{self.rank}/{key}"
        if key.endswith("/setup"):
            self._wait_keys([key])
        return self.pop_message(key)

    def pop_message(self, key):
        data = self.store.get(key)
        self.store.delete_key(key)
        value = json.loads(data)
        if isinstance(value, dict) and "error" in value:
            raise RuntimeError(f"Dedicated EMA peer failed: {value['error']}")
        return value

    def abort(self, seq, error):
        """Wake control waiters on *both* roles, including surplus scorer ranks.

        A process killed inside a tensor collective remains subject to the
        process-group timeout and the enclosing torchrun group's teardown.
        """
        failure = self.store.compare_set("abort", b"", json.dumps({"error": str(error)}))
        keys = []
        for trainer in range(self.widths[_TRAINER]):
            keys.extend(
                f"control/{_SCORER}/{trainer}/{key}" for key in (f"{seq}/ready", f"{seq}/result", f"{seq}/done")
            )
        for scorer in range(self.widths[_SCORER]):
            keys.append(f"control/{_TRAINER}/{scorer}/setup")
            keys.extend(f"control/{_TRAINER}/{scorer}/{step}/command" for step in (seq, seq + 1))
        if not self.groups_match:
            train_groups, score_groups = map(len, self.cp_groups)
            for wave in range(math.ceil(train_groups / score_groups)):
                header = f"record/{seq}/{wave}"
                keys.extend(f"{header}/in/{r}" for r in range(self.widths[_SCORER]))
                for r in range(self.widths[_TRAINER]):
                    keys.extend((f"{header}/out/{r}", f"{header}/next/{r}"))
        self.store.multi_set(keys, [failure] * len(keys))

    def next_command(self, seq):
        # Waiting for the trainer to obtain its next rollout is not an active
        # collective. Keep the usual deadline for every in-flight response.
        key = f"{seq}/command"
        while True:
            try:
                return self.read(key)
            except dist.DistStoreError:
                # A key wait may time out indefinitely. A disconnected store
                # raises DistNetworkError and terminates the worker.
                if self.store.check(["abort"]):
                    error = json.loads(self.store.get("abort"))["error"]
                    raise RuntimeError(f"Dedicated EMA peer failed: {error}") from None

    @torch.no_grad()
    def transfer(self, fields, *, source, peer=None):
        """Coalesce small tensors; split large or noncontiguous shards without materializing them."""
        send_bucket = self._transfer_bucket if peer is None else partial(self._transfer_bucket, peer=peer)
        bucket = []
        size = 0
        scratch = None
        for tensor, dtype, decay in fields:
            if tensor.numel() == 0:
                continue
            elements = _CHUNK_BYTES // max(tensor.element_size(), dtype.itemsize)
            for view in _chunks(tensor, elements):
                length = view.numel() * dtype.itemsize
                offset = size + (-size % dtype.itemsize)
                if offset + length > _CHUNK_BYTES:
                    if scratch is None:
                        scratch = torch.empty(_CHUNK_BYTES, dtype=torch.uint8, device=self.device)
                    send_bucket(bucket, scratch[:size], source)
                    bucket, offset = [], 0
                bucket.append((view, dtype, decay, offset, length))
                size = offset + length
        if bucket:
            if scratch is None:
                scratch = torch.empty(size, dtype=torch.uint8, device=self.device)
            send_bucket(bucket, scratch[:size], source)
            if self.device.type == "cuda":
                # All bucket reuse and averaging is ordered on this stream. Fence
                # once before the acknowledgment, including the last device write.
                torch.cuda.current_stream(self.device).synchronize()

    def _transfer_bucket(self, fields, wire, source, peer=None):
        if self.side == source:
            # Mixed wire dtypes introduce alignment padding between some leaves.
            wire.zero_()
            for tensor, dtype, _, offset, length in fields:
                wire.narrow(0, offset, length).view(dtype).view_as(tensor).copy_(tensor, non_blocking=True)
        if peer is None:
            self.group.broadcast(wire, source).wait()
        else:
            peer_rank = peer + (self.widths[0] if self.side == _TRAINER else 0)
            if self.side == source:
                self.bridge.send([wire], peer_rank, 0).wait()
            else:
                self.bridge.recv([wire], peer_rank, 0).wait()
        if self.side != source:
            for tensor, dtype, decay, offset, length in fields:
                published = wire.narrow(0, offset, length).view(dtype).view_as(tensor)
                copy_or_average_(tensor, published, decay)

    def transfer_shards(self, tag, layout, boxes, fields, *, source):
        """Exchange shard geometry once. Reuse intersections and coalesced rank-to-rank transfers."""
        fields = list(fields)
        if tag == "initialize":
            tag = "update"  # Same fields, degrees, and transfer direction.
        if tag not in self.routes:
            descriptor = json.dumps([layout, pack_boxes(boxes)], separators=(",", ":")).encode()
            self.store.set(f"layout/{tag}/{self.side}/{self.rank}", zlib.compress(descriptor, level=1))
            roles = []
            for side, width in enumerate(self.widths):
                ranks = []
                keys = [f"layout/{tag}/{side}/{rank}" for rank in range(width)]
                self._wait_keys(keys)
                for descriptor in self.store.multi_get(keys):
                    schema, description = json.loads(zlib.decompress(descriptor))
                    if schema != layout:
                        raise ValueError("Dedicated EMA tensor names, dtypes or global shapes differ")
                    ranks.append(description)
                roles.append(ranks)
            self.routes[tag] = (layout, boxes, ShardRoutes(roles, self.side, self.rank, source))
        old_layout, old_boxes, routes = self.routes[tag]
        if layout != old_layout or boxes != old_boxes:
            raise ValueError("Dedicated EMA shard layout changed during a session")
        if routes.direct:
            self.transfer(fields, source=source)
            return
        self._bridge()
        # Each round is a matching. No peer can block a third rank's send.
        for shift in range(max(self.widths)):
            peer = (self.rank + (shift if self.side == _TRAINER else -shift)) % max(self.widths)
            if peer not in routes.by_peer:
                continue
            pieces = ((fields[i][0][selection], *fields[i][1:]) for i, selection in routes.by_peer[peer])
            self.transfer(pieces, source=source, peer=peer)


def _plain_fields(tensors):
    return ((tensor, tensor.dtype, 0.0) for tensor in tensors if tensor is not None)


def _policy_payload(fields, op, decay):
    # A restoring trainer can have uninitialized parameters and persistent
    # buffers. DCP supplies both; only the nonpersistent buffers are needed.
    for tensor, dtype, kind in fields:
        if op != "prepare_restore" or kind == "nonpersistent_buffer":
            yield tensor, dtype, decay if kind == "parameter" and op == "update" else 0.0


def _weight_boxes(weights, fields, op):
    if op != "prepare_restore":
        return weights.boxes
    return [box for box, (_, _, kind) in zip(weights.boxes, fields, strict=True) if kind == "nonpersistent_buffer"]


def _check_version(updates, last, decay, expected_decay):
    if (
        type(updates) is not int
        or type(last) is not int
        or not ((updates == 0 and last == -1) or (0 < updates <= last + 1))
    ):
        raise ValueError("Invalid EMA checkpoint version")
    if type(decay) not in (int, float) or not math.isfinite(decay) or decay != expected_decay:
        raise ValueError("EMA decay cannot change on resume")


class DedicatedEMAClient:
    """One request in flight per rank. No EMA parameters are retained on the trainer."""

    def __init__(
        self,
        policy,
        decay: float,
        *,
        timeout_seconds: int,
        head_backend="torch",
        restoring_from_checkpoint=False,
        policy_cp=1,
        cp_ranks=None,
    ):
        self.decay = decay
        self.updates, self.last_publication = 0, -1
        self.reference_version = 0
        self._pair = _Pair(_TRAINER, timeout_seconds, policy_cp, cp_ranks)
        self._weights = _WeightLayout()
        self._seq = 0
        self._usable = True
        self._pending_score = False
        self._restore_pending = False
        try:
            self._pair.write(
                "setup",
                {
                    "head_backend": head_backend,
                    "decay": decay,
                    "scoring": _scoring_implementation(policy),
                    "packs_sequences": hasattr(policy, "config") and model_supports_sequence_packing(policy),
                },
            )
            self._push_weights(policy, "prepare_restore" if restoring_from_checkpoint else "initialize", 0)
        except Exception as exc:
            try:
                self._pair.abort(max(1, self._seq), exc)
            except (dist.DistError, RuntimeError):
                pass
            raise

    @contextmanager
    def abort_on_training_error(self):
        """Wake the scorer if the trainer fails between submission and collection."""
        try:
            yield
        except BaseException as exc:
            if self._usable:
                self._usable = False
                seq = self._seq if self._pending_score else self._seq + 1
                try:
                    self._pair.abort(seq, exc)
                except (dist.DistError, RuntimeError):
                    pass  # A failed store host cannot receive a terminal notification.
            raise

    @property
    def sequence(self):
        return self._seq

    def _require_loaded(self):
        if self._restore_pending:
            raise RuntimeError("Dedicated EMA requires its checkpoint owner to be restored")

    def bind_checkpoint_step(self, step: int) -> None:
        self._require_loaded()
        check_checkpoint_step(step, self.last_publication)
        if step != self.reference_version:
            with self._command("bind_checkpoint", step=step):
                pass

    @contextmanager
    def _command(self, op, **details):
        if not self._usable:
            raise RuntimeError("Dedicated EMA session is closed or failed")
        if self._pending_score:
            raise RuntimeError("Collect the pending EMA scores before starting another command")
        if op not in ("upload", "close"):
            self._require_loaded()
        self._seq += 1
        seq = self._seq
        version = self.reference_version
        try:
            command = {"seq": seq, "op": op, "version": version, **details}
            if self._pair.widths[0] > self._pair.widths[1]:
                # A narrower scorer sees a subset of the command senders.
                _agree_on_command(command, seq, self._pair.device)
            self._pair.write(f"{seq}/command", command)
            ready = self._pair.read(f"{seq}/ready")
            if ready != {"seq": seq, "version": version}:
                raise RuntimeError("Stale dedicated EMA command response")
            yield seq
            ack = self._pair.read(f"{seq}/done")
            expected_last = details["step"] if op == "update" else self.last_publication
            expected_updates = self.updates + int(op == "update")
            next_version = details["step"] if op in ("update", "bind_checkpoint") else version
            if op == "upload":
                expected_last, expected_updates = details["last"], details["updates"]
                next_version = max(0, expected_last)
            if ack != {"seq": seq, "last": expected_last, "updates": expected_updates, "version": next_version}:
                raise RuntimeError("Dedicated EMA acknowledged a different reference version")
            if op not in ("score", "download", "download_replicated"):
                # The workers have all applied the mutation. Fence the trainer
                # too: a lost ACK must not let a peer publish a later checkpoint.
                dist.barrier()
            self.updates, self.last_publication = expected_updates, expected_last
            self.reference_version = next_version
            if op == "prepare_restore":
                self._restore_pending = True
            elif op == "upload":
                self._restore_pending = False
        except BaseException as exc:
            self._usable = False
            try:
                self._pair.abort(seq, exc)
            except (dist.DistError, RuntimeError):
                pass  # The store host can be the process that failed.
            raise

    def _push_weights(self, policy, op, step):
        layout, fields = self._weights.fields(policy)
        with self._command(op, layout=layout, step=step):
            self._pair.transfer_shards(
                op,
                layout,
                _weight_boxes(self._weights, fields, op),
                _policy_payload(fields, op, self.decay),
                source=_TRAINER,
            )

    def update(self, policy, step: int):
        if type(step) is not int or step != self.reference_version + 1:
            raise ValueError("Dedicated EMA requires the next consecutive optimizer step")
        self._push_weights(policy, "update", step)

    def score(self, input_ids, position_ids, **kwargs):
        return self.begin_score(input_ids, position_ids, **kwargs)()

    def begin_score(
        self, input_ids, position_ids, *, labels, temperature, packing_metadata, prediction_rows, expected_version
    ):
        """Send the record now; collect scores after the policy forward on the trainer.

        Each rank finishes its outstanding input transfers before entering the
        forward. This keeps the trainer off the reference communicator until
        collection, without a background CUDA thread or an extra model copy.
        """
        if type(expected_version) is not int or expected_version != self.reference_version:
            raise ValueError("Requested a stale dedicated EMA reference")
        shape = list(input_ids.shape)
        indices = [input_ids, position_ids, labels]
        if len(shape) != 2 or any(t.shape != input_ids.shape or t.dtype != torch.long for t in indices):
            raise ValueError("Dedicated EMA expects matching int64 token, position and label rows")
        if max(self._pair.cps) > 1 and shape[0] != 1:
            raise ValueError("EMA context parallelism requires one packed token row per data lane")
        if temperature.shape != input_ids.shape or str(temperature.dtype) not in _SCORE_DTYPES:
            raise ValueError("Dedicated EMA temperatures must match the requested rows")
        if prediction_rows is not None and (prediction_rows.ndim != 1 or prediction_rows.dtype != torch.long):
            raise ValueError("Dedicated EMA prediction rows must be one-dimensional int64 indices")
        details = dict(
            shape=shape,
            temperature=str(temperature.dtype),
            lengths=list(packing_metadata.lengths) if packing_metadata is not None else None,
            rows=None if prediction_rows is None else prediction_rows.numel(),
        )
        inputs = [*indices, temperature, prediction_rows]

        def exchange():
            with self._command("score", **details) as seq:
                if not self._pair.groups_match:
                    return (yield from _route_scores(self._pair, seq, details=details, inputs=inputs))
                self._pair.transfer(_plain_fields(inputs), source=_TRAINER)
                yield  # Scoring on the dedicated devices can now overlap the policy forward.
                result = self._pair.read(f"{seq}/result")
                scores = _score_output(self._pair, shape, result)
                self._pair.transfer(_plain_fields([scores]), source=_SCORER)
                return scores

        response = exchange()
        next(response)
        self._pending_score = True

        def collect():
            nonlocal response
            if response is None:
                raise RuntimeError("EMA scores already collected")
            try:
                next(response)
            except StopIteration as done:
                return done.value
            finally:
                response = None
                self._pending_score = False
            raise RuntimeError("Unexpected extra EMA response")

        return collect

    def download_state(self, state: Mapping[str, Tensor], *, replicated_only: bool = False):
        layout, fields, boxes = _checkpoint_fields(state)
        op = "download_replicated" if replicated_only else "download"
        with self._command(op, layout=layout, names=sorted(state) if replicated_only else None):
            self._pair.transfer_shards(op, layout, boxes, _plain_fields(fields), source=_SCORER)
        return self.updates, self.last_publication, self.decay

    def upload_state(self, state: Mapping[str, Tensor], *, updates, last_publication, decay):
        _check_version(updates, last_publication, decay, self.decay)
        layout, fields, boxes = _checkpoint_fields(state)
        with self._command("upload", layout=layout, updates=updates, last=last_publication, decay=decay):
            self._pair.transfer_shards("upload", layout, boxes, _plain_fields(fields), source=_TRAINER)

    def close(self):
        # The trainer fence keeps its rank-zero store alive until all close ACKs arrive.
        with self._command("close"):
            pass
        self._usable = False
        self._pair.shutdown()


def _agree_on_command(command, seq, device):
    """Fail before an FSDP forward if corresponding ranks received different commands."""
    if command["seq"] != seq:
        raise ValueError("Dedicated EMA commands must be strictly ordered")
    key = (
        seq,
        _OPERATIONS.index(command["op"]),
        command["version"],
        command.get("step", -1),
        command.get("last", -1),
        command.get("updates", -1),
    )
    if dist.get_world_size() > 1:
        fields = torch.tensor(key, dtype=torch.int64, device=device)
        all_fields = [torch.empty_like(fields) for _ in range(dist.get_world_size())]
        dist.all_gather(all_fields, fields)
        if not (torch.stack(all_fields) == fields).all().item():
            raise ValueError("Dedicated EMA worker ranks received different operations or versions")


def _score_inputs(pair, command):
    shape = command["shape"]
    if len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape) or math.prod(shape) > 2**31 - 1:
        raise ValueError("Invalid dedicated EMA token shape")
    rows = command["rows"]
    if rows is not None and (type(rows) is not int or not 0 <= rows <= math.prod(shape)):
        raise ValueError("Invalid dedicated EMA prediction row count")
    ids, positions, labels = [torch.empty(shape, dtype=torch.long, device=pair.device) for _ in range(3)]
    temperature = torch.empty(shape, dtype=_SCORE_DTYPES[command["temperature"]], device=pair.device)
    selection = None if rows is None else torch.empty(rows, dtype=torch.long, device=pair.device)
    lengths = command["lengths"]
    packing = None
    if lengths is not None:
        packing = prepare_packed_sequence_metadata(lengths, total_tokens=shape[1], device=pair.device)
        packing.validate_shape(*shape, pair.device)
    return (ids, positions, labels, temperature, selection), packing


def _score_output(pair, shape, result):
    if result["shape"] != shape or result["dtype"] not in _SCORE_DTYPES:
        raise ValueError("Dedicated EMA returned incompatible token scores")
    return torch.empty(shape, dtype=_SCORE_DTYPES[result["dtype"]], device=pair.device)


def _score_single_sequences(score_fn, model, ids, positions, *, labels, temperature, packing_metadata, prediction_rows):
    """Score a trainer record on a reference whose kernel requires isolated sequences."""
    from prime_rl.trainer.rl.loss import shift_tensor_right

    if packing_metadata is None:
        raise ValueError("A single-sequence EMA scorer requires the trainer's explicit sequence lengths")
    packing_metadata.validate_shape(*ids.shape, ids.device)
    boundaries = packing_metadata.offsets
    count = len(boundaries) - 1
    rounds = count
    if dist.is_initialized() and dist.get_world_size() > 1:
        # Each call can enter FSDP and expert collectives. A shorter data lane
        # must also participate in the other lanes' remaining forwards.
        maximum = torch.tensor(count, device=ids.device)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        rounds = maximum.item()
    parts = []
    for index in range(rounds):
        seq = min(index, count - 1)
        start, stop = boundaries[seq : seq + 2]
        rows = prediction_rows
        if rows is not None and count > 1:
            rows = rows[(rows >= start) & (rows < stop)] - start
        metadata = packing_metadata
        if count > 1:
            metadata = prepare_packed_sequence_metadata([stop - start], total_tokens=stop - start, device=ids.device)
        scores = score_fn(
            model,
            ids[:, start:stop],
            positions[:, start:stop],
            labels=labels[:, start:stop],
            temperature=temperature[:, start:stop],
            prediction_rows=rows,
            packing_metadata=metadata,
            shift=False,
        )
        if index < count:
            parts.append(scores)
    # The last prediction of each sequence belongs at the following packed
    # position. Applying the shift here preserves the policy's full score tensor.
    return shift_tensor_right(torch.cat(parts, dim=1) if count > 1 else parts[0])


def _score_record(model, score_fn, tensors, packing):
    ids, positions, labels, temperature, rows = tensors
    if rows is not None and rows.numel():
        valid = (rows[0] >= 0) & (rows[-1] < ids.numel()) & (rows[1:] > rows[:-1]).all()
        if not valid.item():
            raise ValueError("Dedicated EMA prediction rows must be unique ordered token indices")
    scores = score_fn(
        model, ids, positions, labels=labels, temperature=temperature, packing_metadata=packing, prediction_rows=rows
    )
    if scores.shape != ids.shape or str(scores.dtype) not in _SCORE_DTYPES:
        raise ValueError("Reference model did not produce the requested token-aligned scores")
    return scores


def _route_scores(pair, seq, *, details=None, inputs=None, model=None, score_fn=None):
    """Run one request per scorer DP lane per wave, matching FSDP collective counts.

    Each policy CP group supplied one complete packed record, duplicated on its
    lanes. Distribute the sends and returns across those lanes. Fill surplus
    scorer groups on the final wave with a duplicate whose result is discarded.
    """
    pair._bridge()
    policy_width, scorer_width = pair.widths
    policy_cp, scorer_cp = pair.cps
    policy_groups, scorer_groups = pair.cp_groups
    policies, scorers = len(policy_groups), len(scorer_groups)
    radix = max(pair.widths)
    result = None
    for wave in range(math.ceil(policies / scorers)):
        first = wave * scorers
        senders = {}
        for group_idx, scorer_ranks in enumerate(scorer_groups):
            trainer_ranks = policy_groups[(first + group_idx) % policies]
            for lane, scorer in enumerate(scorer_ranks):
                senders[scorer] = trainer_ranks[lane % policy_cp]
        # Transfer only small record descriptions through the store. Token IDs,
        # temperatures, selected rows and returned scores travel on the tensor channel.
        header = f"record/{seq}/{wave}"
        if pair.side == _TRAINER:
            for scorer, trainer in senders.items():
                if pair.rank == trainer:
                    pair.store.set(f"{header}/in/{scorer}", json.dumps(details))
        else:
            key = f"{header}/in/{pair.rank}"
            request = pair.pop_message(key)
            inputs, packing = _score_inputs(pair, request)
        for shift in range(radix):
            peer = (pair.rank + (shift if pair.side == _TRAINER else -shift)) % radix
            trainer, scorer = (pair.rank, peer) if pair.side == _TRAINER else (peer, pair.rank)
            if scorer < scorer_width and senders[scorer] == trainer:
                pair.transfer(_plain_fields(inputs), source=_TRAINER, peer=peer)

        if first + scorers >= policies:
            # Inputs for the final wave are on scorer devices. Its independent
            # forward can run alongside the policy forward, even at unequal widths.
            yield
        receivers = {}
        for group_idx, trainer_ranks in enumerate(policy_groups[first : first + scorers]):
            for lane, trainer in enumerate(trainer_ranks):
                receivers[trainer] = scorer_groups[group_idx][lane % scorer_cp]
        if pair.side == _SCORER:
            scores = _score_record(model, score_fn, inputs, packing)
            response = json.dumps({"shape": list(scores.shape), "dtype": str(scores.dtype)})
            for trainer, scorer in receivers.items():
                if pair.rank == scorer:
                    pair.store.set(f"{header}/out/{trainer}", response)
        elif pair.rank in receivers:
            key = f"{header}/out/{pair.rank}"
            scores = _score_output(pair, details["shape"], pair.pop_message(key))
            result = scores
        for shift in range(radix):
            peer = (pair.rank + (shift if pair.side == _TRAINER else -shift)) % radix
            trainer, scorer = (pair.rank, peer) if pair.side == _TRAINER else (peer, pair.rank)
            if receivers.get(trainer) == scorer:
                pair.transfer(_plain_fields([scores]), source=_SCORER, peer=peer)
        if first + scorers < policies:
            # Bound each wave independently. A trainer assigned to a late wave
            # must not enqueue its send while the reference is still scoring an
            # earlier one, or spend multiple forward deadlines waiting for its ACK.
            key = f"{header}/next"
            if pair.side == _SCORER and pair.rank == 0:
                pair.store.multi_set([f"{key}/{r}" for r in range(policy_width)], [b"1"] * policy_width)
            elif pair.side == _TRAINER:
                key = f"{key}/{pair.rank}"
                pair.pop_message(key)
    return result


@torch.no_grad()
def serve_ema(
    reference_factory, *, decay: float, timeout_seconds: int, score_fn=score_reference, scorer_cp=1, cp_ranks=None
):
    """Serve one controller generation. The factory takes the trainer's resolved vocabulary-head backend."""
    pair = _Pair(_SCORER, timeout_seconds, scorer_cp, cp_ranks)
    seq = 1
    try:
        setup = pair.read("setup")
        if setup["head_backend"] not in ("torch", "auto") or setup["decay"] != decay:
            raise ValueError("Trainer and scorer EMA settings disagree")
        model = reference_factory(setup["head_backend"])
        scoring = _scoring_implementation(model)
        trainer_scoring = dict(setup["scoring"])
        isolate_sequences = (
            setup["packs_sequences"] and hasattr(model, "config") and not model_supports_sequence_packing(model)
        )
        if pair.cps[0] != pair.cps[1]:
            # Context-parallel execution can require a different concrete attention
            # kernel or singleton records while using the same trained backbone.
            for option in ("attention", "packed_metadata", "single_sequence"):
                scoring.pop(option, None)
                trainer_scoring.pop(option, None)
        elif isolate_sequences:
            # The stricter reference is valid even at the same CP degree:
            # it will receive only isolated sequences. Keep the attention
            # implementation and all other scoring capability checks.
            scoring.pop("single_sequence", None)
            trainer_scoring.pop("single_sequence", None)
        if scoring != trainer_scoring:
            raise ValueError(
                f"Trainer and dedicated EMA scoring implementations differ: trainer={setup['scoring']}, scorer={scoring}"
            )
        if isolate_sequences:
            from prime_rl.utils.logger import get_logger

            get_logger().info("Dedicated EMA scores each packed sequence separately on this scorer layout")
            score_fn = partial(_score_single_sequences, score_fn)
        freeze_reference(model)
        weights = _WeightLayout()
        updates, last = 0, -1
        version, restored = 0, False
        restore_pending = False
        while True:
            command = pair.next_command(seq)
            op = command["op"]
            _agree_on_command(command, seq, pair.device)
            if (op in _STARTUP) != (seq == 1) or command["version"] != version:
                raise ValueError("Dedicated EMA command requires a different reference version")
            if restore_pending and op not in ("upload", "close"):
                raise ValueError("Dedicated EMA requires its checkpoint owner to be restored")
            if op in _WEIGHT_TRANSFERS:
                expected = version + 1 if op == "update" else 0
                if command["step"] != expected:
                    raise ValueError("Dedicated EMA update skips or repeats a step")
                layout, fields = weights.fields(model)
            elif op in _CHECKPOINT_TRANSFERS:
                if op == "upload":
                    _check_version(command["updates"], command["last"], command["decay"], decay)
                state = get_model_state_dict(model)
                if op == "download_replicated":
                    state = {name: state[name] for name in command["names"]}
                layout, fields, boxes = _checkpoint_fields(state)
            elif op == "bind_checkpoint":
                if not restored:
                    raise ValueError("Only a restored EMA can bind a historical checkpoint step")
                check_checkpoint_step(command["step"], last)
            if op in (*_WEIGHT_TRANSFERS, *_CHECKPOINT_TRANSFERS) and layout != command["layout"]:
                raise ValueError("Dedicated EMA tensor names, dtypes, shapes or shard layouts differ")

            pair.write(f"{seq}/ready", {"seq": seq, "version": version})
            if op in _WEIGHT_TRANSFERS:
                pair.transfer_shards(
                    op, layout, _weight_boxes(weights, fields, op), _policy_payload(fields, op, decay), source=_TRAINER
                )
                del fields
                restore_pending = op == "prepare_restore"
                if op == "update":
                    updates += 1
                    version = last = command["step"]
                    restored = False
            elif op in _CHECKPOINT_TRANSFERS:
                pair.transfer_shards(
                    op, layout, boxes, _plain_fields(fields), source=_TRAINER if op == "upload" else _SCORER
                )
                if op == "upload":
                    set_model_state_dict(model, state)
                    updates, last = command["updates"], command["last"]
                    version, restored = max(0, last), True
                    restore_pending = False
                del state, fields
            elif op == "bind_checkpoint":
                version, restored = command["step"], False
            elif op == "score":
                restored = False
                if pair.groups_match:
                    tensors, packing = _score_inputs(pair, command)
                    pair.transfer(_plain_fields(tensors), source=_TRAINER)
                    scores = _score_record(model, score_fn, tensors, packing)
                    pair.write(f"{seq}/result", {"shape": list(scores.shape), "dtype": str(scores.dtype)})
                    pair.transfer(_plain_fields([scores]), source=_SCORER)
                else:
                    for _ in _route_scores(pair, seq, model=model, score_fn=score_fn):
                        pass  # The worker proceeds immediately after receipt of the last inputs.
            if op != "score":
                # A partial in-place update cannot be acknowledged on any rank.
                dist.barrier()
            pair.write(f"{seq}/done", {"seq": seq, "updates": updates, "last": last, "version": version})
            if op == "close":
                pair.shutdown()
                return
            seq += 1
    except Exception as exc:
        try:
            pair.abort(seq, exc)
        except (dist.DistError, RuntimeError):
            pass
        raise
