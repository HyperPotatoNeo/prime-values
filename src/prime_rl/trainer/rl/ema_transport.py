"""Synchronous EMA on a separately launched torchrun group with identical FSDP layout.

The default groups remain private to each role. A fenced TCPStore carries command
headers, and each corresponding trainer/scorer rank has a two-member NCCL group
(Gloo on CPU) for tensors. An interrupted command invalidates the entire session.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.checkpoint.state_dict import _get_fqns, get_model_state_dict, set_model_state_dict
from torch.distributed.tensor import DTensor

from prime_rl.trainer.rl.ema import check_checkpoint_step, copy_or_average_, freeze_reference, score_reference
from prime_rl.trainer.serving_weights import serving_dtype
from prime_rl.utils.sequence import prepare_packed_sequence_metadata
from prime_rl.utils.vlm import get_language_model

_CHUNK_BYTES = 16 << 20
_TRAINER, _SCORER = 0, 1
_STARTUP = ("initialize", "prepare_restore")
_WEIGHT_TRANSFERS = (*_STARTUP, "update")
_CHECKPOINT_TRANSFERS = ("download", "upload")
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
    head = getattr(model, "lm_head", None)
    return {
        "model": model_type,
        "head": f"{type(head).__module__}.{type(head).__qualname__}",
        "chunk_size": getattr(head, "chunk_size", None),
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
                layout.append((kind, name, shape, local_shape, str(opt_dtype), str(dtype), shard))
                dtypes.append(dtype)
            self.signature, self.fingerprint, self.dtypes = signature, _digest(layout), dtypes
        return self.fingerprint, [
            (local, dtype, kind) for (kind, _, _), local, dtype in zip(members, locals_, self.dtypes, strict=True)
        ]


def _checkpoint_fields(state: Mapping[str, Tensor]):
    fields = [(name, _local(state[name])) for name in sorted(state)]
    return _digest([(name, list(t.shape), str(t.dtype)) for name, t in fields]), [t for _, t in fields]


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
    def __init__(self, side: int, timeout_seconds: int):
        self.side = side
        rank, width = dist.get_rank(), dist.get_world_size()
        endpoint = os.environ["PRIME_RL_EMA_ENDPOINT"]
        host, separator, port = endpoint.rpartition(":")
        session = os.environ["PRIME_RL_EMA_SESSION"]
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
        self.store = dist.PrefixStore(f"ema-v1/{_digest(session)}/{rank}", root)
        nonce = uuid.uuid4().hex.encode()
        if self.store.compare_set(f"owner/{side}", b"", nonce) != nonce:
            raise RuntimeError("Another process already owns this EMA session and rank")
        self.device = (
            torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        )
        capability = list(torch.cuda.get_device_capability(self.device)) if self.device.type == "cuda" else None
        identity = [3, rank, width, self.device.type, capability, _CHUNK_BYTES]
        self.write(f"hello/{side}", identity)
        if self.read(f"hello/{1 - side}") != identity:
            raise ValueError("Trainer and dedicated EMA rank layouts, device capabilities or wire versions differ")
        tensors = dist.PrefixStore("tensors", self.store)
        if self.device.type == "cuda":
            options = dist.ProcessGroupNCCL.Options()
            options._timeout = timeout
            self.group = dist.ProcessGroupNCCL(tensors, side, 2, options)
        else:
            self.group = dist.ProcessGroupGloo(tensors, side, 2, timeout)

    def write(self, key, value):
        self.store.set(key, json.dumps(value, allow_nan=False))

    def read(self, key):
        data = self.store.get(key)
        self.store.delete_key(key)
        value = json.loads(data)
        if isinstance(value, dict) and "error" in value:
            raise RuntimeError(f"Dedicated EMA peer failed: {value['error']}")
        return value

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
                self.store.check([key])

    @torch.no_grad()
    def transfer(self, fields, *, source):
        """Coalesce small tensors; split large or noncontiguous shards without materializing them."""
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
                    self._transfer_bucket(bucket, scratch[:size], source)
                    bucket, offset = [], 0
                bucket.append((view, dtype, decay, offset, length))
                size = offset + length
        if bucket:
            if scratch is None:
                scratch = torch.empty(size, dtype=torch.uint8, device=self.device)
            self._transfer_bucket(bucket, scratch[:size], source)
            if self.device.type == "cuda":
                # All bucket reuse and averaging is ordered on this stream. Fence
                # once before the acknowledgment, including the last device write.
                torch.cuda.current_stream(self.device).synchronize()

    def _transfer_bucket(self, fields, wire, source):
        if self.side == source:
            # Mixed wire dtypes introduce alignment padding between some leaves.
            wire.zero_()
            for tensor, dtype, _, offset, length in fields:
                wire.narrow(0, offset, length).view(dtype).view_as(tensor).copy_(tensor, non_blocking=True)
        self.group.broadcast(wire, source).wait()
        if self.side != source:
            for tensor, dtype, decay, offset, length in fields:
                published = wire.narrow(0, offset, length).view(dtype).view_as(tensor)
                copy_or_average_(tensor, published, decay)


def _plain_fields(tensors):
    return ((tensor, tensor.dtype, 0.0) for tensor in tensors if tensor is not None)


def _policy_payload(fields, op, decay):
    # A restoring trainer can have uninitialized parameters and persistent
    # buffers. DCP supplies both; only the nonpersistent buffers are needed.
    for tensor, dtype, kind in fields:
        if op != "prepare_restore" or kind == "nonpersistent_buffer":
            yield tensor, dtype, decay if kind == "parameter" and op == "update" else 0.0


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

    def __init__(self, policy, decay: float, *, timeout_seconds: int, restoring_from_checkpoint=False):
        self.decay = decay
        self.updates, self.last_publication = 0, -1
        self.reference_version = 0
        self._pair = _Pair(_TRAINER, timeout_seconds)
        self._weights = _WeightLayout()
        self._seq = 0
        self._usable = True
        self._restore_pending = False
        self._pair.write("setup", {"decay": decay, "scoring": _scoring_implementation(policy)})
        self._push_weights(policy, "prepare_restore" if restoring_from_checkpoint else "initialize", 0)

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
        if op not in ("upload", "close"):
            self._require_loaded()
        self._seq += 1
        seq = self._seq
        version = self.reference_version
        try:
            self._pair.write(f"{seq}/command", {"seq": seq, "op": op, "version": version, **details})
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
            if op not in ("score", "download"):
                # The workers have all applied the mutation. Fence the trainer
                # too: a lost ACK must not let a peer publish a later checkpoint.
                dist.barrier()
            self.updates, self.last_publication = expected_updates, expected_last
            self.reference_version = next_version
            if op == "prepare_restore":
                self._restore_pending = True
            elif op == "upload":
                self._restore_pending = False
        except BaseException:
            self._usable = False
            raise

    def _push_weights(self, policy, op, step):
        layout, fields = self._weights.fields(policy)
        with self._command(op, layout=layout, step=step):
            self._pair.transfer(_policy_payload(fields, op, self.decay), source=_TRAINER)

    def update(self, policy, step: int):
        if type(step) is not int or step != self.reference_version + 1:
            raise ValueError("Dedicated EMA requires the next consecutive optimizer step")
        self._push_weights(policy, "update", step)

    def score(self, input_ids, position_ids, *, labels, temperature, packing_metadata, expected_version):
        if type(expected_version) is not int or expected_version != self.reference_version:
            raise ValueError("Requested a stale dedicated EMA reference")
        shape = list(input_ids.shape)
        indices = [input_ids, position_ids, labels]
        if len(shape) != 2 or any(t.shape != input_ids.shape or t.dtype != torch.long for t in indices):
            raise ValueError("Dedicated EMA expects matching int64 token, position and label rows")
        if temperature.shape != input_ids.shape or str(temperature.dtype) not in _SCORE_DTYPES:
            raise ValueError("Dedicated EMA temperatures must match the requested rows")
        details = dict(
            shape=shape,
            temperature=str(temperature.dtype),
            lengths=list(packing_metadata.lengths) if packing_metadata is not None else None,
        )
        with self._command("score", **details) as seq:
            self._pair.transfer(_plain_fields([*indices, temperature]), source=_TRAINER)
            result = self._pair.read(f"{seq}/result")
            if result["shape"] != shape or result["dtype"] not in _SCORE_DTYPES:
                raise ValueError("Dedicated EMA returned incompatible token scores")
            scores = torch.empty(shape, dtype=_SCORE_DTYPES[result["dtype"]], device=input_ids.device)
            self._pair.transfer(_plain_fields([scores]), source=_SCORER)
        return scores

    def download_state(self, state: Mapping[str, Tensor]):
        layout, fields = _checkpoint_fields(state)
        with self._command("download", layout=layout):
            self._pair.transfer(_plain_fields(fields), source=_SCORER)
        return self.updates, self.last_publication, self.decay

    def upload_state(self, state: Mapping[str, Tensor], *, updates, last_publication, decay):
        _check_version(updates, last_publication, decay, self.decay)
        layout, fields = _checkpoint_fields(state)
        with self._command("upload", layout=layout, updates=updates, last=last_publication, decay=decay):
            self._pair.transfer(_plain_fields(fields), source=_TRAINER)

    def close(self):
        # The trainer fence keeps its rank-zero store alive until all close ACKs arrive.
        with self._command("close"):
            pass
        self._usable = False
        self._pair.group.shutdown()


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
    ids, positions, labels = [torch.empty(shape, dtype=torch.long, device=pair.device) for _ in range(3)]
    temperature = torch.empty(shape, dtype=_SCORE_DTYPES[command["temperature"]], device=pair.device)
    lengths = command["lengths"]
    packing = None
    if lengths is not None:
        packing = prepare_packed_sequence_metadata(lengths, total_tokens=shape[1], device=pair.device)
        packing.validate_shape(*shape, pair.device)
    return (ids, positions, labels, temperature), packing


@torch.no_grad()
def serve_ema(reference_factory, *, decay: float, timeout_seconds: int, score_fn=score_reference):
    """Run one scorer session using the same trainer config as the policy."""
    pair = _Pair(_SCORER, timeout_seconds)
    seq = 1
    try:
        setup = pair.read("setup")
        if setup["decay"] != decay:
            raise ValueError("Trainer and scorer EMA settings disagree")
        model = reference_factory()
        scoring = _scoring_implementation(model)
        if scoring != setup["scoring"]:
            raise ValueError(
                f"Trainer and dedicated EMA scoring implementations differ: trainer={setup['scoring']}, scorer={scoring}"
            )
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
                layout, fields = _checkpoint_fields(state)
            elif op == "bind_checkpoint":
                if not restored:
                    raise ValueError("Only a restored EMA can bind a historical checkpoint step")
                check_checkpoint_step(command["step"], last)
            elif op == "score":
                tensors, packing = _score_inputs(pair, command)
            if op in (*_WEIGHT_TRANSFERS, *_CHECKPOINT_TRANSFERS) and layout != command["layout"]:
                raise ValueError("Dedicated EMA tensor names, dtypes, shapes or shard layouts differ")

            pair.write(f"{seq}/ready", {"seq": seq, "version": version})
            if op in _WEIGHT_TRANSFERS:
                pair.transfer(_policy_payload(fields, op, decay), source=_TRAINER)
                del fields
                restore_pending = op == "prepare_restore"
                if op == "update":
                    updates += 1
                    version = last = command["step"]
                    restored = False
            elif op in _CHECKPOINT_TRANSFERS:
                pair.transfer(_plain_fields(fields), source=_TRAINER if op == "upload" else _SCORER)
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
                pair.transfer(_plain_fields(tensors), source=_TRAINER)
                ids, positions, labels, temperature = tensors
                scores = score_fn(
                    model,
                    ids,
                    positions,
                    labels=labels,
                    temperature=temperature,
                    packing_metadata=packing,
                )
                if scores.shape != ids.shape or str(scores.dtype) not in _SCORE_DTYPES:
                    raise ValueError("Reference model did not produce the requested token-aligned scores")
                pair.write(f"{seq}/result", {"shape": list(scores.shape), "dtype": str(scores.dtype)})
                pair.transfer(_plain_fields([scores]), source=_SCORER)
                del scores, ids, positions, labels, temperature, tensors, packing
            if op != "score":
                # A partial in-place update cannot be acknowledged on any rank.
                dist.barrier()
            pair.write(f"{seq}/done", {"seq": seq, "updates": updates, "last": last, "version": version})
            if op == "close":
                pair.group.shutdown()
                return
            seq += 1
    except Exception as exc:
        # A peer may be waiting at any of these control points. A broken bulk
        # collective is independently bounded by its process-group timeout.
        for stage in ("ready", "result", "done"):
            pair.write(f"{seq}/{stage}", {"error": str(exc)})
        raise
