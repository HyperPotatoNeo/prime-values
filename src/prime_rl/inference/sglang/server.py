"""Serve the Proximax rollout and NCCL publication APIs on the native SGLang event loop."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import itertools
import json
import logging
import os
import secrets
import stat
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import orjson
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from prime_rl.configs.inference_backend import BACKEND_CAPABILITIES, SGLANG_MAX_INFERENCE_RANKS, KVCacheOnUpdate
from prime_rl.inference.sglang.protocol import (
    APPLY_LOADER,
    INITIAL_WEIGHT_VERSION,
    INITIALIZE_LOADER,
    GenerateRequest,
    InitBroadcasterRequest,
    ProtocolError,
    UpdateWeightsRequest,
    build_generate_response,
    build_group_config,
    build_native_generate,
    conflict,
    derive_cache_salt,
    invalid,
    unsupported,
)

logger = logging.getLogger(__name__)

REQUIRED_ENV = ("PV_SGL_GROUP_FILE", "PV_SGL_TP", "PV_SGL_MODEL")
# Leave time within the launcher's 50 s for the native watchdog, scheduler exit and ASGI shutdown.
DRAIN_GRACE_S = 20.0

UNSUPPORTED_ROUTES = {
    "/load_lora_adapter": "LoRA adapters are not supported by the SGLang front-end",
    "/unload_lora_adapter": "LoRA adapters are not supported by the SGLang front-end",
    "/v1/completions": "text completions are not implemented; use /inference/v1/generate for token generation and scoring",
    "/v1/chat/completions": "chat completions are not implemented; use /inference/v1/generate",
}


if TYPE_CHECKING:
    from prime_rl.inference.sglang.runtime import NativeRuntime


@dataclass(frozen=True)
class Settings:
    group_file: Path
    tp_size: int
    model: str
    max_model_len: int | None = None
    api_key: str | None = None
    # Wall-clock bound on one retained NCCL transfer, not a gap between bytes.
    update_timeout_s: float = 1800.0
    # Wall-clock bound on opening or closing the native weight-update session. Kept shorter than
    # any transfer so a hung session fails /health well before a transfer would.
    session_timeout_s: float = 60.0
    init_margin_s: float = 60.0
    kv_on_update: KVCacheOnUpdate = BACKEND_CAPABILITIES["sglang"].kv_on_update

    @property
    def flush_on_weight_update(self) -> bool:
        return self.kv_on_update == "retract"

    def __post_init__(self):
        group_file = Path(self.group_file)
        if not group_file.is_absolute() or ".." in group_file.parts:
            raise ValueError("PV_SGL_GROUP_FILE must be an absolute path without parent references")
        if type(self.tp_size) is not int or not 1 <= self.tp_size <= SGLANG_MAX_INFERENCE_RANKS:
            raise ValueError(f"PV_SGL_TP must be an integer between 1 and {SGLANG_MAX_INFERENCE_RANKS}")
        if not isinstance(self.model, str) or not self.model or len(self.model) > 512 or not self.model.isprintable():
            raise ValueError("PV_SGL_MODEL must be a non-empty printable name")
        if self.kv_on_update not in ("keep", "retract"):
            raise ValueError("PV_SGL_KV_ON_UPDATE must be keep or retract")
        if not 0 < self.session_timeout_s < self.update_timeout_s or self.session_timeout_s > self.init_margin_s:
            raise ValueError(
                "session_timeout_s must be positive, shorter than update_timeout_s and no longer than init_margin_s"
            )
        object.__setattr__(self, "group_file", group_file)

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        missing = [name for name in REQUIRED_ENV if not env.get(name)]
        if missing:
            raise ValueError("missing required environment: " + ", ".join(missing))
        try:
            tp_size = int(env["PV_SGL_TP"])
        except ValueError:
            raise ValueError("PV_SGL_TP must be an integer") from None
        return cls(
            group_file=Path(env["PV_SGL_GROUP_FILE"]),
            tp_size=tp_size,
            model=env["PV_SGL_MODEL"],
            max_model_len=int(env["PV_SGL_MAX_MODEL_LEN"]) if env.get("PV_SGL_MAX_MODEL_LEN") else None,
            api_key=env.get("PV_SGL_API_KEY") or None,
            kv_on_update=env.get("PV_SGL_KV_ON_UPDATE", BACKEND_CAPABILITIES["sglang"].kv_on_update),
        )


def write_group_file(path: Path, config: dict) -> None:
    """Atomically replace the private per-replica group file."""
    parent = path.parent
    try:
        info = os.lstat(parent)
        if not stat.S_ISDIR(info.st_mode):
            raise OSError("parent is not a real directory")
        if info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise OSError("parent directory is not private to this replica")
        if os.path.lexists(path) and not stat.S_ISREG(os.lstat(path).st_mode):
            raise OSError("target exists and is not a regular file")
        data = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        temporary = parent / (".%s.%s.tmp" % (path.name, uuid.uuid4().hex))
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(temporary, flags, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise
        directory = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError as error:
        raise ProtocolError(500, "group_file_error", "cannot write PV_SGL_GROUP_FILE: %s" % error) from error


def _clip(text, limit: int = 500) -> str:
    text = text if isinstance(text, str) else repr(text)
    return text if len(text) <= limit else text[:limit] + "..."


def _describe(error: BaseException) -> str:
    detail = str(error)
    return _clip("%s: %s" % (type(error).__name__, detail) if detail else type(error).__name__)


def _consume(task) -> None:
    if not task.cancelled():
        task.exception()


async def _client_gone(request: Request) -> None:
    """Return when the caller's connection closes. The body is already consumed, so the only
    message left on the channel is http.disconnect."""
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


class Controller:
    """Replica state machine. All mutations happen on the event loop thread."""

    def __init__(self, settings: Settings, native: NativeRuntime, *, elastic_context=None):
        self.settings = settings
        self.native = native
        self.elastic = None
        if elastic_context is not None:
            from prime_rl.inference.sglang.elastic import ElasticPolicy

            self.elastic = ElasticPolicy(elastic_context, self)
        self.gate = "running"  # running | paused | unknown
        # A paused or changing gate parks new dispatches. Running and unknown
        # wake waiters so they can dispatch or return a retryable error.
        self._dispatch_decided = asyncio.Event()
        self._dispatch_decided.set()
        self.broadcaster = "uninitialized"  # uninitialized | ready | failed
        self.broadcaster_config = None
        self.first_version_index = 0
        self.active_versions = Counter()
        self.versions = [INITIAL_WEIGHT_VERSION]  # committed labels, in order
        self.step = None
        self.step_dir = None
        self.inflight = None  # (weight_version, weight_dir) of the running update
        self.inflight_task = None
        self.poison = None
        self.failed_step = None
        self._poisoned = asyncio.Event()
        self._lock = asyncio.Lock()
        # Fixed-length and never reused: native aborts match rids by prefix.
        self._rid_prefix = "pv-%s-" % secrets.token_hex(8)
        self._rid_counter = itertools.count()
        self._generations: set[asyncio.Future] = set()
        self._controls: set[asyncio.Task] = set()
        self._drain_timer: asyncio.TimerHandle | None = None
        self._closing = False

    # -- helpers --------------------------------------------------------
    @staticmethod
    def _start(operation, owners):
        task = asyncio.ensure_future(operation)
        owners.add(task)
        task.add_done_callback(owners.discard)
        task.add_done_callback(_consume)
        return task

    async def control(self, operation):
        """Keep an admitted control operation alive if its HTTP caller disconnects."""
        return await asyncio.shield(self._start(operation, self._controls))

    def start_elastic_operation(self, operation):
        # The gate shields these tasks from HTTP cancellation. Track the actual mutation
        # or join (including superseded joins) until it settles before engine teardown.
        self._admit(allow_draining=True)
        return self._start(operation(), self._controls)

    def _admit(self, *, allow_draining: bool = False) -> None:
        if self._closing:
            raise ProtocolError(503, "shutting_down", "replica is shutting down")
        if not allow_draining and not self.native.accepting():
            raise ProtocolError(503, "native_unavailable", "native engine is shutting down")

    def _guard(self, *, allow_draining: bool = False) -> None:
        self._admit(allow_draining=allow_draining)
        if self.poison is not None:
            raise conflict("replica is fail-closed and must be restarted: " + self.poison)
        if self.inflight is not None:
            raise conflict("weight update v%d is in progress" % self.inflight[0])

    def _fail(self, step: int | None, reason: str) -> None:
        logger.error("SGLang replica is now fail-closed: %s", reason)
        self.poison = reason
        self.failed_step = step
        if self.elastic is not None:
            self.elastic.gate.finish_release(False)
            self.elastic.gate.attestation["artifact"] = None
        self._poisoned.set()

    def _update_result(self, step: int, duplicate: bool) -> dict:
        return {"status": "ok", "weight_version": str(step), "duplicate": duplicate, "transfer": "nccl"}

    # -- pause / resume -------------------------------------------------
    async def _control(self, name: str, operation: Callable, target: str) -> None:
        # Resuming can release requests retained before TERM; it admits no new work.
        self._guard(allow_draining=target == "running")
        async with self._lock:
            self._guard(allow_draining=target == "running")
            if self.gate == target:
                return
            self._dispatch_decided.clear()
            try:
                await asyncio.wait_for(operation(), timeout=self.settings.session_timeout_s)
            except (Exception, asyncio.CancelledError) as error:
                self.gate = "unknown"
                if self.elastic is not None:
                    self._fail(None, "native %s outcome is unknown (%s)" % (name, _describe(error)))
                if isinstance(error, asyncio.CancelledError):
                    raise
                raise ProtocolError(502, "native_error", "native %s failed (%s)" % (name, _describe(error))) from error
            else:
                self.gate = target
            finally:
                if self.gate != "paused":
                    self._dispatch_decided.set()

    async def pause(self) -> None:
        await self._control("pause", partial(self.native.pause, kv_on_update=self.settings.kv_on_update), "paused")

    async def resume(self) -> None:
        await self._control("resume", self.native.resume, "running")

    # -- broadcaster ----------------------------------------------------
    async def init_broadcaster(self, request: InitBroadcasterRequest) -> dict:
        config = build_group_config(request, tp_size=self.settings.tp_size)
        self._guard()
        async with self._lock:
            self._guard()
            if self.broadcaster == "ready":
                if config == self.broadcaster_config:
                    return {"status": "ok", "duplicate": True, "weight_version": self.versions[-1]}
                raise conflict("broadcaster is already initialized; changing group membership is not supported")
            if self.broadcaster == "failed":
                raise conflict("broadcaster initialization failed earlier; restart the replica")
            payload = {
                "load_format": INITIALIZE_LOADER,
                "flush_cache": False,
                "abort_all_requests": False,
            }
            write_group_file(self.settings.group_file, config)
            self.broadcaster = "failed"
            try:
                success, message = await self.native.weight_session(
                    payload,
                    transfer_timeout=request.timeout + self.settings.init_margin_s,
                    session_timeout=self.settings.session_timeout_s,
                )
            except asyncio.CancelledError:
                self._fail(None, "receiver initialization was interrupted")
                raise
            except Exception as error:
                self._fail(None, "receiver initialization outcome unknown (%s)" % _describe(error))
                raise ProtocolError(502, "native_ambiguous", self.poison) from error
            if success is not True:
                raise ProtocolError(502, "init_failed", "receiver initialize failed: %s" % _clip(message))
            self.broadcaster = "ready"
            self.broadcaster_config = config
            return {"status": "ok", "duplicate": False, "weight_version": self.versions[-1]}

    # -- weight update --------------------------------------------------
    async def update_weights(self, request: UpdateWeightsRequest) -> dict:
        # No await between these checks and task creation: this is the single-flight gate.
        key = (request.weight_version, request.weight_dir)
        self._admit()
        if self.poison is not None:
            raise conflict("replica is fail-closed and must be restarted: " + self.poison)
        if self.inflight is not None:
            if self.inflight != key:
                raise conflict("a different weight update (v%d) is already in flight" % self.inflight[0])
            task = self.inflight_task
        elif self.step is not None and request.weight_version <= self.step:
            if request.weight_version < self.step:
                raise conflict("stale weight_version %d; replica is at %d" % (request.weight_version, self.step))
            if request.weight_dir != self.step_dir:
                raise conflict("weight_version %d was already applied with a different weight_dir" % self.step)
            return self._update_result(self.step, duplicate=True)
        else:
            if self.broadcaster != "ready":
                raise conflict("broadcaster is not initialized; call /init_broadcaster first")
            if self.gate != "paused":
                raise conflict("replica must be paused before a weight update")
            self.inflight = key
            task = self._start(self._run_update(request), self._controls)
            self.inflight_task = task
        return await asyncio.shield(task)

    async def _run_update(self, request: UpdateWeightsRequest) -> dict:
        step = request.weight_version
        try:
            async with self._lock:
                self._admit()
                if self.broadcaster != "ready" or self.gate != "paused":
                    raise conflict("replica left the paused, initialized state before the update started")
                # Live NCCL only: weight_dir is never opened, even if it is a ready directory.
                payload = {
                    "load_format": APPLY_LOADER,
                    "flush_cache": self.settings.flush_on_weight_update,
                    "abort_all_requests": False,
                    "weight_version": str(step),
                }
                try:
                    success, message = await self.native.weight_session(
                        payload,
                        transfer_timeout=self.settings.update_timeout_s,
                        session_timeout=self.settings.session_timeout_s,
                    )
                except asyncio.CancelledError:
                    self._fail(step, "weight update v%d was interrupted" % step)
                    raise
                except Exception as error:
                    self._fail(step, "outcome of weight update v%d is unknown (%s)" % (step, _describe(error)))
                    raise ProtocolError(502, "update_ambiguous", self.poison) from error
                if success is True:
                    self.step = step
                    self.step_dir = request.weight_dir
                    self.versions.append(str(step))
                    self.retire_versions()
                    return self._update_result(step, duplicate=False)
                self._fail(
                    step, "native engine reported a failed or partial update to v%d: %s" % (step, _clip(message))
                )
                raise ProtocolError(502, "update_failed", self.poison)
        finally:
            self.inflight = None

    # -- generation -----------------------------------------------------
    def _unavailable(self) -> ProtocolError:
        return ProtocolError(503, "replica_failed", "replica is fail-closed and must be restarted: %s" % self.poison)

    def retire_versions(self) -> None:
        end = self.first_version_index + len(self.versions) - 1
        keep = min(self.active_versions, default=end)
        if keep > self.first_version_index:
            del self.versions[: keep - self.first_version_index]
            self.first_version_index = keep

    async def generate(self, request: GenerateRequest, client_gone=None) -> dict:
        watchers = {asyncio.ensure_future(self._poisoned.wait())}
        if client_gone is not None:
            watchers.add(asyncio.ensure_future(client_gone()))
        for watcher in watchers:
            watcher.add_done_callback(_consume)
        try:
            admitted, response = await self._wait_generation(self._generate(request), watchers)
            # The owner may revoke release while a finished request wakes or a sampler
            # head is encoded off-thread. Check on the returning task, without resampling.
            if self.elastic is not None and not self.elastic.gate.routable.is_set():
                if request.sampling_params.prompt_logprobs is not None:
                    raise ProtocolError(503, "policy_updating", "retry prompt scoring after the policy update")
                await self._wait_for_release(self.elastic.gate, watchers)
            if request.sampling_params.prompt_logprobs is not None:
                self._guard_score(admitted)
            return response
        finally:
            for watcher in watchers:
                watcher.cancel()

    async def _wait_generation(self, operation, watchers):
        call = self._start(operation, self._generations)
        try:
            await asyncio.wait({call, *watchers}, return_when=asyncio.FIRST_COMPLETED)
            if self.poison is not None:
                raise self._unavailable()
            if self._closing or call.cancelled():
                raise ProtocolError(503, "shutting_down", "replica is shutting down")
            if not call.done():
                raise ProtocolError(499, "client_closed_request", "client disconnected; the native request was aborted")
            return call.result()
        finally:
            if not call.done():
                call.cancel()

    async def _wait_for_release(self, gate, watchers=None) -> None:
        # A second pause can open another publication before an awakened request runs.
        timeout = self.settings.update_timeout_s + 2 * self.settings.session_timeout_s
        try:
            async with asyncio.timeout(timeout):
                while not gate.routable.is_set():
                    release = gate.pending_release
                    if release is not None:
                        wait = asyncio.shield(release)
                        released = await wait if watchers is None else await self._wait_generation(wait, watchers)
                        if released:
                            continue
                    raise ProtocolError(503, "policy_unavailable", "publication failed to release an attested policy")
        except TimeoutError as error:
            raise ProtocolError(503, "policy_unavailable", "timed out waiting for an attested policy") from error

    async def _generate(self, request: GenerateRequest) -> tuple[int, dict]:
        if self.poison is not None:
            raise self._unavailable()
        self._admit()
        if self.elastic is not None:
            gate = self.elastic.gate
            if not gate.routable.is_set():
                if not gate.has_released or request.sampling_params.prompt_logprobs is not None:
                    raise ProtocolError(503, "policy_unavailable", "the allocation has not released an attested policy")
                # Wait before selecting the cache namespace and the first admissible version.
                await self._wait_for_release(gate)
                self._admit()
                if self.poison is not None:
                    raise self._unavailable()
        admitted = self.first_version_index + len(self.versions) - 1
        self.active_versions[admitted] += 1
        try:
            return admitted, await self.generate_at(request, admitted)
        finally:
            self.active_versions[admitted] -= 1
            if self.active_versions[admitted] == 0:
                del self.active_versions[admitted]
            self.retire_versions()

    async def _dispatch_generation(self, payload, *, admitted: int, cache_salt: str | None):
        # A fixed worker accepts requests during pause. Bind their prefix namespace
        # to the policy that first dispatches them, including after several swaps.
        while not self._dispatch_decided.is_set():
            await self._dispatch_decided.wait()
        if self.gate != "running":
            raise ProtocolError(503, "policy_unavailable", "native pause state is unknown")
        if self.elastic is not None and not self.elastic.gate.routable.is_set():
            raise ProtocolError(503, "policy_unavailable", "the allocation has not released an attested policy")
        dispatched = self.first_version_index + len(self.versions) - 1
        if dispatched != admitted:
            payload["cache_salt"] = derive_cache_salt(self.versions[-1], cache_salt)
        return dispatched, await self.native.generate(payload)

    def _guard_score(self, admitted: int) -> None:
        # Native action spans cover decode. Return prompt scores only if one
        # committed policy owned the entire request. The scorer retries 503s.
        if (
            not self._dispatch_decided.is_set()
            or self.gate != "running"
            or self.inflight is not None
            or admitted != self.first_version_index + len(self.versions) - 1
        ):
            raise ProtocolError(503, "policy_updating", "retry prompt scoring after the policy update")

    async def generate_at(self, request: GenerateRequest, admitted: int) -> dict:
        rid = "%s%016x" % (self._rid_prefix, next(self._rid_counter))
        payload = build_native_generate(
            request,
            served_model=self.settings.model,
            rid=rid,
            weight_version=self.versions[admitted - self.first_version_index],
        )
        vocab_size = self.native.vocab_size
        if max(request.token_ids) >= vocab_size:
            raise invalid("prompt token id is outside the model vocabulary")
        if request.sampling_params.sampler_head_width > vocab_size:
            raise invalid("score_centering_top_k exceeds the model vocabulary")
        if request.sampling_params.prompt_logprobs is not None:
            self._guard_score(admitted)
        try:
            dispatched, body = await self._dispatch_generation(
                payload, admitted=admitted, cache_salt=request.cache_salt
            )
        except Exception as error:
            if isinstance(error, ValueError):
                raise ProtocolError(400, "native_rejected", _clip(str(error) or type(error).__name__)) from error
            if isinstance(error, ProtocolError):
                raise error
            if isinstance(error, HTTPException):
                message = _clip(str(error.detail))
                if error.status_code in (400, 413, 422):
                    raise ProtocolError(400, "native_rejected", message) from error
                if error.status_code in (429, 503):
                    raise ProtocolError(503, "native_unavailable", message) from error
            logger.error("SGLang generation %s failed", rid, exc_info=error)
            raise ProtocolError(502, "native_error", "native generation failed") from error
        if request.sampling_params.prompt_logprobs is not None:
            self._guard_score(admitted)
        response_args = dict(
            request_id=request.request_id or rid,
            model=self.settings.model,
            created=int(time.time()),
            rid=rid,
            token_ids=request.token_ids,
            params=request.sampling_params,
            return_token_ids=request.return_token_ids,
            vocab_size=vocab_size,
            known_versions=tuple(self.versions),
            admitted_index=dispatched - self.first_version_index,
        )
        if request.sampling_params.sampler_head_width:
            # Large per-action heads would otherwise block admissions on the HTTP event loop.
            return await asyncio.to_thread(build_generate_response, body, **response_args)
        return build_generate_response(body, **response_args)

    def engine_state_changed(self) -> None:
        if self._drain_timer is None and not self._closing and not self.native.accepting():
            loop = asyncio.get_running_loop()
            self._drain_timer = loop.call_later(DRAIN_GRACE_S, self._abort_generations)

    def _abort_generations(self) -> None:
        for call in self._generations:
            call.cancel()
        self.native.finish_request_drain(self._rid_prefix)

    async def shutdown(self) -> None:
        """Settle native work before releasing the engine and its schedulers."""
        self._closing = True
        if self._drain_timer is not None:
            self._drain_timer.cancel()
        calls = self._controls | self._generations
        for call in calls:
            call.cancel()
        if calls:
            await asyncio.wait(calls)

    # -- introspection --------------------------------------------------
    def weight_info(self) -> dict:
        if self.poison is not None:
            state = "failed"
        elif self.inflight is not None:
            state = "updating"
        else:
            state = self.gate
        result = {
            "weight_version": None if self.poison is not None else self.versions[-1],
            "last_committed_weight_version": self.versions[-1],
            "idempotent_weight_updates": True,
            "engine": "sglang",
            "capabilities": {**asdict(BACKEND_CAPABILITIES["sglang"]), "kv_on_update": self.settings.kv_on_update},
            "transfer": "nccl",
            "model": self.settings.model,
            "tp_size": self.settings.tp_size,
            "state": state,
            "paused": self.gate == "paused",
            "broadcaster": self.broadcaster,
            "update_in_flight": self.inflight[0] if self.inflight is not None else None,
            "failed_weight_version": self.failed_step,
            "error": self.poison,
        }

        if self.elastic is not None:
            result["elastic_execution"] = self.elastic.gate.attestation
            if self.elastic.gate.transfer_protocol is not None:
                result["transfer_protocol"] = self.elastic.gate.transfer_protocol
            result["transfer"] = "nccl" if self.elastic.gate.transfer_protocol else "filesystem"
            if self.elastic.gate.attestation["artifact"] is None:
                result["weight_version"] = None
        return result

    async def health(self) -> tuple:
        if self.poison is not None:
            return False, {"status": "failed", "error": self.poison}
        if self._closing or not self.native.accepting():
            return False, {"status": "native_unhealthy"}
        if self.inflight is not None or self.gate == "paused":
            return True, {"status": "paused"}
        if self.gate == "unknown" or not await self.native.probe():
            return False, {"status": "native_unhealthy"}
        return True, {"status": "ok"}


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": code, "code": status_code}}, status_code=status_code)


def _unsupported_route(reason: str):
    async def handler():
        raise ProtocolError(501, "unsupported", reason)

    return handler


def create_app(settings: Settings, *, native: NativeRuntime, elastic_context=None) -> FastAPI:
    controller = Controller(settings, native, elastic_context=elastic_context)
    started = int(time.time())

    @contextlib.asynccontextmanager
    async def lifespan(app):
        native.start(controller.engine_state_changed)
        yield
        await controller.shutdown()

    async def authorize(request: Request):
        if settings.api_key is None or request.url.path == "/health":
            return
        supplied = request.headers.get("authorization", "")
        expected = "Bearer " + settings.api_key
        if not hmac.compare_digest(supplied.encode(), expected.encode()):
            raise ProtocolError(401, "unauthorized", "missing or invalid API key")

    app = FastAPI(
        title="Proximax SGLang front-end",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
        dependencies=[Depends(authorize)],
    )
    app.state.controller = controller

    @app.exception_handler(ProtocolError)
    async def protocol_error(request: Request, error: ProtocolError):
        response = _error_response(error.status_code, error.code, error.message)
        if error.code == "replica_failed":
            # Retrying an ambiguous partial weight update on the same process cannot repair it.
            response.headers["x-should-retry"] = "false"
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        details = error.errors()
        first = details[0] if details else {}
        location = ".".join(str(part) for part in first.get("loc", ()))
        return _error_response(400, "invalid_request", "%s: %s" % (location, first.get("msg", "invalid request")))

    @app.get("/health")
    async def health():
        healthy, detail = await controller.health()
        return JSONResponse(detail, status_code=200 if healthy else 503)

    @app.get("/metrics")
    async def metrics():
        try:
            from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
            from prometheus_client.multiprocess import MultiProcessCollector

            registry = CollectorRegistry()
            MultiProcessCollector(registry)
            body = generate_latest(registry)
        except (ImportError, ValueError) as error:
            raise ProtocolError(503, "metrics_unavailable", "native metrics are not enabled (%s)" % error) from error
        return Response(body, media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models():
        card = {
            "id": settings.model,
            "object": "model",
            "created": started,
            "owned_by": "proximax",
            "root": settings.model,
            "max_model_len": settings.max_model_len,
            "parent": None,
        }
        return JSONResponse({"object": "list", "data": [card]})

    @app.get("/weight_info")
    async def weight_info():
        return JSONResponse(controller.weight_info())

    @app.post("/elastic_control")
    async def elastic_control(request: Request):
        from prime_rl.utils.elastic_execution.serving import ServingMembershipPending, ServingOwnerSuperseded

        policy = controller.elastic
        if policy is None:
            raise conflict("This engine is not allocation-owned")
        command = await request.json()
        controller._admit(allow_draining=True)
        try:
            if isinstance(command, dict) and command.get("action") == "transfer_join":
                result = await policy.gate.join(command, policy.join)
            else:
                result = await policy.gate.run(command, policy.mutate)
        except (ServingOwnerSuperseded, ServingMembershipPending) as error:
            return JSONResponse({"detail": error.detail}, status_code=409)
        except ValueError as error:
            raise conflict(str(error)) from error
        return JSONResponse({"status": "ok", "elastic_execution": policy.gate.attestation, **(result or {})})

    def fixed_mutation():
        if controller.elastic is not None:
            raise conflict("Allocation-owned policy mutations require /elastic_control")

    @app.post("/init_broadcaster")
    async def init_broadcaster(body: InitBroadcasterRequest):
        fixed_mutation()
        return JSONResponse(await controller.control(controller.init_broadcaster(body)))

    @app.post("/pause")
    async def pause(mode: str = "keep", clear_cache: str = "false"):
        fixed_mutation()
        if mode != "keep":
            raise unsupported("only pause mode=keep is supported")
        if clear_cache.lower() not in ("false", "0"):
            raise unsupported("clear_cache on pause is not supported")
        await controller.control(controller.pause())
        return JSONResponse({"status": "ok", "paused": True})

    @app.post("/resume")
    async def resume():
        fixed_mutation()
        await controller.control(controller.resume())
        return JSONResponse({"status": "ok", "paused": False})

    @app.post("/update_weights")
    async def update_weights(body: UpdateWeightsRequest):
        fixed_mutation()
        return JSONResponse(await controller.update_weights(body))

    @app.post("/inference/v1/generate")
    async def generate(body: GenerateRequest, request: Request):
        if await request.is_disconnected():
            raise ProtocolError(499, "client_closed_request", "client disconnected before admission")
        result = await controller.generate(body, client_gone=lambda: _client_gone(request))
        return Response(orjson.dumps(result), media_type="application/json")

    for path, reason in UNSUPPORTED_ROUTES.items():
        app.add_api_route(path, _unsupported_route(reason), methods=["POST"])

    return app
