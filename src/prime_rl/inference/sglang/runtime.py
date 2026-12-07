"""Pinned SGLang 0.5.23 Engine running inside the Proximax rollout worker.

The engine's tokenizer manager, the public API and every call below share one
process and one event loop. Schedulers and the detokenizer stay native
subprocesses owned by the Engine.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from prime_rl.configs.inference_backend import KVCacheOnUpdate
    from prime_rl.inference.sglang.server import Settings

logger = logging.getLogger(__name__)

GRACEFUL_SHUTDOWN_S = 5
# Bound and poll period of upstream health_generate (SGLANG_HEALTH_CHECK_TIMEOUT defaults to 20).
PROBE_TIMEOUT_S = 20.0
PROBE_POLL_S = 1.0
# Optional inherited write end of a launcher pipe: b"1" once the Engine is built, else EOF.
READY_FD_ENV = "PV_SGL_READY_FD"
# mamba_full_memory_ratio measured on full H200s at a 262144-token context with 64 running requests,
# keyed by a Qwen3.5 checkpoint's text hidden size and layer count and the TP size.
PROOF_RATIOS = {(2560, 32, 1): 0.10, (5120, 64, 2): 0.18}


def _consume(task: asyncio.Future) -> None:
    if not task.cancelled():
        task.exception()


class NativeRuntime:
    """Calls into one Engine. Every method runs on the event loop that owns the engine."""

    def __init__(self, engine: Any, tp_size: int, *, probe_timeout: float = PROBE_TIMEOUT_S, managed: bool = False):
        self._engine = engine
        self._manager = engine.tokenizer_manager
        self._tp_size = tp_size
        self._managed = managed
        self._probe_timeout = probe_timeout
        self._probe: asyncio.Task | None = None
        self._engine_stopped = False
        self._rpc = None
        self._activating = False

    def engine_stopped(self) -> None:
        """The native stop hook runs after schedulers and their reply loop have stopped."""
        self._engine_stopped = True

    def start(self, on_state_changed: Callable[[], None]) -> None:
        """Start the native receive loop, which also takes SIGTERM over from the ASGI server.
        Call it from the app lifespan, after the server has installed its own handlers."""
        self._manager.set_engine_state_changed_callback(on_state_changed)
        self._manager.auto_create_handle_loop()

    async def stop(self) -> None:
        """Settle the shared health check before releasing the native engine."""
        if self._probe is not None:
            self._probe.cancel()
            await asyncio.wait({self._probe})

    @property
    def vocab_size(self) -> int:
        return self._manager.model_config.vocab_size

    async def generate(self, payload: dict) -> dict:
        return await self._engine.async_generate(**payload)

    async def pause(self, *, kv_on_update: KVCacheOnUpdate) -> None:
        from sglang.srt.managers.io_struct import PauseGenerationReqInput

        mode = "in_place" if kv_on_update == "keep" else "retract"
        await self._manager.pause_generation(PauseGenerationReqInput(mode=mode))

    async def resume(self) -> None:
        from sglang.srt.managers.io_struct import ContinueGenerationReqInput

        await self._manager.continue_generation(ContinueGenerationReqInput())

    async def activate_epoch(self, number: int) -> tuple[bool, str]:
        """Use Engine.collective_rpc's private wire on the engine's own event loop."""
        import zmq.asyncio

        from prime_rl.inference.sglang.elastic import ACTIVATE_RPC
        from prime_rl.inference.sglang.scheduler import certificate
        from sglang.srt.managers.io_struct import RpcReqInput, RpcReqOutput, async_sock_recv, async_sock_send

        # The controller serializes RPCs. The async view shares the engine's socket and
        # never moves it to another thread. A missing reply retires the entire engine.
        if self._rpc is None:
            self._rpc = zmq.asyncio.Socket.shadow(self._engine.send_to_rpc)
        rid = uuid4().hex
        self._activating = True
        try:
            await async_sock_send(self._rpc, RpcReqInput(rid=rid, method=ACTIVATE_RPC, parameters={"number": number}))
            reply = await async_sock_recv(self._rpc)
        finally:
            self._activating = False
        if not isinstance(reply, RpcReqOutput) or not reply.message.endswith(certificate(rid)):
            raise RuntimeError("SGLang bootstrap reply lacks the TP certificate for this operation")
        return reply.success, reply.message

    def accepting(self) -> bool:
        return not self._manager.gracefully_exit

    def finish_request_drain(self, rid_prefix: str) -> None:
        """Let the native SIGTERM watchdog stop the scheduler after the rollout grace expires."""
        manager = self._manager
        if not manager.gracefully_exit or self._engine_stopped:
            return
        # An in-place paused decode only acknowledges abort on its next forward.
        # All facade callers are now cancelled. Retire their tokenizer records so
        # the watchdog can send ShutdownReq even if the policy can never resume.
        for rid, state in list(manager.rid_to_state.items()):
            if rid.startswith(rid_prefix):
                try:
                    if state.dispatched:
                        manager.abort_request(rid)
                except Exception:
                    logger.exception("Failed to abort %s during terminal drain", rid)
                manager.rid_to_state.pop(rid, None)

    async def probe(self) -> bool:
        """Share one native health check across concurrent callers."""
        if not self.accepting() or self._manager.is_pause or self._activating:
            return self.accepting()
        if self._probe is None or self._probe.done():
            self._probe = asyncio.create_task(self._probe_scheduler())
            self._probe.add_done_callback(_consume)
        probe = self._probe
        await asyncio.wait({probe})  # A disconnected health client does not cancel another client's check.
        return not probe.cancelled() and probe.result()

    async def _probe_scheduler(self) -> bool:
        from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX

        manager = self._manager
        rid = f"{HEALTH_CHECK_RID_PREFIX}_{uuid4().hex}"
        observed = manager.last_receive_tstamp
        request = asyncio.create_task(self._one_token(rid))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._probe_timeout
        try:
            while not request.done() and manager.last_receive_tstamp == observed:
                if manager.is_pause or self._activating:
                    return self.accepting()
                remaining = deadline - loop.time()
                if remaining <= 0:
                    logger.error("SGLang scheduler health probe timed out after %ss", self._probe_timeout)
                    return False
                await asyncio.wait({request}, timeout=min(PROBE_POLL_S, remaining))
            answered = request.done() and not request.cancelled() and request.exception() is None
            return self.accepting() and (answered or manager.last_receive_tstamp != observed)
        finally:
            request.cancel()
            try:
                await asyncio.gather(request, return_exceptions=True)
            finally:
                # A busy scheduler sends HealthCheckOutput without a per-rid result. Release
                # our record even if terminal teardown cancels this settlement a second time.
                manager.rid_to_state.pop(rid, None)

    async def _one_token(self, rid: str) -> None:
        from sglang.srt.managers.io_struct import GenerateReqInput

        request = GenerateReqInput(
            input_ids=[0],
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            rid=rid,
            log_metrics=False,
        )
        stream = self._manager.generate_request(request, None)
        try:
            await stream.__anext__()
        finally:
            await stream.aclose()  # finalize now; a suspended generator would hold the update reader lock

    async def label_weights(self, version: str) -> None:
        from sglang.srt.managers.io_struct import UpdateWeightVersionReqInput

        request = UpdateWeightVersionReqInput(rid=uuid4().hex, new_version=version, abort_all_requests=False)
        await self._manager.update_weight_version(request)
        if self._managed:
            from prime_rl.inference.sglang.scheduler import label_receipt

            path = label_receipt()
            if not path.is_file() or path.read_text() != request.rid:
                raise RuntimeError("SGLang label reply lacks the TP certificate for this operation")

    def _check_weight_reply(self, request, reply):
        from prime_rl.inference.sglang.scheduler import certificate

        message, receipt, tail = reply[1].rpartition(certificate(request.rid))
        version = getattr(request, "weight_version", None)
        # After the schedulers vote, the pinned tokenizer manager can append its
        # own acknowledgement of the same version to a successful tensor or disk load.
        version_message = f" Weight version updated to {version}." if reply[0] is True and version is not None else ""
        if not receipt or tail not in ("", version_message):
            raise RuntimeError("SGLang weight reply lacks the TP certificate for this operation")
        return (reply[0], message.rstrip() + tail, *reply[2:])

    async def load_weights(self, path: str, version: str, *, flush_cache: bool) -> None:
        from sglang.srt.managers.io_struct import UpdateWeightFromDiskReqInput

        request = UpdateWeightFromDiskReqInput(
            rid=uuid4().hex,
            model_path=path,
            load_format="auto",
            weight_version=version,
            keep_pause=True,
            abort_all_requests=False,
            flush_cache=flush_cache,
        )
        success, message, _ = self._check_weight_reply(request, await self._manager.update_weights_from_disk(request))
        if success is not True:
            raise RuntimeError(f"SGLang rejected the policy checkpoint: {message}")

    async def weight_session(
        self, payload: dict, *, transfer_timeout: float, session_timeout: float
    ) -> tuple[bool, str]:
        # Pinned SGLang opens a scheduler weight-update session on every TP worker.
        # A version is committed only after all workers close that session.
        from sglang.srt.managers.io_struct import (
            BeginWeightUpdateReqInput,
            EndWeightUpdateReqInput,
            UpdateWeightsFromTensorReqInput,
        )
        from sglang.srt.utils import MultiprocessingSerializer

        # One empty payload per TP rank, as Engine.update_weights_from_tensor builds them.
        update = UpdateWeightsFromTensorReqInput(
            rid=uuid4().hex,
            serialized_named_tensors=[MultiprocessingSerializer.serialize([]) for _ in range(self._tp_size)],
            **payload,
        )
        manager = self._manager
        begin = BeginWeightUpdateReqInput(rid=uuid4().hex)
        opened, message = self._check_weight_reply(
            begin, await asyncio.wait_for(manager.begin_weight_update(begin), session_timeout)
        )
        if not opened:
            return False, message
        try:
            result = self._check_weight_reply(
                update, await asyncio.wait_for(manager.update_weights_from_tensor(update), transfer_timeout)
            )
        finally:
            if not self._engine_stopped:
                end = EndWeightUpdateReqInput(rid=uuid4().hex)
                closed, message = self._check_weight_reply(
                    end, await asyncio.wait_for(manager.end_weight_update(end), session_timeout)
                )
                if not closed:
                    raise RuntimeError(f"Weight-update session did not close: {message}")
        if self._engine_stopped:
            raise RuntimeError("Native engine stopped before the weight-update session closed")
        return result


def proof_ratio(fields: dict) -> float | None:
    """Return the measured recurrent-state to KV cache ratio for a qualified H200 replica."""
    if (
        "mamba_full_memory_ratio" in fields
        or fields.get("context_length") != 262144
        or fields["max_running_requests"] > 64
        or fields["tp_size"] not in (1, 2)
        # The engine rewrites remote and object-storage paths before it reads their config.
        or "://" in fields["model_path"]
        or os.getenv("SGLANG_USE_MODELSCOPE", "").lower() in {"1", "true", "yes", "y"}
    ):
        return None
    from sglang.srt.utils.hf_transformers_utils import get_config

    # The pinned ModelConfig makes this exact cached call for these fields, so the engine reuses
    # this load for local paths and cold or warm Hub IDs. The shared object is only read.
    config = get_config(
        fields["model_path"],
        trust_remote_code=False,
        revision=None,
        model_override_args={},
        model_config_parser="auto",
    )
    text = getattr(config, "text_config", None)
    if (
        getattr(config, "architectures", None) != ["Qwen3_5ForConditionalGeneration"]
        or getattr(text, "model_type", None) != "qwen3_5_text"
    ):
        return None
    ratio = PROOF_RATIOS.get((text.hidden_size, text.num_hidden_layers, fields["tp_size"]))
    return ratio if ratio is not None and on_full_h200s() else None


def on_full_h200s() -> bool:
    """Check for whole H200s without allocating a CUDA context in the engine parent."""
    try:
        listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    lines = listing.splitlines()
    return bool(lines) and all(re.fullmatch(r"GPU \d+: NVIDIA H200 \(UUID: GPU-[\w-]+\)", line) for line in lines)


def open_engine(factory: Any, config: dict, ready_fd: int | None) -> Any:
    """Construct the engine, then report it once on the launcher's readiness fd and close it.

    The fd is made non-inheritable first so engine subprocesses never hold it open, and it is
    closed without a byte if construction fails.
    """
    if ready_fd is None:
        return factory(**config)
    with os.fdopen(ready_fd, "wb", buffering=0) as ready:
        os.set_inheritable(ready_fd, False)
        engine = factory(**config)
        try:
            ready.write(b"1")
        except OSError:
            engine.shutdown()
            raise
    return engine


def policy_engine_type(*, managed: bool = False):
    # Importing the engine installs the uvloop policy that asyncio.run uses below.
    from sglang.srt.entrypoints.engine import Engine

    if managed:
        from prime_rl.inference.sglang.scheduler import run_scheduler_process as start_scheduler
    else:
        from prime_rl.inference.sglang.scheduler import run_fixed_scheduler as start_scheduler

    # The concrete class, unlike sglang.Engine's lazy module facade, supports the
    # native scheduler extension. The callable must be importable in spawned TP processes.
    class PolicyEngine(Engine):
        run_scheduler_process_func = staticmethod(start_scheduler)

    return PolicyEngine


def run_native_worker(config: dict, settings: Settings, host: str, port: int, ready_fd: int | None = None) -> None:
    """Serve the public endpoints and the engine on one loop until either stops."""
    import uvicorn

    from prime_rl.inference.sglang.server import create_app
    from prime_rl.utils.elastic_execution.context import load_context

    context = load_context("inference")
    engine_type = policy_engine_type(managed=context is not None)

    def construct(**fields):
        engine = engine_type(**fields)
        if context is None:
            return engine
        try:
            # ServerArgs retains the raw, possibly unset tokenizer path in 0.5.23.
            # Compare the resolved metadata the tokenizer manager actually used.
            from sglang.srt.runtime_context import get_serving

            model = engine.tokenizer_manager.model_config
            actual = {
                "model": model.model_path,
                "tokenizer": get_serving().tokenizer_path,
                "dtype": str(model.dtype).removeprefix("torch."),
            }
            if actual != context.get("resolved_serving_config") or settings.model != actual["model"]:
                raise ValueError("Running SGLang model, tokenizer or dtype differs from the admitted identity")
            return engine
        except BaseException:
            engine.shutdown()
            raise

    async def serve() -> None:
        engine = open_engine(construct, config, ready_fd)
        native = NativeRuntime(engine, settings.tp_size, managed=context is not None)
        try:
            # The app lifespan calls native.start() once uvicorn has installed its signal handlers.
            app = create_app(settings, native=native, elastic_context=context)
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host=host,
                    port=port,
                    log_level="info",
                    timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
                )
            )

            # As in the pinned HTTP server: once the tokenizer manager owns SIGTERM it drains,
            # stops the schedulers and then asks the ASGI server to exit.
            def stop_serving():
                native.engine_stopped()
                server.should_exit = True

            engine.tokenizer_manager.set_server_stop_hook(stop_serving)
            # Restore the pinned server's post-initialization GC freeze across native processes.
            await engine.tokenizer_manager.freeze_gc()
            await server.serve()
        finally:
            try:
                await native.stop()
            finally:
                engine.shutdown()

    asyncio.run(serve())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Proximax rollout worker with an in-process SGLang engine")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    from prime_rl.inference.sglang.server import Settings

    # Taken out of the environment so engine subprocesses never see the launcher's fd.
    ready_fd = os.environ.pop(READY_FD_ENV, None)
    config = json.loads(os.environ["PV_SGL_ENGINE_ARGS"])
    ratio = proof_ratio(config)
    if ratio is not None:
        logger.info("Using the measured long-proof mamba_full_memory_ratio %s", ratio)
        config["mamba_full_memory_ratio"] = ratio
    run_native_worker(
        config,
        Settings.from_env(),
        args.host,
        args.port,
        ready_fd=int(ready_fd) if ready_fd else None,
    )


if __name__ == "__main__":
    main()
