"""Exercise the pinned native request types and control lifecycle with a scripted scheduler."""

import asyncio
import inspect
import os
import time
from types import SimpleNamespace

import pytest

import prime_rl.inference.sglang.runtime as runtime_module
from prime_rl.inference.sglang.protocol import APPLY_LOADER, GenerateRequest, build_native_generate
from prime_rl.inference.sglang.runtime import READY_FD_ENV, NativeRuntime, open_engine

TP = 4
STAGES = ["begin_weight_update", "update_weights_from_tensor", "end_weight_update"]
REQUESTS = ["BeginWeightUpdateReqInput", "UpdateWeightsFromTensorReqInput", "EndWeightUpdateReqInput"]
PAYLOAD = {"load_format": APPLY_LOADER, "flush_cache": False, "abort_all_requests": False, "weight_version": "7"}
REFUSED = (False, "refused by a scheduler")
pytest.importorskip("sglang", reason="Requires the pinned SGLang runtime image")

from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.utils import is_health_check_generate_req  # noqa: E402
from sglang.srt.observability.req_time_stats import real_time  # noqa: E402


async def accepted():
    return True, "Success"


async def refused():
    return REFUSED


async def broken():
    raise RuntimeError("scheduler pipe closed")


async def hung():
    await asyncio.Event().wait()


class Manager:
    """Tokenizer-manager double: each native method records its request and awaits a scripted outcome."""

    def __init__(self, **outcomes):
        self.outcomes = outcomes
        self.calls = []
        self.requests = []
        self.cancelled = []

    async def native(self, name, request):
        self.calls.append(name)
        self.requests.append(request)
        try:
            ok, message = await self.outcomes.get(name, accepted)()
            if name in STAGES:
                from prime_rl.inference.sglang.scheduler import certificate

                message = f"{message} {certificate(request.rid)}"
            return ok, message
        except asyncio.CancelledError:
            self.cancelled.append(name)
            raise

    async def begin_weight_update(self, request):
        return await self.native("begin_weight_update", request)

    async def update_weights_from_tensor(self, request):
        return await self.native("update_weights_from_tensor", request)

    async def end_weight_update(self, request):
        return await self.native("end_weight_update", request)

    async def pause_generation(self, request):
        return await self.native("pause_generation", request)

    async def continue_generation(self, request):
        return await self.native("continue_generation", request)


def runtime_for(manager):
    return NativeRuntime(SimpleNamespace(tokenizer_manager=manager), TP)


@pytest.mark.parametrize("stale", [False, True])
def test_collective_rpc_uses_native_wire_and_checks_the_operation_id(stale):
    import zmq.asyncio
    from sglang.srt.managers.io_struct import RpcReqOutput, async_sock_recv, async_sock_send

    from prime_rl.inference.sglang.elastic import ACTIVATE_RPC
    from prime_rl.inference.sglang.scheduler import certificate

    async def check():
        with zmq.Context() as context, context.socket(zmq.DEALER) as engine, context.socket(zmq.DEALER) as peer:
            engine.bind("inproc://policy-test")
            peer.connect("inproc://policy-test")
            manager = SimpleNamespace(gracefully_exit=False, is_pause=False)
            runtime = NativeRuntime(SimpleNamespace(tokenizer_manager=manager, send_to_rpc=engine), TP)
            operation = asyncio.create_task(runtime.activate_epoch(7))
            scheduler = zmq.asyncio.Socket.shadow(peer)
            request = await async_sock_recv(scheduler)
            assert (request.method, request.parameters) == (ACTIVATE_RPC, {"number": 7})
            # The schedulers are executing the bounded RPC and cannot run a probe token.
            assert await runtime.probe()
            reply = RpcReqOutput(success=True, message=certificate("old" if stale else request.rid))
            await async_sock_send(scheduler, reply)
            if stale:
                with pytest.raises(RuntimeError, match="TP certificate"):
                    await operation
            else:
                assert (await operation)[0] is True
            assert not runtime._activating

    asyncio.run(asyncio.wait_for(check(), 3))


def run_session(manager, transfer_timeout=30, session_timeout=30):
    session = runtime_for(manager).weight_session(
        dict(PAYLOAD), transfer_timeout=transfer_timeout, session_timeout=session_timeout
    )
    return asyncio.run(session)


def test_weight_session_brackets_one_transfer_with_an_empty_payload_per_tp_rank():
    from sglang.srt.utils import MultiprocessingSerializer

    manager = Manager()
    assert run_session(manager) == (True, "Success")
    assert manager.calls == STAGES
    assert [type(request).__name__ for request in manager.requests] == REQUESTS
    update = manager.requests[1]
    assert [MultiprocessingSerializer.deserialize(entry) for entry in update.serialized_named_tensors] == [[]] * TP
    assert {name: getattr(update, name) for name in PAYLOAD} == PAYLOAD


@pytest.mark.parametrize("flush_cache", [False, True])
def test_native_tensor_and_disk_manager_keep_the_versioned_rank_certificate(monkeypatch, flush_cache):
    from sglang.srt.managers import tokenizer_control_mixin
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    from prime_rl.inference.sglang.scheduler import certificate

    class NativeManager(Manager):
        is_pause = True
        mm_processor = None
        update_weights_from_tensor = tokenizer_control_mixin.TokenizerControlMixin.update_weights_from_tensor
        update_weights_from_disk = TokenizerManager.update_weights_from_disk

        def auto_create_handle_loop(self):
            pass

        def _update_weight_version_if_provided(self, version):
            self.versions.append(version)

        async def update_weights_from_tensor_communicator(self, request):
            assert request.flush_cache is flush_cache and not request.abort_all_requests
            return [SimpleNamespace(success=True, message=certificate(request.rid))]

        async def _wait_for_model_update_from_disk(self, request):
            assert request.flush_cache is flush_cache and not request.abort_all_requests and request.keep_pause
            return True, certificate(request.rid), 0

    monkeypatch.setattr(tokenizer_control_mixin, "get_parallel", lambda: SimpleNamespace(dp_size=1))

    async def check():
        manager = NativeManager()
        manager.is_pause_cond = asyncio.Condition()
        manager.versions = []
        runtime = runtime_for(manager)
        payload = {**PAYLOAD, "flush_cache": flush_cache}
        ok, message = await runtime.weight_session(payload, transfer_timeout=2, session_timeout=2)
        assert ok and message.strip() == "Weight version updated to 7."
        await runtime.load_weights("/checkpoint", "8", flush_cache=flush_cache)
        assert manager.versions == ["7", "8"]

    asyncio.run(check())


def test_refused_session_is_reported_without_a_transfer_or_a_close():
    manager = Manager(begin_weight_update=refused)
    assert run_session(manager) == REFUSED
    assert manager.calls == STAGES[:1]


def test_partial_transfer_is_reported_after_the_session_closes():
    manager = Manager(update_weights_from_tensor=refused)
    assert run_session(manager) == REFUSED
    assert manager.calls == STAGES


@pytest.mark.parametrize(
    "outcomes, match",
    [({"update_weights_from_tensor": broken}, "pipe closed"), ({"end_weight_update": refused}, "did not close")],
)
def test_broken_transfer_or_unclosed_session_raises_after_the_close_was_attempted(outcomes, match):
    manager = Manager(**outcomes)
    with pytest.raises(RuntimeError, match=match):
        run_session(manager)
    assert manager.calls == STAGES


@pytest.mark.parametrize(
    "stage, bound, reached",
    [
        ("begin_weight_update", "session_timeout", STAGES[:1]),
        ("update_weights_from_tensor", "transfer_timeout", STAGES),
        ("end_weight_update", "session_timeout", STAGES),
    ],
)
def test_hung_stage_is_cancelled_at_its_own_bound_and_an_opened_session_is_still_closed(stage, bound, reached):
    manager = Manager(**{stage: hung})
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError):
        run_session(manager, **{bound: 0.01})
    assert time.monotonic() - started < 10  # the other bound is 30 s
    assert manager.cancelled == [stage]
    assert manager.calls == reached


@pytest.mark.parametrize("policy,native_mode", [("keep", "in_place"), ("retract", "retract")])
def test_pause_and_resume_use_the_configured_native_mode(policy, native_mode):
    manager = Manager()
    runtime = runtime_for(manager)
    asyncio.run(runtime.pause(kv_on_update=policy))
    asyncio.run(runtime.resume())
    assert manager.calls == ["pause_generation", "continue_generation"]
    assert manager.requests[0].mode == native_mode
    assert type(manager.requests[1]).__name__ == "ContinueGenerationReqInput"


@pytest.mark.parametrize("terminal", [False, True])
def test_cancelled_transfer_closes_the_session_unless_the_native_reply_loop_has_stopped(terminal):
    async def scenario():
        entered = asyncio.Event()

        async def transferring():
            entered.set()
            await hung()

        manager = Manager(update_weights_from_tensor=transferring, end_weight_update=hung if terminal else accepted)
        runtime = runtime_for(manager)
        transfer = asyncio.create_task(runtime.weight_session(PAYLOAD, transfer_timeout=30, session_timeout=30))
        await entered.wait()
        if terminal:
            runtime.engine_stopped()
        transfer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(transfer, 1)
        assert manager.calls == (STAGES[:2] if terminal else STAGES)

    asyncio.run(scenario())


def test_terminal_transfer_result_cannot_succeed_without_a_session_close_acknowledgement():
    manager = Manager()
    runtime = runtime_for(manager)

    async def completed_after_stop():
        runtime.engine_stopped()
        return True, "Success"

    manager.outcomes["update_weights_from_tensor"] = completed_after_stop
    with pytest.raises(RuntimeError, match="engine stopped"):
        asyncio.run(runtime.weight_session(PAYLOAD, transfer_timeout=30, session_timeout=30))
    assert manager.calls == STAGES[:2]


def test_generate_forwards_the_payload_as_keywords_accepted_by_the_pinned_engine():
    from sglang import Engine

    received = []

    async def async_generate(**keywords):
        inspect.signature(Engine.async_generate).bind(None, **keywords)
        received.append(keywords)
        return {"output_ids": [17]}

    payload = build_native_generate(
        GenerateRequest(token_ids=[5, 11], sampling_params={"max_tokens": 2, "logprobs": 2}),
        served_model="policy",
        rid="pv-test-0",
        weight_version="default",
    )
    runtime = NativeRuntime(SimpleNamespace(tokenizer_manager=None, async_generate=async_generate), TP)
    assert asyncio.run(runtime.generate(payload)) == {"output_ids": [17]}
    assert received == [payload]


class Probed(Manager):
    """Model the native scheduler's idle result, busy heartbeat and stalled forward."""

    def __init__(self, mode="answer"):
        super().__init__()
        self.mode = mode
        self.gracefully_exit = False
        self.is_pause = False
        self.recover = asyncio.Event()
        self.last_receive_tstamp = real_time()
        self.handle_loops = 0
        self.probes = []
        self.released = []
        self.rid_to_state = {}

    async def pause_generation(self, request):
        self.is_pause = True
        return await super().pause_generation(request)

    async def continue_generation(self, request):
        self.is_pause = False
        return await super().continue_generation(request)

    def auto_create_handle_loop(self):
        self.handle_loops += 1

    def set_engine_state_changed_callback(self, callback):
        self.state_changed = callback

    def progress(self):
        # Strictly later than any tic the runtime took before this call.
        self.last_receive_tstamp = real_time() + 1e-6

    async def generate_request(self, obj, request=None):
        self.probes.append((obj, request))
        self.rid_to_state[obj.rid] = obj
        try:
            if self.mode == "busy" and is_health_check_generate_req(obj):
                await asyncio.sleep(0)
                self.progress()  # A prefill batch acknowledges this id without a per-request result.
                await asyncio.Event().wait()
            if self.mode != "answer":
                await self.recover.wait()
            del self.rid_to_state[obj.rid]
            self.progress()
            yield {"output_ids": [1], "meta_info": {"id": obj.rid}}
        except BaseException as error:
            self.released.append((obj.rid, type(error).__name__))
            raise


def probing(mode="answer", **keywords):
    manager = Probed(mode)
    return manager, NativeRuntime(SimpleNamespace(tokenizer_manager=manager), TP, **keywords)


def test_idle_probe_runs_one_metrics_exempt_token_and_finalizes_its_native_request():
    manager, runtime = probing()

    async def scenario():
        return [await runtime.probe(), await runtime.probe()]

    assert asyncio.run(scenario()) == [True, True]
    assert runtime.accepting()
    (first, request), (second, _) = manager.probes
    assert request is None
    for obj in (first, second):
        assert type(obj) is GenerateReqInput
        assert (obj.input_ids, obj.sampling_params, obj.log_metrics) == (
            [0],
            {"max_new_tokens": 1, "temperature": 0.0},
            False,
        )
        assert is_health_check_generate_req(obj)
    assert first.rid != second.rid and len(first.rid) == len(second.rid)
    assert manager.released == [(first.rid, "GeneratorExit"), (second.rid, "GeneratorExit")]


def test_wedged_engine_fails_the_bounded_probe_and_a_later_answer_recovers():
    manager, runtime = probing("wedged", probe_timeout=0.05)

    async def scenario():
        started = time.monotonic()
        assert await runtime.probe() is False
        assert time.monotonic() - started < 5
        # A health timeout must not latch admission closed during a long re-prefill.
        assert runtime.accepting()
        manager.recover.set()
        assert await runtime.probe() is True
        assert runtime.accepting()

    asyncio.run(scenario())
    assert len(manager.probes) == 2
    assert manager.rid_to_state == {}
    assert [reason for _, reason in manager.released] == ["CancelledError", "GeneratorExit"]


def test_busy_probe_gets_a_fresh_native_heartbeat_without_leaking_a_request():
    manager, runtime = probing("busy", probe_timeout=0.1)

    async def scenario():
        assert await runtime.probe() is True
        assert await runtime.probe() is True
        assert manager.rid_to_state == {}

    asyncio.run(scenario())
    assert len(manager.probes) == 2
    assert all(reason == "CancelledError" for _, reason in manager.released)


def test_concurrent_health_checks_share_one_probe():
    manager, runtime = probing()

    async def scenario():
        return await asyncio.gather(*(runtime.probe() for _ in range(3)))

    assert asyncio.run(scenario()) == [True, True, True]
    assert len(manager.probes) == 1


def test_a_paused_engine_is_not_judged_even_when_the_pause_overlaps_a_probe():
    manager, runtime = probing("wedged", probe_timeout=0.2)

    async def scenario():
        check = asyncio.ensure_future(runtime.probe())
        await asyncio.sleep(0.01)
        await runtime.pause(kv_on_update="keep")
        assert await check is True and runtime.accepting()
        assert await runtime.probe() is True
        await runtime.resume()
        await runtime.stop()

    asyncio.run(scenario())
    assert len(manager.probes) == 1
    assert manager.calls == ["pause_generation", "continue_generation"]


def test_a_draining_engine_is_unhealthy_without_a_probe():
    manager, runtime = probing()
    manager.gracefully_exit = True
    assert not runtime.accepting()
    assert asyncio.run(runtime.probe()) is False
    assert manager.probes == []


@pytest.mark.parametrize("paused", [False, True])
def test_terminal_drain_unblocks_native_watchdog_without_changing_pause_state(monkeypatch, paused):
    from sglang.srt.managers import tokenizer_manager as tm
    from sglang.srt.managers.io_struct import AbortReq, ShutdownReq

    wire = []
    stopped = []
    manager = SimpleNamespace(
        gracefully_exit=False,
        is_pause=paused,
        enable_metrics=False,
        server_status=tm.ServerStatus.Up,
        rid_to_state={},
        encoder_dispatch_ready={},
        _dispatch_to_scheduler=wire.append,
        _subprocess_watchdog=None,
        _server_stop_hook=lambda: stopped.append(True),
        asyncio_tasks=set(),
    )
    manager.abort_request = tm.TokenizerManager.abort_request.__get__(manager)
    runtime = runtime_for(manager)
    for rid in ("pv-lane-disconnected", "pv-lane-active", "pv-lane-undispatched", "other-owner"):
        manager.rid_to_state[rid] = SimpleNamespace(dispatched=not rid.endswith("undispatched"), abort_sent=False)
    # The real handler retains a dispatched request until the scheduler answers.
    rid = "pv-lane-disconnected"
    tm.TokenizerManager._release_req_states_on_failure(manager, {rid: manager.rid_to_state[rid]})
    runtime.finish_request_drain("pv-lane-")
    assert len(manager.rid_to_state) == 4
    assert [req.rid for req in wire] == [rid]

    manager.gracefully_exit = True
    runtime.finish_request_drain("pv-lane-")
    assert list(manager.rid_to_state) == ["other-owner"]
    assert all(isinstance(req, AbortReq) for req in wire)
    assert [req.rid for req in wire] == [rid, "pv-lane-active"]
    del manager.rid_to_state["other-owner"]  # Its own handler settles independently.

    # Run the pinned shutdown path without signalling any OS processes.
    monkeypatch.delenv("SGL_FORCE_SHUTDOWN", raising=False)
    monkeypatch.setattr(tm, "collect_scheduler_processes", lambda: [])
    monkeypatch.setattr(tm, "kill_process_tree", lambda *args, **kwargs: None)
    asyncio.run(asyncio.wait_for(tm.TokenizerManager.sigterm_watchdog(manager), 1))
    assert len(wire) == 3 and isinstance(wire[-1], ShutdownReq)
    assert manager.is_pause == paused and stopped == [True]


def test_start_runs_the_native_receive_loop_and_stop_cancels_an_in_flight_probe():
    manager, runtime = probing("wedged")

    async def scenario():
        runtime.start(manager.progress)
        assert manager.state_changed == manager.progress
        check = asyncio.ensure_future(runtime.probe())
        await asyncio.sleep(0.01)
        await runtime.stop()
        assert await check is False

    asyncio.run(scenario())
    assert manager.handle_loops == 1
    assert manager.released == [(manager.probes[0][0].rid, "CancelledError")]


def test_repeated_probe_cancellation_still_releases_its_owned_request(monkeypatch):
    manager, runtime = probing("wedged")

    async def scenario():
        entered, settling = asyncio.Event(), asyncio.Event()

        async def retained(rid):
            manager.rid_to_state[rid] = object()
            entered.set()
            try:
                await hung()
            finally:
                settling.set()
                await hung()

        monkeypatch.setattr(runtime, "_one_token", retained)
        check = asyncio.create_task(runtime.probe())
        await entered.wait()
        runtime._probe.cancel()
        await settling.wait()
        runtime._probe.cancel()  # terminal loop cleanup interrupts cancellation settlement
        assert await asyncio.wait_for(check, 1) is False
        assert manager.rid_to_state == {}

    asyncio.run(scenario())


class Built:
    """Engine factory double that records whether the ready fd was inheritable during construction."""

    def __init__(self, fd):
        self.fd = fd
        self.shutdowns = 0

    def __call__(self, **config):
        self.config = config
        self.inheritable = os.get_inheritable(self.fd)
        return self

    def shutdown(self):
        self.shutdowns += 1


def ready_pipe():
    read, write = os.pipe()
    os.set_inheritable(write, True)  # as pass_fds leaves it in the worker
    return read, write


def test_constructed_engine_reports_ready_once_on_an_fd_its_subprocesses_cannot_inherit():
    read, write = ready_pipe()
    factory = Built(write)
    try:
        assert open_engine(factory, {"model_path": "policy"}, write) is factory
        assert (factory.config, factory.inheritable, factory.shutdowns) == ({"model_path": "policy"}, False, 0)
        assert os.read(read, 8) == b"1"
        assert os.read(read, 8) == b""
    finally:
        os.close(read)


def test_failed_engine_construction_closes_the_ready_fd_without_a_byte():
    read, write = ready_pipe()

    def factory(**config):
        raise RuntimeError("scheduler failed to start")

    try:
        with pytest.raises(RuntimeError, match="failed to start"):
            open_engine(factory, {}, write)
        assert os.read(read, 8) == b""
    finally:
        os.close(read)


def test_engine_is_shut_down_when_its_readiness_cannot_be_reported():
    read, write = ready_pipe()
    os.close(read)
    factory = Built(write)
    with pytest.raises(BrokenPipeError):
        open_engine(factory, {}, write)
    assert factory.shutdowns == 1


def test_main_takes_the_ready_fd_out_of_the_environment_before_the_engine_starts(monkeypatch, tmp_path):
    seen = {}

    def worker(config, settings, host, port, ready_fd=None):
        seen.update(config=config, tp=settings.tp_size, port=port, fd=ready_fd, env=os.environ.get(READY_FD_ENV))

    monkeypatch.setattr(runtime_module, "run_native_worker", worker)
    environment = {
        "PV_SGL_ENGINE_ARGS": '{"tp_size": 4}',
        "PV_SGL_GROUP_FILE": str(tmp_path / "group.json"),
        "PV_SGL_TP": "4",
        "PV_SGL_MODEL": "policy",
        READY_FD_ENV: "9",
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    runtime_module.main(["--port", "8123"])
    assert seen == {"config": {"tp_size": 4}, "tp": 4, "port": 8123, "fd": 9, "env": None}
