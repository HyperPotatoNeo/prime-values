"""The real admin client must not repeat an ambiguous collective reload."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from prime_rl.utils.client import init_nccl_broadcast, update_weights


@pytest.mark.parametrize("outcome", ["success", "server_error", "lost_response"])
def test_reload_is_single_attempt_and_only_success_resumes(outcome):
    calls = []
    version = "6"

    async def handle(request):
        nonlocal version
        calls.append((request.url.path, json.loads(request.content) if request.content else None))
        if request.url.path == "/weight_info":
            return httpx.Response(200, json={"weight_version": version})
        if request.url.path == "/update_weights":
            if outcome == "server_error":
                return httpx.Response(500, json={"error": "reload failed"})
            if outcome == "lost_response":
                # The receiver may already have completed its collective. The
                # HTTP boundary cannot infer that replaying it would be safe.
                raise httpx.ReadError("response lost after request", request=request)
            version = "7"
        return httpx.Response(200, json={"status": "ok"})

    async def run():
        async with httpx.AsyncClient(base_url="http://engine", transport=httpx.MockTransport(handle)) as client:
            await update_weights([client], weight_dir=None, step=7)

    if outcome == "success":
        asyncio.run(run())
        assert [path for path, _ in calls if path != "/weight_info"] == ["/pause", "/update_weights", "/resume"]
    else:
        error = httpx.HTTPStatusError if outcome == "server_error" else httpx.ReadError
        with pytest.raises(error):
            asyncio.run(run())
        assert [path for path, _ in calls if path != "/weight_info"] == ["/pause", "/update_weights"]
    assert [body for path, body in calls if path == "/update_weights"] == [{"weight_dir": None, "weight_version": 7}]


@pytest.mark.parametrize("step", [None, 2, 3, 4])
def test_versioned_cache_rejects_reused_labels_before_loading(step):
    from fastapi import HTTPException

    from prime_rl.inference.vllm.server import update_weights as server_update

    calls = []

    async def version():
        return "3"

    async def load(method, args):
        calls.append((method, args))

    async def label(value):
        calls.append(("label", value))

    async def body():
        return {"weight_dir": "/owned/checkpoint", "weight_version": step}

    engine = SimpleNamespace(get_weight_version=version, collective_rpc=load, update_weight_version=label)
    request = SimpleNamespace(
        json=body, app=SimpleNamespace(state=SimpleNamespace(engine_client=engine, salt_cache_by_weight_version=True))
    )
    if step != 4:
        with pytest.raises(HTTPException) as error:
            asyncio.run(server_update(request))
        assert error.value.status_code == 400
        assert calls == []
    else:
        assert asyncio.run(server_update(request)) == {"status": "ok"}
        assert calls == [("update_weights_from_path", ("/owned/checkpoint",)), ("label", "4")]


@pytest.mark.parametrize("disconnect", ["response_lost", "request_cancelled"])
def test_nccl_checkpoint_retry_joins_retained_server_adoption(tmp_path, disconnect):
    """Normal NCCL watcher updates carry a checkpoint path, unlike initial resume.

    Exercise the real admin client, server routes and retained coordinator. The
    engine collective is a controlled stand-in; this is not a GPU/NCCL test.
    """
    from prime_rl.inference.vllm import server

    async def check():
        started, finish = asyncio.Event(), asyncio.Event()
        state = dict(posts=0, collectives=0, labels=[], version="19", paused=False)

        async def pause_generation(*, mode, clear_cache):
            assert mode == "keep" and clear_cache is False
            state["paused"] = True

        async def resume_generation():
            assert state["version"] == "20" and state["collectives"] == 1
            state["paused"] = False

        async def get_weight_version():
            return state["version"]

        async def collective_rpc(method, args):
            assert method == "update_weights_from_path" and args == (tmp_path.as_posix(),)
            assert (tmp_path / "NCCL_READY").is_file()
            assert state["paused"]
            state["collectives"] += 1
            started.set()
            if disconnect == "request_cancelled":
                await finish.wait()

        async def update_weight_version(version):
            assert state["paused"]
            state["labels"].append(version)
            state["version"] = version

        app = SimpleNamespace(
            state=SimpleNamespace(
                engine_client=SimpleNamespace(
                    pause_generation=pause_generation,
                    resume_generation=resume_generation,
                    get_weight_version=get_weight_version,
                    collective_rpc=collective_rpc,
                    update_weight_version=update_weight_version,
                ),
                salt_cache_by_weight_version=False,
            )
        )

        async def transport(request):
            async def body():
                return json.loads(request.content)

            routed_request = SimpleNamespace(app=app, json=body)
            if request.url.path == "/update_weights":
                state["posts"] += 1
                if state["posts"] == 1 and disconnect == "request_cancelled":
                    waiter = asyncio.create_task(server.update_weights(routed_request))
                    await started.wait()
                    waiter.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await waiter
                    assert state["labels"] == [] and state["paused"]
                    assert not app.state.weight_update_coordinator.task.done()
                    raise httpx.ReadError("request disconnected during collective", request=request)
                if state["posts"] == 2:
                    finish.set()
                result = await server.update_weights(routed_request)
                if state["posts"] == 1:
                    raise httpx.ReadError("response lost after collective", request=request)
            else:
                route = {"/pause": server.pause, "/resume": server.resume, "/weight_info": server.weight_info}
                result = await route[request.url.path](routed_request)
            return httpx.Response(200, json=result)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport), base_url="http://policy") as client:
            await asyncio.wait_for(update_weights([client], tmp_path, step=20), timeout=5)
        assert state == dict(posts=2, collectives=1, labels=["20"], version="20", paused=False)

    asyncio.run(check())


@pytest.mark.parametrize("status", [404, 503])
def test_init_broadcaster_propagates_receiver_failure(status):
    transport = httpx.MockTransport(lambda request: httpx.Response(status))

    async def initialize():
        async with httpx.AsyncClient(base_url="http://engine", transport=transport) as client:
            await init_nccl_broadcast([client], "trainer", 29500, 60, endpoint_tp=1)

    with pytest.raises(httpx.HTTPStatusError, match=str(status)):
        asyncio.run(initialize())


def test_nccl_requires_equal_rank_groups():
    with pytest.raises(ValueError, match="at least one"):
        asyncio.run(init_nccl_broadcast([], "trainer", 29500, 60))

    async def check():
        async with httpx.AsyncClient(base_url="http://engine") as client:
            with pytest.raises(ValueError, match="endpoint count"):
                await init_nccl_broadcast([client, client], "trainer", 29500, 60, inference_world_size=3, endpoint_tp=2)

    asyncio.run(check())


def test_real_client_publishes_through_the_sglang_adapter_over_asgi(tmp_path):
    """Drive the public adapter and concurrent publications with the production trainer client."""
    from prime_rl.inference.sglang import protocol
    from prime_rl.inference.sglang.server import Settings, create_app

    spans = [{"version": "default", "start": 0, "end": 1}, {"version": "2", "start": 1, "end": 2}]

    async def check():
        admitted, release = asyncio.Event(), asyncio.Event()
        loads = []
        operations = []

        async def weight_session(body, **timeouts):
            loads.append(body)
            operations.append("publish")
            return True, "Success"

        async def pause():
            operations.append("pause")

        async def resume():
            operations.append("resume")

        async def generate(body):
            admitted.set()
            await release.wait()  # held across both publications: kept, never aborted
            meta = {
                "id": body["rid"],
                "finish_reason": {"type": "length", "length": 2},
                "prompt_tokens": len(body["input_ids"]),
                "completion_tokens": 2,
                "weight_version": "2",
                "weight_versions": spans,
            }
            return {"text": "", "output_ids": [17, 23], "meta_info": meta}

        settings = Settings(
            group_file=tmp_path / "group.json",
            tp_size=2,
            model="policy",
            api_key="front-secret",
        )
        native = SimpleNamespace(
            accepting=lambda: True, weight_session=weight_session, pause=pause, resume=resume, generate=generate
        )
        app = create_app(settings, native=native)
        transport = httpx.ASGITransport(app=app)
        weights = tmp_path / "weights" / "step_2"

        async with httpx.AsyncClient(transport=transport, base_url="http://policy") as anonymous:
            with pytest.raises(httpx.HTTPStatusError, match="401"):
                await init_nccl_broadcast([anonymous], "trainer", 29500, 60, inference_world_size=2, endpoint_tp=2)
        assert operations == []

        headers = {"Authorization": "Bearer front-secret"}
        async with httpx.AsyncClient(transport=transport, base_url="http://policy", headers=headers) as client:
            await init_nccl_broadcast([client], "trainer", 29500, 60, inference_world_size=2, endpoint_tp=2)
            assert json.loads(settings.group_file.read_text()) == {
                "host": "trainer",
                "port": 29500,
                "rank_offset": 0,
                "inference_world_size": 2,
                "timeout": 60,
                "tp": 2,
            }

            generation = {"token_ids": [5, 11], "sampling_params": {"max_tokens": 2}}
            pending = asyncio.ensure_future(client.post("/inference/v1/generate", json=generation))
            await asyncio.wait_for(admitted.wait(), timeout=5)

            await asyncio.wait_for(update_weights([client], None, step=1), timeout=5)
            await asyncio.wait_for(update_weights([client], weights, step=2), timeout=5)
            assert (weights / "NCCL_READY").is_file() and not pending.done()
            info = (await client.get("/weight_info")).json()
            assert (info["weight_version"], info["state"], info["broadcaster"]) == ("2", "running", "ready")

            release.set()
            response = await asyncio.wait_for(pending, timeout=5)
            assert response.status_code == 200, response.text
            assert response.json()["choices"][0]["weight_versions"] == spans

        assert operations == ["publish", "pause", "publish", "resume", "pause", "publish", "resume"]
        assert [load.get("weight_version") for load in loads] == [None, "1", "2"]
        assert [load["load_format"] for load in loads] == [protocol.INITIALIZE_LOADER] + [protocol.APPLY_LOADER] * 2
        assert all(load["abort_all_requests"] is False for load in loads)
        assert str(weights) not in json.dumps(loads)

    asyncio.run(check())


class _Log:
    def __init__(self):
        self.warnings, self.infos = [], []

    def warning(self, message):
        self.warnings.append(message)

    def info(self, message):
        self.infos.append(message)

    def debug(self, message):
        pass


@pytest.mark.parametrize("status", [200, 404, 500, 503])
def test_vllm_init_broadcaster_keeps_status_errors_non_fatal_but_visible(monkeypatch, status):
    from prime_rl.utils import client as admin

    log = _Log()
    monkeypatch.setattr(admin, "get_logger", lambda: log)
    transport = httpx.MockTransport(lambda request: httpx.Response(status, text="receiver unavailable"))

    async def initialize():
        async with httpx.AsyncClient(base_url="http://engine", transport=transport) as client:
            await init_nccl_broadcast([client], "trainer", 29500, 60, inference_world_size=1)

    asyncio.run(initialize())  # endpoint_tp=None is the baseline vLLM contract
    if status == 200:
        assert log.warnings == [] and "NCCL broadcast initialized on 1 servers" in log.infos
        return
    assert not any("initialized on 1" in message for message in log.infos)
    first, summary = log.warnings
    if status == 404:
        assert "does not exist" in first
    else:
        assert f"HTTP {status}" in first
    assert "only 0/1" in summary


def test_vllm_init_broadcaster_transport_failure_still_raises():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    async def initialize():
        async with httpx.AsyncClient(base_url="http://engine", transport=httpx.MockTransport(refuse)) as client:
            await init_nccl_broadcast([client], "trainer", 29500, 60, inference_world_size=1)

    with pytest.raises(httpx.ConnectError):
        asyncio.run(initialize())


@pytest.mark.parametrize(
    "inherited",
    [{"VLLM_API_KEY": "EMPTY"}, {"PV_SGL_API_KEY": "EMPTY"}, {"PV_SGL_API_KEY": "EMPTY", "VLLM_API_KEY": "EMPTY"}],
)
def test_loopback_empty_sentinel_admits_the_real_headerless_admin_client(tmp_path, monkeypatch, inherited):
    from prime_rl.configs.shared import ClientConfig
    from prime_rl.inference.sglang.launch import resolve_public_key
    from prime_rl.inference.sglang.server import Settings, create_app
    from prime_rl.utils.client import setup_admin_clients

    for name in ("PV_SGL_API_KEY", "VLLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in inherited.items():
        monkeypatch.setenv(name, value)  # orchestrator and launcher inherit the same values

    worker_env = dict(
        inherited,
        PV_SGL_GROUP_FILE=str(tmp_path / "group.json"),
        PV_SGL_TP="1",
        PV_SGL_MODEL="policy",
    )
    assert resolve_public_key(worker_env, loopback=True) is None
    assert "PV_SGL_API_KEY" not in worker_env and "VLLM_API_KEY" not in worker_env
    native = SimpleNamespace(accepting=lambda: True, weight_session=AsyncMock(return_value=(True, "Success")))
    app = create_app(Settings.from_env(worker_env), native=native)

    async def check():
        # The production admin client; only its socket transport is swapped for the in-process app.
        (admin,) = setup_admin_clients(ClientConfig(base_url=["http://policy/v1"], api_key_var="VLLM_API_KEY"))
        await admin.aclose()
        assert "authorization" not in admin.headers
        asgi = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=asgi, base_url=admin.base_url, headers=admin.headers) as client:
            await init_nccl_broadcast([client], "trainer", 29500, 60, inference_world_size=1, endpoint_tp=1)
            info = (await client.get("/weight_info")).json()
        assert info["broadcaster"] == "ready"

    asyncio.run(check())
