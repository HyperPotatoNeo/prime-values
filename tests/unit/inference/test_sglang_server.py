"""Public contract of the SGLang front-end over one in-process native Engine.

The controller is driven through a direct double of NativeRuntime, its only seam to
the Engine: no SGLang installation, loopback server or HTTP transport is involved.
"""

import asyncio
import contextlib
import json
import os
import stat

import httpx
import pytest

from prime_rl.inference.sglang import protocol
from prime_rl.inference.sglang.server import Settings, create_app

TP = 2
GENERATE = "/inference/v1/generate"
PARTIAL = "The full weights of the ModelRunner are partially updated. Please discard the whole weights."
INIT = {
    "host": "10.0.0.5",
    "port": 29500,
    "rank_offset": 2,
    "inference_world_size": 8,
    "timeout": 1200,
    "quantize_in_weight_transfer": False,
}


def span(version, start, end):
    return {"version": version, "start": start, "end": end}


def native_generation(payload, output_ids, spans, *, logprobs=None, top=None, finish=None, cached=0, **overrides):
    """One non-streaming Engine.async_generate result in the pinned SGLang shape."""
    meta = {
        "id": payload["rid"],
        "finish_reason": finish or {"type": "length", "length": len(output_ids)},
        "prompt_tokens": len(payload["input_ids"]),
        "completion_tokens": len(output_ids),
        "cached_tokens": cached,
        "weight_version": spans[-1]["version"] if spans else "default",
        "e2e_latency": 0.25,
    }
    if spans is not None:
        meta["weight_versions"] = spans
    if logprobs is not None:
        meta["output_token_logprobs"] = [[value, token, None] for value, token in zip(logprobs, output_ids)]
    if top is not None:
        meta["output_top_logprobs"] = top
    meta.update(overrides)
    return {"text": "", "output_ids": output_ids, "meta_info": meta}


class FakeEngine:
    """Direct double of NativeRuntime, the controller's only seam to the in-process Engine."""

    vocab_size = 1000

    def __init__(self):
        self.calls = []  # (method, argument) in call order
        self.dropped = []  # rids whose native generation observed its cancellation
        self.alive = True
        self.gate = None  # holds every generation until set
        self.update_gate = None
        self.update_result = (True, "Success")  # or an exception the weight session raises
        self.reply = lambda payload: native_generation(
            payload, [17, 23], [span("default", 0, 2)], logprobs=[-0.5, -0.25]
        )

    def made(self, method):
        return [argument for name, argument in self.calls if name == method]

    def names(self):
        return [name for name, _ in self.calls]

    def applies(self):
        sessions = self.made("weight_session")
        return [payload for payload, *_ in sessions if payload["load_format"] == protocol.APPLY_LOADER]

    async def probe(self):
        return self.alive

    def accepting(self):
        return self.alive

    def finish_request_drain(self, rid_prefix):
        self.calls.append(("finish_request_drain", rid_prefix))

    async def pause(self, *, kv_on_update):
        self.calls.append(("pause", kv_on_update))

    async def resume(self):
        self.calls.append(("resume", None))

    async def weight_session(self, payload, *, transfer_timeout, session_timeout):
        self.calls.append(("weight_session", (payload, transfer_timeout, session_timeout)))
        if payload["load_format"] != protocol.APPLY_LOADER:
            return True, "Success"
        if self.update_gate is not None:
            await self.update_gate.wait()
        if isinstance(self.update_result, BaseException):
            raise self.update_result
        return self.update_result

    async def generate(self, payload):
        self.calls.append(("generate", payload))
        try:
            if self.gate is not None:
                await self.gate.wait()
        except asyncio.CancelledError:
            self.dropped.append(payload["rid"])
            raise
        reply = self.reply(payload)
        if isinstance(reply, BaseException):
            raise reply
        return reply


@contextlib.asynccontextmanager
async def harness(tmp_path, **overrides):
    native = FakeEngine()
    settings = Settings(**{"group_file": tmp_path / "group.json", "tp_size": TP, "model": "policy", **overrides})
    native.app = create_app(settings, native=native)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=native.app), base_url="http://pv") as client:
        yield client, native, settings


async def paused_replica(client):
    response = await client.post("/init_broadcaster", json=INIT)
    assert response.status_code == 200, response.text
    response = await client.post("/pause", params={"mode": "keep", "clear_cache": "false"})
    assert response.status_code == 200, response.text


async def advance(client, step, weight_dir=None):
    response = await client.post("/update_weights", json={"weight_dir": weight_dir, "weight_version": step})
    assert response.status_code == 200, response.text
    return response.json()


async def until(predicate):
    for _ in range(2000):
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition was not reached")


def generate_body(top_level=None, **sampling):
    params = {"max_tokens": 2, "temperature": 1.0, "logprobs": 0}
    params.update(sampling)
    body = {"token_ids": [5, 11], "sampling_params": params, "model": "policy"}
    body.update(top_level or {})
    return body


class Caller:
    """One raw ASGI generate request whose client can hang up on demand."""

    def __init__(self, app, connected=True):
        self.status = None
        self._gone = asyncio.Event()
        if not connected:
            self._gone.set()
        self._body = json.dumps(generate_body()).encode()
        self._delivered = False
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": GENERATE,
            "raw_path": GENERATE.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"pv"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(self._body)).encode()),
            ],
            "client": ("127.0.0.1", 1),
            "server": ("pv", 80),
        }
        self.task = asyncio.ensure_future(app(scope, self._receive, self._send))

    def hang_up(self):
        self._gone.set()

    async def _receive(self):
        if not self._delivered:
            self._delivered = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        await self._gone.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message):
        if message["type"] == "http.response.start":
            self.status = message["status"]


# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
def test_settings_come_from_launcher_env(tmp_path):
    env = {
        "PV_SGL_GROUP_FILE": str(tmp_path / "group.json"),
        "PV_SGL_TP": "4",
        "PV_SGL_MODEL": "policy",
    }
    settings = Settings.from_env(env)
    assert (settings.tp_size, settings.model, settings.api_key) == (4, "policy", None)
    assert settings.kv_on_update == "keep"
    assert Settings.from_env(dict(env, PV_SGL_KV_ON_UPDATE="retract")).kv_on_update == "retract"
    with pytest.raises(ValueError, match="PV_SGL_KV_ON_UPDATE"):
        Settings.from_env(dict(env, PV_SGL_KV_ON_UPDATE="drop"))
    with pytest.raises(ValueError, match="PV_SGL_TP"):
        Settings.from_env({key: value for key, value in env.items() if key != "PV_SGL_TP"})
    with pytest.raises(ValueError):
        Settings.from_env(dict(env, PV_SGL_GROUP_FILE="relative/group.json"))


# ----------------------------------------------------------------------
# /init_broadcaster
# ----------------------------------------------------------------------
def test_init_broadcaster_writes_group_file_and_opens_one_initialize_session_without_version(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, settings):
            response = await client.post("/init_broadcaster", json=INIT)
            assert response.status_code == 200, response.text
            assert response.json() == {"status": "ok", "duplicate": False, "weight_version": "default"}

            written = json.loads(settings.group_file.read_text())
            assert written == {
                "host": "10.0.0.5",
                "port": 29500,
                "rank_offset": 2,
                "inference_world_size": 8,
                "timeout": 1200,
                "tp": TP,
            }
            assert stat.S_IMODE(os.stat(settings.group_file).st_mode) == 0o600
            assert [path.name for path in tmp_path.iterdir()] == ["group.json"]

            initialize = {"load_format": protocol.INITIALIZE_LOADER, "flush_cache": False, "abort_all_requests": False}
            transfer_timeout = INIT["timeout"] + settings.init_margin_s
            assert native.calls == [("weight_session", (initialize, transfer_timeout, settings.session_timeout_s))]
            info = (await client.get("/weight_info")).json()
            assert info["weight_version"] == "default"
            assert info["broadcaster"] == "ready"

            again = await client.post("/init_broadcaster", json=INIT)
            assert again.status_code == 200 and again.json()["duplicate"] is True
            assert len(native.calls) == 1

            moved = await client.post("/init_broadcaster", json=dict(INIT, rank_offset=4))
            assert moved.status_code == 409
            assert len(native.calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "change",
    [
        {"rank_offset": 3},
        {"rank_offset": 8},
        {"quantize_in_weight_transfer": True},
        {"host": "bad host;rm"},
        {"port": 0},
        {"port": "29500"},
        {"timeout": 0},
        {"load_format": "os.system"},
    ],
)
def test_init_broadcaster_rejects_invalid_input_before_touching_file_or_native(tmp_path, change):
    async def scenario():
        async with harness(tmp_path) as (client, native, settings):
            response = await client.post("/init_broadcaster", json=dict(INIT, **change))
            assert response.status_code == 400, response.text
            assert native.calls == []
            assert not settings.group_file.exists()

    asyncio.run(scenario())


def test_init_broadcaster_refuses_a_group_file_in_a_shared_directory(tmp_path):
    async def scenario():
        shared = tmp_path / "shared"
        shared.mkdir()
        os.chmod(shared, 0o777)
        async with harness(tmp_path, group_file=shared / "group.json") as (client, native, settings):
            response = await client.post("/init_broadcaster", json=INIT)
            assert response.status_code == 500
            assert response.json()["error"]["type"] == "group_file_error"
            assert native.calls == []
            assert list(shared.iterdir()) == []

    asyncio.run(scenario())


# ----------------------------------------------------------------------
# /pause, /resume, /update_weights
# ----------------------------------------------------------------------
def test_pause_and_resume_reach_the_engine_once_and_other_pause_modes_are_unsupported(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            for params in ({"mode": "abort"}, {"mode": "wait"}, {"mode": "keep", "clear_cache": "true"}):
                response = await client.post("/pause", params=params)
                assert response.status_code == 400
                assert response.json()["error"]["type"] == "unsupported_feature"
            assert native.calls == []

            assert (await client.post("/pause", params={"mode": "keep", "clear_cache": "false"})).status_code == 200
            assert (await client.post("/pause", params={"mode": "keep", "clear_cache": "false"})).status_code == 200
            assert native.names() == ["pause"]
            assert (await client.get("/weight_info")).json()["paused"] is True
            assert (await client.get("/health")).json() == {"status": "paused"}

            assert (await client.post("/resume")).status_code == 200
            assert (await client.post("/resume")).status_code == 200
            assert native.names() == ["pause", "resume"]
            assert (await client.get("/health")).json() == {"status": "ok"}

    asyncio.run(scenario())


@pytest.mark.parametrize("operation", ["pause", "resume"])
def test_failed_gate_operation_releases_waiters_and_can_recover(tmp_path, operation):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            if operation == "resume":
                await paused_replica(client)
            entered, fail = asyncio.Event(), asyncio.Event()
            original = getattr(native, operation)

            async def fail_operation(**kwargs):
                entered.set()
                await fail.wait()
                raise RuntimeError("native control failed")

            setattr(native, operation, fail_operation)
            control = asyncio.create_task(client.post("/" + operation))
            await entered.wait()
            queued = asyncio.create_task(client.post(GENERATE, json=generate_body()))
            await until(lambda: native.app.state.controller.active_versions.total() == 1)
            fail.set()
            assert (await control).status_code == 502
            response = await asyncio.wait_for(queued, 1)
            assert (response.status_code, response.json()["error"]["type"]) == (503, "policy_unavailable")
            assert (await client.post(GENERATE, json=generate_body(prompt_logprobs=0))).status_code == 503
            assert not native.made("generate")
            setattr(native, operation, original)
            assert (await client.post("/resume")).status_code == 200
            assert (await client.post(GENERATE, json=generate_body())).status_code == 200

    asyncio.run(scenario())


def test_draining_engine_fails_health_and_refuses_admission(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            await paused_replica(client)
            controller = native.app.state.controller
            # TERM can arrive after admission but before an update acquires its lock.
            await controller._lock.acquire()
            update_body = {"weight_dir": None, "weight_version": 7}
            update = asyncio.create_task(client.post("/update_weights", json=update_body))
            await until(lambda: controller.inflight is not None)
            native.alive = False
            controller._lock.release()
            assert (await update).status_code == 503
            assert controller.inflight is None and native.applies() == []

            health = await client.get("/health")
            assert (health.status_code, health.json()) == (503, {"status": "native_unhealthy"})
            refused = await client.post(GENERATE, json=generate_body())
            assert (refused.status_code, refused.json()["error"]["type"]) == (503, "native_unavailable")
            assert (await client.post("/pause")).status_code == 503
            assert (await client.post("/init_broadcaster", json=INIT)).status_code == 503
            assert (await client.post("/update_weights", json=update_body)).status_code == 503
            assert native.names() == ["weight_session", "pause"]

            # Allow existing paused work to finish, while new work stays refused.
            assert (await client.post("/resume")).status_code == 200
            assert native.names() == ["weight_session", "pause", "resume"]
            assert (await client.get("/health")).status_code == 503
            assert (await client.post(GENERATE, json=generate_body())).status_code == 503

    asyncio.run(scenario())


def test_update_requires_initialized_and_paused_replica(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            body = {"weight_dir": None, "weight_version": 1}
            assert (await client.post("/update_weights", json=body)).status_code == 409
            assert (await client.post("/init_broadcaster", json=INIT)).status_code == 200
            assert (await client.post("/update_weights", json=body)).status_code == 409
            assert native.applies() == []
            for bad in ({"weight_version": 1, "lora_name": "a"}, {"weight_version": -1}, {"weight_version": "1"}, {}):
                assert (await client.post("/update_weights", json=bad)).status_code == 400
            assert native.applies() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("options,mode", [({}, "keep"), ({"kv_on_update": "retract"}, "retract")])
def test_update_is_live_nccl_only_idempotent_and_rejects_stale_or_ambiguous_duplicates(tmp_path, options, mode):
    async def scenario():
        ready = tmp_path / "weights" / "step_7"
        ready.mkdir(parents=True)
        (ready / "NCCL_READY").touch()
        (ready / "model.safetensors").write_bytes(b"checkpoint")
        async with harness(tmp_path, **options) as (client, native, settings):
            await paused_replica(client)
            assert native.made("pause") == [mode]
            result = await advance(client, 7, str(ready))
            assert result == {"status": "ok", "weight_version": "7", "duplicate": False, "transfer": "nccl"}
            assert native.applies() == [
                {
                    "load_format": protocol.APPLY_LOADER,
                    "flush_cache": mode == "retract",
                    "abort_all_requests": False,
                    "weight_version": "7",
                }
            ]
            assert native.made("weight_session")[-1][1:] == (settings.update_timeout_s, settings.session_timeout_s)
            assert str(ready) not in json.dumps(native.calls)
            assert native.names() == ["weight_session", "pause", "weight_session"]

            info = (await client.get("/weight_info")).json()
            assert info["capabilities"]["kv_on_update"] == mode
            assert str(info.get("weight_version")) == str(7)
            assert info["idempotent_weight_updates"] is True

            duplicate = await advance(client, 7, str(ready))
            assert duplicate["duplicate"] is True
            assert len(native.applies()) == 1

            stale = await client.post("/update_weights", json={"weight_dir": str(ready), "weight_version": 6})
            assert stale.status_code == 409 and "stale" in stale.json()["error"]["message"]
            other_dir = await client.post("/update_weights", json={"weight_dir": None, "weight_version": 7})
            assert other_dir.status_code == 409
            assert len(native.applies()) == 1

            assert (await client.post("/resume")).status_code == 200
            assert native.names()[-1] == "resume"
            # The engine is running again, so the next step must pause first.
            late = await client.post("/update_weights", json={"weight_dir": None, "weight_version": 8})
            assert late.status_code == 409

    asyncio.run(scenario())


def test_concurrent_same_version_updates_share_one_native_collective(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.update_gate = asyncio.Event()
            await paused_replica(client)
            body = {"weight_dir": "/shared/step_7", "weight_version": 7}
            first = asyncio.ensure_future(client.post("/update_weights", json=body))
            second = asyncio.ensure_future(client.post("/update_weights", json=body))
            await until(lambda: len(native.applies()) == 1)
            await asyncio.sleep(0.05)

            other = await client.post("/update_weights", json={"weight_dir": "/shared/step_8", "weight_version": 8})
            assert other.status_code == 409
            info = (await client.get("/weight_info")).json()
            assert info["weight_version"] == "default"
            assert (info["state"], info["update_in_flight"]) == ("updating", 7)
            assert (await client.post("/resume")).status_code == 409
            assert "resume" not in native.names()

            native.update_gate.set()
            responses = await asyncio.gather(first, second)
            assert [response.status_code for response in responses] == [200, 200]
            assert len(native.applies()) == 1
            assert (await client.get("/weight_info")).json()["weight_version"] == "7"

    asyncio.run(scenario())


@pytest.mark.parametrize("native_status, public_status", [(413, 400), (429, 503), (500, 502)])
def test_native_abort_preserves_public_error_status(tmp_path, native_status, public_status):
    from fastapi import HTTPException

    def reject(payload):
        raise HTTPException(native_status, detail="engine rejected the request")

    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.reply = reject
            assert (await client.post(GENERATE, json=generate_body())).status_code == public_status
            assert len(native.made("generate")) == 1

    asyncio.run(scenario())


def test_session_timeout_must_be_shorter_than_the_transfer_timeout(tmp_path):
    base = {"group_file": tmp_path / "group.json", "tp_size": TP, "model": "m"}
    for bad in (
        {"session_timeout_s": 0},
        {"session_timeout_s": 5.0, "update_timeout_s": 5.0},
        {"session_timeout_s": 61.0},
    ):
        with pytest.raises(ValueError, match="session_timeout_s"):
            Settings(**base, **bad)


@pytest.mark.parametrize(
    ("outcome", "code", "reason"),
    [
        ((False, PARTIAL), "update_failed", "partially updated"),
        (TimeoutError(), "update_ambiguous", "TimeoutError"),  # a session or transfer bound expired
        (RuntimeError("Weight-update session did not close: busy"), "update_ambiguous", "did not close"),
    ],
)
def test_failed_or_ambiguous_update_fails_closed_and_releases_in_flight_requests(tmp_path, outcome, code, reason):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.gate = asyncio.Event()
            native.update_result = outcome
            assert (await client.post("/init_broadcaster", json=INIT)).status_code == 200
            pending = asyncio.ensure_future(client.post(GENERATE, json=generate_body()))
            await until(lambda: native.made("generate"))
            rid = native.made("generate")[0]["rid"]
            assert (await client.post("/pause", params={"mode": "keep", "clear_cache": "false"})).status_code == 200

            body = {"weight_dir": None, "weight_version": 7}
            response = await client.post("/update_weights", json=body)
            assert (response.status_code, response.json()["error"]["type"]) == (502, code)
            info = (await client.get("/weight_info")).json()
            assert (info["weight_version"], info["last_committed_weight_version"]) == (None, "default")
            assert (info["state"], info["failed_weight_version"], info["update_in_flight"]) == ("failed", 7, None)
            assert reason in info["error"]
            health = await client.get("/health")
            assert (health.status_code, health.json()["status"]) == (503, "failed")
            # The retained request is released with an error, never a label, and its native call is cancelled.
            released = await pending
            assert (released.status_code, released.json()["error"]["type"]) == (503, "replica_failed")
            assert released.headers["x-should-retry"] == "false"
            await until(lambda: native.dropped == [rid])

            # Nothing is replayed, resumed or admitted once the replica is fail-closed.
            native.update_result = (True, "Success")
            calls = list(native.calls)
            assert (await client.post("/update_weights", json=body)).status_code == 409
            assert (await client.post("/resume")).status_code == 409
            for request in (generate_body(), generate_body(prompt_logprobs=1)):
                refused = await client.post(GENERATE, json=request)
                assert (refused.status_code, refused.headers["x-should-retry"]) == (503, "false")
            assert native.calls == calls

    asyncio.run(scenario())


# ----------------------------------------------------------------------
# /inference/v1/generate
# ----------------------------------------------------------------------
def test_generate_maps_sampling_and_returns_ids_logprobs_spans_usage_and_finish(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            top = [
                [[-0.12345678912345, 17, None], [-3.98765432198765, 999, None]],
                [[-0.0000000000012345, 23, None], [-30.5, 4, None]],
            ]
            native.reply = lambda payload: native_generation(
                payload,
                [17, 23],
                [span("default", 0, 2)],
                logprobs=[-0.12345678912345, -0.0000000000012345],
                top=top,
                finish={"type": "stop", "matched": 23},
                cached=1,
            )
            request = {
                "request_id": "req-exact",
                "token_ids": [5, 11],
                "model": "policy",
                "cache_salt": "group-1",
                "stream": False,
                "sampling_params": {
                    "max_tokens": 2,
                    "temperature": 1,
                    "top_p": 0.9,
                    "top_k": 40,
                    "presence_penalty": 0.5,
                    "frequency_penalty": 0.25,
                    "repetition_penalty": 1.1,
                    "stop": "</s>",
                    "stop_token_ids": [99, 23],
                    "logprobs": 2,
                    "seed": -1,
                    "detokenize": False,
                    "return_token_ids": True,
                    "prompt_logprobs": None,
                    "logit_bias": None,
                },
            }
            response = await client.post(GENERATE, json=request)
            assert response.status_code == 200, response.text

            sent = native.made("generate")[0]
            assert set(sent) == {
                "input_ids",
                "sampling_params",
                "return_logprob",
                "top_logprobs_num",
                "stream",
                "rid",
                "cache_salt",
            }
            assert sent["input_ids"] == [5, 11]
            assert sent["sampling_params"] == {
                "max_new_tokens": 2,
                "min_new_tokens": 0,
                "temperature": 1.0,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.0,
                "frequency_penalty": 0.25,
                "presence_penalty": 0.5,
                "repetition_penalty": 1.1,
                "ignore_eos": False,
                "skip_special_tokens": True,
                "spaces_between_special_tokens": True,
                "stop": ["</s>"],
                "stop_token_ids": [23, 99],
            }
            assert sent["return_logprob"] is True and sent["top_logprobs_num"] == 2 and sent["stream"] is False
            assert sent["rid"].startswith("pv-") and sent["rid"] != "req-exact"
            assert sent["cache_salt"] == protocol.derive_cache_salt("default", "group-1")
            assert "group-1" not in sent["cache_salt"]

            payload = response.json()
            assert isinstance(payload.pop("created"), int)
            assert payload == {
                "request_id": "req-exact",
                "model": "policy",
                "choices": [
                    {
                        "index": 0,
                        "token_ids": [17, 23],
                        "finish_reason": "stop",
                        "stop_reason": 23,
                        "logprobs": {
                            "content": [
                                {
                                    "token": "token_id:17",
                                    "logprob": -0.12345678912345,
                                    "bytes": None,
                                    "top_logprobs": [
                                        {"token": "token_id:17", "logprob": -0.12345678912345, "bytes": None},
                                        {"token": "token_id:999", "logprob": -3.98765432198765, "bytes": None},
                                    ],
                                },
                                {
                                    "token": "token_id:23",
                                    "logprob": -0.0000000000012345,
                                    "bytes": None,
                                    "top_logprobs": [
                                        {"token": "token_id:23", "logprob": -0.0000000000012345, "bytes": None},
                                        {"token": "token_id:4", "logprob": -30.5, "bytes": None},
                                    ],
                                },
                            ]
                        },
                        "weight_versions": [{"version": "default", "start": 0, "end": 2}],
                        "routed_experts": None,
                    }
                ],
                "prompt_logprobs": None,
                "prompt_token_ids": None,
                "kv_transfer_params": None,
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 2,
                    "total_tokens": 4,
                    "prompt_tokens_details": {"cached_tokens": 1},
                    "completion_tokens_details": None,
                },
            }

    asyncio.run(scenario())


def test_generate_without_logprobs_or_filters_sends_native_defaults(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.reply = lambda payload: native_generation(payload, [17, 23], [span("default", 0, 2)])
            body = {"token_ids": [5, 11], "sampling_params": {"max_tokens": 2, "top_k": 0}}
            response = await client.post(GENERATE, json=body)
            assert response.status_code == 200, response.text
            sent = native.made("generate")[0]
            assert sent["return_logprob"] is False and "top_logprobs_num" not in sent
            assert "top_k" not in sent["sampling_params"] and "stop" not in sent["sampling_params"]
            choice = response.json()["choices"][0]
            assert choice["logprobs"] is None
            assert (choice["finish_reason"], choice["stop_reason"]) == ("length", None)
            assert response.json()["usage"]["prompt_tokens_details"] is None
            assert response.json()["request_id"] == sent["rid"]

    asyncio.run(scenario())


def test_filtered_action_top_alternatives_use_token_wire_floor(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.reply = lambda payload: native_generation(
                payload,
                [17],
                [span("default", 0, 1)],
                logprobs=[0.0],
                top=[[(0.0, 17, None), (-3.4028234663852886e38, 37, None)]],
            )
            result = await client.post(GENERATE, json=generate_body(top_k=1, temperature=0.8, logprobs=2))
            assert result.status_code == 200
            (row,) = result.json()["choices"][0]["logprobs"]["content"]
            assert row["logprob"] == 0.0
            assert [(entry["token"], entry["logprob"]) for entry in row["top_logprobs"]] == [
                ("token_id:17", 0.0),
                ("token_id:37", -9999.0),
            ]

    asyncio.run(scenario())


@pytest.mark.parametrize("sampling", [{}, {"prompt_logprobs": 1}])
def test_out_of_vocabulary_prompt_does_not_reach_the_engine(tmp_path, sampling):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            reply = await client.post(GENERATE, json=generate_body({"token_ids": [native.vocab_size]}, **sampling))
            assert reply.status_code == 400
            assert native.made("generate") == []

    asyncio.run(scenario())


def test_request_seed_forwarding_and_independent_unseeded_draws(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):

            async def generate(params):
                return await client.post(GENERATE, json=generate_body({"request_id": "same-public-id"}, **params))

            for seed, expected in [(0, 0), (-2, -2), (2**63, -(2**63)), (2**64 - 1, -1)]:
                responses = await asyncio.gather(generate({"seed": seed}), generate({"seed": seed}))
                assert all(response.status_code == 200 for response in responses)
                assert [p["sampling_params"]["sampling_seed"] for p in native.made("generate")[-2:]] == [
                    expected,
                    expected,
                ]
            responses = await asyncio.gather(generate({}), generate({}), generate({"seed": -1}))
            assert all(response.status_code == 200 for response in responses)
            assert all("sampling_seed" not in p["sampling_params"] for p in native.made("generate")[-3:])

    asyncio.run(scenario())


@pytest.mark.parametrize("prompt_k,action_k", [(0, None), (2, 1), (1, 2)])
def test_prompt_scoring_returns_exact_ids_and_separate_top_k(tmp_path, prompt_k, action_k):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            # The real model's last vocabulary ID is displayed as zero by pinned SGLang.
            # Its score must be gathered for 999, even when that token falls outside top-k.
            def reply(payload):
                assert payload["input_ids"] == [5, 999, 11]
                assert payload["return_logprob"] and payload["logprob_start_len"] == 0
                assert payload.get("top_logprobs_num", 0) == max(prompt_k, action_k or 0)
                return native_generation(
                    payload,
                    [17],
                    [span("default", 0, 1)],
                    logprobs=[-0.91],
                    top=[[(-0.4, 7, None), (-0.91, 17, None)]],
                    input_token_logprobs=[(None, 5, None), (-9.5, 0, None), (-0.37, 11, None)],
                    input_top_logprobs=[None, [(-0.7, 5, None), (-1.2, 6, None)], [(-0.37, 11, None), (-1.8, 6, None)]],
                )

            native.reply = reply
            request = generate_body(
                {"token_ids": [5, 999, 11], "return_token_ids": True}, prompt_logprobs=prompt_k, logprobs=action_k
            )
            response = await client.post(GENERATE, json=request)
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["prompt_token_ids"] == [5, 999, 11]
            rows = body["prompt_logprobs"]
            assert rows[0] is None
            assert rows[1]["999"] == {"logprob": -9.5, "rank": None}
            assert list(rows[1]) == ["999", "5", "6"][: 1 + prompt_k]
            assert rows[2]["11"] == {"logprob": -0.37, "rank": 1 if prompt_k else None}
            actions = body["choices"][0]["logprobs"]
            if action_k is None:
                assert actions is None
            else:
                (action,) = actions["content"]
                assert action["logprob"] == -0.91
                assert [a["token"] for a in action["top_logprobs"]] == ["token_id:7", "token_id:17"][:action_k]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "rows",
    [
        [(None, 5, None)],  # truncated
        [(0.0, 5, None), (-0.4, 11, None)],  # invented first-token score
        [(None, 5, None), (-0.4, 17, None)],  # wrong target
    ],
)
def test_rejects_incomplete_or_shifted_prompt_scores(tmp_path, rows):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.reply = lambda p: native_generation(p, [17], [span("default", 0, 1)], input_token_logprobs=rows)
            response = await client.post(GENERATE, json=generate_body(prompt_logprobs=0, logprobs=None))
            assert (response.status_code, response.json()["error"]["type"]) == (502, "native_contract_violation")

    asyncio.run(scenario())


def test_prompt_scoring_retries_across_weight_adoption(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.gate = asyncio.Event()

            def score(p):
                return native_generation(
                    p, [17], [span("7", 0, 1)], input_token_logprobs=[(None, 5, None), (-2.75, 11, None)]
                )

            native.reply = score
            body = generate_body(prompt_logprobs=0, logprobs=None)
            assert (await client.post("/init_broadcaster", json=INIT)).status_code == 200
            pending = asyncio.create_task(client.post(GENERATE, json=body))
            await until(lambda: native.made("generate"))
            assert (await client.post("/pause")).status_code == 200
            assert (await client.post(GENERATE, json=body)).status_code == 503
            await advance(client, 7)
            assert (await client.post("/resume")).status_code == 200
            native.gate.set()
            assert (await pending).status_code == 503
            retry = await client.post(GENERATE, json=body)
            assert retry.status_code == 200
            assert retry.json()["prompt_logprobs"] == [None, {"11": {"logprob": -2.75, "rank": None}}]

    asyncio.run(scenario())


def test_generate_rejects_stale_unknown_or_malformed_weight_spans(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            await paused_replica(client)
            await advance(client, 7)
            assert (await client.post("/resume")).status_code == 200

            native.reply = lambda payload: native_generation(
                payload, [17, 23], [span("7", 0, 2)], logprobs=[-0.5, -0.25]
            )
            accepted = await client.post(GENERATE, json=generate_body())
            assert accepted.status_code == 200, accepted.text
            assert accepted.json()["choices"][0]["weight_versions"] == [span("7", 0, 2)]

            bad_spans = [
                None,  # label only: must not be expanded into a synthetic span
                [],
                [span("default", 0, 2)],  # older than the version live at admission
                [span("8", 0, 2)],  # never committed by this replica
                [span("7", 0, 1)],  # does not cover every token
                [span("7", 0, 3)],  # covers more than was sampled
                [span("7", 1, 2)],  # gap at the start
                [span("7", 0, 1), span("7", 1, 2)],  # repeated label
                [span("7", 0, 1), span("default", 1, 2)],  # out of commit order
                [{"version": 7, "start": 0, "end": 2}],
                [{"version": "7", "start": 0}],
            ]
            for spans in bad_spans:
                native.reply = lambda payload, spans=spans: native_generation(
                    payload, [17, 23], spans, logprobs=[-0.5, -0.25], weight_version="7"
                )
                response = await client.post(GENERATE, json=generate_body())
                assert response.status_code == 502, (spans, response.text)
                assert response.json()["error"]["type"] == "native_contract_violation"

            native.reply = lambda payload: native_generation(
                payload, [17, 23], [span("7", 0, 2)], logprobs=[-0.5, -0.25], weight_version="default"
            )
            assert (await client.post(GENERATE, json=generate_body())).status_code == 502

    asyncio.run(scenario())


def test_generate_rejects_misaligned_results_native_aborts_and_engine_errors(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            good = [span("default", 0, 2)]
            replies = [
                lambda p: native_generation(p, [17, 23], good),  # logprobs requested but absent
                lambda p: native_generation(p, [17, 23], good, logprobs=[-0.5]),
                lambda p: native_generation(
                    p, [17, 23], good, output_token_logprobs=[[-0.5, 17, None], [-0.25, 24, None]]
                ),
                lambda p: native_generation(
                    p, [17, 23], good, output_token_logprobs=[[-0.5, 17, None], [None, 23, None]]
                ),
                lambda p: native_generation(p, [17, 23], good, logprobs=[-0.5, 0.75]),
                lambda p: native_generation(p, [17, 23], good, logprobs=[-0.5, -0.25], completion_tokens=3),
                lambda p: native_generation(p, [17, 23], good, logprobs=[-0.5, -0.25], prompt_tokens=9),
                lambda p: native_generation(p, [17, 23], good, logprobs=[-0.5, -0.25], id="someone-else"),
                lambda p: native_generation(
                    p, [17, 23], good, logprobs=[-0.5, -0.25], finish={"type": "abort", "message": "x"}
                ),
                lambda p: native_generation(p, [17, 23], good, logprobs=[-0.5, -0.25], finish={"type": "mystery"}),
                lambda p: native_generation(p, [], [span("default", 0, 0)], logprobs=[]),
                lambda p: [native_generation(p, [17, 23], good, logprobs=[-0.5, -0.25])],
            ]
            for index, reply in enumerate(replies):
                native.reply = reply
                response = await client.post(GENERATE, json=generate_body())
                assert response.status_code == 502, (index, response.text)

            native.reply = lambda p: native_generation(p, [17, 23], good, logprobs=[-0.5, -0.25])
            missing_top = await client.post(GENERATE, json=generate_body(logprobs=2))
            assert missing_top.status_code == 502
            native.reply = lambda p: ValueError("input is longer than the context")
            too_long = await client.post(GENERATE, json=generate_body())
            assert too_long.status_code == 400
            assert "longer than the context" in too_long.json()["error"]["message"]
            native.reply = lambda p: RuntimeError("scheduler crashed")
            crashed = await client.post(GENERATE, json=generate_body())
            assert (crashed.status_code, crashed.json()["error"]["type"]) == (502, "native_error")
            assert (await client.get("/health")).json() == {"status": "ok"}

    asyncio.run(scenario())


def test_default_generation_uses_the_native_context_budget_and_sampler():
    for sampling in ({}, {"max_tokens": None, "seed": None}, {"seed": -1}):
        request = protocol.GenerateRequest(token_ids=[3], sampling_params=sampling)
        native = protocol.build_native_generate(request, served_model="policy", rid="r", weight_version="default")
        assert native["sampling_params"]["max_new_tokens"] is None
        assert "sampling_seed" not in native["sampling_params"]


def test_bridged_turn_routing_offset_leaves_dense_native_arguments_unchanged():
    def native_args(sampling):
        request = protocol.GenerateRequest(token_ids=[5, 11, 7], sampling_params=sampling)
        return protocol.build_native_generate(request, served_model="policy", rid="r", weight_version="default")

    baseline = native_args({})
    for offset in (None, 0, 2, 3):
        assert native_args({"routed_experts_prompt_start": offset}) == baseline


def test_generate_declares_unsupported_paths_without_calling_native(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            sampling_cases = [
                {"n": 2},
                {"prompt_logprobs": 21},
                {"seed": 2**64},
                {"seed": -(2**63) - 1},
                {"logit_bias": {"5": 1.0}},
                {"structured_outputs": {"json": {}}},
                {"allowed_token_ids": [1]},
                {"routed_experts_prompt_start": -1},
                {"routed_experts_prompt_start": 3},
                {"routed_experts_prompt_start": True},
                {"routed_experts_prompt_start": 1.5},
                {"routed_experts_prompt_start": "1"},
                {"return_routed_experts": True},
                {"made_up_knob": 1},
                {"logprobs": 21},
                {"top_p": 0},
                {"temperature": "1"},
                {"max_tokens": 2, "min_tokens": 3},
                {"stop": [""]},
            ]
            for sampling in sampling_cases:
                response = await client.post(GENERATE, json=generate_body(**sampling))
                assert response.status_code == 400, (sampling, response.text)
            top_level_cases = [
                ({"stream": True}, 400),
                ({"model": "adapter-a"}, 404),
                ({"priority": 5}, 400),
                ({"features": {"image": "x"}}, 400),
                ({"kv_transfer_params": {"a": 1}}, 400),
                ({"token_ids": []}, 400),
                ({"token_ids": [-1]}, 400),
                ({"token_ids": [True]}, 400),
                ({"request_id": "bad id!"}, 400),
            ]
            for top_level, status in top_level_cases:
                response = await client.post(GENERATE, json=generate_body(top_level))
                assert response.status_code == status, (top_level, response.text)
            assert native.calls == []

    asyncio.run(scenario())


def test_active_and_queued_requests_use_their_dispatch_policy_across_two_updates(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            body = generate_body({"cache_salt": "same-branch"})
            old_salt = protocol.derive_cache_salt("default", "same-branch")
            new_salt = protocol.derive_cache_salt("8", "same-branch")
            mixed = [span("default", 0, 1), span("8", 1, 2)]
            current = [span("8", 0, 2)]
            native.gate = asyncio.Event()
            native.reply = lambda payload: native_generation(
                payload, [17, 23], mixed if payload["cache_salt"] == old_salt else current, logprobs=[-0.5, -0.25]
            )
            assert (await client.post("/init_broadcaster", json=INIT)).status_code == 200
            pending = asyncio.create_task(client.post(GENERATE, json=body))
            await until(lambda: native.made("generate"))

            assert (await client.post("/pause", params={"mode": "keep", "clear_cache": "false"})).status_code == 200
            queued = asyncio.create_task(client.post(GENERATE, json=body))
            await until(lambda: native.app.state.controller.active_versions.total() == 2)
            await advance(client, 7)
            await advance(client, 8)
            assert native.app.state.controller.versions == ["default", "7", "8"]
            assert [p["cache_salt"] for p in native.made("generate")] == [old_salt]
            assert (await client.post("/resume")).status_code == 200
            native.gate.set()
            first, second = await asyncio.gather(pending, queued)
            fresh = await client.post(GENERATE, json=body)
            for response, expected in ((first, mixed), (second, current), (fresh, current)):
                assert response.status_code == 200, response.text
                assert response.json()["choices"][0]["weight_versions"] == expected
            assert [p["cache_salt"] for p in native.made("generate")] == [old_salt, new_salt, new_salt]
            assert native.app.state.controller.versions == ["8"]

    asyncio.run(scenario())


def test_queued_request_rejects_native_spans_from_before_its_first_dispatch(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            await paused_replica(client)
            queued = asyncio.create_task(client.post(GENERATE, json=generate_body()))
            await until(lambda: native.app.state.controller.active_versions.total() == 1)
            await advance(client, 7)
            assert (await client.post("/resume")).status_code == 200
            # The double returns valid-looking tokens attributed to the old policy.
            response = await queued
            assert (response.status_code, response.json()["error"]["type"]) == (502, "native_contract_violation")
            assert native.made("generate")[0]["cache_salt"] == protocol.derive_cache_salt("7", None)

    asyncio.run(scenario())


# ----------------------------------------------------------------------
# Cancellation: client disconnect and shutdown
# ----------------------------------------------------------------------
def test_disconnect_cancels_only_its_own_native_generation(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.gate = asyncio.Event()
            gone = Caller(native.app)
            await until(lambda: len(native.made("generate")) == 1)
            kept = Caller(native.app)
            await until(lambda: len(native.made("generate")) == 2)
            doomed, alive = (payload["rid"] for payload in native.made("generate"))
            assert doomed.startswith("pv-") and doomed != alive

            gone.hang_up()
            await gone.task
            assert gone.status == 499
            await until(lambda: native.dropped)
            assert native.dropped == [doomed]

            native.gate.set()
            await kept.task
            assert kept.status == 200
            assert native.dropped == [doomed]
            assert not native.app.state.controller.active_versions

    asyncio.run(scenario())


def test_disconnect_before_admission_never_reaches_native(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            caller = Caller(native.app, connected=False)
            await caller.task
            assert caller.status == 499
            assert native.calls == []
            assert not native.app.state.controller.active_versions

    asyncio.run(scenario())


def test_disconnects_while_paused_cancel_dispatched_and_retained_generations_and_release_their_version(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            controller = native.app.state.controller
            native.gate = asyncio.Event()
            assert (await client.post("/init_broadcaster", json=INIT)).status_code == 200
            dispatched = Caller(native.app)
            await until(lambda: len(native.made("generate")) == 1)
            assert (await client.post("/pause", params={"mode": "keep", "clear_cache": "false"})).status_code == 200
            retained = Caller(native.app)
            await until(lambda: controller.active_versions.total() == 2)
            (active,) = native.made("generate")

            dispatched.hang_up()
            retained.hang_up()
            await asyncio.gather(dispatched.task, retained.task)
            assert (dispatched.status, retained.status) == (499, 499)
            await until(lambda: native.dropped)
            assert native.dropped == [active["rid"]]
            assert native.made("generate") == [active] and "resume" not in native.names()
            assert not controller.active_versions

            await advance(client, 7)
            # Abandoned requests no longer pin the version they were admitted under.
            assert controller.versions == ["7"]
            assert (await client.post("/resume")).status_code == 200
            native.gate = None
            native.reply = lambda payload: native_generation(
                payload, [17, 23], [span("7", 0, 2)], logprobs=[-0.5, -0.25]
            )
            fresh = await client.post(GENERATE, json=generate_body())
            assert fresh.status_code == 200, fresh.text
            assert fresh.json()["choices"][0]["weight_versions"] == [span("7", 0, 2)]

    asyncio.run(scenario())


def test_shutdown_cancels_retained_generations_after_the_native_drain_grace(tmp_path, monkeypatch):
    monkeypatch.setattr("prime_rl.inference.sglang.server.DRAIN_GRACE_S", 0.02)

    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            native.gate = asyncio.Event()
            abandoned = Caller(native.app)
            await until(lambda: len(native.made("generate")) == 1)
            waiting = Caller(native.app)
            await until(lambda: len(native.made("generate")) == 2)
            first, second = (payload["rid"] for payload in native.made("generate"))
            abandoned.task.cancel()  # what uvicorn does when its graceful timeout expires
            await asyncio.wait({abandoned.task})
            await until(lambda: native.dropped == [first])

            controller = native.app.state.controller
            native.alive = False
            controller.engine_state_changed()
            deadline = controller._drain_timer
            controller.engine_state_changed()
            assert deadline is controller._drain_timer and not waiting.task.done()
            await asyncio.wait_for(waiting.task, 2)
            assert waiting.status == 503
            assert native.dropped == [first, second]
            assert native.made("finish_request_drain") == [controller._rid_prefix]
            await controller.shutdown()
            refused = await client.post(GENERATE, json=generate_body())
            assert (refused.status_code, refused.json()["error"]["type"]) == (503, "shutting_down")
            assert len(native.made("generate")) == 2

    asyncio.run(scenario())


def test_shutdown_settles_an_in_flight_publication(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            await paused_replica(client)
            native.update_gate = asyncio.Event()
            update = asyncio.create_task(advance(client, 7))
            await until(lambda: len(native.applies()) == 1)
            controller = native.app.state.controller
            await controller.shutdown()
            with pytest.raises(asyncio.CancelledError):
                await update
            assert controller.weight_info()["state"] == "failed"
            assert controller.weight_info()["last_committed_weight_version"] == "default"
            assert (await client.post("/resume")).status_code == 503

    asyncio.run(scenario())


# ----------------------------------------------------------------------
# Fixed surface
# ----------------------------------------------------------------------
def test_models_unsupported_routes_and_no_generic_proxy(tmp_path):
    async def scenario():
        async with harness(tmp_path) as (client, native, _):
            models = (await client.get("/v1/models")).json()
            assert (await client.post("/elastic_control", json={})).status_code == 409
            assert models["object"] == "list"
            assert [card["id"] for card in models["data"]] == ["policy"]
            for path in (
                "/load_lora_adapter",
                "/unload_lora_adapter",
                "/v1/completions",
                "/v1/chat/completions",
            ):
                response = await client.post(path, json={})
                assert response.status_code == 501, path
                assert response.json()["error"]["type"] == "unsupported"
            for path in (
                "/generate",
                "/update_weights_from_tensor",
                "/update_weights_from_disk",
                "/flush_cache",
                "/docs",
                "/openapi.json",
            ):
                assert (await client.post(path, json={})).status_code in (404, 405), path
            assert native.calls == []

    asyncio.run(scenario())


def test_optional_front_end_api_key_guards_everything_but_health(tmp_path):
    async def scenario():
        async with harness(tmp_path, api_key="secret") as (client, native, _):
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/weight_info")).status_code == 401
            assert (await client.post("/pause")).status_code == 401
            assert (await client.post(GENERATE, json=generate_body())).status_code == 401
            wrong = await client.get("/weight_info", headers={"Authorization": "Bearer nope"})
            assert wrong.status_code == 401
            right = await client.get("/weight_info", headers={"Authorization": "Bearer secret"})
            assert right.status_code == 200
            assert native.calls == []

    asyncio.run(scenario())


def test_sglang_sampler_head_requests_128_ranks_without_truncating_the_policy(tmp_path):
    import base64

    import numpy as np

    async def run():
        async with harness(tmp_path) as (client, native, _):
            logits = np.linspace(-3, 3, 256, dtype=np.float32)
            scaled = logits / 0.65
            scores = scaled - np.log(np.exp(scaled).sum())
            ids = np.argsort(scores)[::-1][:128]

            def reply(payload):
                assert payload["top_logprobs_num"] == 128 and payload["return_logprob"]
                assert "top_k" not in payload["sampling_params"] and payload["sampling_params"]["temperature"] == 0.65
                return native_generation(
                    payload,
                    [7],
                    [span("default", 0, 1)],
                    logprobs=[float(scores[7])],
                    top=[[[float(scores[i]), int(i), None] for i in ids]],
                )

            native.reply = reply
            extra = {"score_centering_top_k": 128}
            result = await client.post(GENERATE, json=generate_body(temperature=0.65, extra_args=extra, logprobs=1))
            assert result.status_code == 200, result.text
            body = result.json()
            (choice,) = body["choices"]
            assert body["prompt_token_ids"] == [5, 11] and choice["token_ids"] == [7]
            head = choice["sampler_head"]
            assert head["shape"] == [1, 128]
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(head["ids"]), "<i4"), ids)
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(head["logprobs"]), "<f4"), scores[ids])
            for invalid in ({"top_p": 0.9, "extra_args": extra}, {"extra_args": {"sampler_replay": True}}):
                rejected = await client.post(GENERATE, json=generate_body(**invalid))
                assert rejected.status_code == 400
            assert len(native.made("generate")) == 1

    asyncio.run(run())
