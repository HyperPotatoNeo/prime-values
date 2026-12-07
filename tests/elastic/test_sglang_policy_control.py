"""Managed SGLang HTTP requests through the real owner, membership gate and policy controller."""

import asyncio
import json
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI, InternalServerError

from prime_rl.inference.sglang.protocol import GenerateRequest, ProtocolError, derive_cache_salt
from prime_rl.inference.sglang.server import Settings, create_app
from prime_rl.utils.client import prefill_logprobs

from . import test_policy_pool as shared

serving = shared.serving


class Native:
    vocab_size = 128

    def __init__(self):
        self.version = "default"
        self.calls = []
        self.salts = []
        self.load_started = asyncio.Event()
        self.finish_load = asyncio.Event()
        self.last_token = asyncio.Event()
        self.return_token = asyncio.Event()
        self.return_token.set()
        self.fail = False

    def accepting(self):
        return True

    async def probe(self):
        return True

    async def pause(self, *, kv_on_update):
        assert kv_on_update == "keep"
        self.calls.append("pause")

    async def resume(self):
        self.calls.append("resume")

    async def label_weights(self, version):
        self.calls.append("label " + version)
        self.version = version

    async def load_weights(self, path, version, *, flush_cache):
        assert flush_cache is False
        # The owner verified the inventory and pinned these actual bytes for this reader.
        assert (Path(path) / "weights.bin").read_bytes() == f"weights-{version}".encode()
        self.calls.append("load " + version)
        self.load_started.set()
        await self.finish_load.wait()
        if self.fail:
            raise RuntimeError("one rank failed to reload")
        self.version = version

    async def generate(self, payload):
        self.calls.append("generate " + self.version)
        self.salts.append(payload["cache_salt"])
        version = self.version
        self.last_token.set()
        await self.return_token.wait()
        return {
            "output_ids": [17],
            "meta_info": {
                "id": payload["rid"],
                "weight_version": version,
                "weight_versions": [(version, 0, 1)],
                "finish_reason": {"type": "length"},
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "input_token_logprobs": [(None, 5, None), (-2.0, 11, None)],
                "input_top_logprobs": [None, [(-0.5, 42, None)]],
            },
        }


@pytest.mark.parametrize("failed_disk", [False, True])
def test_owner_routes_only_a_released_and_attested_disk_version(serving, failed_disk):
    async def run():
        s = serving
        member = s.member("a")
        base = member["artifact"]
        native = Native()
        ctx = {
            **s.context,
            "pod_uid": member["pod_uid"],
            "incarnation": member["incarnation"],
            "serving_identity": {k: member[k] for k in ("base_model", "tokenizer", "dtype", "runtime")},
        }
        app = create_app(
            Settings(group_file=s.root / "group.json", tp_size=1, model=base["path"]),
            native=native,
            elastic_context=ctx,
        )
        commands = []
        score_waiting = asyncio.Event()

        async def record(request):
            if request.url.path == "/elastic_control":
                commands.append(json.loads(await request.aread()))

        async def record_retry(response):
            if response.status_code == 503 and "x-stainless-retry-count" in response.request.headers:
                score_waiting.set()

        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://a", event_hooks={"request": [record], "response": [record_retry]}
        ) as client:
            configs = [SimpleNamespace(base_url=member["base_url"], headers={})]
            sdk = AsyncOpenAI(api_key="EMPTY", base_url="http://a/v1", http_client=client, max_retries=0, timeout=2.0)

            async def score(ids):
                return await prefill_logprobs(sdk, base["path"], ids)

            endpoint = SimpleNamespace(admin_clients=[client], train_clients=configs, eval_clients=configs, score=score)
            s.pool.endpoint_factory = lambda record: endpoint

            async def generate(*, score=False):
                return await client.post(
                    "/inference/v1/generate",
                    json={
                        "token_ids": [5, 11],
                        "return_token_ids": True,
                        "sampling_params": {"max_tokens": 1, "prompt_logprobs": 0 if score else None},
                    },
                )

            assert (await client.get("/health")).status_code == 200
            assert (await generate()).status_code == 503
            assert (await generate(score=True)).status_code == 503
            assert (await client.post("/resume")).status_code == 409
            assert native.calls == []
            s.request([member])
            await s.pool.reconcile()
            assert native.calls == ["pause", "label 0", "resume"]
            stale = commands[0]
            assert (await generate()).json()["choices"][0]["weight_versions"] == [
                {"version": "0", "start": 0, "end": 1}
            ]
            publication = shared._publish(s, 1)
            native.fail = failed_disk
            native.return_token.clear()
            native.last_token.clear()
            old_action = asyncio.create_task(generate())
            await shared.wait_for_barrier(native.last_token, old_action)
            async with s.pool.publication_lock:
                change = asyncio.create_task(s.pool.update_weights(None, step=1))
                await shared.wait_for_barrier(native.load_started, change)
                try:
                    assert (await generate(score=True)).status_code == 503
                    # A new turn is still sent to this routable pool member. It must
                    # survive publication without sampling or pinning version zero.
                    assert await s.pool.select_train_client(Counter()) is configs[0]
                    new_action = asyncio.create_task(generate())
                    pending = asyncio.create_task(s.pool.score([5, 11]))
                    await shared.wait_for_barrier(score_waiting, pending)
                    native.return_token.set()
                    assert not new_action.done() and not old_action.done()
                    assert native.calls.count("generate 0") == 2
                    assert list(s.pool.group_pins.values()) == ["a"]
                finally:
                    native.finish_load.set()
                if failed_disk:
                    with pytest.raises(httpx.HTTPStatusError):
                        await change
                else:
                    await change
            info = (await client.get("/weight_info")).json()
            if failed_disk:
                assert (await old_action).status_code == 503
                assert (await new_action).json()["error"]["type"] == "replica_failed"
                assert info["state"] == "failed"
                assert info["last_committed_weight_version"] == "0"
                assert (await generate()).status_code == 503
                assert (await generate(score=True)).status_code == 503
                with pytest.raises(InternalServerError) as error:
                    await pending
                assert error.value.response.headers["x-should-retry"] == "false"
                assert "generate 1" not in native.calls
            else:
                old_reply = await old_action
                assert old_reply.status_code == 200
                assert old_reply.json()["choices"][0]["weight_versions"] == [{"version": "0", "start": 0, "end": 1}]
                next_reply = await new_action
                assert next_reply.status_code == 200
                assert next_reply.json()["choices"][0]["weight_versions"] == [{"version": "1", "start": 0, "end": 1}]
                assert await pending == [0.0, -2.0]
                assert info["weight_version"] == "1"
                assert info["elastic_execution"]["artifact"] == publication
                assert (await client.post("/elastic_control", json=stale)).status_code == 409
                retry = await generate(score=True)
                assert retry.status_code == 200
                assert retry.json()["choices"][0]["weight_versions"] == [{"version": "1", "start": 0, "end": 1}]
                assert retry.json()["prompt_token_ids"] == [5, 11]
                assert retry.json()["prompt_logprobs"] == [None, {"11": {"logprob": -2.0, "rank": None}}]
                assert native.calls == [
                    "pause",
                    "label 0",
                    "resume",
                    "generate 0",
                    "generate 0",
                    "pause",
                    "load 1",
                    "resume",
                    "generate 1",
                    "generate 1",
                    "generate 1",
                ]
                assert native.salts == [derive_cache_salt("0", None)] * 2 + [derive_cache_salt("1", None)] * 3

            assert s.pool.group_pins == {}

    asyncio.run(run())


@asynccontextmanager
async def released_replica(s):
    member = s.member("a")
    native = Native()
    app = create_app(
        Settings(group_file=s.root / "group.json", tp_size=1, model=member["artifact"]["path"]),
        native=native,
        elastic_context={
            **s.context,
            "pod_uid": member["pod_uid"],
            "incarnation": member["incarnation"],
            "serving_identity": {k: member[k] for k in ("base_model", "tokenizer", "dtype", "runtime")},
        },
    )
    commands = []

    async def record(request):
        if request.url.path == "/elastic_control":
            commands.append(json.loads(await request.aread()))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://a", event_hooks={"request": [record]}
    ) as client:
        configs = [SimpleNamespace(base_url=member["base_url"], headers={})]
        s.pool.endpoint_factory = lambda _: SimpleNamespace(
            admin_clients=[client], train_clients=configs, eval_clients=configs
        )
        membership = s.request([member])
        await s.pool.reconcile()
        yield app.state.controller, native, client, commands, membership


TURN = {"token_ids": [5, 11], "sampling_params": {"max_tokens": 1}}


def observe_publication_wait(controller):
    observed = asyncio.Event()
    wait = controller._wait_for_release

    async def watch(gate, watchers=None):
        observed.set()
        await wait(gate, watchers)

    controller._wait_for_release = watch
    return observed


@pytest.mark.parametrize(
    "mutation,loses_fence", [("pause", False), ("resume", False), ("resume", True), ("load_weights", True)]
)
def test_failed_mutation_or_fence_rejects_current_and_new_turns(serving, mutation, loses_fence):
    async def run():
        s = serving
        async with released_replica(s) as (controller, native, client, commands, membership):
            observed = observe_publication_wait(controller)
            entered, finish = asyncio.Event(), asyncio.Event()
            original = getattr(native, mutation)
            native.finish_load.set()
            shared._publish(s, 1)

            async def interrupted(*args, **kwargs):
                entered.set()
                await finish.wait()
                if not loses_fence:
                    raise RuntimeError("uncertain native outcome")
                await original(*args, **kwargs)
                shared.atomic_json(
                    Path(s.context["control_dir"]) / "authority.json",
                    dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2),
                )

            setattr(native, mutation, interrupted)
            async with s.pool.publication_lock:
                change = asyncio.create_task(s.pool.update_weights(None, step=1))
                await shared.wait_for_barrier(entered, change)
                queued = asyncio.create_task(client.post("/inference/v1/generate", json=TURN))
                try:
                    await shared.wait_for_barrier(observed, queued)
                    assert (await client.post("/elastic_control", json=commands[0])).status_code == 409
                    assert not queued.done()
                finally:
                    finish.set()
                if loses_fence:
                    assert await change is False
                else:
                    with pytest.raises(httpx.HTTPStatusError):
                        await change
            async with asyncio.timeout(1):
                for response in (await queued, await client.post("/inference/v1/generate", json=TURN)):
                    assert response.status_code == 503
                    assert response.json()["error"]["type"] == (
                        "policy_unavailable" if loses_fence else "replica_failed"
                    )
            assert not any(call.startswith("generate ") for call in native.calls)
            assert not controller.active_versions

            if loses_fence:
                setattr(native, mutation, original)
                membership.update(term=2, writer_term=1, revision=1, operation_id="new-owner")
                shared.atomic_json(s.pool.membership_path, membership)
                async with asyncio.timeout(3):
                    await s.pool.reconcile()
                    async with s.pool.publication_lock:
                        assert await s.pool.update_weights(None, step=1)
                    s.pool.publication_settled(1)
                    response = await client.post("/inference/v1/generate", json=TURN)
                assert response.status_code == 200
                assert response.json()["choices"][0]["weight_versions"] == [{"version": "1", "start": 0, "end": 1}]

    asyncio.run(run())


def test_bad_adoption_payload_wakes_turns_held_by_previous_pause(serving):
    async def run():
        async with released_replica(serving) as (controller, native, client, commands, _):
            pause = {**commands[-1], "action": "pause", "sequence": commands[-1]["sequence"] + 1}
            assert (await client.post("/elastic_control", json=pause)).status_code == 200
            observed = observe_publication_wait(controller)
            queued = asyncio.create_task(client.post("/inference/v1/generate", json=TURN))
            await shared.wait_for_barrier(observed, queued)
            artifact = shared._publish(serving, 1, lambda shard: shard.write_bytes(b"damaged-1"))
            adopt = {
                **pause,
                "action": "adopt",
                "sequence": pause["sequence"] + 1,
                "artifact": artifact,
                "inventory_path": artifact["manifest_path"],
                "load_path": artifact["path"],
            }
            rejected = await client.post("/elastic_control", json=adopt)
            assert rejected.status_code == 409 and "weights.bin" in rejected.text
            async with asyncio.timeout(1):
                for response in (await queued, await client.post("/inference/v1/generate", json=TURN)):
                    assert response.status_code == 503 and response.json()["error"]["type"] == "policy_unavailable"
            assert native.calls == ["pause", "label 0", "resume", "pause"]

    asyncio.run(run())


def test_disconnect_timeout_and_shutdown_during_healthy_publication(serving):
    async def run():
        async with released_replica(serving) as (controller, native, client, commands, _):

            async def control(action):
                latest = max(commands, key=lambda c: c["sequence"])
                command = {**latest, "action": action, "sequence": latest["sequence"] + 1}
                response = await client.post("/elastic_control", json=command)
                assert response.status_code == 200

            await control("pause")
            observed = observe_publication_wait(controller)
            surviving = asyncio.create_task(client.post("/inference/v1/generate", json=TURN))
            await shared.wait_for_barrier(observed, surviving)
            assert (await client.post("/elastic_control", json=commands[0])).status_code == 409
            observed.clear()
            gone = asyncio.Event()
            departing = asyncio.create_task(
                controller.generate(GenerateRequest.model_validate(TURN), client_gone=gone.wait)
            )
            await shared.wait_for_barrier(observed, departing)
            gone.set()
            with pytest.raises(ProtocolError) as error:
                await departing
            assert error.value.status_code == 499
            settings = controller.settings
            controller.settings = replace(settings, update_timeout_s=0.02, session_timeout_s=0.005)
            try:
                expired = await asyncio.wait_for(client.post("/inference/v1/generate", json=TURN), timeout=1)
            finally:
                controller.settings = settings
            assert expired.status_code == 503 and "timed out" in expired.json()["error"]["message"]
            assert not surviving.done()
            await control("resume")
            assert (await surviving).status_code == 200

            await control("pause")
            observed.clear()
            closing = asyncio.create_task(client.post("/inference/v1/generate", json=TURN))
            await shared.wait_for_barrier(observed, closing)
            await controller.shutdown()
            assert (await closing).json()["error"]["type"] == "shutting_down"
            assert not controller.active_versions
            assert native.calls.count("generate 0") == 1

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["release", "disconnect", "shutdown", "failure", "poison", "timeout"])
def test_revocation_after_native_completion_keeps_the_original_turn(serving, outcome):
    async def run():
        async with released_replica(serving) as (controller, native, _, _, _):
            gate = controller.elastic.gate
            complete = native.generate
            held = asyncio.Queue()
            wait = controller._wait_generation

            async def observe(operation, watchers):
                if isinstance(operation, asyncio.Future):
                    held.put_nowait(None)
                return await wait(operation, watchers)

            controller._wait_generation = observe

            async def revoke(payload):
                body = await complete(payload)
                asyncio.get_running_loop().call_soon(gate._hold_release)
                return body

            native.generate = revoke
            if outcome == "timeout":
                controller.settings = replace(controller.settings, update_timeout_s=0.1, session_timeout_s=0.01)
            gone = asyncio.Event()
            turn = asyncio.create_task(controller.generate(GenerateRequest.model_validate(TURN), gone.wait))
            async with asyncio.timeout(2):
                await held.get()
                if outcome == "release":
                    gate.finish_release(True)
                    gate._hold_release()
                    await held.get()
                    assert not turn.done()
                    gate.finish_release(True)
                    result = await turn
                    assert result["choices"][0]["weight_versions"] == [{"version": "0", "start": 0, "end": 1}]
                else:
                    if outcome == "disconnect":
                        gone.set()
                    elif outcome == "shutdown":
                        await controller.shutdown()
                    elif outcome == "failure":
                        gate.finish_release(False)
                    elif outcome == "poison":
                        controller._fail(1, "partial update")
                    with pytest.raises(ProtocolError) as failure:
                        await turn
                    assert failure.value.status_code == (499 if outcome == "disconnect" else 503)
                assert native.calls.count("generate 0") == 1
                assert not controller.active_versions

    asyncio.run(run())


@pytest.mark.parametrize("score", [False, True])
def test_publication_while_encoding_a_sampler_head(serving, monkeypatch, score):
    from prime_rl.inference.sglang import server

    async def run():
        async with released_replica(serving) as (controller, native, client, _, _):
            gate = controller.elastic.gate
            loop = asyncio.get_running_loop()
            generate = native.generate
            encode = server.build_generate_response

            async def native_head(payload):
                body = await generate(payload)
                body["meta_info"].update(
                    output_token_logprobs=[(-0.5, 17, None)], output_top_logprobs=[[(-0.5, 17, None)]]
                )
                return body

            def revoke_during_encoding(*args, **kwargs):
                loop.call_soon_threadsafe(gate._hold_release)
                return encode(*args, **kwargs)

            native.generate = native_head
            monkeypatch.setattr(server, "build_generate_response", revoke_during_encoding)
            held = observe_publication_wait(controller)
            sampling = dict(max_tokens=1, extra_args={"score_centering_top_k": 1}, prompt_logprobs=0 if score else None)
            turn = asyncio.create_task(
                client.post("/inference/v1/generate", json={**TURN, "sampling_params": sampling})
            )
            async with asyncio.timeout(2):
                if score:
                    response = await turn
                    assert response.status_code == 503 and response.json()["error"]["type"] == "policy_updating"
                else:
                    await shared.wait_for_barrier(held, turn)
                    assert not turn.done()
                    gate.finish_release(True)
                    response = await turn
                    assert response.status_code == 200
                    choice = response.json()["choices"][0]
                    assert choice["sampler_head"]["shape"] == [1, 1] and choice["token_ids"] == [17]
                    assert choice["weight_versions"] == [{"version": "0", "start": 0, "end": 1}]
            assert native.calls.count("generate 0") == 1

    asyncio.run(run())
