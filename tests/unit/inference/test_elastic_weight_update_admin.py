"""Exercise the real owned admin routes with a controlled engine, without GPUs."""

import asyncio
import json
import os
import time
from argparse import Namespace
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from prime_rl.inference.vllm import server
from prime_rl.utils.elastic_execution import serving
from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool
from prime_rl.utils.elastic_execution.serving import ServingOperationGate
from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, sha256_file


@pytest.mark.parametrize("managed", [False, True])
def test_owned_lora_disables_stock_routes_and_request_driven_resolvers(monkeypatch, managed):
    from vllm import envs
    from vllm.entrypoints.serve.lora.api_router import attach_router

    from prime_rl.inference.server import setup_vllm_env

    for name, default in {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "VLLM_USE_DEEP_GEMM": "0",
        "VLLM_MOE_USE_DEEP_GEMM": "0",
    }.items():
        monkeypatch.setenv(name, os.environ.get(name, default))
    monkeypatch.setenv("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "True")
    if managed:
        monkeypatch.setenv("PRIME_ELASTIC_CONTEXT", "/owned/role.json")
    else:
        monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    setup_vllm_env(SimpleNamespace(enable_lora=True, use_deep_gemm=False, log=SimpleNamespace(json_logging=False)))
    assert envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING is not managed
    if managed:
        app = FastAPI()
        attach_router(app)
        assert not any("lora_adapter" in route.path for route in app.routes)


def typed_refusal(response, command, code, *, observed_term):
    """A typed wait marker on the wire, exactly as the orchestrator pool classifies it."""
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == code and detail["request_term"] == command["term"]
    assert detail["observed_term"] == observed_term
    for key in ("run_uid", "attempt_uid", "pod_uid", "incarnation", "unit_uid", "operation_id"):
        assert detail[key] == command[key]
    assert PolicyMembershipPool._projection_marker(response, command) == code


def untyped_refusal(response, command):
    """An ordinary refusal keeps vLLM's error envelope; the pool raises instead of retrying."""
    assert response.status_code == 409 and isinstance(response.json()["error"]["message"], str)
    assert PolicyMembershipPool._projection_marker(response, command) is None
    with pytest.raises(httpx.HTTPStatusError):
        response.raise_for_status()


@pytest.mark.parametrize("kind", ["base", "full", "lora"])
def test_owned_admin_routes_attest_actual_adoption_and_reject_unfenced_updates(tmp_path, kind, monkeypatch):
    def publish(step, name):
        root = tmp_path / name
        root.mkdir()
        (root / "weights.bin").write_bytes(b"immutable fixture weights %d" % step)
        identity = dict(
            run_uid="run", attempt_uid="attempt", term=1, generation=0, step=step, kind=kind, base_model="model"
        )
        manifest_path = tmp_path / f"{name}.manifest.json"
        atomic_json(manifest_path, artifact_manifest(root, ["weights.bin"], identity=identity), immutable=True)
        return root, dict(
            schema_version=1,
            **identity,
            path=str(root),
            manifest_path=str(manifest_path),
            sha256=sha256_file(manifest_path),
        )

    async def check():
        step = 0 if kind == "base" else 1
        root, artifact = publish(step, "artifact")
        serving_identity = dict(base_model="model", tokenizer="tokenizer", dtype="bfloat16", runtime="digest")
        context = dict(
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            pod_uid="pod",
            incarnation="process",
            control_dir=str(tmp_path),
            serving_identity=serving_identity,
        )
        atomic_json(tmp_path / "authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1))
        atomic_json(
            tmp_path / "policy-membership.json",
            dict(
                schema_version=1,
                run_uid="run",
                attempt_uid="attempt",
                term=1,
                generation=0,
                revision=0,
                members=[dict(unit_uid="unit", pod_uid="pod", incarnation="process")],
            ),
        )
        events, state = [], {"paused": False, "version": "default"}

        async def pause_generation(*, mode, clear_cache):
            assert mode == "keep" and clear_cache is False
            if state.get("engine_error"):
                raise RuntimeError("engine core died")
            state["paused"] = True
            events.append("pause")
            if fence := state.pop("fence_after_pause", None):
                fence()  # a membership fence commits while the paused engine's command is still in flight

        async def resume_generation():
            assert state["version"] == str(step)
            state["paused"] = False
            events.append("resume")

        async def is_paused():
            return state["paused"]

        async def collective_rpc(method, args):
            assert state["paused"]
            assert method == "update_weights_from_path" and args == (str(root),)
            events.append("full")

        async def label(value):
            state["version"] = value
            events.append("label")

        async def version():
            return state["version"]

        async def lora_loader(request):
            assert state["paused"] and request.load_inplace
            assert request.lora_name == "adapter" and request.lora_path == str(root)
            events.append("lora")
            return {"status": "ok"}

        from vllm.entrypoints.serve.exception_handling.register import init_exception_handler

        # vLLM's own exception handlers, as its build_app registers them around this router.
        app = FastAPI()
        app.state.args = Namespace(log_error_stack=False)
        init_exception_handler(app)
        app.include_router(server.router)
        app.state.engine_client = SimpleNamespace(
            pause_generation=pause_generation,
            resume_generation=resume_generation,
            is_paused=is_paused,
            collective_rpc=collective_rpc,
            update_weight_version=label,
            get_weight_version=version,
        )
        app.state.openai_serving_models = SimpleNamespace(load_lora_adapter=lora_loader, lora_requests={})
        app.state.elastic_execution_gate = ServingOperationGate(context, str(root))
        command = dict(
            schema_version=2,
            source="direct-caller",
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            operation_id="publish",
            membership_revision=0,
            publication_hold=False,
            closed_step=None,
            unit_uid="unit",
            pod_uid="pod",
            incarnation="process",
            serving_identity=serving_identity,
            artifact=artifact,
            load_path=str(root),
            lora_name="adapter",
        )
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://engine") as client:
            for path, body in [
                ("/pause", {}),
                ("/resume", {}),
                ("/update_weights", {"weight_version": 1}),
                ("/load_lora_adapter", {"lora_name": "adapter", "lora_path": str(root)}),
            ]:
                response = await client.post(path, json=body)
                assert response.status_code == 409
            assert events == []

            def numbered(sequence, action, **changed):
                return {**command, "sequence": sequence, "action": action, **changed}

            # One caller's numbered commands; the second adopt is the same command delivered again.
            for sequence, action in ((1, "pause"), (2, "adopt"), (2, "adopt"), (3, "resume")):
                response = await client.post("/elastic_control", json=numbered(sequence, action))
                response.raise_for_status()
            response = await client.get("/weight_info")
            assert response.json()["elastic_execution"]["artifact"] == artifact
            # The real route answers late copies of older commands, an unnumbered command, the
            # unordered schema and another caller with 409; none reaches the engine or the attestation.
            for refused in (
                numbered(1, "pause"),
                numbered(2, "adopt"),
                {**command, "action": "pause"},
                numbered(4, "pause", schema_version=1),
                numbered(4, "pause", source="another-caller"),
            ):
                response = await client.post("/elastic_control", json=refused)
                untyped_refusal(response, refused)
            response = await client.get("/weight_info")
            assert response.json()["elastic_execution"]["artifact"] == artifact and not state["paused"]
            command["sequence"] = 4
            if kind != "full":
                # An engine failure stays a server error, never a refusal the pool could retry. A failed
                # mutation fences the gate for good, so the full case keeps its gate for the fence checks.
                state["engine_error"] = True
                response = await client.post("/elastic_control", json=numbered(4, "pause"))
                assert response.status_code == 500 and response.json()["error"]["type"] == "InternalServerError"
                with pytest.raises(httpx.HTTPStatusError):
                    response.raise_for_status()
            if kind == "full":
                lagged = {**command, "action": "pause", "generation": 1, "membership_revision": 1}
                response = await client.post("/elastic_control", json=lagged)
                typed_refusal(response, lagged, "MEMBERSHIP_SUPERSEDED", observed_term=1)
                assert response.json()["detail"]["observed_revision"] == 0
                response = await client.post("/elastic_control", json={**lagged, "term": 2})
                untyped_refusal(response, {**lagged, "term": 2})

                # These are distinct supervisor projections. Exercise the real
                # route's HTTP 409 marker while the orchestrator's grant lags.
                local_authority = tmp_path / "orchestrator-authority.json"
                atomic_json(local_authority, dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1))
                pool = PolicyMembershipPool(
                    {
                        **context,
                        "authority_path": str(local_authority),
                        "canonical_dir": str(tmp_path / "canonical"),
                        "scratch_dir": str(tmp_path / "scratch"),
                        "deadline": time.time() + 30,
                    },
                    "model",
                    lambda member: pytest.fail("Existing endpoint only"),
                )
                pool.members = {
                    "unit": {"state": "routable", "pod_uid": "pod", "incarnation": "process", **serving_identity}
                }
                pool.revision = 0
                pool.endpoints = {"unit": SimpleNamespace(admin_clients=[client])}
                atomic_json(tmp_path / "canonical/policy-publications/step_1.json", artifact, immutable=True)
                observed = asyncio.Event()
                answers = []

                async def response_hook(response):
                    if response.request.url.path == "/elastic_control":
                        await response.aread()
                        answers.append((response, json.loads(response.request.content)))
                        observed.set()

                client.event_hooks["response"].append(response_hook)
                # A fence (revision 1, hold, closed step) commits while a pause is in flight.
                fence = tmp_path / "policy-membership.json"
                committed = fence.read_bytes()
                advanced = {**json.loads(committed), "revision": 1, "publication_hold": True, "closed_step": 1}
                # Membership changes while the pause verifies the new publication.
                # The gate's post-hash check answers MEMBERSHIP_ADVANCED before the engine pauses.
                verify = serving.verify_weight_manifest

                def verify_then_fence(path, manifest):
                    result = verify(path, manifest)
                    atomic_json(fence, advanced)
                    return result

                monkeypatch.setattr(serving, "verify_weight_manifest", verify_then_fence)
                root2, artifact2 = publish(2, "artifact-2")
                hashed = numbered(5, "pause", artifact=artifact2, load_path=str(root2))
                response = await client.post("/elastic_control", json=hashed)
                typed_refusal(response, hashed, "MEMBERSHIP_ADVANCED", observed_term=1)
                assert not state["paused"] and events[-1] == "resume"
                monkeypatch.undo()
                fence.write_bytes(committed)
                # In the window after the pause, the gate's post-pause check answers the same way.
                state["fence_after_pause"] = lambda: atomic_json(fence, advanced)
                response = await client.post("/elastic_control", json=numbered(6, "pause"))
                typed_refusal(response, numbered(6, "pause"), "MEMBERSHIP_ADVANCED", observed_term=1)
                assert response.json()["detail"]["observed_revision"] == 1 and state["paused"]
                # The pool sending under the superseded revision treats it as superseded.
                assert await asyncio.wait_for(pool.update_weights(None, step=1), timeout=5) is False
                assert len(answers) == 3
                typed_refusal(*answers[2], "MEMBERSHIP_ADVANCED", observed_term=1)
                fence.write_bytes(committed)
                atomic_json(
                    tmp_path / "authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2)
                )
                answers.clear()
                observed.clear()
                updating = asyncio.create_task(pool.update_weights(None, step=1))
                await asyncio.wait_for(observed.wait(), timeout=2)
                typed_refusal(*answers[0], "OWNER_GRANT_SUPERSEDED", observed_term=2)
                assert not updating.done() and pool.term == 1
                atomic_json(local_authority, dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2))
                assert await asyncio.wait_for(updating, timeout=2) is False
        adopted = ["pause", "label", "resume"] if kind == "base" else ["pause", kind, "label", "resume"]
        assert events == adopted + (["pause"] if kind == "full" else [])

    asyncio.run(check())
