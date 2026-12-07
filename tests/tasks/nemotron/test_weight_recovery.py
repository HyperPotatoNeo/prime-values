"""Fault injection for lost weight-update requests and acknowledgements."""

import asyncio

import httpx
import pytest

from prime_rl.utils.client import update_weights
from prime_rl.utils.weight_update import WeightUpdateConflict, WeightUpdateCoordinator


@pytest.mark.parametrize("lost", ["request", "response"])
def test_filesystem_update_survives_lost_connection(tmp_path, lost):
    async def check():
        coordinator = WeightUpdateCoordinator()
        state = dict(version="19", loads=0, posts=0, paused=False)

        async def transport(request):
            path = request.url.path
            if path == "/pause":
                state["paused"] = True
            elif path == "/resume":
                assert state["version"] == "20"
                state["paused"] = False
            elif path == "/weight_info":
                return httpx.Response(200, json=dict(weight_version=state["version"], idempotent_weight_updates=True))
            elif path == "/update_weights":
                state["posts"] += 1
                if lost == "request" and state["posts"] == 1:
                    raise httpx.ReadError("request lost", request=request)

                async def adopt():
                    assert state["paused"]
                    state["loads"] += 1
                    state["version"] = "20"

                await coordinator.run(str(tmp_path), 20, adopt)
                if lost == "response" and state["posts"] == 1:
                    raise httpx.ReadError("acknowledgement lost", request=request)
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport), base_url="http://policy") as client:
            await update_weights([client], tmp_path, step=20)
        assert state == dict(version="20", loads=1, posts=2, paused=False)

    asyncio.run(check())


def test_disconnect_does_not_cancel_load_or_allow_overlapping_versions():
    async def check():
        coordinator = WeightUpdateCoordinator()
        started, finish = asyncio.Event(), asyncio.Event()
        calls = []

        async def adopt():
            calls.append(20)
            started.set()
            await finish.wait()

        request = asyncio.create_task(coordinator.run("/step20", 20, adopt))
        await started.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        with pytest.raises(WeightUpdateConflict):
            await coordinator.run("/step21", 21, adopt)
        retry = asyncio.create_task(coordinator.run("/step20", 20, adopt))
        finish.set()
        await retry
        await coordinator.run("/step20", 20, adopt)
        assert calls == [20]
        with pytest.raises(WeightUpdateConflict):
            await coordinator.run("/different-path", 20, adopt)

    asyncio.run(check())


@pytest.mark.parametrize("adopted", [False, True])
def test_nccl_lost_response_never_repeats_collective(adopted):
    async def check():
        state = dict(posts=0, version="19", resumed=False)

        async def transport(request):
            if request.url.path == "/weight_info":
                return httpx.Response(200, json=dict(weight_version=state["version"], idempotent_weight_updates=True))
            if request.url.path == "/update_weights":
                state["posts"] += 1
                if adopted:
                    state["version"] = "20"
                raise httpx.ReadError("lost", request=request)
            if request.url.path == "/resume":
                state["resumed"] = True
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport), base_url="http://policy") as client:
            if adopted:
                await update_weights([client], None, step=20)
            else:
                with pytest.raises(httpx.ReadError):
                    await update_weights([client], None, step=20)
        assert state["posts"] == 1
        assert state["resumed"] is adopted

    asyncio.run(check())


def test_successful_http_response_with_wrong_version_never_resumes(tmp_path):
    async def check():
        resumed = []

        async def transport(request):
            if request.url.path == "/resume":
                resumed.append(True)
            return httpx.Response(200, json=dict(weight_version="19", idempotent_weight_updates=True))

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport), base_url="http://policy") as client:
            with pytest.raises(RuntimeError, match="not confirmed"):
                await update_weights([client], tmp_path, step=20)
        assert resumed == []

    asyncio.run(check())


@pytest.mark.parametrize("adopted", [False, True])
def test_nonnull_checkpoint_without_idempotency_is_never_replayed(tmp_path, adopted):
    async def check():
        state = dict(posts=0, version="19", resumed=False)

        async def transport(request):
            if request.url.path == "/weight_info":
                return httpx.Response(200, json=dict(weight_version=state["version"]))
            if request.url.path == "/update_weights":
                state["posts"] += 1
                if adopted:
                    state["version"] = "20"
                raise httpx.ReadError("lost acknowledgement", request=request)
            if request.url.path == "/resume":
                state["resumed"] = True
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport), base_url="http://policy") as client:
            if adopted:
                await update_weights([client], tmp_path, step=20)
            else:
                with pytest.raises(httpx.ReadError):
                    await update_weights([client], tmp_path, step=20)
        assert state == dict(posts=1, version="20" if adopted else "19", resumed=adopted)

    asyncio.run(check())


def test_failed_adoption_is_retained_and_blocks_a_later_collective():
    async def check():
        coordinator = WeightUpdateCoordinator()
        calls = []

        async def fail():
            calls.append(20)
            raise RuntimeError("collective failed")

        for _ in range(2):
            with pytest.raises(RuntimeError, match="collective failed"):
                await coordinator.run("/step20", 20, fail)
        with pytest.raises(WeightUpdateConflict, match="Previous weight adoption failed"):
            await coordinator.run("/step21", 21, fail)
        assert calls == [20]

    asyncio.run(check())
