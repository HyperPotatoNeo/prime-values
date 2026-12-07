import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import msgspec
import pytest

from prime_rl.configs.value import ValueEvaluatorConfig
from prime_rl.value.client import ValueEvaluatorClient
from prime_rl.value.service import ValueRequestService, ValueServiceUnavailable
from prime_rl.value.types import ValueEvaluationRequest, ValueEvaluationResponse, ValueVersionResponse


def test_client_adds_response_grace_only_to_the_read_timeout():
    async def run_test() -> None:
        client = ValueEvaluatorClient(ValueEvaluatorConfig(request_timeout=12.0))

        assert client._client.timeout.read == 17.0
        assert client._client.timeout.connect == 12.0
        assert client._client.timeout.pool == 12.0
        assert client._client.timeout.write == 12.0
        await client.close()

    asyncio.run(run_test())


def test_wait_for_ready_retries_server_errors():
    async def run_test() -> None:
        client = ValueEvaluatorClient(ValueEvaluatorConfig(base_url=["http://eval:1"]))
        client._client.get = AsyncMock(
            side_effect=[
                httpx.Response(503, request=httpx.Request("GET", "http://eval:1/health")),
                httpx.Response(200, request=httpx.Request("GET", "http://eval:1/health")),
            ]
        )

        with patch("prime_rl.value.client.asyncio.sleep", new_callable=AsyncMock) as sleep:
            await client.wait_for_ready()

        sleep.assert_awaited_once_with(1.0)
        assert client._client.get.await_count == 2
        await client.close()

    asyncio.run(run_test())


def test_wait_for_ready_rejects_client_errors():
    async def run_test() -> None:
        client = ValueEvaluatorClient(ValueEvaluatorConfig(base_url=["http://eval:1"]))
        client._client.get = AsyncMock(
            return_value=httpx.Response(404, request=httpx.Request("GET", "http://eval:1/health"))
        )

        with patch("prime_rl.value.client.asyncio.sleep", new_callable=AsyncMock) as sleep:
            sleep.side_effect = AssertionError("client errors must not be retried")
            with pytest.raises(httpx.HTTPStatusError):
                await client.wait_for_ready()

        sleep.assert_not_awaited()
        assert client._client.get.await_count == 1
        await client.close()

    asyncio.run(run_test())


def test_version_uses_minimum_replica_watermark_during_update_skew():
    async def run_test() -> None:
        client = ValueEvaluatorClient(ValueEvaluatorConfig(base_url=["http://eval-0:1", "http://eval-1:2"]))
        encoder = msgspec.msgpack.Encoder()
        client._client.get = AsyncMock(
            side_effect=[
                httpx.Response(
                    200,
                    content=encoder.encode(ValueVersionResponse(version=4)),
                    request=httpx.Request("GET", "http://eval-0:1/version"),
                ),
                httpx.Response(
                    200,
                    content=encoder.encode(ValueVersionResponse(version=5)),
                    request=httpx.Request("GET", "http://eval-1:2/version"),
                ),
            ]
        )

        assert await client.version() == 4
        metrics = client.metrics()
        assert metrics["value/evaluator_version_watermark"] == 4
        assert metrics["value/evaluator_response_version_latest"] == -1
        await client.close()

    asyncio.run(run_test())


def test_version_metric_tracks_the_latest_coherent_replica_poll():
    async def run_test() -> None:
        client = ValueEvaluatorClient(ValueEvaluatorConfig(base_url=["http://eval:1"]))
        encoder = msgspec.msgpack.Encoder()
        client._client.get = AsyncMock(
            side_effect=[
                httpx.Response(
                    200,
                    content=encoder.encode(ValueVersionResponse(version=4)),
                    request=httpx.Request("GET", "http://eval:1/version"),
                ),
                httpx.Response(
                    200,
                    content=encoder.encode(ValueVersionResponse(version=3)),
                    request=httpx.Request("GET", "http://eval:1/version"),
                ),
            ]
        )

        assert await client.version() == 4
        assert await client.version() == 3
        assert client.metrics()["value/evaluator_version_watermark"] == 3
        await client.close()

    asyncio.run(run_test())


def test_evaluation_metrics_cover_volume_latency_errors_and_version():
    async def run_test() -> None:
        client = ValueEvaluatorClient(ValueEvaluatorConfig(base_url=["http://eval:1"]))
        encoder = msgspec.msgpack.Encoder()
        client._client.post = AsyncMock(
            return_value=httpx.Response(
                200,
                content=encoder.encode(ValueEvaluationResponse(values=[[0.1, 0.2], [0.3]], version=7)),
                request=httpx.Request("POST", "http://eval:1/evaluate"),
            )
        )

        await client.evaluate([[1, 2], [3]])
        metrics = client.metrics()

        assert metrics["value/evaluator_requests"] == 1
        assert metrics["value/evaluator_sequences"] == 2
        assert metrics["value/evaluator_tokens"] == 3
        assert metrics["value/evaluator_errors"] == 0
        assert metrics["value/evaluator_error_rate"] == 0
        assert metrics["value/evaluator_latency_seconds_mean"] > 0
        assert metrics["value/evaluator_latency_seconds_max"] > 0
        assert metrics["value/evaluator_response_version_latest"] == 7
        assert metrics["value/evaluator_version_watermark"] == -1
        await client.close()

    asyncio.run(run_test())


def test_evaluate_rejects_oversized_request_before_http():
    async def run_test() -> None:
        client = ValueEvaluatorClient(
            ValueEvaluatorConfig(
                base_url=["http://eval:1"],
                max_pending_tokens=4,
            )
        )
        client._client.post = AsyncMock()

        with pytest.raises(ValueError, match="5 tokens across 2 sequences"):
            await client.evaluate([[1, 2, 3], [4, 5]])

        client._client.post.assert_not_awaited()
        metrics = client.metrics()
        assert metrics["value/evaluator_requests"] == 1
        assert metrics["value/evaluator_sequences"] == 2
        assert metrics["value/evaluator_tokens"] == 5
        assert metrics["value/evaluator_errors"] == 1
        await client.close()

    asyncio.run(run_test())


@pytest.mark.asyncio
@pytest.mark.parametrize(("max_pending_tokens", "max_pending_requests"), [(10, 3), (30, 1)])
async def test_client_backpressure_with_service_queue(max_pending_tokens, max_pending_requests):
    config = ValueEvaluatorConfig(
        max_pending_tokens=max_pending_tokens,
        max_pending_requests=max_pending_requests,
        max_batch_tokens=6,
        batch_wait_ms=0,
    )
    service = ValueRequestService(config, seq_len=8, vocab_size=10, version=1)
    client = ValueEvaluatorClient(config)
    posted = asyncio.Queue()

    async def post(url, *, content, headers):
        request = httpx.Request("POST", url, content=content, headers=headers)
        payload = msgspec.msgpack.decode(content, type=ValueEvaluationRequest)
        posted.put_nowait(payload.token_ids)
        try:
            ticket = service._submit(payload)
        except ValueServiceUnavailable:
            return httpx.Response(503, request=request)
        response = await asyncio.wrap_future(ticket.future)
        return httpx.Response(200, content=msgspec.msgpack.encode(response), request=request)

    client._client.post = post
    requests = [asyncio.create_task(client.evaluate([[token] * 6])) for token in range(1, 4)]
    try:
        async with asyncio.timeout(3):
            for version in range(5, 8):
                tokens = await posted.get()
                batch = service.take_batch(wait_for_first=False)
                assert batch is not None and batch.token_ids == tokens
                assert service.metrics()["value/service_pending_requests"] == 1
                service.complete(batch, [[float(version)] * len(seq) for seq in tokens], version=version)
            results = await asyncio.gather(*requests)
        assert sorted(response.version for response in results) == [5, 6, 7]
        assert service.metrics()["value/service_rejected_full"] == 0
        assert service.metrics()["value/service_pending_tokens"] == 0
    finally:
        await client.close()
        service.close()
        await asyncio.gather(*requests, return_exceptions=True)


@pytest.mark.asyncio
async def test_client_skips_saturated_replica_and_honors_global_concurrency():
    first_endpoint, other_endpoint = "http://first:1", "http://other:2"
    client = ValueEvaluatorClient(
        ValueEvaluatorConfig(
            base_url=[first_endpoint, other_endpoint],
            max_concurrency=3,
            max_pending_tokens=10,
            max_pending_requests=2,
        )
    )
    posted = asyncio.Queue()

    async def post(url, *, content, headers):
        request = httpx.Request("POST", url, content=content, headers=headers)
        payload = msgspec.msgpack.decode(content, type=ValueEvaluationRequest)
        finish = asyncio.get_running_loop().create_future()
        posted.put_nowait((url, finish))
        version = await finish
        response = ValueEvaluationResponse([[0.0] * len(seq) for seq in payload.token_ids], version)
        return httpx.Response(200, content=msgspec.msgpack.encode(response), request=request)

    client._client.post = post
    requests = []
    try:
        async with asyncio.timeout(3):
            admissions = []
            for length in (8, 2, 3):
                requests.append(asyncio.create_task(client.evaluate([[1] * length])))
                admissions.append(await posted.get())
            assert [url for url, _ in admissions] == [
                f"{first_endpoint}/evaluate",
                f"{other_endpoint}/evaluate",
                f"{other_endpoint}/evaluate",
            ]
            requests.append(asyncio.create_task(client.evaluate([[1]])))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert posted.empty()  # A replica has capacity but the global limit is full.
            admissions[1][1].set_result(6)
            assert (await requests[1]).version == 6
            url, finish = await posted.get()
            assert url == f"{first_endpoint}/evaluate"
            finish.set_result(7)
            admissions[0][1].set_result(5)
            admissions[2][1].set_result(6)
            results = await asyncio.gather(*requests)
        assert [response.version for response in results] == [5, 6, 6, 7]
    finally:
        await client.close()
        await asyncio.gather(*requests, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_evaluation_releases_capacity_only_after_http_completion():
    client = ValueEvaluatorClient(ValueEvaluatorConfig(max_pending_tokens=4))
    posted = asyncio.Queue()

    async def post(url, *, content, headers):
        finish = asyncio.get_running_loop().create_future()
        posted.put_nowait(finish)
        await finish
        response = ValueEvaluationResponse([[0.0] * 4], version=9)
        return httpx.Response(
            200, content=msgspec.msgpack.encode(response), request=httpx.Request("POST", url, headers=headers)
        )

    client._client.post = post
    requests = []
    try:
        async with asyncio.timeout(3):
            first = asyncio.create_task(client.evaluate([[1] * 4]))
            requests.append(first)
            finish = await posted.get()
            waiting = asyncio.create_task(client.evaluate([[2] * 4]))
            requests.append(waiting)
            await asyncio.sleep(0)
            waiting.cancel()
            first.cancel()
            for task in (waiting, first):
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert not finish.done() and posted.empty()
            active = asyncio.create_task(client.evaluate([[3] * 4]))
            requests.append(active)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert posted.empty()  # Caller cancellation did not retire the remote ticket.
            finish.set_result(None)
            (await posted.get()).set_result(None)
            assert (await active).version == 9
    finally:
        await client.close()
        await asyncio.gather(*requests, return_exceptions=True)


@pytest.mark.asyncio
async def test_close_wakes_capacity_waiters_and_joins_owned_http():
    client = ValueEvaluatorClient(ValueEvaluatorConfig(max_pending_requests=1))
    posted = asyncio.Event()

    async def post(*args, **kwargs):
        posted.set()
        await asyncio.Future()

    client._client.post = post
    running = asyncio.create_task(client.evaluate([[1]]))
    waiting = asyncio.create_task(client.evaluate([[2]]))
    try:
        async with asyncio.timeout(3):
            await posted.wait()
            await client.close()
            with pytest.raises(asyncio.CancelledError):
                await running
            with pytest.raises(RuntimeError, match="value evaluator client is closed"):
                await waiting
        assert not client._inflight
    finally:
        await client.close()
        await asyncio.gather(running, waiting, return_exceptions=True)
