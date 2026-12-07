from __future__ import annotations

import asyncio
import time

import httpx
import msgspec

from prime_rl.configs.value import ValueEvaluatorConfig
from prime_rl.value.types import ValueEvaluationRequest, ValueEvaluationResponse, ValueVersionResponse

_RESPONSE_GRACE_SECONDS = 5.0


class ValueEvaluatorClient:
    def __init__(self, config: ValueEvaluatorConfig):
        self.config = config
        self._urls = tuple(url.rstrip("/") for url in config.base_url)
        if not self._urls:
            raise ValueError("value evaluator requires at least one endpoint")
        self._next_url = 0
        self._endpoint_usage: dict[str, tuple[int, int]] = dict.fromkeys(self._urls, (0, 0))
        self._inflight: dict[asyncio.Task[httpx.Response], tuple[str, int]] = {}
        self._capacity_changed = asyncio.Event()
        self._closed = False
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                config.request_timeout + _RESPONSE_GRACE_SECONDS,
                connect=config.request_timeout,
                pool=config.request_timeout,
                write=config.request_timeout,
            )
        )
        self._request_encoder = msgspec.msgpack.Encoder()
        self._evaluation_decoder = msgspec.msgpack.Decoder(type=ValueEvaluationResponse)
        self._version_decoder = msgspec.msgpack.Decoder(type=ValueVersionResponse)
        self._requests = 0
        self._sequences = 0
        self._tokens = 0
        self._errors = 0
        self._latency_seconds = 0.0
        self._max_latency_seconds = 0.0
        self._latest_response_version = -1
        self._replica_watermark = -1

    async def wait_for_ready(self) -> None:
        async def wait(url: str) -> None:
            while True:
                try:
                    response = await self._client.get(f"{url}/health")
                    response.raise_for_status()
                    return
                except httpx.HTTPStatusError as error:
                    if not error.response.is_server_error:
                        raise
                except (httpx.HTTPError, OSError):
                    pass
                await asyncio.sleep(1.0)

        await asyncio.gather(*(wait(url.rstrip("/")) for url in self.config.base_url))

    async def _reserve_endpoint(self, tokens: int) -> str:
        while not self._closed:
            if len(self._inflight) < self.config.max_concurrency:
                for offset in range(len(self._urls)):
                    index = (self._next_url + offset) % len(self._urls)
                    url = self._urls[index]
                    requests, pending_tokens = self._endpoint_usage[url]
                    if (
                        requests < self.config.max_pending_requests
                        and pending_tokens + tokens <= self.config.max_pending_tokens
                    ):
                        self._endpoint_usage[url] = (requests + 1, pending_tokens + tokens)
                        self._next_url = (index + 1) % len(self._urls)
                        return url
            # Reservations and completion callbacks run on this event loop. No
            # release can interleave between the capacity check and clearing.
            self._capacity_changed.clear()
            await self._capacity_changed.wait()
        raise RuntimeError("value evaluator client is closed")

    def _release_endpoint(self, url: str, tokens: int) -> None:
        requests, pending_tokens = self._endpoint_usage[url]
        self._endpoint_usage[url] = (requests - 1, pending_tokens - tokens)
        self._capacity_changed.set()

    def _finish_request(self, request: asyncio.Task[httpx.Response]) -> None:
        url, tokens = self._inflight.pop(request)
        self._release_endpoint(url, tokens)
        if not request.cancelled():
            request.exception()  # A cancelled caller may no longer be awaiting the request.

    async def evaluate(self, token_ids: list[list[int]]) -> ValueEvaluationResponse:
        started_at = time.perf_counter()
        tokens = sum(map(len, token_ids))
        self._requests += 1
        self._sequences += len(token_ids)
        self._tokens += tokens
        try:
            if tokens > self.config.max_pending_tokens:
                raise ValueError(
                    f"value request has {tokens} tokens across {len(token_ids)} sequences; "
                    f"value_function.evaluator.max_pending_tokens is {self.config.max_pending_tokens}"
                )
            url = await self._reserve_endpoint(tokens)
            try:
                payload = self._request_encoder.encode(ValueEvaluationRequest(token_ids=token_ids))
                request = asyncio.create_task(
                    self._client.post(
                        f"{url}/evaluate",
                        content=payload,
                        headers={"content-type": "application/msgpack"},
                    )
                )
            except BaseException:
                self._release_endpoint(url, tokens)
                raise
            self._inflight[request] = (url, tokens)
            request.add_done_callback(self._finish_request)
            # The evaluator still owns a ticket if the caller disconnects.
            # Hold capacity until the HTTP operation itself has finished.
            response = await asyncio.shield(request)
            response.raise_for_status()
            result = self._evaluation_decoder.decode(response.content)
            if len(result.values) != len(token_ids):
                raise ValueError(f"value evaluator returned {len(result.values)} sequences for {len(token_ids)} inputs")
            for index, (values, tokens) in enumerate(zip(result.values, token_ids, strict=True)):
                if len(values) != len(tokens):
                    raise ValueError(
                        f"value evaluator sequence {index} length {len(values)} does not match token length {len(tokens)}"
                    )
            self._latest_response_version = max(self._latest_response_version, result.version)
            return result
        except Exception:
            self._errors += 1
            raise
        finally:
            latency = time.perf_counter() - started_at
            self._latency_seconds += latency
            self._max_latency_seconds = max(self._max_latency_seconds, latency)

    async def version(self) -> int:
        versions = []
        for url in self.config.base_url:
            response = await self._client.get(f"{url.rstrip('/')}/version")
            response.raise_for_status()
            versions.append(self._version_decoder.decode(response.content).version)
        # Replicas finish one collective update a few milliseconds apart. The
        # minimum is the coherent readiness watermark: reaching N means every
        # endpoint has adopted at least N, without treating transient skew as
        # a fatal condition.
        watermark = min(versions)
        self._replica_watermark = watermark
        return watermark

    def metrics(self) -> dict[str, float]:
        """Cumulative evaluator-service metrics for orchestrator/W&B logging."""
        return {
            "value/evaluator_requests": float(self._requests),
            "value/evaluator_sequences": float(self._sequences),
            "value/evaluator_tokens": float(self._tokens),
            "value/evaluator_errors": float(self._errors),
            "value/evaluator_error_rate": self._errors / self._requests if self._requests else 0.0,
            "value/evaluator_latency_seconds_mean": (self._latency_seconds / self._requests if self._requests else 0.0),
            "value/evaluator_latency_seconds_max": self._max_latency_seconds,
            "value/evaluator_response_version_latest": float(self._latest_response_version),
            "value/evaluator_version_watermark": float(self._replica_watermark),
        }

    async def wait_for_version(self, minimum: int) -> None:
        while await self.version() < minimum:
            await asyncio.sleep(0.5)

    async def close(self) -> None:
        self._closed = True
        self._capacity_changed.set()
        requests = tuple(self._inflight)
        for request in requests:
            request.cancel()
        try:
            await asyncio.gather(*requests, return_exceptions=True)
        finally:
            await self._client.aclose()
