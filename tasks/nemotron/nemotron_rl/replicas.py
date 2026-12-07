"""Distribute frozen-judge requests across isolated one-GPU servers."""

import asyncio
import itertools
import logging
import os
import urllib.request
from functools import lru_cache

from openai import AsyncOpenAI


def probe_inline_qwen(url, model):
    from .secondary_judge import probe_models

    # vLLM can still list its model while its inference engine is unhealthy.
    health = url.rstrip("/").removesuffix("/v1") + "/health"
    with urllib.request.urlopen(health, timeout=10) as response:
        if response.status != 200:
            raise OSError(f"Qwen health returned HTTP {response.status}")
    probe_models(url, model)


async def wait_for_inline_qwen(urls, model, *, poll_seconds=15):
    """The inline judge round-robins through every configured replica."""
    logger = logging.getLogger(__name__)
    while True:
        results = await asyncio.gather(
            *(asyncio.to_thread(probe_inline_qwen, url, model) for url in urls), return_exceptions=True
        )
        failures = []
        for url, result in zip(urls, results, strict=True):
            if isinstance(result, (OSError, LookupError, ValueError)):
                failures.append(f"{url}: {result}")
            elif isinstance(result, BaseException):
                raise result
        if not failures:
            return
        logger.warning("Waiting for inline Qwen model %s at %s", model, ", ".join(failures))
        await asyncio.sleep(poll_seconds)


class QwenRecovery:
    """Coalesce worker-local probes only after the inline judge exhausts transport retries."""

    def __init__(self, urls, model):
        self.urls, self.model = urls, model
        self.failed = False
        self.probe = None

    async def wait(self):
        while self.failed or (self.probe is not None and not self.probe.done()):
            if self.probe is None or self.probe.done():
                self.failed = False
                self.probe = asyncio.create_task(wait_for_inline_qwen(self.urls, self.model))
            try:
                await asyncio.shield(self.probe)
            except BaseException:
                self.failed = True
                raise


@lru_cache(maxsize=32)
def qwen_recovery(urls, model):
    return QwenRecovery(urls, model)


class ReplicaClient:
    def __init__(self, urls):
        clients = [AsyncOpenAI(base_url=url, api_key="local", max_retries=0, timeout=7200) for url in urls]
        offset = os.getpid() % len(clients)
        self.clients = itertools.cycle(clients[offset:] + clients[:offset])
        self.completions = self

    async def create(self, **request):
        return await next(self.clients).completions.create(**request)
