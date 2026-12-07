from __future__ import annotations

import asyncio
import math
import os
import posixpath
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import lru_cache
from itertools import cycle
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx
import verifiers.v1 as vf
from httpx import AsyncClient
from openai import AsyncOpenAI, InternalServerError
from pydantic import BaseModel, FiniteFloat, StrictInt
from renderers import RendererConfig
from tenacity import AsyncRetrying, retry, retry_if_exception, stop_after_attempt, stop_after_delay, wait_exponential
from verifiers.v1.configs.client import EvalClientConfig, TrainClientConfig

from prime_rl.configs.inference_backend import serving_addresses, serving_hosts
from prime_rl.configs.shared import ClientConfig
from prime_rl.utils.logger import get_logger

# Identity tuple used by ``select_train_client`` to key load counts. ``base_url``
# distinguishes servers; ``X-data-parallel-rank`` distinguishes DP shards within a
# server, since the router uses that header to route to specific GPU ranks.
ClientIdentity = tuple[str, str | None]


def client_identity(client: vf.ClientConfig) -> ClientIdentity:
    """Stable identity for load balancing across inference clients."""
    return (client.base_url, client.headers.get("X-data-parallel-rank"))


@lru_cache(maxsize=512)
def serving_route_identities(url: str):
    # HTTPX's path is decoded once, as in ASGI. Encoded '?' and '#' stay
    # inside that path. Query parameters do not establish a separate model.
    parsed = httpx.URL(url)
    paths = {parsed.path}
    if any(segment in (".", "..") for segment in parsed.path.split("/")):
        # ASGI can receive decoded dot segments verbatim. An upstream router
        # can also normalize them, so either destination can overlap the policy.
        paths.add(posixpath.normpath(parsed.path))
    roots = {path.rstrip("/").removesuffix("/v1") for path in paths}
    return frozenset((parsed.scheme, host, parsed.port, root) for host in serving_hosts(parsed.host) for root in roots)


class FrozenRouteError(ValueError):
    """A configured frozen request cannot be distinguished from the mutable policy."""


@lru_cache(maxsize=512)
def _uses_local_wildcard(url: str, ports: frozenset[int]) -> bool:
    return any(host == "127.0.0.1" and port in ports for host, port in serving_addresses(url, ports))


class FrozenRouteChanged(RuntimeError):
    """A policy claim during this request invalidated its response."""


class FrozenRouteClaims:
    """Only outstanding same-model requests have entries, shared across frozen pools."""

    def __init__(self):
        self.watchers = {}

    @contextmanager
    def watch(self, url: str):
        claimed = asyncio.Event()
        routes = serving_route_identities(url)
        for route in routes:
            self.watchers.setdefault(route, set()).add(claimed)
        try:
            yield claimed.is_set
        finally:
            for route in routes:
                watchers = self.watchers[route]
                watchers.remove(claimed)
                if not watchers:
                    del self.watchers[route]

    def claim(self, url: str) -> None:
        if self.watchers:
            for route in serving_route_identities(url):
                for watcher in self.watchers.get(route, ()):
                    watcher.set()


class FrozenRouteGuard:
    def __init__(self, model: str, policy_pool: InferencePool):
        self.model = model
        self.policy_pool = policy_pool
        self.local_ports = frozenset(getattr(policy_pool, "local_policy_ipv4_wildcard_ports", ()))
        self.fixed_endpoints = getattr(policy_pool, "fixed_policy_endpoints", frozenset())
        self.claims = None
        if hasattr(policy_pool, "frozen_route_claims"):
            if policy_pool.frozen_route_claims is None:
                policy_pool.frozen_route_claims = FrozenRouteClaims()
            self.claims = policy_pool.frozen_route_claims
        self.revision = object()
        self.policy_routes = set()

    def check_urls(self, urls) -> object:
        pool = self.policy_pool
        revision = getattr(pool, "serving_route_revision", None)
        if revision is None or self.revision != revision:
            clients = getattr(pool, "serving_route_clients", None)
            if clients is None:
                clients = (*pool.train_clients, *pool.admin_clients)
            self.policy_routes = {
                route for client in clients for route in serving_route_identities(str(client.base_url))
            }
            self.revision = revision
        if any(
            not self.policy_routes.isdisjoint(serving_route_identities(str(url)))
            or (self.fixed_endpoints and not self.fixed_endpoints.isdisjoint(serving_addresses(str(url))))
            or (self.local_ports and _uses_local_wildcard(str(url), self.local_ports))
            for url in urls
        ):
            raise FrozenRouteError(f"frozen model {self.model!r} shares a mutable live policy endpoint")

        return revision

    def check_client(self, client: vf.ClientConfig) -> object:
        return self.check_urls((client.base_url,))

    @contextmanager
    def pin(self, client: vf.ClientConfig):
        """Track this URL throughout a request, including any internal SDK retries."""
        revision = self.check_client(client)
        with self.claims.watch(client.base_url) if self.claims is not None else nullcontext() as claimed:
            yield
            current = self.check_client(client)  # A currently overlapping endpoint is a configuration error.
            # Custom pools without claim notifications use their membership revision.
            changed = claimed() if claimed is not None else current != revision
            if changed:
                raise FrozenRouteChanged(f"Policy membership changed during a frozen request to {client.base_url}")


@runtime_checkable
class InferencePool(Protocol):
    """Protocol for inference pools (static or elastic)."""

    @property
    def model_name(self) -> str:
        """Get current model name for inference requests."""
        ...

    tokenizer_name: str
    """Stable tokenizer artifact; adapter updates only change the served model name."""

    frozen_route_guard: FrozenRouteGuard | None

    @property
    def train_clients(self) -> list[vf.ClientConfig]:
        """Get inference clients."""
        ...

    @property
    def admin_clients(self) -> list[AsyncClient]:
        """Get admin clients."""
        ...

    def update_model_name(self, model_name: str) -> None:
        """Update the model name."""
        ...

    async def get_eval_client(self) -> vf.ClientConfig:
        """Get next eval client in round-robin fashion."""
        ...

    async def select_train_client(self, load: Mapping[ClientIdentity, int]) -> vf.ClientConfig:
        """Pick the train client with lowest in-flight load.

        Waits for at least one train client to be available, then returns
        the one with the smallest ``load[client_identity(client)]``. The
        caller owns the in-flight counter; the pool just picks against it.
        """
        ...

    async def wait_for_ready(self, model_name: str, timeout: int | None = None) -> None:
        """Wait for inference pool to be ready."""
        ...

    async def update_weights(self, weight_dir: Path | None, lora_name: str | None = None, step: int = 0) -> None:
        """Update weights on all inference servers."""
        ...

    async def score(self, token_ids: list[int]) -> list[float]:
        """Prefill-score ``token_ids`` under the pool's model — one logprob per token."""
        ...

    async def stop(self) -> None:
        """Stop the inference pool."""
        ...


class PrefillScorer:
    """Prefill-scores token ids against a pool's *current* endpoints. Resolves one
    client per endpoint, cached by endpoint identity — so it fills once for a
    static pool and tolerates churn for an elastic one (a departed endpoint is
    simply never selected again; its client is closed at stop). Round-robins over
    the live endpoints."""

    def __init__(self) -> None:
        self._clients: dict = {}  # client_identity -> AsyncOpenAI, one per endpoint
        self._rr = 0

    async def score(
        self,
        configs: list[vf.ClientConfig],
        model: str,
        token_ids: list[int],
        *,
        before_request: Callable[[vf.ClientConfig], None] | None = None,
        route_guard: FrozenRouteGuard | None = None,
    ) -> list[float]:
        if not configs:
            raise RuntimeError("no inference endpoints available to prefill-score")
        cfg = configs[self._rr % len(configs)]
        if before_request is not None:
            before_request(cfg)
        self._rr += 1
        key = client_identity(cfg)
        openai = self._clients.get(key)
        if openai is None:
            # Build the OpenAI client straight from the config fields — works for any
            # ClientConfig type; resolve_client would hand back an EvalClient (no `.openai`)
            # for these chat-completions teacher configs.
            openai = self._clients[key] = AsyncOpenAI(
                base_url=cfg.base_url,
                api_key=os.environ.get(cfg.api_key_var) or "EMPTY",
                default_headers=cfg.headers or None,
            )
        pin_route = (lambda: route_guard.pin(cfg)) if route_guard is not None else None
        return await prefill_logprobs(openai, model, token_ids, pin_route=pin_route)

    async def aclose(self) -> None:
        await asyncio.gather(*(c.close() for c in self._clients.values()))


class StaticInferencePool:
    """Static inference pool with fixed client list."""

    serving_route_revision = 0
    frozen_route_guard: FrozenRouteGuard | None = None

    def __init__(
        self,
        client_config: ClientConfig,
        model_name: str,
        train_client_type: str = "openai_chat_completions",
        eval_client_type: str = "openai_chat_completions",
        renderer_config: RendererConfig | None = None,
        pool_size: int | None = None,
        tokenizer_name: str | None = None,
    ):
        self.tokenizer_name = tokenizer_name or model_name
        renderer_model_name = self.tokenizer_name if train_client_type == "renderer" else None
        self._train_clients = setup_clients(
            client_config,
            client_type=train_client_type,
            renderer_config=renderer_config,
            renderer_model_name=renderer_model_name,
            pool_size=pool_size,
        )
        self._eval_clients = setup_clients(client_config, client_type=eval_client_type)
        self._admin_clients = setup_admin_clients(client_config)
        self._skip_model_check = client_config.skip_model_check
        self._wait_for_ready_timeout = client_config.wait_for_ready_timeout
        self._eval_cycle = cycle(self._eval_clients)
        self._scorer = PrefillScorer()
        self.model_name = model_name

    @property
    def train_clients(self) -> list[vf.ClientConfig]:
        return self._train_clients

    @property
    def admin_clients(self) -> list[AsyncClient]:
        return self._admin_clients

    def update_model_name(self, model_name: str) -> None:
        self.model_name = model_name

    @property
    def eval_clients(self) -> list[vf.ClientConfig]:
        return self._eval_clients

    async def get_eval_client(self) -> vf.ClientConfig:
        return next(self._eval_cycle)

    async def select_train_client(self, load: Mapping[ClientIdentity, int]) -> vf.ClientConfig:
        while not self.train_clients:
            await asyncio.sleep(0.5)
        return min(self.train_clients, key=lambda c: load[client_identity(c)])

    async def wait_for_ready(self, model_name: str, timeout: int | None = None) -> None:
        budget = self._wait_for_ready_timeout if timeout is None else timeout
        deadline = asyncio.get_running_loop().time() + budget
        await check_health(self._admin_clients, timeout=budget)
        async with asyncio.timeout_at(deadline):
            await maybe_check_has_model(self._admin_clients, model_name, skip_model_check=self._skip_model_check)

    async def update_weights(self, weight_dir: Path | None, lora_name: str | None = None, step: int = 0) -> None:
        await update_weights(self._admin_clients, weight_dir, lora_name=lora_name, step=step)

    async def score(self, token_ids: list[int]) -> list[float]:
        """Prefill-score ``token_ids`` under this pool's model (one logprob per
        token, 0.0 for the leading token). Delegates to the shared scorer."""
        return await self._scorer.score(
            self.train_clients, self.model_name, token_ids, route_guard=self.frozen_route_guard
        )

    async def stop(self) -> None:
        await self._scorer.aclose()


async def setup_inference_pool(
    client_config: ClientConfig,
    model_name: str,
    train_client_type: str = "openai_chat_completions",
    eval_client_type: str = "openai_chat_completions",
    renderer_config: RendererConfig | None = None,
    pool_size: int | None = None,
    allocation_owned: bool = False,
    tokenizer_name: str | None = None,
) -> InferencePool:
    """Create an inference pool from config (static or elastic)."""
    if allocation_owned:
        from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool, execution_context

        context = execution_context()
        if context is None:
            raise ValueError("Allocation-owned policy serving requires its supervisor context")
        return PolicyMembershipPool.from_config(
            context,
            client_config,
            model_name,
            train_client_type=train_client_type,
            eval_client_type=eval_client_type,
            renderer_config=renderer_config,
            pool_size=pool_size,
            tokenizer_name=tokenizer_name,
        )
    if client_config.is_elastic:
        from prime_rl.utils.elastic import ElasticInferencePool

        return await ElasticInferencePool.from_config(
            client_config,
            model_name=model_name,
            train_client_type=train_client_type,
            eval_client_type=eval_client_type,
            renderer_config=renderer_config,
            pool_size=pool_size,
            tokenizer_name=tokenizer_name,
        )

    return StaticInferencePool(
        client_config,
        model_name=model_name,
        train_client_type=train_client_type,
        eval_client_type=eval_client_type,
        renderer_config=renderer_config,
        pool_size=pool_size,
        tokenizer_name=tokenizer_name,
    )


def setup_clients(
    client_config: ClientConfig,
    client_type: str = "openai_chat_completions",
    renderer_config: RendererConfig | None = None,
    renderer_model_name: str | None = None,
    pool_size: int | None = None,
) -> list[vf.ClientConfig]:
    """Build v1 client configs (one per base_url × DP rank). ``client_type``
    ``renderer`` → token-in/out (``TrainClientConfig``, with the renderer the env
    server should use forwarded as a serialized config so it doesn't fall back to the
    default renderer); otherwise plain chat-completions (``EvalClientConfig``)."""
    if pool_size is not None:
        raise ValueError(
            "pool_size is obsolete in the native producer: renderers now use an elastic multiplexed pool; "
            "a fixed pool size cannot be translated to multiplex. Remove pool_size."
        )
    is_renderer = client_type == "renderer"
    config_cls = TrainClientConfig if is_renderer else EvalClientConfig
    renderer_extra: dict = {}
    if is_renderer:
        renderer_extra = {
            "renderer": renderer_config,
            "renderer_model_name": renderer_model_name,
        }
    env_headers = {
        k: v for k, v in ((k, os.getenv(v)) for k, v in client_config.headers_from_env.items()) if v is not None
    }
    clients: list[vf.ClientConfig] = []
    for base_url in client_config.base_url:
        for dp_rank in range(client_config.dp_rank_count):
            headers = {**client_config.headers, **env_headers}
            if client_config.dp_rank_count > 1:
                headers["X-data-parallel-rank"] = str(dp_rank)
            clients.append(
                config_cls(base_url=base_url, api_key_var=client_config.api_key_var, headers=headers, **renderer_extra)
            )
    return clients


def setup_admin_clients(client_config: ClientConfig) -> list[AsyncClient]:
    """Create dedicated admin clients for weight update operations.

    Uses a separate connection pool to avoid queueing behind streaming requests.
    When admin_base_url is set, uses those URLs instead of base_url, allowing
    weight updates to bypass routers in disaggregated P/D deployments.
    """
    urls = client_config.admin_base_url if client_config.admin_base_url else client_config.base_url

    def _setup_admin_client(base_url: str) -> httpx.AsyncClient:
        env_headers = {
            k: v for k, v in ((k, os.getenv(v)) for k, v in client_config.headers_from_env.items()) if v is not None
        }
        headers = {**client_config.headers, **env_headers}
        api_key = os.getenv(client_config.api_key_var, "EMPTY")
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"

        # Strip /v1 suffix since admin endpoints are at root level
        base_url = base_url.rstrip("/").removesuffix("/v1")

        return AsyncClient(
            base_url=base_url,
            headers=headers,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=1),
            timeout=httpx.Timeout(None),
        )

    return [_setup_admin_client(base_url) for base_url in urls]


async def maybe_check_has_model(
    admin_clients: list[AsyncClient], model_name: str, skip_model_check: bool = False
) -> None:
    if skip_model_check:
        return
    logger = get_logger()
    logger.debug(f"Checking if model {model_name} is in the inference pool")
    results = await asyncio.gather(*[admin_client.get("/v1/models") for admin_client in admin_clients])
    for admin_client, result in zip(admin_clients, results):
        models = result.json()["data"]
        if not any(model["id"] == model_name for model in models):
            raise ValueError(f"Model {model_name} was not found in the inference pool on {admin_client.base_url}")
    logger.debug(f"Model {model_name} was found in the inference pool")


async def check_health(
    admin_clients: list[AsyncClient], interval: int = 1, log_interval: int = 10, timeout: int = 1800
) -> None:
    logger = get_logger()
    loop = asyncio.get_running_loop()
    started = loop.time()

    async def _check_health(admin_client: AsyncClient) -> None:
        last_log = started
        logger.debug("Starting pinging /health to check health")
        while True:
            try:
                response = await admin_client.get("/health")
                if response.status_code == 404:
                    logger.warning("The route /health does not exist. Skipping health check.")
                    return
                response.raise_for_status()
                logger.debug(f"Inference pool is ready after {loop.time() - started:.1f} seconds")
                return
            except httpx.HTTPError as e:
                now = loop.time()
                if now - last_log >= log_interval:
                    logger.warning(
                        f"Inference server is not ready after {now - started:.1f} seconds "
                        f"(Error: {e}) on {admin_client.base_url}"
                    )
                    last_log = now
            await asyncio.sleep(interval)

    try:
        # Admin clients have no network timeout. Bound requests and retries together,
        # cancelling every outstanding replica check when the readiness budget expires.
        async with asyncio.timeout(timeout):
            await asyncio.gather(*[_check_health(admin_client) for admin_client in admin_clients])
    except TimeoutError:
        msg = f"Inference server is not ready after {timeout} seconds. Aborting..."
        logger.error(msg)
        raise TimeoutError(msg) from None


NCCL_READY_MARKER = "NCCL_READY"


def _is_retryable_admin_error(exception: BaseException) -> bool:
    """Check if an exception should trigger a retry for an admin op (pause/resume/update_weights)."""
    if isinstance(exception, httpx.HTTPStatusError):
        # Retry on transient server errors (5xx, e.g. engine briefly unresponsive);
        # client errors (4xx) won't fix themselves on retry.
        return exception.response.status_code >= 500
    # Retry on transport-level failures (timeouts, connection resets, etc.) so the
    # per-attempt read timeout below turns a stuck server into a bounded retry loop
    # instead of hanging forever on the global timeout=None admin client.
    if isinstance(exception, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return False


# Per-attempt read timeout for admin ops, overridable per call. The admin
# AsyncClient uses `timeout=None`, so without this a stuck server would hang the
# weight update forever: the read timeout converts a hang into a TimeoutException
# that tenacity retries. Sized for `/pause`, which drains in-flight requests
# (mode="keep") and so can legitimately take a while.
ADMIN_TIMEOUT_S = 300.0
# `/update_weights` runs a collective NCCL receive across all DP workers, which
# can take longer than the other admin ops.
UPDATE_WEIGHTS_TIMEOUT_S = 720.0


async def _admin_post(
    client: AsyncClient, path: str, *, timeout_s: float = ADMIN_TIMEOUT_S, retry_transient: bool = True, **kwargs
) -> None:
    """POST an admin op with a bounded per-attempt timeout, retrying transient errors.

    The total wall-clock budget across all retries is twice the per-attempt timeout.
    """
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(_is_retryable_admin_error),
        stop=stop_after_delay(2 * timeout_s) | stop_after_attempt(10 if retry_transient else 1),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    ):
        with attempt:
            response = await client.post(
                path,
                timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=60.0, pool=10.0),
                **kwargs,
            )
            response.raise_for_status()


async def _pause_engines(admin_clients: list[AsyncClient], *, step: int) -> None:
    """Pause all inference engines, waiting for in-flight requests to drain."""
    logger = get_logger()
    logger.info(f"Updating policy in-flight to v{step}")
    await asyncio.gather(
        *[_admin_post(client, "/pause", params={"mode": "keep", "clear_cache": "false"}) for client in admin_clients]
    )
    logger.debug("All inference engines paused")


async def _resume_engines(admin_clients: list[AsyncClient]) -> None:
    """Resume all inference engines after weight update.

    Resuming is idempotent (it just clears the paused flag), so retrying transient
    failures is safe; a dropped /resume would leave engines paused indefinitely.
    """
    logger = get_logger()
    await asyncio.gather(*[_admin_post(client, "/resume") for client in admin_clients])
    logger.debug("All inference engines resumed")


async def _weight_info(client: AsyncClient) -> dict:
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(_is_retryable_admin_error),
        stop=stop_after_attempt(10),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    ):
        with attempt:
            response = await client.get("/weight_info", timeout=30.0)
            response.raise_for_status()
            return response.json()


async def _adopt_weights(client: AsyncClient, weight_dir: str | None, step: int) -> None:
    info = await _weight_info(client)
    # Only a server that retains the operation across disconnects can safely
    # accept repeated POSTs. Keep legacy/NCCL transfers single-shot.
    replay_safe = weight_dir is not None and info.get("idempotent_weight_updates") is True
    try:
        await _admin_post(
            client,
            "/update_weights",
            json={"weight_dir": weight_dir, "weight_version": step},
            timeout_s=UPDATE_WEIGHTS_TIMEOUT_S,
            retry_transient=replay_safe,
        )
    except Exception as error:
        if not _is_retryable_admin_error(error):
            raise
        # Even a legacy server may have completed the operation but lost its
        # HTTP response. Verify rather than repeat an unsafe collective.
        info = await _weight_info(client)
        if str(info.get("weight_version")) != str(step):
            raise
        get_logger().warning(f"Recovered lost weight-update acknowledgement from {client.base_url} at step {step}")
    info = await _weight_info(client)
    if str(info.get("weight_version")) != str(step):
        raise RuntimeError(f"Weight adoption not confirmed by {client.base_url} at step {step}: {info}")


async def update_weights(
    admin_clients: list[AsyncClient],
    weight_dir: Path | None,
    lora_name: str | None = None,
    step: int = 0,
) -> None:
    """Update weights on static inference servers.

    Pauses generation while retaining in-flight requests, performs the weight
    update and label publication, then resumes only after every server succeeds.
    All DP workers must be idle to participate in the collective transfer.

    New rollout groups use version-specific cache salts. Existing requests retain
    their context and KV cache across keep-mode updates; a sampled-token version
    does not imply that all of its cached context was computed by that version.
    """
    logger = get_logger()

    weight_dir_posix = weight_dir.as_posix() if weight_dir is not None else None

    if lora_name is not None and weight_dir is not None:
        await load_lora_adapter(admin_clients, lora_name, weight_dir)
    else:
        # Pause engines so all DP workers drain in-flight work and can join the NCCL broadcast
        await _pause_engines(admin_clients, step=step)

        # Create ready marker before servers enter receive path (used by NCCL broadcast)
        if weight_dir is not None:
            nccl_ready_file = weight_dir / NCCL_READY_MARKER
            nccl_ready_file.parent.mkdir(parents=True, exist_ok=True)
            nccl_ready_file.touch()
            logger.debug(f"Created NCCL_READY marker at {nccl_ready_file}")

        results = await asyncio.gather(
            *[_adopt_weights(client, weight_dir_posix, step) for client in admin_clients], return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        # A failed/partial adoption or label publication leaves engines paused.
        # Resuming with an old label would misrepresent the active weights.
        await _resume_engines(admin_clients)


def _is_retryable_lora_error(exception: BaseException) -> bool:
    """Check if an exception should trigger a retry for LoRA loading."""
    if isinstance(exception, httpx.HTTPStatusError):
        # Retry on 404 (adapter not found) or 500 (server error during loading)
        return exception.response.status_code in (404, 500)
    # Retry on transport-level failures (timeouts, connection resets, etc.) so
    # the per-call read timeout below turns a stuck server into a bounded retry
    # loop instead of propagating as a hard failure on the first hiccup.
    if isinstance(exception, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return False


# Per-attempt and total bounds for `/load_lora_adapter`. A LoRA load is fast
# (small adapter file + KV cache reset, single-digit seconds in practice) but
# the global admin AsyncClient uses `timeout=None`, so a stuck server hangs
# the orchestrator forever inside `ElasticInferencePool._sync_server_adapter`.
# `_PER_ATTEMPT` converts a hang into a TimeoutException so tenacity retries;
# `_TOTAL` is the wall-clock budget across all retries — pick whichever
# stop condition fires first.
LORA_LOAD_READ_TIMEOUT_S = 30.0
LORA_LOAD_TOTAL_TIMEOUT_S = 120.0


async def load_lora_adapter(admin_clients: list[AsyncClient], lora_name: str, lora_path: Path) -> None:
    """Make a HTTP post request to the vLLM server to load a LoRA adapter.

    Uses our wrapper around vLLM's /v1/load_lora_adapter. The prefix cache is not reset
    here; the orchestrator salts it per weight version (see ``orchestrator/envs.py``) so
    KV computed under old weights is never reused.

    Retries with exponential backoff if the adapter files are not found,
    which can happen due to NFS propagation delays.
    """
    logger = get_logger()
    lora_path_posix = lora_path.as_posix()

    @retry(
        retry=retry_if_exception(_is_retryable_lora_error),
        stop=stop_after_delay(LORA_LOAD_TOTAL_TIMEOUT_S) | stop_after_attempt(10),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def _load_lora_adapter(admin_client: AsyncClient) -> None:
        logger.debug(f"Sending request to load LoRA adapter {lora_name} from {lora_path}")
        response = await admin_client.post(
            "/load_lora_adapter",
            json={"lora_name": lora_name, "lora_path": lora_path_posix},
            timeout=httpx.Timeout(connect=10.0, read=LORA_LOAD_READ_TIMEOUT_S, write=60.0, pool=10.0),
        )
        response.raise_for_status()

    await asyncio.gather(*[_load_lora_adapter(admin_client) for admin_client in admin_clients])


async def unload_lora_adapter(admin_clients: list[AsyncClient], lora_name: str) -> None:
    """Make a HTTP post request to the vLLM server to unload a LoRA adapter."""
    logger = get_logger()

    async def _unload_lora_adapter(admin_client: AsyncClient) -> None:
        logger.debug(f"Sending request to unload LoRA adapter {lora_name}")
        await admin_client.post("/v1/unload_lora_adapter", json={"lora_name": lora_name})
        # TODO: The first one can fail, but subsequent ones should succeed.
        # response.raise_for_status()

    await asyncio.gather(*[_unload_lora_adapter(admin_client) for admin_client in admin_clients])


async def init_nccl_broadcast(
    admin_clients: list[AsyncClient],
    host: str,
    port: int,
    timeout: int,
    inference_world_size: int | None = None,
    quantize_in_weight_transfer: bool = False,
    endpoint_tp: int | None = None,
) -> None:
    """Initialize NCCL broadcast on all inference servers.

    Each admin client represents one inference server with the same number of GPUs. The function computes
    per-server rank_offset and gpus_per_server so that every inference GPU
    gets a unique rank in the NCCL broadcast group.

    When a launcher supplies an endpoint TP width, validate the expected membership before contacting a receiver.
    """
    logger = get_logger()

    if not admin_clients:
        raise ValueError("NCCL publication requires at least one inference admin endpoint")
    if inference_world_size is None:
        inference_world_size = len(admin_clients)
        logger.warning(
            f"inference_world_size not provided, defaulting to {inference_world_size} (one GPU per admin client)"
        )

    if endpoint_tp is not None and inference_world_size != len(admin_clients) * endpoint_tp:
        raise ValueError("NCCL inference ranks must match the configured endpoint count times tensor-parallel width")
    gpus_per_server = inference_world_size // len(admin_clients)

    logger.info(
        f"Initializing NCCL broadcast: {len(admin_clients)} servers, "
        f"inference_world_size={inference_world_size}, gpus_per_server={gpus_per_server}"
    )

    async def _init_nccl_broadcast(admin_client: AsyncClient, rank_offset: int) -> bool:
        response = await admin_client.post(
            "/init_broadcaster",
            json={
                "host": host,
                "port": port,
                "rank_offset": rank_offset,
                "inference_world_size": inference_world_size,
                "timeout": timeout,
                "quantize_in_weight_transfer": quantize_in_weight_transfer,
            },
        )
        if endpoint_tp is None and not response.is_success:
            # Optional receiver route, as in the baseline vLLM client: report the status and continue.
            # Transport failures still raise; launcher-declared (SGLang) endpoints always raise.
            if response.status_code == 404:
                logger.warning("The route /init_broadcaster does not exist. Skipping NCCL broadcast initialization.")
            else:
                logger.warning(
                    f"/init_broadcaster on {admin_client.base_url} returned HTTP {response.status_code}; "
                    "NCCL broadcast initialization was not acknowledged on this server"
                )
            return False
        response.raise_for_status()
        return True

    initialized = await asyncio.gather(
        *[
            _init_nccl_broadcast(admin_client, client_num * gpus_per_server)
            for client_num, admin_client in enumerate(admin_clients)
        ]
    )
    if all(initialized):
        logger.info(f"NCCL broadcast initialized on {len(admin_clients)} servers")
    else:
        logger.warning(f"NCCL broadcast initialized on only {sum(initialized)}/{len(admin_clients)} servers")


class _TokenScore(BaseModel):
    logprob: FiniteFloat


class _PrefillResponse(BaseModel):
    """Shared token endpoint fields consumed by both fixed and elastic teacher scoring."""

    prompt_token_ids: list[StrictInt] | None = None
    prompt_logprobs: list[dict[int, _TokenScore] | None] | None


def _policy_score_pending(error: BaseException) -> bool:
    return (
        isinstance(error, InternalServerError)
        and error.status_code == 503
        and isinstance(error.body, dict)
        and error.body.get("type") in {"policy_updating", "policy_unavailable"}
    )


async def prefill_logprobs(
    openai: AsyncOpenAI,
    model: str,
    token_ids: list[int],
    *,
    pin_route: Callable[[], AbstractContextManager] | None = None,
) -> list[float]:
    """Score exact token IDs on the token endpoint. The first token has no preceding context."""
    # The token endpoint is mounted at server root. Keep the SDK's auth, retries and
    # timeout handling, and parse just the teacher fields without importing a serving engine.
    base = str(openai.base_url).rstrip("/").removesuffix("/v1")
    body = {
        "model": model,
        "token_ids": token_ids,
        "return_token_ids": True,
        "sampling_params": {"max_tokens": 1, "temperature": 1.0, "top_p": 1.0, "prompt_logprobs": 1},
    }
    read_timeout = openai.timeout.read if isinstance(openai.timeout, httpx.Timeout) else openai.timeout
    budget = read_timeout if read_timeout is not None and math.isfinite(read_timeout) else 600.0
    # Replay the exact prompt with a fresh route pin after a weight transfer or transient endpoint claim.
    # After a policy wait is observed, bound all attempts from the original request
    # start. Ordinary teacher responses retain the SDK's transport and retry budget.
    deadline = asyncio.get_running_loop().time() + budget
    async with asyncio.timeout(None) as policy_wait:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(lambda err: isinstance(err, FrozenRouteChanged) or _policy_score_pending(err)),
            wait=wait_exponential(multiplier=0.25, max=5),
            before_sleep=lambda _: policy_wait.reschedule(deadline),
            reraise=True,
        ):
            with attempt, pin_route() if pin_route is not None else nullcontext():
                http_response = await openai.post(f"{base}/inference/v1/generate", cast_to=httpx.Response, body=body)
    response = _PrefillResponse.model_validate_json(http_response.content)
    if response.prompt_token_ids is not None and response.prompt_token_ids != token_ids:
        raise ValueError("Prefill response must score the exact submitted prompt token IDs")
    prompt_logprobs = response.prompt_logprobs
    if not prompt_logprobs or len(prompt_logprobs) != len(token_ids):
        raise ValueError("Prefill response must contain one prompt logprob row per token")
    if prompt_logprobs[0] is not None:
        raise ValueError("Prefill response must have a null logprob row for the leading token")

    # Each remaining row can include top-k alternatives alongside the actual prompt token.
    scores = [0.0]
    for position, entry in enumerate(prompt_logprobs[1:], start=1):
        token_id = token_ids[position]
        if entry is None or token_id not in entry:
            raise ValueError(f"Prefill response is missing logprob for token {token_id} at position {position}")
        scores.append(entry[token_id].logprob)
    return scores
