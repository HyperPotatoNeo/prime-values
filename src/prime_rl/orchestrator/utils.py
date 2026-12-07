import asyncio
import ctypes
import gc
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson

from prime_rl.configs.inference_backend import resolve_allocated_policy_urls, serving_addresses
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.sampler import local_wildcard_addresses, native_sampling_route
from prime_rl.orchestrator.value_context import validate_group_leave_one_out_renderer
from prime_rl.utils.client import setup_inference_pool
from prime_rl.utils.logger import InterceptHandler, get_logger, setup_logger
from prime_rl.utils.utils import (
    get_broadcast_dir,
    get_ckpt_dir,
    get_step_path,
)


async def setup_policy_inference_pool(*, config: OrchestratorConfig, tokenizer):
    """Build the live policy inference pool + matching renderer. Returns
    ``(renderer, inference_pool)``.

    Training is renderer-only: the renderer object is the canonical
    messages → token ids path (sft backfill, opsd scoring prefixes, echo role
    attribution) and is always built. The renderer-client sampling path is
    wired onto the pool; when no train env samples from the live policy the
    renderer is still kept for client-side tokenization and the pool's evals
    use plain chat-completions."""
    from renderers.base import create_renderer

    from prime_rl.orchestrator.algo.base import validate_tokenizer_compatibility

    client_config = config.model.client
    model_name = config.model.name
    if config.learner_tokenizer_name is not None:
        await asyncio.to_thread(validate_tokenizer_compatibility, config.tokenizer.name, config.learner_tokenizer_name)
    renderer = create_renderer(tokenizer, config.renderer)
    value_config = getattr(config, "value_function", None)
    if value_config is not None and value_config.privileged_context == "group_leave_one_out":
        validate_group_leave_one_out_renderer(renderer)
    get_logger().info(f"Initialized {type(renderer).__name__} for {model_name}")
    if config.any_policy_sourced:
        get_logger().info("Using direct renderer rollout client")
    else:
        get_logger().info("No policy-sourced train env — renderer kept for client-side tokenization only")
    wildcard_families = getattr(config, "local_policy_wildcard_families", {})
    fixed_endpoints = local_wildcard_addresses(wildcard_families) | {
        ("::1", port) for port, families in wildcard_families.items() if 6 in families
    }
    local_sockets = {
        f"http://{'[' + host + ']' if ':' in host else host}:{port}": None
        for host, port in getattr(config, "local_policy_sockets", ())
    }
    if local_sockets:
        resolved = await asyncio.to_thread(resolve_allocated_policy_urls, local_sockets)
        fixed_endpoints.update(address for url in resolved for address in serving_addresses(url))
    native_urls = getattr(config, "native_policy_urls", ())
    if getattr(config, "fixed_policy_node", None):
        # Only fixed Slurm supplies these listeners. Learn numeric addresses on
        # this allocation before a same-named frozen client can select a worker.
        mutable_name = (config.model.lora.name if config.model.lora else None) or model_name
        algorithms = [env.algo or config.algo for env in config.train.env] or [config.algo]
        references = [algo.teacher if algo.type == "opd" else algo.sampling.source for algo in algorithms]
        if (
            config.fixed_sglang
            or client_config.is_elastic
            or any(ref != "policy" and ref.name == mutable_name for ref in references)
        ):
            listeners, _ = config.allocated_policy_listeners()
            urls = await asyncio.to_thread(resolve_allocated_policy_urls, listeners)
            config.validate_policy_routes(
                list(urls),
                sglang=config.fixed_sglang,
                managed_policy=not client_config.is_elastic,
                ipv4_wildcard_ports=config.local_policy_ipv4_wildcard_ports,
            )
            fixed_endpoints.update(address for url in urls for address in serving_addresses(url))
    inference_pool = await setup_inference_pool(
        client_config,
        model_name=model_name,
        train_client_type="renderer",
        eval_client_type="openai_chat_completions",
        renderer_config=config.renderer,
        tokenizer_name=config.tokenizer.name,
        pool_size=config.pool_size,
        **({"allocation_owned": True} if "PRIME_ELASTIC_CONTEXT" in os.environ else {}),
    )
    if config.model.lora is not None or "PRIME_ELASTIC_CONTEXT" in os.environ:
        inference_pool.lora_name = config.model.lora.name if config.model.lora else None
    if "PRIME_ELASTIC_CONTEXT" in os.environ:
        # Elastic owns all live routes and checks the backend configuration at admission.
        inference_pool.native_sampling_route = lambda _url: True
    elif native_urls and getattr(config, "fixed_policy_node", None):
        # The fixed launcher knows its router URLs only for the stock, unmodified backend wiring.
        inference_pool.native_sampling_route = frozenset(native_urls).__contains__
    elif native_urls:
        client_urls = [client_config.router_url] if client_config.is_elastic else client_config.base_url
        inference_pool.native_sampling_route = await asyncio.to_thread(
            native_sampling_route,
            native_urls,
            config.local_policy_wildcard_families,
            [url for url in client_urls if url],
            local_workers=bool(local_sockets),
            uvicorn_binds=config.fixed_sglang,
        )
    if fixed_endpoints:
        inference_pool.fixed_policy_endpoints = frozenset(fixed_endpoints)
    if ports := getattr(config, "local_policy_ipv4_wildcard_ports", ()):
        inference_pool.local_policy_ipv4_wildcard_ports = tuple(ports)
    return renderer, inference_pool


def save_rollouts(rollouts: list[dict], path: Path) -> None:
    """Save rollouts (Trace dicts, already JSON-serializable) to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    opts = orjson.OPT_APPEND_NEWLINE | orjson.OPT_SERIALIZE_NUMPY
    with open(path, "wb") as f:
        for rollout in rollouts:
            f.write(orjson.dumps(rollout, default=str, option=opts))


def intercept_vf_logging(logger: str = "verifiers", level: str = "DEBUG", prefix: str | None = None):
    """Intercepts verifiers logging and routes through prime-rl logger with optional prefix."""
    vf_logger = logging.getLogger(logger)
    vf_logger.handlers.clear()
    vf_logger.addHandler(InterceptHandler(prefix=prefix))
    vf_logger.setLevel(level.upper())
    vf_logger.propagate = False


def setup_env_server_logging(log_level: str, json_logging: bool = False) -> None:
    """Configure logging for an env-server process: prime-rl's logger + routing v1's stdlib
    logs through it. Passed to verifiers' ``serve_env`` so it runs in the broker and in every
    spawned worker — fresh ``spawn`` processes that otherwise have no handlers and would drop
    their per-rollout logs."""
    setup_logger(log_level, json_logging=json_logging)
    intercept_vf_logging(logger="verifiers.v1", level=log_level)


def set_default_executor(max_workers: int = 64) -> None:
    """Scale the default asyncio thread pool so asyncio.to_thread has enough capacity."""
    get_logger().info(f"Setting default executor to ThreadPoolExecutor(max_workers={max_workers})")
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(max_workers=max_workers))


def trim_process_memory() -> None:
    """Return freed heap pages to the OS on glibc systems."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception as exc:
        get_logger().debug(f"malloc_trim(0) failed: {exc!r}")


def get_weight_dir(
    output_dir: Path,
    step: int,
    check_exists: bool = True,
    wait_timeout: int | None = None,
    *,
    adapter: bool | None = None,
) -> Path:
    """Get the weight directory for a given checkpoint step.

    Args:
        output_dir: The output directory for the run.
        step: The checkpoint step.
        check_exists: If True, raises FileNotFoundError if no weight directory exists.
            If False, returns the broadcast directory path without checking existence
            (useful for NCCL mode where weights are broadcasted, not stored on disk).
        wait_timeout: Maximum time in seconds to wait for a stable directory to appear.
            If None, no waiting is performed.
        adapter: Validate a serving adapter (True) or full model (False). None checks readiness markers only.
    """
    ckpt_weight_dir = get_step_path(get_ckpt_dir(output_dir), step) / "weight"
    broadcast_weight_dir = get_step_path(get_broadcast_dir(output_dir), step)

    invalid = None

    def find_stable_dir() -> Path | None:
        nonlocal invalid
        for path, marker in (
            (ckpt_weight_dir, ckpt_weight_dir.parent / "STABLE"),
            (broadcast_weight_dir, broadcast_weight_dir / "STABLE"),
        ):
            if not marker.is_file() or not path.is_dir():
                continue
            if adapter is not None:
                from prime_rl.orchestrator.ckpt import validate_serving_weights

                try:
                    validate_serving_weights(path, adapter=adapter)
                except (FileNotFoundError, ValueError, TypeError, KeyError) as error:
                    invalid = error
                    continue
            return path
        return None

    # Check immediately, then wait if needed
    result = find_stable_dir()
    if result is None and wait_timeout:
        start_time = time.time()
        while time.time() - start_time < wait_timeout:
            time.sleep(1)
            result = find_stable_dir()
            if result:
                break

    if result:
        return result
    if not check_exists:
        return broadcast_weight_dir

    if invalid is not None:
        raise ValueError(f"No complete serving weights for step {step}: {invalid}") from invalid
    raise FileNotFoundError(f"No weight directory found for checkpoint step {step}")


def compute_pass_metrics(rewards: list[float]) -> dict[str, float]:
    """Unbiased pass@k and pass^k for one example's binary (0/1) rewards.

    pass@k = 1 - C(n-c, k) / C(n, k)  (at least one of k samples correct)
    pass^k = C(c, k) / C(n, k)        (all k samples correct)

    ``n`` = number of rewards, ``c`` = number correct, ``k`` = powers of 2 in [1, n].
    ``math.comb`` returns 0 when ``k`` exceeds its first argument, so the edge cases
    (``n - c < k`` → pass@k = 1; ``c < k`` → pass^k = 0) fall out without branching.
    """
    n = len(rewards)
    c = sum(1 for r in rewards if r == 1.0)
    out: dict[str, float] = {}
    k = 1
    while k <= n:
        n_choose_k = math.comb(n, k)
        out[f"pass@{k}"] = 1.0 - math.comb(n - c, k) / n_choose_k
        out[f"pass^{k}"] = math.comb(c, k) / n_choose_k
        k *= 2
    return out
