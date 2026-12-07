from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field

import wandb
from httpx import AsyncClient
from prometheus_client.parser import text_string_to_metric_families

from prime_rl.utils.logger import get_logger

POLL_INTERVAL = 5.0
WINDOW_SIZE = 20
PD_ROLES = {"prefill", "decode"}

COUNTER_KEYS = {
    "sglang:generation_tokens_total": "generation_tokens_total",
    "sglang:prompt_tokens_total": "prompt_tokens_total",
    "vllm:prompt_tokens": "prompt_tokens_total",
    "vllm:prompt_tokens_total": "prompt_tokens_total",
    "vllm:generation_tokens": "generation_tokens_total",
    "vllm:generation_tokens_total": "generation_tokens_total",
    "vllm:request_success": "request_success_total",
    "vllm:request_success_total": "request_success_total",
    "vllm:prefix_cache_queries": "prefix_cache_queries",
    "vllm:prefix_cache_queries_total": "prefix_cache_queries",
    "vllm:prefix_cache_hits": "prefix_cache_hits",
    "vllm:prefix_cache_hits_total": "prefix_cache_hits",
    "vllm:nixl_num_failed_transfers_total": "nixl_failed_transfers_total",
    "vllm:nixl_num_failed_notifications_total": "nixl_failed_notifications_total",
    "vllm:nixl_num_kv_expired_reqs_total": "nixl_kv_expired_requests_total",
}

GAUGE_KEYS = {
    "sglang:num_running_reqs": "running_requests",
    "sglang:num_queue_reqs": "waiting_requests",
    "sglang:token_usage": "kv_cache_usage_perc",
    "vllm:num_requests_running": "running_requests",
    "vllm:num_requests_waiting": "waiting_requests",
    "vllm:kv_cache_usage_perc": "kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc": "kv_cache_usage_perc",
    "vllm:cpu_cache_usage_perc": "cpu_cache_usage_perc",
    "vllm:gpu_prefix_cache_hit_rate": "gpu_prefix_cache_hit_rate",
    "vllm:cpu_prefix_cache_hit_rate": "cpu_prefix_cache_hit_rate",
}

HISTOGRAM_SUM_KEYS = {
    "vllm:request_prefill_time_seconds_sum": "request_prefill_time_seconds_sum",
    "vllm:request_decode_time_seconds_sum": "request_decode_time_seconds_sum",
    "vllm:request_queue_time_seconds_sum": "request_queue_time_seconds_sum",
    "vllm:time_to_first_token_seconds_sum": "time_to_first_token_seconds_sum",
    "vllm:inter_token_latency_seconds_sum": "inter_token_latency_seconds_sum",
    "vllm:e2e_request_latency_seconds_sum": "e2e_request_latency_seconds_sum",
    "vllm:nixl_xfer_time_seconds_sum": "nixl_xfer_time_seconds_sum",
    "vllm:nixl_bytes_transferred_sum": "nixl_bytes_transferred_sum",
}

HISTOGRAM_COUNT_KEYS = {
    "vllm:request_prefill_time_seconds_count": "request_prefill_time_seconds_count",
    "vllm:request_decode_time_seconds_count": "request_decode_time_seconds_count",
    "vllm:request_queue_time_seconds_count": "request_queue_time_seconds_count",
    "vllm:time_to_first_token_seconds_count": "time_to_first_token_seconds_count",
    "vllm:inter_token_latency_seconds_count": "inter_token_latency_seconds_count",
    "vllm:e2e_request_latency_seconds_count": "e2e_request_latency_seconds_count",
    "vllm:nixl_xfer_time_seconds_count": "nixl_xfer_time_seconds_count",
    "vllm:nixl_bytes_transferred_count": "nixl_bytes_transferred_count",
}


@dataclass
class EngineRollup:
    running_requests: float = 0.0
    waiting_requests: float = 0.0
    kv_cache_usage_perc: float = 0.0
    cpu_cache_usage_perc: float | None = None
    gpu_prefix_cache_hit_rate: float | None = None
    cpu_prefix_cache_hit_rate: float | None = None
    prompt_tokens_total: float = 0.0
    generation_tokens_total: float = 0.0
    request_success_total: float = 0.0
    prefix_cache_queries: float = 0.0
    prefix_cache_hits: float = 0.0
    nixl_failed_transfers_total: float = 0.0
    nixl_failed_notifications_total: float = 0.0
    nixl_kv_expired_requests_total: float = 0.0
    request_prefill_time_seconds_sum: float = 0.0
    request_prefill_time_seconds_count: float = 0.0
    request_decode_time_seconds_sum: float = 0.0
    request_decode_time_seconds_count: float = 0.0
    request_queue_time_seconds_sum: float = 0.0
    request_queue_time_seconds_count: float = 0.0
    time_to_first_token_seconds_sum: float = 0.0
    time_to_first_token_seconds_count: float = 0.0
    inter_token_latency_seconds_sum: float = 0.0
    inter_token_latency_seconds_count: float = 0.0
    e2e_request_latency_seconds_sum: float = 0.0
    e2e_request_latency_seconds_count: float = 0.0
    nixl_xfer_time_seconds_sum: float = 0.0
    nixl_xfer_time_seconds_count: float = 0.0
    nixl_bytes_transferred_sum: float = 0.0
    nixl_bytes_transferred_count: float = 0.0


@dataclass
class NodeRollup:
    engines: dict[str, EngineRollup] = field(default_factory=dict)
    # Measured-only parsing records the (engine, attribute) pairs the scrape carried. None is the
    # ordinary form, where an absent sample reads as zero.
    measured: set[tuple[str, str]] | None = None

    @property
    def engine_count(self) -> int:
        return len(self.engines)

    def summed(self, attribute: str) -> float:
        return sum(getattr(engine, attribute) for engine in self.engines.values())

    def measures(self, attribute: str) -> bool:
        """Every engine of this scrape carried `attribute` (always true for ordinary parsing)."""
        return self.measured is None or all((engine, attribute) in self.measured for engine in self.engines)

    def delta(self, earlier: NodeRollup, attribute: str) -> float | None:
        """Growth of a cumulative total since `earlier`, or None for a reset or, under measured-only
        parsing, unless both scrapes measured it on the same engines."""
        if self.measured is not None:
            if self.engines.keys() != earlier.engines.keys() or not (
                self.measures(attribute) and earlier.measures(attribute)
            ):
                return None
            changes = [
                getattr(engine, attribute) - getattr(earlier.engines[key], attribute)
                for key, engine in self.engines.items()
            ]
            return sum(changes) if all(change >= 0 for change in changes) else None
        delta = self.summed(attribute) - earlier.summed(attribute)
        return None if delta < 0 else delta

    def values(self, attribute: str) -> list[float]:
        return [value for engine in self.engines.values() if (value := getattr(engine, attribute)) is not None]


@dataclass(frozen=True)
class MetricsEndpoint:
    client: AsyncClient
    role: str | None
    key: str


@dataclass(frozen=True)
class TimedRollup:
    timestamp: float
    rollup: NodeRollup


@dataclass(frozen=True)
class EndpointSample:
    endpoint: MetricsEndpoint
    timestamp: float
    rollup: NodeRollup


RECOGNIZED_KEYS = {**GAUGE_KEYS, **COUNTER_KEYS, **HISTOGRAM_SUM_KEYS, **HISTOGRAM_COUNT_KEYS}


def parse_prometheus_text(text: str, *, measured_only: bool = False) -> NodeRollup:
    """Parse vLLM Prometheus metrics into per-engine counters, gauges, and histogram totals.

    ``measured_only`` creates engines only from recognized vLLM samples, so a scrape
    with no vLLM measurement (empty, or process metrics only) yields no engines
    rather than an engine of default zeros. Ordinary polling keeps the upstream form.
    """
    engines: dict[str, EngineRollup] = {}
    measured = set() if measured_only else None
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if measured_only and sample.name not in RECOGNIZED_KEYS:
                continue
            engine_id = sample.labels.get("engine", "aggregate")
            engine = engines.setdefault(engine_id, EngineRollup())
            if measured is not None:
                measured.add((engine_id, RECOGNIZED_KEYS[sample.name]))
            if sample.name in GAUGE_KEYS:
                setattr(engine, GAUGE_KEYS[sample.name], float(sample.value))
            elif sample.name in COUNTER_KEYS:
                attribute = COUNTER_KEYS[sample.name]
                setattr(engine, attribute, getattr(engine, attribute) + float(sample.value))
            elif sample.name in HISTOGRAM_SUM_KEYS:
                setattr(engine, HISTOGRAM_SUM_KEYS[sample.name], float(sample.value))
            elif sample.name in HISTOGRAM_COUNT_KEYS:
                setattr(engine, HISTOGRAM_COUNT_KEYS[sample.name], float(sample.value))
    return NodeRollup(engines=engines, measured=measured)


def build_metrics_endpoints(
    admin_clients: list[AsyncClient], roles: list[str | None] | None = None
) -> list[MetricsEndpoint]:
    """Attach optional P/D roles to admin clients used for metrics polling."""
    if roles is None:
        roles = [None] * len(admin_clients)
    if len(roles) != len(admin_clients):
        raise ValueError(f"Got {len(roles)} inference metric role(s) for {len(admin_clients)} admin client(s)")

    endpoints: list[MetricsEndpoint] = []
    for client, role in zip(admin_clients, roles):
        normalized_role = role if role in PD_ROLES else None
        if role is not None and normalized_role is None:
            raise ValueError(f"Unsupported inference metrics role: {role}")
        endpoints.append(MetricsEndpoint(client=client, role=normalized_role, key=str(client.base_url).rstrip("/")))
    return endpoints


def max_vio(values: list[float]) -> float:
    """Return the max-load violation used for MoE load-balance reporting."""
    if not values:
        return 0.0
    balanced_load = sum(values) / len(values)
    if balanced_load == 0:
        return 0.0
    return (max(values) - balanced_load) / balanced_load


def endpoint_rates(samples: list[EndpointSample], previous: dict[str, TimedRollup], *attributes: str) -> list[float]:
    """Return one rate per endpoint with a valid interval for every requested counter."""
    rates = []
    for sample in samples:
        earlier = previous.get(sample.endpoint.key)
        if earlier is None or sample.timestamp <= earlier.timestamp:
            continue
        total = 0.0
        for attribute in attributes:
            delta = sample.rollup.delta(earlier.rollup, attribute)
            if delta is None:
                break
            total += delta
        else:
            rates.append(total / (sample.timestamp - earlier.timestamp))
    return rates


def counter_rate(samples: list[EndpointSample], previous: dict[str, TimedRollup], attribute: str) -> float | None:
    rates = endpoint_rates(samples, previous, attribute)
    return sum(rates) if rates else None


def counter_ratio(
    samples: list[EndpointSample],
    previous: dict[str, TimedRollup],
    numerator_attribute: str,
    denominator_attribute: str,
) -> float | None:
    """Compute a scope-level ratio from cumulative counters, including histogram sums and counts."""
    numerator_delta = 0.0
    denominator_delta = 0.0
    for sample in samples:
        previous_sample = previous.get(sample.endpoint.key)
        if previous_sample is None:
            continue
        endpoint_numerator_delta = sample.rollup.delta(previous_sample.rollup, numerator_attribute)
        endpoint_denominator_delta = sample.rollup.delta(previous_sample.rollup, denominator_attribute)
        if endpoint_numerator_delta is None or endpoint_denominator_delta is None:
            continue
        numerator_delta += endpoint_numerator_delta
        denominator_delta += endpoint_denominator_delta
    if denominator_delta <= 0:
        return None
    return numerator_delta / denominator_delta


def mean(values: list[float]) -> float | None:
    """Return the arithmetic mean for non-empty metric value lists."""
    if not values:
        return None
    return sum(values) / len(values)


def build_scope_metrics(
    scope: str,
    samples: list[EndpointSample],
    previous: dict[str, TimedRollup],
    *,
    measured_token_rates: list[float] | None = None,
) -> dict[str, float]:
    """Build W&B metric values for one inference scope."""

    def observed(attribute: str) -> list[float] | None:
        """Per-engine values; None (series omitted) unless every engine of every sample measured them."""
        if not all(sample.rollup.measures(attribute) for sample in samples):
            return None
        return [value for sample in samples for value in sample.rollup.values(attribute)]

    running_values = observed("running_requests")
    waiting_values = observed("waiting_requests")
    kv_values = observed("kv_cache_usage_perc")
    cpu_kv_values = observed("cpu_cache_usage_perc")
    prefix_gauge_values = observed("gpu_prefix_cache_hit_rate") or []
    cpu_prefix_values = observed("cpu_prefix_cache_hit_rate") or []

    prefix = f"inference/{scope}"
    metrics: dict[str, float] = {}
    for name, values in (("running", running_values), ("waiting", waiting_values)):
        if values is not None:
            metrics[f"{prefix}/{name}_requests"] = sum(values)
    for name, values in (("running", running_values), ("waiting", waiting_values)):
        if values is not None:
            metrics[f"{prefix}/{name}_imbalance"] = max_vio(values)
    for attribute in (
        "nixl_failed_transfers_total",
        "nixl_failed_notifications_total",
        "nixl_kv_expired_requests_total",
    ):
        if observed(attribute) is not None:
            metrics[f"{prefix}/{attribute}"] = sum(sample.rollup.summed(attribute) for sample in samples)

    if kv_values:
        metrics[f"{prefix}/kv_cache_usage_mean"] = sum(kv_values) / len(kv_values)
        metrics[f"{prefix}/kv_cache_usage_max"] = max(kv_values)
    if cpu_kv_values:
        metrics[f"{prefix}/cpu_kv_cache_usage_mean"] = sum(cpu_kv_values) / len(cpu_kv_values)
        metrics[f"{prefix}/cpu_kv_cache_usage_max"] = max(cpu_kv_values)

    prefix_cache_hit_rate = counter_ratio(samples, previous, "prefix_cache_hits", "prefix_cache_queries")
    if prefix_cache_hit_rate is None:
        prefix_cache_hit_rate = mean(prefix_gauge_values)
    if prefix_cache_hit_rate is not None:
        metrics[f"{prefix}/prefix_cache_hit_rate"] = prefix_cache_hit_rate
    cpu_prefix_cache_hit_rate = mean(cpu_prefix_values)
    if cpu_prefix_cache_hit_rate is not None:
        metrics[f"{prefix}/cpu_prefix_cache_hit_rate"] = cpu_prefix_cache_hit_rate

    if measured_token_rates is None:
        attributes = [
            name
            for role, name in (("prefill", "prompt_tokens_total"), ("decode", "generation_tokens_total"))
            if scope in ("agg", role)
        ]
        token_rates = [
            rate for attribute in attributes if (rate := counter_rate(samples, previous, attribute)) is not None
        ]
    else:
        token_rates = measured_token_rates
    if token_rates:
        metrics[f"{prefix}/throughput"] = sum(token_rates)

    counter_metrics = {
        "completed_requests": "request_success_total",
        "nixl_transfers_per_second": "nixl_xfer_time_seconds_count",
        "nixl_bytes_per_second": "nixl_bytes_transferred_sum",
    }
    for metric_name, attribute in counter_metrics.items():
        rate = counter_rate(samples, previous, attribute)
        if rate is not None:
            metrics[f"{prefix}/{metric_name}"] = rate

    histogram_metrics = {
        "avg_queue_time_seconds": (
            "request_queue_time_seconds_sum",
            "request_queue_time_seconds_count",
        ),
        "avg_ttft_seconds": (
            "time_to_first_token_seconds_sum",
            "time_to_first_token_seconds_count",
        ),
        "avg_tpot_seconds": (
            "inter_token_latency_seconds_sum",
            "inter_token_latency_seconds_count",
        ),
        "avg_e2e_latency_seconds": (
            "e2e_request_latency_seconds_sum",
            "e2e_request_latency_seconds_count",
        ),
        "nixl_transfer_time_seconds": (
            "nixl_xfer_time_seconds_sum",
            "nixl_xfer_time_seconds_count",
        ),
        "nixl_avg_bytes_per_transfer": (
            "nixl_bytes_transferred_sum",
            "nixl_bytes_transferred_count",
        ),
    }
    for metric_name, (sum_attribute, count_attribute) in histogram_metrics.items():
        value = counter_ratio(samples, previous, sum_attribute, count_attribute)
        if value is not None:
            metrics[f"{prefix}/{metric_name}"] = value

    prefill_time = counter_ratio(
        samples,
        previous,
        "request_prefill_time_seconds_sum",
        "request_prefill_time_seconds_count",
    )
    decode_time = counter_ratio(
        samples,
        previous,
        "request_decode_time_seconds_sum",
        "request_decode_time_seconds_count",
    )
    if scope == "prefill":
        if prefill_time is not None:
            metrics[f"{prefix}/avg_time_seconds"] = prefill_time
    elif scope == "decode":
        if decode_time is not None:
            metrics[f"{prefix}/avg_time_seconds"] = decode_time
    else:
        time_values = [value for value in (prefill_time, decode_time) if value is not None]
        if time_values:
            metrics[f"{prefix}/avg_time_seconds"] = sum(time_values) / len(time_values)

    return metrics


class InferenceMetricsCollector:
    """Polls vLLM Prometheus /metrics and logs smoothed role-aware values to W&B.

    The ``agg`` scope is always logged. The ``prefill`` and ``decode`` scopes are
    logged only when endpoints are explicitly or implicitly identified as a
    disaggregated P/D deployment.
    """

    def __init__(
        self,
        admin_clients: list[AsyncClient],
        roles: list[str | None] | None = None,
        *,
        membership=None,
        sink=None,
    ):
        # Allocation-owned execution only. `membership` is the committed policy pool (members,
        # endpoints, revision), re-read at every poll instead of the admin-client snapshot;
        # `sink(metrics, observed_at)` replaces the direct W&B call. Both default to off.
        self.membership = membership
        self.sink = sink
        self.membership_revision: int | None = None
        self.probationary = 0
        self.endpoints = build_metrics_endpoints(admin_clients, roles=roles)
        self.metric_history: dict[str, deque[float]] = {}
        self.previous: dict[str, TimedRollup] = {}
        self.task: asyncio.Task | None = None
        self.has_pd_roles = {endpoint.role for endpoint in self.endpoints if endpoint.role is not None} == PD_ROLES

    async def start(self):
        if self.sink is None:
            wandb.define_metric("inference/*", step_metric="_timestamp")

        async def poll_loop():
            while True:
                try:
                    await self.collect_and_log()
                except Exception as e:
                    if self.sink is not None:
                        raise
                    get_logger().debug(f"Inference metrics poll failed: {e!r}")
                await asyncio.sleep(POLL_INTERVAL)

        self.task = asyncio.create_task(poll_loop())

    def adopt_membership(self) -> None:
        """Poll exactly the committed serving membership, keyed by unit, pod and process incarnation.

        Any change of revision or endpoint identity starts fresh counter baselines and a new
        smoothing segment, so no delta or average spans two incarnations or two memberships.
        """
        pool = self.membership
        endpoints, self.probationary = [], 0
        for uid, member in pool.members.items():
            if member["state"] not in ("routable", "retiring"):
                self.probationary += 1  # prepared capacity is reported, never counted as active service
                continue
            for index, client in enumerate(pool.endpoints[uid].admin_clients):
                key = f"{uid}/{member['pod_uid']}/{member['incarnation']}/{index}"
                endpoints.append(MetricsEndpoint(client=client, role=None, key=key))
        changed = {endpoint.key for endpoint in endpoints} != {endpoint.key for endpoint in self.endpoints}
        if changed or pool.revision != self.membership_revision:
            self.previous.clear()
            self.metric_history.clear()
        self.membership_revision = pool.revision
        self.endpoints = endpoints

    def emit_sample(self, metrics: dict[str, float], responding: int, rate_covered: int | None = None) -> None:
        """Report current scrape coverage alongside metrics smoothed only across complete populations."""
        expected = len(self.endpoints)
        if responding != expected or (rate_covered is not None and 0 < rate_covered < expected):
            # A partial population is an observation, never a sample of the
            # complete aggregate. The next complete poll starts a fresh window.
            self.metric_history.clear()
            payload = dict(metrics)
        else:
            for key in [key for key in self.metric_history if key not in metrics]:
                del self.metric_history[key]
            for key, value in metrics.items():
                self.metric_history.setdefault(key, deque(maxlen=WINDOW_SIZE)).append(value)
            payload = {key: sum(self.metric_history[key]) / len(self.metric_history[key]) for key in metrics}
        payload["inference/agg/endpoints_expected"] = expected
        payload["inference/agg/endpoints_responding"] = responding
        if rate_covered is not None:
            payload["inference/agg/endpoints_rate_covered"] = rate_covered
            payload["inference/agg/endpoints_probationary"] = self.probationary
            payload["inference/agg/membership_revision"] = self.membership_revision
            if expected:
                payload["inference/agg/interval_coverage"] = rate_covered / expected
        if self.sink is not None:
            self.sink(payload, time.time())
        else:
            wandb.log({**payload, "_timestamp": time.time()})

    async def collect_and_log(self):
        now = time.monotonic()
        if self.membership is not None:
            self.adopt_membership()

        measured_only = self.membership is not None

        async def fetch(endpoint: MetricsEndpoint) -> EndpointSample | None:
            try:
                response = await endpoint.client.get("/metrics", timeout=5.0)
                response.raise_for_status()
                rollup = parse_prometheus_text(response.text, measured_only=measured_only)
            except Exception as e:
                get_logger().debug(f"Failed to read metrics from {endpoint.client.base_url}: {e!r}")
                return None
            if measured_only and not rollup.engines:
                # A scrape without engine measurements is a coverage gap for allocation-owned runs.
                get_logger().debug(f"No engine measurements in metrics from {endpoint.client.base_url}")
                return None
            return EndpointSample(endpoint=endpoint, timestamp=now, rollup=rollup)

        results = await asyncio.gather(*(fetch(endpoint) for endpoint in self.endpoints))
        samples = [sample for sample in results if sample is not None]
        if not samples:
            self.emit_sample({}, 0, 0 if measured_only else None)
            return

        measured_rates = None
        if self.membership is not None:
            measured_rates = endpoint_rates(samples, self.previous, "prompt_tokens_total", "generation_tokens_total")
        metrics = build_scope_metrics("agg", samples, self.previous, measured_token_rates=measured_rates)
        if self.has_pd_roles:
            for role in sorted(PD_ROLES):
                role_samples = [sample for sample in samples if sample.endpoint.role == role]
                if role_samples:
                    metrics.update(build_scope_metrics(role, role_samples, self.previous))

        self.emit_sample(metrics, len(samples), len(measured_rates) if measured_rates is not None else None)
        for sample in samples:
            self.previous[sample.endpoint.key] = TimedRollup(timestamp=sample.timestamp, rollup=sample.rollup)

    def raise_if_failed(self) -> None:
        if self.task is not None and self.task.done() and not self.task.cancelled():
            self.task.result()

    async def stop(self):
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            finally:
                self.task = None
