"""How an env's train rollouts are produced — the sample strategy.

The algorithm (``algo/``) consumes finalized rollouts and compiles them into
per-token loss-component weights; the sampler owns where those rollouts come
from. Today that is one question — which model generates them — and its
consequences (sampling logprobs, prefix-cache salting, and off-policy
staleness are all liveness questions about the source). Future sampling
strategies (replay buffers, branching) extend here, not the algorithm.
"""

from __future__ import annotations

import socket
from collections.abc import Callable, Collection, Mapping, Sequence
from ipaddress import ip_address
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import verifiers.v1 as vf

from prime_rl.configs.algorithm import FrozenModelConfig, SamplingConfig
from prime_rl.configs.inference_backend import NATIVE_MIN_POSITIVE_TEMPERATURE
from prime_rl.orchestrator.algo import connect_frozen_pool
from prime_rl.orchestrator.provenance import MIN_POSITIVE_TEMPERATURE_KEY

if TYPE_CHECKING:
    from renderers import RendererConfig

    from prime_rl.utils.client import InferencePool


def local_wildcard_addresses(wildcard_families: Mapping[int, Sequence[int]]) -> set[tuple[str, int]]:
    """Addresses reachable on these worker sockets from the orchestrator node."""
    if not wildcard_families:
        return set()
    import psutil

    addresses = set()
    for bindings in psutil.net_if_addrs().values():
        for binding in bindings:
            version = {socket.AF_INET: 4, socket.AF_INET6: 6}.get(binding.family)
            if version and "%" not in binding.address:
                addresses.update(
                    (binding.address, port) for port, families in wildcard_families.items() if version in families
                )
    return addresses


def native_sampling_route(
    urls: Collection[str],
    wildcard_families: Mapping[int, Sequence[int]],
    client_urls: Collection[str] = (),
    *,
    local_workers: bool = False,
    uvicorn_binds: bool = False,
) -> Callable[[str], bool | None]:
    """Classify native, external and ambiguous destinations using the launch's address snapshot."""

    def literal(host):
        try:
            address = ip_address(host)
        except ValueError:
            return None
        return getattr(address, "ipv4_mapped", None) or address

    def endpoint(url):
        try:
            parsed = urlsplit(url)
            host = (parsed.hostname or "").removesuffix(".")
            port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
            if (
                parsed.scheme not in ("http", "https")
                or parsed.path.rstrip("/") not in ("", "/v1")
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
                or not host
                or "%" in host
                or not port
            ):
                return None
            return parsed.scheme, host, port
        except ValueError:
            return None

    # Look up only listener names and candidate clients on a matching scheme/port.
    # Construction runs off the event loop. A completed rollout only reads this snapshot.
    dns = {}

    def resolve(host):
        if (address := literal(host)) is not None:
            return {address}
        if host not in dns:
            try:
                dns[host] = {literal(row[4][0]) for row in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)}
            except OSError:
                dns[host] = set()
        return dns[host]

    def normalized(ips, port):
        # Unspecified addresses are binds, not unique client destinations.
        wildcard = 4 in wildcard_families.get(port, ())
        return {"127.0.0.1" if wildcard and ip.version == 4 and ip.is_loopback else str(ip) for ip in ips}

    declared = {key for url in urls if (key := endpoint(url)) is not None}
    # Uvicorn/asyncio binds each available local address of a named host. vLLM
    # pre-binds a single socket. A non-local DNS answer is never positive proof.
    interfaces = local_wildcard_addresses({port: (4, 6) for _, _, port in declared}) if uvicorn_binds else set()
    owned = {}
    possible = {}
    for scheme, host, port in declared:
        key = (scheme, port)
        owned.setdefault(key, set())
        if not local_workers and literal(host) is None:
            continue  # A separately launched worker can be attested by its exact hostname.
        ips = resolve(host)
        if len(ips) == 1:
            owned[key].update(normalized(ips, port))
        else:
            possible.setdefault(key, set()).update(normalized(ips, port))
            owned[key].update(normalized((ip for ip in ips if (str(ip), port) in interfaces), port))
    for host, port in local_wildcard_addresses(wildcard_families):
        for scheme in ("http", "https"):
            if (scheme, port) in owned:
                owned[scheme, port].update(normalized((literal(host),), port))
    for url in client_urls:
        if (key := endpoint(url)) is not None:
            scheme, host, port = key
            if (scheme, port) in owned and (local_workers or key not in declared):
                resolve(host)

    def matches(url):
        key = endpoint(url)
        if key is None:
            return False
        scheme, host, port = key
        socket_key = (scheme, port)
        if socket_key not in owned:
            return False
        address = literal(host)
        if not local_workers and key in declared:
            return address is None or not address.is_unspecified
        ips = {address} if address is not None else dns.get(host)
        if ips is None:
            return False
        if not ips:
            return None if local_workers else False
        targets = normalized(ips, port)
        native = owned[socket_key]
        candidates = native | possible.get(socket_key, set())
        # Some HTTP clients can connect to an unspecified address through loopback.
        # The spelling doesn't identify which server accepted the completed request.
        if local_workers and (
            ("0.0.0.0" in targets and "127.0.0.1" in candidates) or ("::" in targets and "::1" in candidates)
        ):
            return None
        if targets <= native:
            return True
        if targets & candidates:
            return None
        return False

    return matches


class Sampler:
    """One env's rollout source.

    ``pool`` is the pool train rollouts are generated from: the policy pool,
    swapped for a connected frozen pool in :meth:`setup` when the source is an
    inline frozen model. A frozen source *generates* rollouts, so its pool uses
    the renderer (token-in/out) client (built from ``renderer_config``) — the
    rollout must carry tokens for training."""

    def __init__(
        self, config: SamplingConfig, policy_pool: InferencePool, renderer_config: RendererConfig | None = None
    ):
        assert config.source is not None, "sampling.source must be resolved by config validation"
        self.config = config
        self.pool: InferencePool = policy_pool
        self.renderer_config = renderer_config
        self.connected_pools: list[InferencePool] = []  # client pools connected in setup(); closed at shutdown

    async def setup(self) -> None:
        """Connect a client pool to a frozen sampling source and wait for
        readiness. Must run before dispatching."""
        if isinstance(self.config.source, FrozenModelConfig):
            from renderers import AutoRendererConfig

            self.pool = await connect_frozen_pool(
                self.config.source, policy_pool=self.pool, renderer_config=self.renderer_config or AutoRendererConfig()
            )
            self.connected_pools.append(self.pool)

    @property
    def samples_from_live_policy(self) -> bool:
        return self.config.source == "policy"

    def record_temperature_floor(self, trace: vf.WireTrace, client: vf.ClientConfig) -> None:
        """Bind the new trace to the dispatched worker's effective-temperature contract."""
        owns_route = getattr(self.pool, "native_sampling_route", None)
        if not self.samples_from_live_policy or owns_route is None:
            return
        for call in trace.calls:
            temperature = call.sampling.temperature if call.sampling is not None else None
            if temperature is None or not 0 < temperature < NATIVE_MIN_POSITIVE_TEMPERATURE:
                continue
            if call.error is None and call.node is not None and 0 <= call.node < len(trace.nodes):
                node = trace.nodes[call.node]
                if node.sampled and any(node.mask):
                    native = owns_route(client.base_url)
                    if native is None:
                        from prime_rl.orchestrator.episodes import UnsupportedEpisodeError

                        raise UnsupportedEpisodeError(
                            f"Cannot score a sampled policy call at temperature {temperature} on {client.base_url}: "
                            "the configured addresses do not identify a single sampling temperature. "
                            f"Use a dedicated hostname or address, or request at least {NATIVE_MIN_POSITIVE_TEMPERATURE}."
                        )
                    if native:
                        trace.info[MIN_POSITIVE_TEMPERATURE_KEY] = NATIVE_MIN_POSITIVE_TEMPERATURE
                    return

    def sampling_args(self, args: dict) -> dict:
        """Source-specific sampling-arg overrides. Sampling logprobs are only
        needed for importance ratios on policy-sampled tokens — frozen
        endpoints may reject the knob."""
        if not self.samples_from_live_policy:
            args.pop("logprobs", None)
        return args
