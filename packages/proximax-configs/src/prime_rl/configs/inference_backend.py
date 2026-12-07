"""Features of fixed-allocation policy endpoints in Proximax."""

import ipaddress
import socket
from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

InferenceBackend = Literal["vllm", "sglang"]
KVCacheOnUpdate = Literal["keep", "retract"]
# vLLM 0.32 SamplingParams and the SGLang token facade both floor positive temperatures.
NATIVE_MIN_POSITIVE_TEMPERATURE = 0.01
SGLANG_MAX_INFERENCE_RANKS = 4096  # The fixed publication protocol's world-size field.
SGLANG_POLICY_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"


def validate_sglang_policy_snapshot(config: dict, tp: int) -> None:
    """Check the dense policy loader against the local snapshot before reserving a GPU."""
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or architectures[:1] != [SGLANG_POLICY_ARCHITECTURE]:
        raise ValueError(f"SGLang policy loading requires {SGLANG_POLICY_ARCHITECTURE}, found {architectures!r}")
    if config.get("model_type") != "qwen3_5":
        raise ValueError("SGLang policy loading requires model_type=qwen3_5")
    text = config.get("text_config") or {}
    if not isinstance(text, dict):
        raise ValueError("Expected a Qwen3.5 text_config object")
    if any(c.get(k) is not None for c in (config, text) for k in ("quantization_config", "compression_config")):
        raise ValueError("Quantized SGLang policy snapshots are unsupported")

    def positive(name, default=None):
        value = text.get(name, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"SGLang policy text_config.{name} must be a positive integer")
        return value

    # SGLang 0.5.23's Qwen3_5TextConfig inherits these Qwen3NextConfig defaults.
    # Its layers_block_type uses the interval, even if the HF config also lists layer_types.
    layers = positive("num_hidden_layers", 48)
    interval = positive("full_attention_interval")
    # Every dense layer shards two MLP projections of this width across TP.
    if positive("intermediate_size", 5632) % tp:
        raise ValueError(f"SGLang dense MLP intermediate_size must be divisible by TP={tp}")
    if text.get("hidden_act", "silu") != "silu":
        raise ValueError("SGLang's dense Qwen3.5 MLP requires hidden_act=silu")
    if layers >= interval:
        q = positive("num_attention_heads", 16)
        kv = positive("num_key_value_heads", 2)
        if q % tp or (kv % tp and tp % kv):
            raise ValueError(f"SGLang full attention with {q} query and {kv} KV heads cannot shard at TP={tp}")
    if interval > 1:
        for field, default in (("linear_num_key_heads", 16), ("linear_num_value_heads", 32)):
            if positive(field, default) % tp:
                raise ValueError(f"SGLang linear attention {field} must be divisible by TP={tp}")


def _literal_ip(host: str):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # The system IPv4 parser also accepts numeric spellings such as 127.1.
        try:
            return ipaddress.IPv4Address(socket.inet_aton(host))
        except OSError:
            return None
    return (address.ipv4_mapped or address) if isinstance(address, ipaddress.IPv6Address) else address


def serving_hosts(host: str, *, ipv4_wildcard: bool = False) -> tuple[str, ...]:
    """Possible literal destinations of a serving host, without a DNS lookup."""
    host = host.removesuffix(".")
    if host == "localhost":
        return ("127.0.0.1", "::1")
    address = _literal_ip(host)
    if address is None:
        return (host,)
    if ipv4_wildcard and address.version == 4 and address.is_loopback:
        return ("127.0.0.1",)
    if address.is_unspecified:
        return ("127.0.0.1" if address.version == 4 else "::1",)
    return (str(address),)


def serving_addresses(url: str, ipv4_wildcard_ports: Collection[int] = ()) -> set[tuple[str, int]]:
    parsed = urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return {(host, port) for host in serving_hosts(parsed.hostname or "", ipv4_wildcard=port in ipv4_wildcard_ports)}


def wildcard_families(bind: str, *, sglang: bool = False, local: bool = False) -> tuple[int, ...]:
    """IP families a package-managed wildcard can receive.

    vLLM pre-binds a raw IPv6 socket using the kernel default. SGLang's
    asyncio server explicitly binds IPv6-only. For a remote raw socket the
    worker's kernel setting is unknown, so include both possible families.
    An empty bind denotes llm-d's Go tcp ":port" dual-stack listener.
    """
    if not bind:
        return (4, 6)
    address = _literal_ip(bind)
    if address is None or not address.is_unspecified:
        return ()
    if address.version == 4:
        return (4,)
    if sglang:
        return (6,)
    if local:
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
                if sock.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY):
                    return (6,)
        except OSError:
            pass  # No local evidence that excludes the IPv4 family.
    return (4, 6)


def resolve_allocated_policy_urls(urls: dict[str, int | None]) -> set[str]:
    """Expand the fixed allocation's own TCP listeners once, on its compute node."""
    expanded = set(urls)
    by_host = {}
    for url, version in urls.items():
        for host, port in serving_addresses(url):
            try:
                ipaddress.ip_address(host)
                continue
            except ValueError:
                pass
            if host not in by_host:
                try:
                    answers = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
                except OSError as exc:
                    raise ValueError(f"Could not resolve allocated policy listener {host!r}") from exc
                by_host[host] = {ipaddress.ip_address(answer[4][0]) for answer in answers}
            ips = [ip for ip in by_host[host] if version is None or ip.version == version]
            if not ips:
                raise ValueError(f"No matching addresses for allocated policy listener {host!r}")
            for ip in ips:
                address = f"[{ip}]" if ip.version == 6 else str(ip)
                expanded.add(f"http://{address}:{port}/v1")
    return expanded


@dataclass(frozen=True)
class BackendCapabilities:
    prompt_logprobs: bool
    lora: bool
    dp_rank_header: bool
    kv_on_update: KVCacheOnUpdate


BACKEND_CAPABILITIES = {
    "vllm": BackendCapabilities(prompt_logprobs=True, lora=True, dp_rank_header=True, kv_on_update="keep"),
    "sglang": BackendCapabilities(prompt_logprobs=True, lora=False, dp_rank_header=False, kv_on_update="keep"),
}
