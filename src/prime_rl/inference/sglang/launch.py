"""Start one Proximax rollout worker with its in-process SGLang engine."""

import ipaddress
import json
import logging
import os
import selectors
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack, suppress
from pathlib import Path

from prime_rl.configs.inference import InferenceConfig, SGLangConfig
from prime_rl.inference.sglang.protocol import APPLY_LOADER, INITIAL_WEIGHT_VERSION, INITIALIZE_LOADER
from prime_rl.utils.nccl_compat import disable_nccl_p2p_if_unavailable

VERSION = "0.5.23"
LOADERS = [INITIALIZE_LOADER, APPLY_LOADER]
WORKER_MODULE = "prime_rl.inference.sglang.runtime"
# Wall-clock bound on Engine construction: the model load plus every TP rank's init.
STARTUP_TIMEOUT_S = 1800
# Leave time for escalation within the RL launcher's 60-second shutdown grace.
SHUTDOWN_TIMEOUT_S = 50
# Per-replica running-request limit when inference.sglang leaves it unset. 64 was measured at a
# 262144-token context; starting it at 131072 tokens is policy. Other contexts keep the 8K default.
LONG_CONTEXT_TOKENS = 131072
LONG_CONTEXT_RUNNING_REQUESTS = 64
DEFAULT_RUNNING_REQUESTS = 256


def native_args(config: InferenceConfig, port: int, *, elastic: bool = False) -> dict:
    """Pinned ServerArgs fields for one TP group. The engine opens no listener on host/port."""
    limits = config.sglang or SGLangConfig()
    config.check_sglang_profile(elastic=elastic)
    running = limits.max_running_requests
    if running is None:
        long_context = (config.model.max_model_len or 0) >= LONG_CONTEXT_TOKENS
        running = LONG_CONTEXT_RUNNING_REQUESTS if long_context else DEFAULT_RUNNING_REQUESTS
    if config.parallel.dp != 1 or config.api_server_count != 1:
        raise ValueError("Launch one SGLang TP group per inference endpoint")
    fields = {
        "model_path": config.model.name,
        "trust_remote_code": config.model.trust_remote_code,
        "host": "127.0.0.1",
        "port": port,
        "tp_size": config.parallel.tp,
        "dtype": "bfloat16",
        "enable_fp32_lm_head": True,
        "weight_version": INITIAL_WEIGHT_VERSION,
        "random_seed": config.seed,
        "schedule_policy": limits.schedule_policy,
        # The rollout sampler owns per-request draws independently of model kernels.
        "enable_deterministic_inference": False,
        "sampling_backend": "pytorch",  # The fixed and elastic workers register their seeded sampler here.
        "max_running_requests": running,
        "chunked_prefill_size": limits.chunked_prefill_size,
        "mem_fraction_static": config.gpu_memory_utilization,
        "enable_metrics": True,
        # Engine() silences native logs to "error" when this is omitted; the CLI default was info.
        "log_level": "info",
        "mamba_radix_cache_strategy": "extra_buffer_lazy",
        "custom_weight_loader": list(LOADERS),
    }
    if config.model.max_model_len is not None:
        fields["context_length"] = config.model.max_model_len
    if config.model.enforce_eager:
        fields["disable_cuda_graph"] = True
    if config.enable_prefix_caching is False:
        fields["disable_radix_cache"] = True
    # When unset, the serving worker may apply a measured long-proof ratio (runtime.proof_ratio).
    if limits.mamba_full_memory_ratio is not None:
        fields["mamba_full_memory_ratio"] = limits.mamba_full_memory_ratio
    return fields


def serving_metadata(config: InferenceConfig, fields: dict) -> tuple[dict, dict]:
    """Identity of the local full-weight policy requested from the pinned SGLang runtime.

    The owner can resolve these explicit engine arguments without CUDA or SGLang installed.
    Before serving, the worker compares the engine's actual model, tokenizer and dtype with
    this proof. An unset tokenizer uses the model's own snapshot.
    """
    parsed = {
        "model": config.model.name,
        "tokenizer": fields.get("tokenizer_path"),
        "dtype": config.model.dtype,
        "revision": fields.get("revision"),
        "tokenizer_revision": None,
        "enable_lora": config.enable_lora,
    }
    resolved = {
        "model": fields["model_path"],
        "tokenizer": fields.get("tokenizer_path") or fields["model_path"],
        "dtype": fields["dtype"],
    }
    return parsed, resolved


def stop(proc: subprocess.Popen) -> None:
    # Repeated TERM must not turn an orderly native drain into immediate group KILL.
    previous_handler = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        proc.terminate()
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=SHUTDOWN_TIMEOUT_S)
    finally:
        try:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        finally:
            signal.signal(signal.SIGTERM, previous_handler)


def start_worker(command: list, env: dict, stack: ExitStack, timeout: float = STARTUP_TIMEOUT_S) -> subprocess.Popen:
    """Start the worker in its own process group and return once its Engine is constructed.

    The worker inherits the write end of a pipe as PV_SGL_READY_FD, writes b"1" after Engine()
    returns and closes it. Nothing else bounds this wait: the Engine itself waits on a hung TP
    rank for as long as that rank stays alive.
    """
    reader, writer = os.pipe()
    with open(reader, "rb", buffering=0) as ready:
        try:
            worker = subprocess.Popen(
                command,
                env=dict(env, PV_SGL_READY_FD=str(writer)),
                start_new_session=True,
                pass_fds=(writer,),
            )
            stack.callback(stop, worker)
        finally:
            # The worker now holds the only write end, so its exit reads as EOF here.
            os.close(writer)
        with selectors.DefaultSelector() as selector:
            selector.register(ready, selectors.EVENT_READ)
            if not selector.select(timeout):
                raise TimeoutError(f"SGLang engine was not constructed within {timeout:.0f}s")
        if ready.read(1) != b"1":
            raise RuntimeError("SGLang worker closed its startup pipe before the engine was ready")
        return worker


def exit_on_term(signum, frame):
    raise SystemExit(128 + signum)


def align_nccl_transports() -> None:
    """Keep the native engine and trainer on compatible NCCL transports."""
    # SGLang 0.5.23 otherwise forces legacy CUDA IPC, while a co-located trainer
    # may export cuMem file descriptors. -2 is NCCL 2.32.3's native auto-detect.
    os.environ.setdefault("NCCL_CUMEM_ENABLE", "-2")
    try:
        disable_nccl_p2p_if_unavailable()
    except Exception as error:  # no NVML on this host
        logging.getLogger(__name__).warning("NCCL transport check skipped: %s", error)


API_KEY_VARS = ("PV_SGL_API_KEY", "VLLM_API_KEY")
# Clients send no Authorization header for this value, so it never names a key.
NO_KEY = "EMPTY"


def resolve_public_key(env: dict, *, loopback: bool) -> str | None:
    """Normalize inherited API-key variables for the worker environment, in place."""
    key = next((env[name] for name in API_KEY_VARS if env.get(name) not in (None, "", NO_KEY)), None)
    if key is None and not loopback:
        raise ValueError("Set the inference and orchestrator VLLM_API_KEY to serve SGLang beyond loopback")
    for name in API_KEY_VARS:
        if env.get(name) in ("", NO_KEY):
            del env[name]
    if key is not None:
        env["PV_SGL_API_KEY"] = key
    return key


def run(config: InferenceConfig) -> None:
    from prime_rl.utils.elastic_execution.context import load_context

    context = load_context("inference")
    host = config.local_listener.host
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    align_nccl_transports()
    inherited = dict(os.environ)
    resolve_public_key(inherited, loopback=loopback)
    python = os.environ.get("PV_SGLANG_PYTHON", sys.executable)
    # The supervisor and engine can have separate environments. Verify both the
    # runtime pin and its installed policy adapter before loading model weights.
    verify = (
        "from importlib.metadata import version; "
        "from prime_rl.inference.sglang import receiver, runtime, server; "
        "print(version('sglang'))"
    )
    version = subprocess.check_output([python, "-c", verify], text=True).splitlines()[-1].strip()
    if version != VERSION:
        raise RuntimeError(f"SGLang {VERSION} required, found {version}")
    # Pinned ServerArgs reads `port` only to derive DP-attention ZMQ ports, which this profile never
    # enables; NCCL takes its own free port. The public port is just a distinct per-replica value.
    fields = native_args(config, config.server.port, elastic=context is not None)
    if context is not None:
        parsed, resolved = serving_metadata(config, fields)
        if parsed != context.get("serving_config") or resolved != context.get("resolved_serving_config"):
            raise ValueError("SGLang launch arguments differ from the admitted policy identity")
        if context.get("transfer_protocol") is not None:
            from prime_rl.inference.sglang.elastic import ELASTIC_APPLY_LOADER, ELASTIC_INIT_LOADER
            from prime_rl.utils.elastic_execution.transfer import PROTOCOL

            if context["transfer_protocol"] != PROTOCOL or context.get("transfer_ranks") != config.parallel.tp:
                raise ValueError("SGLang transfer protocol or rank count differs from the assigned TP group")
            fields["custom_weight_loader"].extend([ELASTIC_INIT_LOADER, ELASTIC_APPLY_LOADER])
    with tempfile.TemporaryDirectory(prefix="pv-sglang-") as directory, ExitStack() as stack:
        env = dict(
            inherited,
            # The rollout wire reports the sampling distribution. SGLang reads this
            # switch at import, so pin it in each spawned worker before loading its sampler.
            SGLANG_RETURN_ORIGINAL_LOGPROB="0",
            PV_SGL_GROUP_FILE=str(Path(directory) / "group.json"),
            PV_SGL_ENGINE_ARGS=json.dumps(fields),
            PV_SGL_TP=str(config.parallel.tp),
            PV_SGL_MODEL=config.model.name,
            PV_SGL_KV_ON_UPDATE=(config.sglang or SGLangConfig()).kv_on_update,
        )
        if config.model.max_model_len is not None:
            env["PV_SGL_MAX_MODEL_LEN"] = str(config.model.max_model_len)
        previous_handler = signal.signal(signal.SIGTERM, exit_on_term)
        stack.callback(signal.signal, signal.SIGTERM, previous_handler)
        # The worker binds the public port only after all native TP ranks initialize.
        command = [python, "-m", WORKER_MODULE, "--host", host, "--port", str(config.server.port)]
        worker = start_worker(command, env, stack)
        raise RuntimeError(f"SGLang worker stopped (exit {worker.wait()})")
