import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from ipaddress import IPv4Address, IPv6Address, ip_address
from pathlib import Path
from subprocess import Popen
from threading import Event, Thread
from urllib.parse import urlparse

import psutil
import pynvml
import tomli_w

from prime_rl.configs.algorithm import FrozenModelConfig
from prime_rl.configs.inference import VllmRouterConfig
from prime_rl.configs.rl import VALUE_TRAIN_RDZV_PORT, RLConfig
from prime_rl.entrypoints.inference import vllm_overrides_fragment
from prime_rl.orchestrator.provenance import NATIVE_VLLM_URLS_ENV
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import (
    clean_future_steps,
    format_log_message,
    get_ckpt_dir,
    get_log_dir,
    resolve_latest_ckpt_step,
    validate_fixed_resume_target,
    validate_output_dir,
)
from prime_rl.utils.process import (
    DEFAULT_COMMON_ENV_VARS,
    DEFAULT_INFERENCE_ENV_VARS,
    DEFAULT_TRAINER_ENV_VARS,
    cleanup_process,
    cleanup_processes,
    cleanup_threads,
    monitor_process,
    set_proc_title,
)

RL_TOML = "rl.toml"
RL_SBATCH = "rl.sbatch"

TRAINER_TOML = "trainer.toml"
ORCHESTRATOR_TOML = "orchestrator.toml"
INFERENCE_TOML = "inference.toml"
VALUE_TOML = "value.toml"
POLICY_RDZV_PORT = 29500
EMA_RDZV_PORT = 29521
VLLM_LISTENER_OVERRIDES = frozenset(
    {"host", "port", "headless", "api_server_count", "uds", "ssl_keyfile", "ssl_certfile", "root_path"}
)
SLURM_ROUTER_WIRING = frozenset(
    {
        "ROUTER_PORT",
        "BACKEND_PORT",
        "PREFILL_PORT",
        "DECODE_PORT",
        "PORT",
        "ALL_ROUTER_ARGS",
        "REPLICA_IDX",
        "REPLICA_BASE",
        "RANK_IN_REPLICA",
        "INFERENCE_DP_LOCAL",
        "HOSTNAMES_STR",
        "CONFIG_DIR",
        "CONFIG_PATH",
    }
)


def get_physical_gpu_ids() -> list[int | str]:
    """Keep the order of a whole-GPU ordinal or UUID mask when subdividing it."""
    raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_visible is None:
        pynvml.nvmlInit()
        try:
            return list(range(pynvml.nvmlDeviceGetCount()))
        finally:
            pynvml.nvmlShutdown()
    if not raw_visible.strip():
        return []

    tokens = [token.strip() for token in raw_visible.split(",")]
    selectors: list[int | str] = []
    if all(token.startswith("GPU-") for token in tokens):
        for token in tokens:
            try:
                selector = f"GPU-{uuid.UUID(token[4:])}"
            except ValueError as exc:
                raise ValueError("CUDA_VISIBLE_DEVICES requires full GPU UUIDs") from exc
            if selector.lower() != token.lower():
                raise ValueError("CUDA_VISIBLE_DEVICES requires full GPU UUIDs")
            selectors.append(selector)
    else:
        for token in tokens:
            digits = token[1:] if token.startswith(("-", "+")) else token
            if not digits.isascii() or not digits.isdecimal():
                raise ValueError("CUDA_VISIBLE_DEVICES must list integer ordinals or full GPU UUIDs")
            ordinal = int(token)
            if ordinal < 0:
                break
            selectors.append(ordinal)
    if len(selectors) != len(set(selectors)):
        raise ValueError("CUDA_VISIBLE_DEVICES must identify distinct physical GPUs")
    if not selectors:
        return []

    from torch.cuda import device_count

    # CUDA stops at the first unavailable selector. Splitting the mask must not recover later devices.
    return selectors[: device_count()]


def _configured_ports(config: RLConfig) -> set[int]:
    """Listeners in the resolved config that may start after ports are assigned."""
    ports = {POLICY_RDZV_PORT, VALUE_TRAIN_RDZV_PORT}
    for component in (config.trainer, config.orchestrator):
        if component.weight_broadcast.type == "nccl":
            ports.add(component.weight_broadcast.port)
        transport = component.rollout_transport
        if transport.type == "zmq":
            ports.update(range(transport.port, transport.port + 3))
    if config.trainer.metrics_server is not None:
        ports.add(config.trainer.metrics_server.port)
    if config.inference is not None:
        ports.update((config.inference.server.port, config.inference.data_parallel_rpc_port))
        if (listener := config.inference.vllm_tcp_listener) is not None:
            ports.add(listener[2])
    if config.value_function is not None:
        value = config.value_function
        ports.update((value.transport.port, value.weight_broadcast.port, value.weight_broadcast.control_port))
        ports.update(port for url in value.evaluator.base_url if (port := urlparse(url).port) is not None)
    return ports


def _numeric_or_loopback_addresses(host: str) -> set[IPv4Address | IPv6Address]:
    if "%" in host:
        return set()
    with suppress(ValueError):
        return {ip_address(host)}
    if host == "localhost":
        with suppress(socket.gaierror):
            addresses = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
            return {ip_address(address[4][0]) for address in addresses}
    return set()


def _local_native_vllm_urls(config: RLConfig) -> str:
    client = config.orchestrator.model.client
    if config.inference is None or client.is_elastic:
        return ""
    listener = config.inference.vllm_tcp_listener
    if listener is None:
        return ""
    scheme, host, port = listener
    host = host.lower()
    # vLLM binds AF_INET for hostnames and AF_INET6 only for literal IPv6.
    bindings = _numeric_or_loopback_addresses(host)
    if host == "localhost":
        bindings = {address for address in bindings if address.version == 4}
    if len(bindings) != 1:
        return ""
    (binding,) = bindings
    local_ips = {
        ip_address(entry.address.split("%", 1)[0])
        for entries in psutil.net_if_addrs().values()
        for entry in entries
        if entry.family in (socket.AF_INET, socket.AF_INET6)
    }
    if not (binding.is_unspecified or binding.is_loopback or binding in local_ips):
        return ""

    native_urls = []
    for url in client.base_url:
        parsed = urlparse(url)
        client_port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
        if (
            parsed.scheme == scheme
            and client_port == port
            and parsed.path.rstrip("/") in ("", "/v1")
            and parsed.username is None
            and parsed.password is None
            and not (parsed.params or parsed.query or parsed.fragment)
        ):
            addresses = _numeric_or_loopback_addresses(parsed.hostname or "")
            if addresses and all(
                not address.is_unspecified
                and (
                    address == binding
                    or (
                        binding.is_unspecified
                        and address.version == binding.version
                        and (address.is_loopback or address in local_ips)
                    )
                )
                for address in addresses
            ):
                native_urls.append(url)
    return " ".join(native_urls)


def _stock_slurm_vllm_router(config: RLConfig) -> bool:
    inference = config.inference
    if inference is None or config.orchestrator.model.client.is_elastic:
        return False
    if config.slurm is not None and config.slurm.pre_run_command:
        return False
    deployment = inference.deployment
    if deployment.router.type != "vllm-router":
        return False
    overrides = [inference.vllm_extra]
    env_vars = config.env_vars.keys() | inference.env_vars.keys()
    if deployment.type == "disaggregated":
        overrides.extend((deployment.prefill_vllm_overrides, deployment.decode_vllm_overrides))
        env_vars |= deployment.prefill_env_vars.keys() | deployment.decode_env_vars.keys()
    if env_vars & SLURM_ROUTER_WIRING:
        return False
    return not any(values.keys() & VLLM_LISTENER_OVERRIDES for values in overrides)


def _cleanup_local_processes(processes: list[Popen], ema_process: Popen | None) -> None:
    if ema_process is None or ema_process.poll() is not None:
        cleanup_processes(processes)
        return

    # Let torchrun terminate its ranks. Keep their identities in case the supervisor exits first.
    descendants = []
    with suppress(psutil.NoSuchProcess):
        descendants = psutil.Process(ema_process.pid).children(recursive=True)
    ema_process.terminate()

    try:
        cleanup_processes(processes)
        try:
            ema_process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            cleanup_process(ema_process.pid, signal.SIGKILL)
            ema_process.wait()
    finally:
        for descendant in descendants:
            with suppress(psutil.NoSuchProcess):
                descendant.kill()


def write_config(config: RLConfig, output_dir: Path, exclude: set[str] | None = None) -> None:
    """Write resolved config to disk, excluding launcher-only fields."""
    output_dir.mkdir(parents=True, exist_ok=True)
    config_dict = config.model_dump(exclude=exclude, exclude_none=True, mode="json")
    with open(output_dir / RL_TOML, "wb") as f:
        tomli_w.dump(config_dict, f)


def write_subconfigs(config: RLConfig, output_dir: Path) -> None:
    """Write resolved subconfigs to disk as TOML files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / TRAINER_TOML, "wb") as f:
        tomli_w.dump(config.trainer.model_dump(exclude_none=True, mode="json"), f)

    with open(output_dir / ORCHESTRATOR_TOML, "wb") as f:
        tomli_w.dump(config.orchestrator.model_dump(exclude_none=True, mode="json"), f)

    if config.inference is not None:
        # Exclude launcher-only fields that are not needed by the vLLM server
        exclude_inference = {"deployment", "slurm", "output_dir", "dry_run"}
        with open(output_dir / INFERENCE_TOML, "wb") as f:
            tomli_w.dump(config.inference.model_dump(exclude=exclude_inference, exclude_none=True, mode="json"), f)

    if config.value_function is not None:
        with open(output_dir / VALUE_TOML, "wb") as f:
            tomli_w.dump(config.value_function.model_dump(exclude_none=True, mode="json"), f)


def rl_local(config: RLConfig):
    assert config.deployment.type == "single_node"

    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"),
        json_logging=config.log.json_logging,
    )

    config_dir = config.output_dir / "configs"
    write_subconfigs(config, config_dir)
    logger.info(f"Wrote subconfigs to {config_dir}")

    if config.dry_run:
        logger.success("Dry run complete. To start an RL run locally, remove --dry-run from your command.")
        return

    # Derive launcher-local GPU IDs from deployment config
    gpu_offset = 0
    num_infer_gpus = config.deployment.num_infer_gpus if config.inference is not None else 0
    infer_local_gpu_ids = list(range(gpu_offset, gpu_offset + num_infer_gpus))
    gpu_offset += num_infer_gpus
    trainer_local_gpu_ids = list(range(gpu_offset, gpu_offset + config.deployment.num_train_gpus))
    gpu_offset += config.deployment.num_train_gpus
    num_value_train_gpus = config.deployment.num_value_train_gpus if config.value_function is not None else 0
    value_trainer_local_gpu_ids = list(range(gpu_offset, gpu_offset + num_value_train_gpus))
    gpu_offset += num_value_train_gpus
    num_value_eval_gpus = config.deployment.num_value_eval_gpus if config.value_function is not None else 0
    value_evaluator_local_gpu_ids = list(range(gpu_offset, gpu_offset + num_value_eval_gpus))
    gpu_offset += num_value_eval_gpus
    total_requested_gpus = gpu_offset + config.deployment.num_ema_gpus
    ema_local_gpu_ids = list(range(gpu_offset, total_requested_gpus))
    physical_gpu_ids = get_physical_gpu_ids()
    if total_requested_gpus > len(physical_gpu_ids):
        raise ValueError(
            f"Requested {total_requested_gpus} GPUs via deployment settings, but only "
            f"{len(physical_gpu_ids)} physical GPU(s) are available: {physical_gpu_ids}"
        )
    physical_gpu_mapping = {local_id: physical_gpu_ids[local_id] for local_id in range(total_requested_gpus)}
    logger.info(f"Using local->physical GPU mapping: {physical_gpu_mapping}")

    infer_gpu_ids = [physical_gpu_mapping[local_gpu_id] for local_gpu_id in infer_local_gpu_ids]
    trainer_gpu_ids = [physical_gpu_mapping[local_gpu_id] for local_gpu_id in trainer_local_gpu_ids]
    value_trainer_gpu_ids = [physical_gpu_mapping[local_gpu_id] for local_gpu_id in value_trainer_local_gpu_ids]
    value_evaluator_gpu_ids = [physical_gpu_mapping[local_gpu_id] for local_gpu_id in value_evaluator_local_gpu_ids]
    ema_gpu_ids = [physical_gpu_mapping[local_gpu_id] for local_gpu_id in ema_local_gpu_ids]

    if ema_gpu_ids and isinstance(ema_gpu_ids[0], int):
        default_order = config.env_vars.get("CUDA_DEVICE_ORDER", DEFAULT_COMMON_ENV_VARS["CUDA_DEVICE_ORDER"])
        gpu_role_envs = [config.trainer.env_vars]
        if config.inference is not None:
            gpu_role_envs.append(config.inference.env_vars)
        if config.value_function is not None:
            gpu_role_envs.append(config.value_function.env_vars)
        if len({env.get("CUDA_DEVICE_ORDER", default_order) for env in gpu_role_envs}) > 1:
            raise ValueError("Dedicated EMA GPU ordinals require the same CUDA_DEVICE_ORDER in all local GPU roles")

    start_command = sys.argv
    logger.info("Starting RL run")
    logger.debug(f"RL start command: {' '.join(start_command)}")

    # Build shared W&B env vars for subprocesses. Shared mode is always on for
    # the rl entrypoint — trainer and orchestrator log to a single W&B run.
    # The monitor short-circuits when WANDB_MODE=disabled/offline is also set.
    wandb_shared_env: dict[str, str] = {
        "WANDB_SHARED_MODE": "1",
        "WANDB_SHARED_RUN_ID": os.environ.get("WANDB_SHARED_RUN_ID", uuid.uuid4().hex),
    }

    # Preserve explicitly configured external clients while allowing the native port override.
    if config.inference is not None and not config.orchestrator.model.client.is_elastic:
        base_url = config.orchestrator.model.client.base_url[0]
        parsed = urlparse(base_url)
        client_port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
        listener = config.inference.vllm_tcp_listener
        expected_port = listener[2] if listener is not None else config.inference.server.port
        if client_port not in {config.inference.server.port, expected_port}:
            raise ValueError(
                f"orchestrator.model.client.base_url port ({client_port}) does not match "
                f"the vLLM server port ({expected_port}). "
                f"Update the base_url to use port {expected_port} to match the inference server."
            )

    # Prepare paths to communicate with the trainer
    log_dir = get_log_dir(config.output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Start processes
    processes: list[Popen] = []
    ema_process = None
    monitor_threads: list[Thread] = []
    error_queue: list[Exception] = []
    stop_events: dict[str, Event] = {}
    run_done_file = (config.output_dir / f".rl_done_local_{os.getpid()}").resolve()
    run_done_file.unlink(missing_ok=True)

    def sigterm_handler(signum, frame):
        logger.warning("Received SIGTERM, terminating all processes...")
        sys.exit(1)

    previous_sigterm = signal.signal(signal.SIGTERM, sigterm_handler)

    try:
        from prime_rl.utils.utils import get_free_port

        reserved_ports = _configured_ports(config) if ema_gpu_ids else set()

        def next_local_port():
            port = get_free_port()
            while port in reserved_ports:
                port = get_free_port()
            reserved_ports.add(port)
            return port

        # Optionally, start inference process
        if config.inference:
            inference_cmd = ["inference", "@", (config_dir / INFERENCE_TOML).as_posix()]
            logger.info(f"Starting inference on GPU(s) {' '.join(map(str, infer_gpu_ids))}")
            logger.debug(f"Inference start command: {' '.join(inference_cmd)}")
            # If we don't log stdout, the server hangs
            with open(log_dir / "inference.log", "w") as log_file:
                inference_process = Popen(
                    inference_cmd,
                    env={
                        **os.environ,
                        **DEFAULT_COMMON_ENV_VARS,
                        **DEFAULT_INFERENCE_ENV_VARS,
                        **config.env_vars,
                        **config.inference.env_vars,
                        "CUDA_VISIBLE_DEVICES": ",".join(map(str, infer_gpu_ids)),
                    },
                    stdout=log_file,
                    stderr=log_file,
                )
            processes.append(inference_process)

            # Start monitoring thread
            stop_event = Event()
            stop_events["inference"] = stop_event
            monitor_thread = Thread(
                target=monitor_process,
                args=(inference_process, stop_event, error_queue, "inference"),
                daemon=True,
            )
            monitor_thread.start()
            monitor_threads.append(monitor_thread)
        else:
            logger.warning(
                "No [inference] block configured - the policy inference server will not be started here. "
                "Every algorithm requires a policy inference pool for evals + weight sync; "
                "make sure one is running at orchestrator.model.client.base_url "
                f"({', '.join(config.orchestrator.model.client.base_url)}), otherwise the orchestrator "
                "will hang waiting for it."
            )

        if config.value_function is not None:
            value_config_path = (config_dir / VALUE_TOML).as_posix()
            evaluator_assignments = (
                zip(value_evaluator_gpu_ids, config.value_function.evaluator.base_url, strict=True)
                if config.value_function.evaluator.placement == "dedicated"
                else ()
            )
            for evaluator_rank, (gpu_id, base_url) in enumerate(evaluator_assignments):
                evaluator_cmd = ["value-evaluator", "@", value_config_path]
                evaluator_port = urlparse(base_url).port
                if evaluator_port is None:
                    raise ValueError(f"Value evaluator base_url has no port: {base_url}")
                log_name = "value_evaluator.log" if evaluator_rank == 0 else f"value_evaluator_{evaluator_rank}.log"
                logger.info(f"Starting value evaluator {evaluator_rank} on GPU {gpu_id}")
                with open(log_dir / log_name, "w") as log_file:
                    evaluator_process = Popen(
                        evaluator_cmd,
                        env={
                            **os.environ,
                            **DEFAULT_COMMON_ENV_VARS,
                            **DEFAULT_TRAINER_ENV_VARS,
                            **config.env_vars,
                            **config.value_function.env_vars,
                            "CUDA_VISIBLE_DEVICES": str(gpu_id),
                            "VALUE_EVALUATOR_RANK": str(evaluator_rank),
                            "VALUE_EVALUATOR_PORT": str(evaluator_port),
                            "WANDB_SHARED_LABEL": f"value-evaluator-{evaluator_rank}",
                        },
                        stdout=log_file,
                        stderr=log_file,
                    )
                processes.append(evaluator_process)
                stop_event = Event()
                stop_events[f"value-evaluator-{evaluator_rank}"] = stop_event
                monitor_thread = Thread(
                    target=monitor_process,
                    args=(
                        evaluator_process,
                        stop_event,
                        error_queue,
                        f"value-evaluator-{evaluator_rank}",
                    ),
                    daemon=True,
                )
                monitor_thread.start()
                monitor_threads.append(monitor_thread)

            value_trainer_cmd = [
                "torchrun",
                "--role=value-trainer",
                f"--rdzv-endpoint=localhost:{next_local_port()}",
                f"--rdzv-id={uuid.uuid4().hex}",
                f"--log-dir={log_dir / 'value_trainer' / 'torchrun'}",
                f"--local-ranks-filter={','.join(map(str, config.value_function.log.ranks_filter))}",
                "--redirect=3",
                "--tee=3",
                f"--nproc-per-node={len(value_trainer_gpu_ids)}",
                "-m",
                "prime_rl.value.train",
                "@",
                value_config_path,
            ]
            logger.info(f"Starting value trainer on GPU(s) {' '.join(map(str, value_trainer_gpu_ids))}")
            with open(log_dir / "value_trainer.log", "w") as log_file:
                value_trainer_process = Popen(
                    value_trainer_cmd,
                    env={
                        **os.environ,
                        **DEFAULT_COMMON_ENV_VARS,
                        **DEFAULT_TRAINER_ENV_VARS,
                        **config.env_vars,
                        **config.value_function.env_vars,
                        **wandb_shared_env,
                        "WANDB_SHARED_LABEL": "value-trainer",
                        "CUDA_VISIBLE_DEVICES": ",".join(map(str, value_trainer_gpu_ids)),
                        "PRIME_RL_RUN_DONE_FILE": str(run_done_file),
                    },
                    stdout=log_file,
                    stderr=log_file,
                )
            processes.append(value_trainer_process)
            stop_event = Event()
            stop_events["value-trainer"] = stop_event
            monitor_thread = Thread(
                target=monitor_process,
                args=(value_trainer_process, stop_event, error_queue, "value-trainer"),
                daemon=True,
            )
            monitor_thread.start()
            monitor_threads.append(monitor_thread)

        frozen_endpoints: list[str] = []
        for env in config.orchestrator.train.env:
            algo = env.algo
            assert algo is not None, "TrainEnvConfig.algo must be resolved before launch (inherit_env_algorithms)"
            for ref in (algo.sampling.source, getattr(algo, "teacher", None)):
                if isinstance(ref, FrozenModelConfig):
                    frozen_endpoints.append(f"{ref.name} ({', '.join(ref.base_url)})")
        if frozen_endpoints:
            endpoints = ", ".join(dict.fromkeys(frozen_endpoints))
            logger.info(
                "Frozen model references are configured - the rl entrypoint does not start them. "
                f"Make sure these endpoints are serving before the orchestrator starts: {endpoints}; "
                "otherwise rollouts will hang."
            )

        orchestrator_cmd = ["orchestrator", "@", (config_dir / ORCHESTRATOR_TOML).as_posix()]
        logger.info("Starting orchestrator process")
        logger.debug(f"Orchestrator start command: {' '.join(orchestrator_cmd)}")
        with open(log_dir / "orchestrator.log", "w") as log_file:
            orchestrator_process = Popen(
                orchestrator_cmd,
                stdout=log_file,
                stderr=log_file,
                env={
                    **os.environ,
                    **DEFAULT_COMMON_ENV_VARS,
                    "LOGURU_FORCE_COLORS": "1",
                    "WANDB_PROGRAM": "uv run rl",
                    "WANDB_ARGS": json.dumps(start_command),
                    **config.env_vars,
                    **config.orchestrator.env_vars,
                    **wandb_shared_env,
                    NATIVE_VLLM_URLS_ENV: _local_native_vllm_urls(config),
                    "WANDB_SHARED_LABEL": "orchestrator",
                },
            )
        processes.append(orchestrator_process)

        # Start monitoring thread
        stop_event = Event()
        stop_events["orchestrator"] = stop_event
        monitor_thread = Thread(
            target=monitor_process,
            args=(orchestrator_process, stop_event, error_queue, "orchestrator"),
            daemon=True,
        )
        monitor_thread.start()
        monitor_threads.append(monitor_thread)

        roles = [("trainer", "prime_rl.trainer.rl.train", trainer_gpu_ids)]
        ema_env = {}
        if ema_gpu_ids:
            ema_env = {
                "PRIME_RL_EMA_ENDPOINT": f"127.0.0.1:{next_local_port()}",
                "PRIME_RL_EMA_SESSION": uuid.uuid4().hex,
            }
            roles.append(("ema", "prime_rl.trainer.rl.ema_worker", ema_gpu_ids))
        for role, module, gpu_ids in roles:
            cmd = [
                "torchrun",
                f"--role={role}",
                f"--rdzv-endpoint=localhost:{next_local_port()}",
                f"--rdzv-id={uuid.uuid4().hex}",
                f"--log-dir={log_dir / role / 'torchrun'}",
                f"--local-ranks-filter={','.join(map(str, config.trainer.log.ranks_filter))}",
                "--redirect=3",
                "--tee=3",
                f"--nproc-per-node={len(gpu_ids)}",
                "-m",
                module,
                "@",
                (config_dir / TRAINER_TOML).as_posix(),
            ]
            logger.info(f"Starting {role} on GPU(s) {' '.join(map(str, gpu_ids))}")
            logger.debug(f"{role} start command: {' '.join(cmd)}")
            with open(log_dir / f"{role}.log", "w") as log_file:
                process = Popen(
                    cmd,
                    env={
                        **os.environ,
                        **DEFAULT_COMMON_ENV_VARS,
                        **DEFAULT_TRAINER_ENV_VARS,
                        "LOGURU_FORCE_COLORS": "1",
                        "WANDB_PROGRAM": "uv run rl",
                        "WANDB_ARGS": json.dumps(start_command),
                        **config.env_vars,
                        **config.trainer.env_vars,
                        **wandb_shared_env,
                        **ema_env,
                        "WANDB_SHARED_LABEL": role,
                        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids)),
                    },
                    stdout=log_file,
                    stderr=log_file,
                )
            if role == "ema":
                ema_process = process
            else:
                processes.append(process)
            stop_event = Event()
            stop_events[role] = stop_event
            monitor_thread = Thread(target=monitor_process, args=(process, stop_event, error_queue, role), daemon=True)
            monitor_thread.start()
            monitor_threads.append(monitor_thread)

        # Monitor all processes for failures
        logger.success("Startup complete. Showing orchestrator logs...")

        tail_process = Popen(["tail", "-F", "--", str(log_dir / "orchestrator.log")])
        processes.append(tail_process)

        # Check for errors from monitor threads
        while True:
            if error_queue:
                logger.error(f"Error: {error_queue[0]}")
                logger.error("Terminating all processes...")
                sys.exit(1)
            if stop_events["orchestrator"].is_set() and stop_events["trainer"].is_set():
                break
            time.sleep(1)

        # Each monitor records the exit code before setting its completion event.
        if error_queue:
            logger.error(f"Error: {error_queue[0]}")
            sys.exit(1)
        if ema_process is not None:
            try:
                code = ema_process.wait(timeout=config.trainer.dist_timeout_seconds)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("EMA scorer timed out after trainer shutdown") from exc
            if code:
                raise RuntimeError(f"EMA scorer failed with exit code {code}")

        logger.success("Training finished!")

        if config.value_function is not None:
            run_done_file.touch()
            if value_trainer_process.poll() is None:
                logger.info("Waiting for the value trainer to write its final checkpoint")
                value_trainer_process.wait(timeout=config.value_function.dist_timeout_seconds)
            if value_trainer_process.returncode != 0:
                raise RuntimeError(f"Value trainer failed with exit code {value_trainer_process.returncode}")

    except KeyboardInterrupt:
        logger.warning("Received interrupt signal, terminating all processes...")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error occurred: {e}")
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            _cleanup_local_processes(processes, ema_process)
            cleanup_threads(monitor_threads)
            run_done_file.unlink(missing_ok=True)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)


def write_slurm_script(config: RLConfig, config_dir: Path, script_path: Path) -> None:
    """Write the SLURM script to disk."""
    from jinja2 import Environment, FileSystemLoader

    assert config.slurm is not None
    assert config.slurm.template_path is not None

    env = Environment(loader=FileSystemLoader(config.slurm.template_path.parent), keep_trailing_newline=True)
    template = env.get_template(config.slurm.template_path.name)

    offload = config.inference.kv_cache_offload if config.inference is not None else None
    is_mooncake = offload is not None and offload.type == "mooncake"
    mooncake_vars = dict(
        kv_offload=offload is not None,
        kv_offload_mooncake=is_mooncake,
        kv_offload_cpu_bytes=int(offload.cpu.num_bytes) if is_mooncake else 0,
        kv_offload_disk_path=str(offload.disk.path) if (is_mooncake and offload.disk is not None) else "",
        kv_offload_device_name=offload.device_name if is_mooncake else "",
    )

    # Per-component env vars: launcher defaults (shared + multi-node-specific) with the
    # user's config merged on top. Runtime wiring stays in the template.
    trainer_env_vars = {
        **DEFAULT_COMMON_ENV_VARS,
        **DEFAULT_TRAINER_ENV_VARS,
        **config.env_vars,
        **config.trainer.env_vars,
    }
    orchestrator_env_vars = {**DEFAULT_COMMON_ENV_VARS, **config.env_vars, **config.orchestrator.env_vars}
    inference_env_vars = (
        {**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars, **config.inference.env_vars}
        if config.inference
        else {}
    )
    value_env_vars = (
        {
            **DEFAULT_COMMON_ENV_VARS,
            **DEFAULT_TRAINER_ENV_VARS,
            **config.env_vars,
            **config.value_function.env_vars,
        }
        if config.value_function is not None
        else {}
    )
    value_template_vars = dict(
        value_enabled=config.value_function is not None,
        value_evaluator_dedicated=(
            config.value_function is not None and config.value_function.evaluator.placement == "dedicated"
        ),
        num_value_train_nodes=(
            config.deployment.num_value_train_nodes if config.deployment.type == "multi_node" else 0
        ),
        num_value_eval_nodes=(config.deployment.num_value_eval_nodes if config.deployment.type == "multi_node" else 0),
        value_evaluator_port=(config.value_function.evaluator.port if config.value_function is not None else 29612),
        value_train_rdzv_port=VALUE_TRAIN_RDZV_PORT,
        value_ranks_filter=(
            ",".join(map(str, config.value_function.log.ranks_filter)) if config.value_function is not None else "0"
        ),
        value_env_vars=value_env_vars,
    )
    ema_template_vars = {}
    if config.deployment.type == "multi_node":
        ema_template_vars["num_ema_nodes"] = config.deployment.num_ema_nodes
        if config.deployment.num_ema_nodes:
            ports = _configured_ports(config)
            ema_template_vars["ema_rdzv_port"] = EMA_RDZV_PORT
            ema_template_vars["ema_transfer_port"] = next(
                port for port in range(29520, 65536) if port not in ports and port != EMA_RDZV_PORT
            )
            ema_template_vars["ema_close_timeout"] = config.trainer.dist_timeout_seconds

    if config.deployment.type == "single_node":
        script = template.render(
            **config.slurm.template_vars,
            config_path=config_dir / RL_TOML,
            output_dir=config.output_dir,
            gpus_per_node=config.deployment.gpus_per_node,
        )
    elif config.inference is not None and config.inference.deployment.type == "disaggregated":
        infer_deploy = config.inference.deployment

        script = template.render(
            **config.slurm.template_vars,
            is_disaggregated=True,
            config_dir=config_dir,
            output_dir=config.output_dir,
            orchestrator_output_dir=config.orchestrator.output_dir,
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=infer_deploy.num_nodes * config.deployment.num_infer_replicas,
            nodes_per_infer_replica=infer_deploy.num_nodes,
            num_infer_replicas=config.deployment.num_infer_replicas,
            num_prefill_nodes=infer_deploy.num_prefill_nodes,
            num_decode_nodes=infer_deploy.num_decode_nodes,
            prefill_nodes_per_replica=infer_deploy.prefill_nodes_per_replica,
            decode_nodes_per_replica=infer_deploy.decode_nodes_per_replica,
            num_prefill_replicas=infer_deploy.num_prefill_replicas,
            num_decode_replicas=infer_deploy.num_decode_replicas,
            gpus_per_node=config.deployment.gpus_per_node,
            router=infer_deploy.router,
            native_vllm_router=_stock_slurm_vllm_router(config),
            prefill_port=infer_deploy.prefill_port,
            decode_port=infer_deploy.decode_port,
            inference_tp=config.inference.parallel.tp,
            inference_data_parallel_rpc_port=config.inference.data_parallel_rpc_port,
            use_deep_gemm=config.inference.use_deep_gemm,
            prefill_env_vars=infer_deploy.prefill_env_vars,
            decode_env_vars=infer_deploy.decode_env_vars,
            trainer_env_vars=trainer_env_vars,
            orchestrator_env_vars=orchestrator_env_vars,
            inference_env_vars=inference_env_vars,
            prefill_vllm_extra_json=vllm_overrides_fragment(infer_deploy.prefill_vllm_overrides),
            decode_vllm_extra_json=vllm_overrides_fragment(infer_deploy.decode_vllm_overrides),
            dp_per_node=config.deployment.gpus_per_node // config.inference.parallel.tp,
            **mooncake_vars,
            use_nccl_broadcast=config.weight_broadcast is not None and config.weight_broadcast.type == "nccl",
            ranks_filter=",".join(map(str, config.trainer.log.ranks_filter)),
            orchestrator_on_inference=config.deployment.orchestrator_on_inference,
            **value_template_vars,
            **ema_template_vars,
        )
    else:
        script = template.render(
            **config.slurm.template_vars,
            is_disaggregated=False,
            config_dir=config_dir,  # TODO: should prob have each subconfig path separately
            output_dir=config.output_dir,
            orchestrator_output_dir=config.orchestrator.output_dir,
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.total_infer_nodes,
            nodes_per_infer_replica=config.deployment.infer_nodes_per_replica,
            num_infer_replicas=config.deployment.num_infer_replicas,
            gpus_per_node=config.deployment.gpus_per_node,
            router=config.inference.deployment.router if config.inference else VllmRouterConfig(),
            native_vllm_router=_stock_slurm_vllm_router(config),
            infer_nodes_per_replica=config.deployment.infer_nodes_per_replica,
            backend_port=config.inference.deployment.backend_port if config.inference else 8100,
            inference_tp=config.inference.parallel.tp if config.inference else 1,
            inference_enable_expert_parallel=config.inference.enable_expert_parallel if config.inference else False,
            inference_data_parallel_rpc_port=config.inference.data_parallel_rpc_port if config.inference else 29600,
            dp_per_node=(config.deployment.gpus_per_node // config.inference.parallel.tp) if config.inference else 1,
            **mooncake_vars,
            use_nccl_broadcast=config.weight_broadcast is not None and config.weight_broadcast.type == "nccl",
            ranks_filter=",".join(map(str, config.trainer.log.ranks_filter)),
            orchestrator_on_inference=config.deployment.orchestrator_on_inference,
            trainer_env_vars=trainer_env_vars,
            orchestrator_env_vars=orchestrator_env_vars,
            inference_env_vars=inference_env_vars,
            **value_template_vars,
            **ema_template_vars,
        )

    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)


def validate_value_tokenizer_compatibility(config: RLConfig) -> None:
    """Fail before launch if a distinct critic would reinterpret policy token IDs."""
    if config.value_function is None or config.value_function.model is None:
        return
    from transformers import AutoTokenizer

    policy_config = config.orchestrator.tokenizer
    policy_name = policy_config.name or config.orchestrator.model.name
    policy_trust = (
        policy_config.trust_remote_code
        if policy_config.trust_remote_code is not None
        else config.orchestrator.model.trust_remote_code
    )
    value_name = config.value_function.tokenizer_name or config.value_function.model.name
    if value_name == policy_name:
        return

    policy_tokenizer = AutoTokenizer.from_pretrained(policy_name, trust_remote_code=policy_trust)
    value_tokenizer = AutoTokenizer.from_pretrained(
        value_name,
        trust_remote_code=config.value_function.model.trust_remote_code,
    )
    special_id_fields = ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")
    vocab_matches = policy_tokenizer.get_vocab() == value_tokenizer.get_vocab()
    special_ids_match = all(
        getattr(policy_tokenizer, field) == getattr(value_tokenizer, field) for field in special_id_fields
    )
    if not vocab_matches or not special_ids_match:
        raise ValueError(
            "value model tokenizer is incompatible with policy token IDs; choose a value model with the identical "
            "vocabulary/ID mapping, or set value_function.tokenizer_name to the compatible tokenizer explicitly"
        )


def rl_slurm(config: RLConfig):
    assert config.slurm is not None

    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"), json_logging=config.log.json_logging
    )

    config_dir = config.output_dir / "configs"
    log_dir = get_log_dir(config.output_dir)

    if config.deployment.type == "single_node":
        write_config(config, config_dir, exclude={"slurm", "dry_run", "clean_output_dir"})
        logger.info(f"Wrote config to {config_dir / RL_TOML}")

        train_env_names = [env.resolved_name for env in config.orchestrator.train.env]
        eval_env_names = [env.resolved_name for env in config.orchestrator.eval.env] if config.orchestrator.eval else []

        log_message = format_log_message(
            log_dir=log_dir,
            trainer=True,
            orchestrator=True,
            inference=True,
            train_env_names=train_env_names,
            eval_env_names=eval_env_names,
        )
    else:
        write_subconfigs(config, config_dir)
        logger.info(f"Wrote subconfigs to {config_dir}")

        train_env_names = [env.resolved_name for env in config.orchestrator.train.env]
        eval_env_names = [env.resolved_name for env in config.orchestrator.eval.env] if config.orchestrator.eval else []

        has_infer = config.deployment.infer_nodes_per_replica > 0
        log_message = format_log_message(
            log_dir=log_dir,
            trainer=True,
            orchestrator=has_infer,
            inference=has_infer,
            train_env_names=train_env_names,
            eval_env_names=eval_env_names,
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.total_infer_nodes if has_infer else 0,
        )

    script_path = config.output_dir / RL_SBATCH
    if config.trainer.dedicated_ema:
        log_message += f"\n  EMA scorer:       tail -F {log_dir}/ema.log"
    write_slurm_script(config, config_dir, script_path)
    logger.info(f"Wrote SLURM script to {script_path}")

    if config.dry_run:
        logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    logger.info(f"Submitting: sbatch {script_path}")
    result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"sbatch failed: {result.stderr.strip()}")
        sys.exit(1)

    logger.success(f"{result.stdout.strip()}\n\n{log_message}")


def rl(config: RLConfig):
    resuming = config.ckpt is not None and config.ckpt.resume_step is not None
    clean = config.clean_output_dir and not os.environ.get("NEVER_CLEAN_OUTPUT_DIR")
    ckpt_output_dir = config.ckpt.output_dir if config.ckpt else None
    validate_output_dir(config.output_dir, resuming=resuming, clean=clean, ckpt_output_dir=ckpt_output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if ckpt_output_dir is not None:
        ckpt_output_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale rollouts and broadcasts. When resuming, anything past the resume
    # step is stale. When training from scratch, every existing step directory is
    # stale — without this, a fresh run in a dirty output_dir would pick up rollouts
    # from a previous run and the orchestrator would see a negative async level.
    resume_step: int | None = None
    if resuming:
        resume_step = config.ckpt.resume_step
        if resume_step == -1:
            ckpt_base = ckpt_output_dir if ckpt_output_dir is not None else config.output_dir
            resume_step = resolve_latest_ckpt_step(get_ckpt_dir(ckpt_base))

    validate_fixed_resume_target(resume_step, config.trainer.max_steps)
    if resume_step is not None:
        get_logger().info(f"Resuming from step {resume_step}, cleaning future rollouts and broadcasts")
        clean_future_steps(config.output_dir, resume_step)
    else:
        get_logger().info("Training from scratch, cleaning any stale rollouts and broadcasts")
        clean_future_steps(config.output_dir, -1)

    if not config.dry_run:
        from prime_rl.trainer.model import pre_download_model

        pre_download_model(config.trainer.model.name)
        if config.value_function is not None and config.value_function.model is not None:
            if config.value_function.model.name != config.trainer.model.name:
                pre_download_model(config.value_function.model.name)
        validate_value_tokenizer_compatibility(config)

    if config.slurm is not None:
        rl_slurm(config)
    else:
        rl_local(config)


def main():
    set_proc_title("Launcher")
    rl(cli(RLConfig))


if __name__ == "__main__":
    main()
