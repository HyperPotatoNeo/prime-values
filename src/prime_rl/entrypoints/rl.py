import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from subprocess import Popen
from threading import Event, Thread
from urllib.parse import urlparse

import pynvml

from prime_rl.configs.algorithm import FrozenModelConfig
from prime_rl.configs.inference import VllmRouterConfig
from prime_rl.configs.rl import VALUE_TRAIN_RDZV_PORT, RLConfig
from prime_rl.configs.trainer import SamplerReplayLossConfig
from prime_rl.entrypoints.inference import role_overrides, vllm_overrides_fragment
from prime_rl.utils.config import cli, write_resolved_config
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.pathing import (
    clean_future_steps,
    format_log_message,
    get_log_dir,
    guard_unmanaged_paths,
    prepare_dry_run_output_dir,
    validate_output_dir,
)
from prime_rl.utils.process import (
    DEFAULT_COMMON_ENV_VARS,
    DEFAULT_INFERENCE_ENV_VARS,
    DEFAULT_TRAINER_ENV_VARS,
    cleanup_processes,
    cleanup_threads,
    monitor_process,
    set_proc_title,
)
from prime_rl.utils.replay_files import FIXED_CONSUMER_ENV, bind_fixed_consumer

RL_CONFIG = "rl.json"
RL_SBATCH = "rl.sbatch"

TRAINER_CONFIG = "trainer.json"
ORCHESTRATOR_CONFIG = "orchestrator.json"
INFERENCE_CONFIG = "inference.json"
VALUE_CONFIG = "value.json"
EMA_RDZV_PORT = 29521


def _configured_ports(config: RLConfig) -> set[int | None]:
    """Explicit listeners that may start after the launcher chooses rendezvous ports."""
    ports = {29500, VALUE_TRAIN_RDZV_PORT, EMA_RDZV_PORT}
    if config.trainer.weight_broadcast.type == "nccl":
        ports.add(config.trainer.weight_broadcast.port)
    if config.trainer.metrics_server is not None:
        ports.add(config.trainer.metrics_server.port)
    for transport in (config.trainer.rollout_transport, config.orchestrator.rollout_transport):
        if transport.type == "zmq":
            ports.update(range(transport.port, transport.port + 3))
    if config.inference is not None:
        inference = config.inference
        ports.add(inference.data_parallel_rpc_port)
        ports.add(inference.server.port)
        if (listener := inference.local_listener) is not None:
            ports.add(listener.port)
        if inference.backend == "sglang" and config.deployment.type == "single_node":
            ports.update(range(inference.server.port, inference.server.port + inference.parallel.dp))
    if config.value_function is not None:
        value = config.value_function
        ports.update((value.transport.port, value.weight_broadcast.port, value.weight_broadcast.control_port))
        ports.update(urlparse(url).port for url in value.evaluator.base_url)
    return ports


def get_physical_gpu_ids() -> list[int] | list[str]:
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
    tokens = [part.strip() for part in raw_visible.split(",")]
    selectors: list[int] | list[str]
    if all(token.startswith("GPU-") for token in tokens):
        try:
            selectors = [f"GPU-{uuid.UUID(token[4:])}" for token in tokens]
        except ValueError as exc:
            raise ValueError("CUDA_VISIBLE_DEVICES must list full GPU UUIDs when using UUID selectors") from exc
        if any(value.lower() != token.lower() for value, token in zip(selectors, tokens, strict=True)):
            raise ValueError("CUDA_VISIBLE_DEVICES must list full GPU UUIDs when using UUID selectors")
    else:
        ordinals = []
        for token in tokens:
            digits = token[1:] if token.startswith(("-", "+")) else token
            if not digits.isascii() or not digits.isdecimal():
                raise ValueError("CUDA_VISIBLE_DEVICES must list integer ordinals or full GPU UUIDs")
            ordinal = int(token)
            if ordinal < 0:
                break
            ordinals.append(ordinal)
        selectors = ordinals
    if not selectors:
        return []
    if len(selectors) != len(set(selectors)):
        raise ValueError("CUDA_VISIBLE_DEVICES must identify distinct physical GPUs")
    # An out-of-range ordinal or an unavailable UUID ends the visible prefix.
    # Splitting the mask must never expose a device beyond that boundary.
    from torch.cuda import device_count

    return selectors[: device_count()]


def _sglang_gpu_ordinals(gpu_ids: list[str], env: dict[str, str]) -> list[int]:
    """SGLang indexes NVML with the same integers it passes to CUDA. Verify both namespaces."""
    pynvml.nvmlInit()
    try:
        ordinals = [pynvml.nvmlDeviceGetIndex(pynvml.nvmlDeviceGetHandleByUUID(token)) for token in gpu_ids]
    finally:
        pynvml.nvmlShutdown()
    # Probe a separate process with exactly the proposed child mask and device order.
    # Container-local CUDA ordinals need not name the NVML device with the same index.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, torch; print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) "
            "for i in range(torch.cuda.device_count())]))",
        ],
        env={**env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, ordinals))},
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        raise ValueError(f"Cannot verify the SGLang CUDA ordinal mapping for {gpu_ids}: {probe.stderr.strip()}")
    actual = [token.removeprefix("GPU-").lower() for token in json.loads(probe.stdout)]
    if actual != [token[4:] for token in gpu_ids]:
        raise ValueError("SGLang CUDA ordinals do not match the requested GPU UUIDs at the corresponding NVML indices")
    return ordinals


def write_config(config: RLConfig, output_dir: Path, exclude: set[str] | None = None) -> None:
    """Write resolved JSON without dropping explicit disabled optional sections."""
    guard_unmanaged_paths(output_dir)
    write_resolved_config(config, output_dir / RL_CONFIG, exclude=exclude)


def write_subconfigs(config: RLConfig, output_dir: Path) -> None:
    """Write lossless resolved JSON for the component CLIs."""
    guard_unmanaged_paths(output_dir)
    if config.trainer.model.cp > 1:
        # CP ranks consume a shared data row. Persist the actual launcher allocation
        # so the ordinary checkpoint importer can establish the physical trainer world.
        write_resolved_config(config.deployment, output_dir / "deployment.json")
    components = (
        (TRAINER_CONFIG, config.trainer, None),
        (ORCHESTRATOR_CONFIG, config.orchestrator, None),
        (INFERENCE_CONFIG, config.inference, {"deployment", "slurm", "output_dir", "dry_run"}),
        (VALUE_CONFIG, config.value_function, None),
    )
    for filename, component, exclude in components:
        if component is not None:
            write_resolved_config(component, output_dir / filename, exclude=exclude)


def rl_local(config: RLConfig, *, fixed_replay_env: dict[str, str] | None = None):
    assert config.deployment.type == "single_node"

    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"),
        json_logging=config.log.json_logging,
    )

    artifact_dir = prepare_dry_run_output_dir(config.output_dir) if config.dry_run else config.output_dir
    config_dir = artifact_dir / "configs"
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
    ema_local_gpu_ids = list(range(gpu_offset, gpu_offset + config.deployment.num_ema_gpus))
    total_requested_gpus = gpu_offset + config.deployment.num_ema_gpus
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

    # Prepare paths to communicate with the trainer
    log_dir = get_log_dir(config.output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Start processes
    processes: list[Popen] = []
    supervisors: set[Popen] = set()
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
        reserved_ports = _configured_ports(config)

        def next_local_port():
            from prime_rl.utils.utils import get_free_port

            port = get_free_port()
            while port in reserved_ports:
                port = get_free_port()
            reserved_ports.add(port)
            return port

        # Optionally, start inference process
        if config.inference:
            inference_cmd = ["inference", "@", (config_dir / INFERENCE_CONFIG).as_posix()]
            # vLLM serves all local DP ranks from one process; SGLang runs one independent TP group
            # per endpoint on consecutive ports, matching orchestrator.model.client.base_url.
            tp = config.inference.parallel.tp
            sglang = config.inference.backend == "sglang"
            inference_env = ordinary_child_environment(
                {
                    **os.environ,
                    **DEFAULT_COMMON_ENV_VARS,
                    **DEFAULT_INFERENCE_ENV_VARS,
                    **config.env_vars,
                    **config.inference.env_vars,
                }
            )
            if sglang and infer_gpu_ids and isinstance(infer_gpu_ids[0], str):
                infer_gpu_ids = _sglang_gpu_ordinals(infer_gpu_ids, inference_env)
            groups = (
                [infer_gpu_ids[i : i + tp] for i in range(0, len(infer_gpu_ids), tp)] if sglang else [infer_gpu_ids]
            )
            for rank, gpu_ids in enumerate(groups):
                name = "inference" if rank == 0 else f"inference_{rank}"
                cmd = inference_cmd
                if sglang:
                    port = str(config.inference.server.port + rank)
                    cmd = [*inference_cmd, "--server.port", port, "--parallel.dp", "1", "--api-server-count", "1"]
                logger.info(f"Starting {name} on GPU(s) {' '.join(map(str, gpu_ids))}")
                logger.debug(f"Inference start command: {' '.join(cmd)}")
                # If we don't log stdout, the server hangs
                with open(log_dir / f"{name}.log", "w") as log_file:
                    inference_process = Popen(
                        cmd,
                        env={**inference_env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids))},
                        stdout=log_file,
                        stderr=log_file,
                    )
                processes.append(inference_process)
                if sglang:
                    supervisors.add(inference_process)

                # Start monitoring thread
                stop_event = Event()
                stop_events[name] = stop_event
                monitor_thread = Thread(
                    target=monitor_process,
                    args=(inference_process, stop_event, error_queue, name),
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
            value_config_path = (config_dir / VALUE_CONFIG).as_posix()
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
                        env=ordinary_child_environment(
                            {
                                **os.environ,
                                **DEFAULT_COMMON_ENV_VARS,
                                **DEFAULT_TRAINER_ENV_VARS,
                                **config.env_vars,
                                **config.value_function.env_vars,
                                "CUDA_VISIBLE_DEVICES": str(gpu_id),
                                "VALUE_EVALUATOR_RANK": str(evaluator_rank),
                                "VALUE_EVALUATOR_PORT": str(evaluator_port),
                                "WANDB_SHARED_LABEL": f"value-evaluator-{evaluator_rank}",
                            }
                        ),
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
                    env=ordinary_child_environment(
                        {
                            **os.environ,
                            **DEFAULT_COMMON_ENV_VARS,
                            **DEFAULT_TRAINER_ENV_VARS,
                            **config.env_vars,
                            **config.value_function.env_vars,
                            **wandb_shared_env,
                            "WANDB_SHARED_LABEL": "value-trainer",
                            "CUDA_VISIBLE_DEVICES": ",".join(map(str, value_trainer_gpu_ids)),
                            "PRIME_RL_RUN_DONE_FILE": str(run_done_file),
                        }
                    ),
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

        orchestrator_cmd = ["orchestrator", "@", (config_dir / ORCHESTRATOR_CONFIG).as_posix()]
        if config.inference:
            listener = config.inference.local_listener
            if listener is not None and listener.scheme:
                orchestrator_cmd += [
                    "--native-policy-urls",
                    *(listener.local_client_url(i) for i in range(len(groups))),
                ]
        if config.orchestrator.local_policy_sockets:
            orchestrator_cmd += ["--local-policy-sockets", json.dumps(config.orchestrator.local_policy_sockets)]
        if config.orchestrator.fixed_sglang:
            orchestrator_cmd.append("--fixed-sglang")
        if config.orchestrator.local_policy_wildcard_families:
            orchestrator_cmd += [
                "--local-policy-wildcard-families",
                json.dumps(config.orchestrator.local_policy_wildcard_families),
            ]
        logger.info("Starting orchestrator process")
        logger.debug(f"Orchestrator start command: {' '.join(orchestrator_cmd)}")
        with open(log_dir / "orchestrator.log", "w") as log_file:
            orchestrator_process = Popen(
                orchestrator_cmd,
                stdout=log_file,
                stderr=log_file,
                env=ordinary_child_environment(
                    {
                        **os.environ,
                        **DEFAULT_COMMON_ENV_VARS,
                        "LOGURU_FORCE_COLORS": "1",
                        "WANDB_PROGRAM": "uv run rl",
                        "WANDB_ARGS": json.dumps(start_command),
                        **config.env_vars,
                        **config.orchestrator.env_vars,
                        **wandb_shared_env,
                        "WANDB_SHARED_LABEL": "orchestrator",
                    }
                ),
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

        ema_env = {}
        groups = [("trainer", "prime_rl.trainer.rl.train", trainer_gpu_ids)]
        if ema_gpu_ids:
            ema_env = {
                "PROXIMAX_EMA_ENDPOINT": f"127.0.0.1:{next_local_port()}",
                "PROXIMAX_EMA_SESSION": uuid.uuid4().hex,
            }
            groups.append(("ema", "prime_rl.trainer.rl.ema_worker", ema_gpu_ids))
        training_processes = {}
        for role, module, gpu_ids in groups:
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
                (config_dir / TRAINER_CONFIG).as_posix(),
            ]
            logger.info(f"Starting {role} on GPU(s) {' '.join(map(str, gpu_ids))}")
            logger.debug(f"{role} start command: {' '.join(cmd)}")
            with open(log_dir / f"{role}.log", "w") as log_file:
                process = Popen(
                    cmd,
                    env=ordinary_child_environment(
                        {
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
                        }
                    )
                    | (fixed_replay_env or {}),
                    stdout=log_file,
                    stderr=log_file,
                )
            processes.append(process)
            training_processes[role] = process
            if role == "ema":
                supervisors.add(process)
            stop_events[role] = Event()
            monitor_thread = Thread(
                target=monitor_process, args=(process, stop_events[role], error_queue, role), daemon=True
            )
            monitor_thread.start()
            monitor_threads.append(monitor_thread)

        # Monitor all processes for failures
        logger.success("Startup complete. Showing orchestrator logs...")

        tail_process = Popen(["tail", "-F", "--", str(log_dir / "orchestrator.log")])
        processes.append(tail_process)

        # Check for errors from monitor threads
        while not (stop_events["orchestrator"].is_set() and stop_events["trainer"].is_set()):
            if error_queue:
                error = error_queue[0]
                logger.error(f"Error: {error}")
                logger.error("Terminating all processes...")
                sys.exit(1)

            # Small delay to avoid busy waiting
            time.sleep(1)

        # Check if any critical process failed
        if orchestrator_process.returncode != 0:
            logger.error(f"Orchestrator failed with exit code {orchestrator_process.returncode}")
            sys.exit(1)

        trainer_process = training_processes["trainer"]
        if trainer_process.returncode != 0:
            logger.error(f"Trainer failed with exit code {trainer_process.returncode}")
            sys.exit(1)

        if ema_gpu_ids:
            # The trainer closes its scoring session after its last save. The worker must confirm that close.
            code = training_processes["ema"].wait(timeout=config.trainer.dist_timeout_seconds)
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
        # A repeated TERM must not interrupt cleanup while another role still owns GPUs.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            cleanup_processes(processes, supervisors=supervisors)
            cleanup_threads(monitor_threads)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
    run_done_file.unlink(missing_ok=True)


def _slurm_worker_bind_overrides(config: RLConfig) -> dict[int, list[tuple[str, int | None]]]:
    """Overrides to wildcard TCP binds, indexed in stock Slurm's admin endpoint order."""
    inference, deployment = config.inference, config.deployment
    if inference is None or inference.backend != "vllm":
        return {}
    placement = inference.deployment
    workers_per_node = deployment.gpus_per_node // inference.parallel.tp
    roles = [(deployment.infer_nodes_per_replica, {}, None)]
    if placement.type == "disaggregated":
        roles = [
            (placement.num_prefill_nodes, placement.prefill_vllm_overrides, None),
            (
                placement.num_decode_nodes,
                placement.decode_vllm_overrides,
                getattr(placement.router, "decode_sidecar_port", None),
            ),
        ]
    result = {}
    offset = 0
    for count, overrides, sidecar in roles * deployment.num_infer_replicas:
        end = offset + count * workers_per_node
        extra = inference.vllm_extra | overrides
        headless = extra.get("headless") or extra.get("api_server_count", inference.api_server_count) == 0
        host = None if headless or extra.get("uds") else extra.get("host") or "0.0.0.0"
        port = extra.get("port")
        if host != "0.0.0.0" or port is not None or sidecar is not None:
            for index in range(offset, end):
                binds = [] if host is None else [(host, port)]
                if sidecar is not None:
                    binds.append(("", sidecar + (index - offset) % workers_per_node))
                result[index] = binds
        offset = end
    return result


def _stock_slurm_sampling_route(config: RLConfig) -> bool:
    """Whether the rendered router and every backend keep the launcher's sampling route."""
    inference = config.inference
    if (
        inference is None
        or config.orchestrator.model.client.is_elastic
        or not config._uses_builtin_slurm_template()
        or not config.slurm.shared_fs
        or config.slurm.pre_run_command
    ):
        return False
    placement = inference.deployment
    if placement.router.type != "vllm-router":
        return False
    overrides = [inference.vllm_extra]
    environment = config.env_vars.keys() | inference.env_vars.keys()
    if placement.type == "disaggregated":
        overrides += [placement.prefill_vllm_overrides, placement.decode_vllm_overrides]
        environment |= placement.prefill_env_vars.keys() | placement.decode_env_vars.keys()
    if environment.intersection(
        {
            "CONFIG_DIR",
            "CONFIG_PATH",
            "PROJECT_DIR",
            "HOSTNAMES_STR",
            "INFER_URLS",
            "ADMIN_URLS",
            "ALL_ROUTER_ARGS",
            "ROUTER_PORT",
            "BACKEND_PORT",
            "PREFILL_PORT",
            "DECODE_PORT",
            "PORT",
            "INFERENCE_DP_LOCAL",
            "REPLICA_IDX",
            "REPLICA_BASE",
            "RANK_IN_REPLICA",
            "NODES_PER_INFER_REPLICA",
        }
    ):
        return False
    listener_keys = {"host", "port", "uds", "headless", "api_server_count", "root_path", "ssl_keyfile", "ssl_certfile"}
    return inference.api_server_count > 0 and not any(listener_keys.intersection(values) for values in overrides)


def write_slurm_script(config: RLConfig, config_dir: Path, script_path: Path) -> None:
    """Write the SLURM script to disk."""
    from prime_rl.entrypoints.slurm import load_slurm_template

    assert config.slurm is not None
    assert config.slurm.template_path is not None

    template = load_slurm_template(config.slurm.template_path)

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
    trainer_env_vars = ordinary_child_environment(trainer_env_vars)
    orchestrator_env_vars = ordinary_child_environment(orchestrator_env_vars)
    inference_env_vars = ordinary_child_environment(inference_env_vars)
    value_env_vars = ordinary_child_environment(value_env_vars)
    role_template_vars = dict(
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
    if config.deployment.type == "multi_node":
        role_template_vars["num_ema_nodes"] = config.deployment.num_ema_nodes
        role_template_vars["fixed_worker_binds"] = _slurm_worker_bind_overrides(config)
        role_template_vars["native_sampling_route"] = _stock_slurm_sampling_route(config)
        if config.deployment.num_ema_nodes:
            # The transfer store lives on the policy head. The scorer's torchrun store lives on its own head.
            ports = _configured_ports(config)
            role_template_vars["ema_rdzv_port"] = EMA_RDZV_PORT
            role_template_vars["ema_transfer_port"] = next(port for port in range(29520, 65536) if port not in ports)
            role_template_vars["ema_close_timeout"] = config.trainer.dist_timeout_seconds

    if config.deployment.type == "single_node":
        script = template.render(
            **config.slurm.template_vars,
            config_path=config_dir / RL_CONFIG,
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
            prefill_port=infer_deploy.prefill_port,
            decode_port=infer_deploy.decode_port,
            inference_tp=config.inference.parallel.tp,
            inference_data_parallel_rpc_port=config.inference.data_parallel_rpc_port,
            use_deep_gemm=config.inference.use_deep_gemm,
            prefill_env_vars=ordinary_child_environment(infer_deploy.prefill_env_vars),
            decode_env_vars=ordinary_child_environment(infer_deploy.decode_env_vars),
            trainer_env_vars=trainer_env_vars,
            orchestrator_env_vars=orchestrator_env_vars,
            inference_env_vars=inference_env_vars,
            **role_overrides(infer_deploy),
            prefill_vllm_extra_json=vllm_overrides_fragment(infer_deploy.prefill_vllm_overrides),
            decode_vllm_extra_json=vllm_overrides_fragment(infer_deploy.decode_vllm_overrides),
            dp_per_node=config.deployment.gpus_per_node // config.inference.parallel.tp,
            **mooncake_vars,
            use_nccl_broadcast=config.weight_broadcast is not None and config.weight_broadcast.type == "nccl",
            ranks_filter=",".join(map(str, config.trainer.log.ranks_filter)),
            orchestrator_on_inference=config.deployment.orchestrator_on_inference,
            **role_template_vars,
        )
    else:
        script = template.render(
            **config.slurm.template_vars,
            is_disaggregated=False,
            inference_backend=config.inference.backend if config.inference else "vllm",
            config_dir=config_dir,  # TODO: should prob have each subconfig path separately
            output_dir=config.output_dir,
            orchestrator_output_dir=config.orchestrator.output_dir,
            num_train_nodes=config.deployment.num_train_nodes,
            num_infer_nodes=config.deployment.total_infer_nodes,
            nodes_per_infer_replica=config.deployment.infer_nodes_per_replica,
            num_infer_replicas=config.deployment.num_infer_replicas,
            gpus_per_node=config.deployment.gpus_per_node,
            router=config.inference.deployment.router if config.inference else VllmRouterConfig(),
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
            **role_template_vars,
        )

    # Manual sbatch inherits the caller's shell too. Keep all scheduler
    # directives before the first command, then clear supervisor-only bindings.
    lines = script.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.strip() and not line.lstrip().startswith("#")), len(lines))
    if start and not lines[start - 1].endswith("\n"):
        lines[start - 1] += "\n"
    lines.insert(start, "unset PRIME_ELASTIC_CONTEXT PRIME_ELASTIC_OWNER_CONTEXT\n")
    script = "".join(lines)
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)


def validate_value_tokenizer_compatibility(config: RLConfig) -> None:
    """Fail before launch if a distinct critic would reinterpret policy token IDs."""
    if config.value_function is None or config.value_function.model is None:
        return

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

    from transformers import AutoTokenizer

    from prime_rl.utils.olmicro_config import register_olmicro_config

    register_olmicro_config()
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


def rl_slurm(config: RLConfig, *, fixed_replay_env: dict[str, str] | None = None):
    assert config.slurm is not None

    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"), json_logging=config.log.json_logging
    )

    artifact_dir = prepare_dry_run_output_dir(config.output_dir) if config.dry_run else config.output_dir
    config_dir = artifact_dir / "configs"
    log_dir = get_log_dir(config.output_dir)

    if config.deployment.type == "single_node":
        write_config(config, config_dir, exclude={"slurm", "dry_run", "clean_output_dir"})
        logger.info(f"Wrote config to {config_dir / RL_CONFIG}")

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

    script_path = artifact_dir / RL_SBATCH
    if config.trainer.dedicated_ema:
        log_message += f"\n  EMA scorer:       tail -F {log_dir}/ema.log"
    write_slurm_script(config, config_dir, script_path)
    logger.info(f"Wrote SLURM script to {script_path}")

    if config.dry_run:
        if (
            config.deployment.type == "multi_node"
            and isinstance(config.trainer.loss, SamplerReplayLossConfig)
            and config.trainer.loss.retention == "consumed"
        ):
            logger.success("Dry run complete. Launch this combined RL config without --dry-run to bind replay cleanup.")
        else:
            logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    logger.info(f"Submitting: sbatch {script_path}")
    result = subprocess.run(
        ["sbatch", str(script_path)],
        capture_output=True,
        text=True,
        env=ordinary_child_environment(os.environ) | (fixed_replay_env or {}),
    )
    if result.returncode != 0:
        logger.error(f"sbatch failed: {result.stderr.strip()}")
        sys.exit(1)

    logger.success(f"{result.stdout.strip()}\n\n{log_message}")


def rl(config: RLConfig):
    if config.elastic_execution:
        from prime_rl.utils.elastic_execution.launch import launch

        return launch(config)
    return rl_fixed(config)


def ordinary_child_environment(values):
    """Filter supervisor bindings at the child boundary without changing the parent."""
    return {
        name: value
        for name, value in values.items()
        if not name.startswith("PRIME_ELASTIC_") and name != FIXED_CONSUMER_ENV
    }


def rl_fixed(config: RLConfig):
    launch = rl_slurm if config.slurm is not None else rl_local
    ckpt = config.trainer.ckpt
    policy_ckpt = ckpt if config.trainer.max_concurrent_runs == 1 else config.orchestrator.ckpt
    resuming = policy_ckpt is not None and policy_ckpt.resume_step is not None
    clean = config.clean_output_dir and not os.environ.get("NEVER_CLEAN_OUTPUT_DIR")
    ckpt_output_dir = (ckpt.output_dir or config.trainer.output_dir) if ckpt else None
    value = config.value_function
    if value is not None and value.evaluator.placement == "trainer" and value.model is not None:
        from transformers import AutoConfig

        from prime_rl.configs.value import validate_trainer_placed_value_architecture
        from prime_rl.utils.olmicro_config import register_olmicro_config

        # An offline config-only preview can still render before a remote model is downloaded.
        # Local snapshots and actual launches validate the configured architecture before any role starts.
        if not config.dry_run or Path(value.model.name).is_dir():
            register_olmicro_config()
            metadata = AutoConfig.from_pretrained(value.model.name, trust_remote_code=value.model.trust_remote_code)
            validate_trainer_placed_value_architecture(metadata)
    if clean and not resuming and value is not None and value.ckpt is not None and value.ckpt.resume_step is not None:
        clean_roots = (config.output_dir, ckpt_output_dir)
        if any(path is not None and value.output_dir.resolve().is_relative_to(path.resolve()) for path in clean_roots):
            raise ValueError("clean_output_dir would delete the requested value checkpoint before restore")

    if config.orchestrator.ckpt is not None and (
        config.trainer.max_concurrent_runs > 1
        or config.orchestrator.model.lora is not None
        or config.orchestrator.ckpt.shared_adapter is not None
    ):
        # The standalone orchestrator otherwise infers this from its LoRA config.
        config.orchestrator.ckpt.shared_adapter = config.trainer.max_concurrent_runs > 1

    if config.trainer.max_concurrent_runs == 1:
        from prime_rl.trainer.rl.fixed_checkpoint import archive_superseded_checkpoints, bind_fixed_resume

        resume_step = bind_fixed_resume(config)
    else:
        # The initial adapter's committed cut lives in its own run directory.
        # A service-wide DCP lookup can turn a real "-1" resume into a fresh
        # start and remove all of that adapter's published weights and rollouts.
        from prime_rl.utils.pathing import select_adapter_checkpoint, validate_fixed_resume_target

        dep = config.deployment
        world = dep.num_train_gpus if dep.type == "single_node" else dep.num_train_nodes * dep.gpus_per_node
        resume_step = (
            select_adapter_checkpoint(config.orchestrator.output_dir, policy_ckpt.resume_step, world)
            if resuming
            else None
        )
        validate_fixed_resume_target(resume_step, config.orchestrator.max_steps)
        if resuming:
            policy_ckpt.resume_step = resume_step
            if ckpt is not None:
                ckpt.resume_step = resume_step
            if config.ckpt is not None:
                config.ckpt.resume_step = resume_step

    from prime_rl.orchestrator.grading import bind_fixed_grading

    bind_fixed_grading(config.orchestrator, resume_step, run_root=config.output_dir)
    validate_output_dir(
        config.output_dir, resuming=resuming, clean=clean, ckpt_output_dir=ckpt_output_dir, dry_run=config.dry_run
    )
    if config.dry_run:
        return launch(config)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    if ckpt_output_dir is not None:
        ckpt_output_dir.mkdir(parents=True, exist_ok=True)

    from prime_rl.trainer.model import pre_download_model

    pre_download_model(config.trainer.model.name)
    if config.value_function is not None and config.value_function.model is not None:
        if config.value_function.model.name != config.trainer.model.name:
            pre_download_model(config.value_function.model.name)
    validate_value_tokenizer_compatibility(config)
    if config.trainer.max_concurrent_runs == 1:
        archive_superseded_checkpoints(config)

    # Clean stale rollouts and broadcasts. When resuming, anything past the resume
    # step is stale. When training from scratch, every existing step directory is
    # stale — without this, a fresh run in a dirty output_dir would pick up rollouts
    # from a previous run and the orchestrator would see a negative async level.
    if resume_step is not None:
        get_logger().info(f"Resuming from step {resume_step}, cleaning future rollouts and broadcasts")
    else:
        get_logger().info("Training from scratch, cleaning any stale rollouts and broadcasts")
    # A checkpointed shared trainer has its own batch numbering. Its packer
    # resets that queue at startup; each orchestrator cleans its own exchange
    # under its registration lease before announcing the selected checkpoint.
    if config.trainer.max_concurrent_runs == 1 or policy_ckpt is None:
        clean_future_steps(
            config.trainer.output_dir,
            resume_step if resume_step is not None else -1,
            orchestrator_output_dir=config.orchestrator.output_dir,
        )

    loss = config.trainer.loss
    if isinstance(loss, SamplerReplayLossConfig) and (
        loss.retention == "consumed"
        or loss.retention == "auto"
        and (config.slurm is None or config._uses_builtin_slurm_template())
    ):
        if config.trainer.max_concurrent_runs != 1 or config.trainer.loss.directory is None:
            raise ValueError("Consumed sampler replay requires a single fixed run and a resolved replay directory")
        # Never embed this authority in a reusable Slurm script or exported role config.
        binding = bind_fixed_consumer(config.trainer.loss.directory, config.trainer.output_dir)
        return launch(config, fixed_replay_env=binding)
    return launch(config)


def main():
    set_proc_title("Launcher")
    config = cli(RLConfig)
    result = rl(config)
    if config.elastic_execution:
        from prime_rl.utils.elastic_execution.launch import result_exit_code

        raise SystemExit(result_exit_code(result))


if __name__ == "__main__":
    main()
