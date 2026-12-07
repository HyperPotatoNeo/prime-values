import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from prime_rl.configs.inference import InferenceConfig
from prime_rl.utils.config import cli, find_package_resource, write_resolved_config
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.pathing import format_log_message, get_config_dir, get_log_dir, prepare_dry_run_output_dir
from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_INFERENCE_ENV_VARS, set_proc_title

INFERENCE_CONFIG = "inference.json"
INFERENCE_SBATCH = "inference.sbatch"


def vllm_overrides_fragment(overrides: dict[str, Any]) -> str:
    """Render per-role vLLM overrides as a JSON fragment for the ROLE_EXTRA bash string.

    Returns a leading-comma fragment with quotes escaped for the double-quoted assignment
    (e.g. `, \\"max_num_seqs\\": 256`), or an empty string when there are no overrides.
    """
    if not overrides:
        return ""
    return ", " + json.dumps(overrides)[1:-1].replace('"', '\\"')


def role_overrides(deployment) -> dict[str, str]:
    """JSON object members inserted after the per-rank topology in the worker args."""
    prefill = {"all2all_backend": "deepep_high_throughput", **deployment.prefill_vllm_overrides}
    decode = {
        "all2all_backend": "deepep_low_latency",
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
        **deployment.decode_vllm_overrides,
    }
    return {"prefill_options": json.dumps(prefill)[1:-1], "decode_options": json.dumps(decode)[1:-1]}


def write_slurm_script(config: InferenceConfig, config_path: Path, script_path: Path) -> None:
    """Write the SLURM script to disk."""
    from prime_rl.entrypoints.slurm import load_slurm_template

    assert config.slurm is not None
    assert config.slurm.template_path is not None

    template = load_slurm_template(config.slurm.template_path)

    is_disaggregated = config.deployment.type == "disaggregated"
    is_multi_node = config.deployment.type == "multi_node"
    dp_per_node = config.deployment.gpus_per_node // config.parallel.tp
    templates_dir = find_package_resource("templates")
    if (
        dp_per_node == 0
        and templates_dir
        and config.slurm.template_path.resolve() == (templates_dir / "inference.sbatch.j2").resolve()
    ):
        raise ValueError("inference.parallel.tp exceeds the GPUs allocated per Slurm node")

    offload = config.kv_cache_offload
    is_mooncake = offload is not None and offload.type == "mooncake"

    template_vars = dict(
        **config.slurm.template_vars,
        config_path=config_path,
        output_dir=config.output_dir,
        gpus_per_node=config.deployment.gpus_per_node,
        dp_per_node=dp_per_node,
        num_nodes=getattr(config.deployment, "num_nodes", 1),
        inference_tp=config.parallel.tp,
        is_multi_node=is_multi_node,
        port=config.server.port,
        is_disaggregated=is_disaggregated,
        kv_offload=offload is not None,
        kv_offload_mooncake=is_mooncake,
        kv_offload_cpu_bytes=int(offload.cpu.num_bytes) if is_mooncake else 0,
        kv_offload_disk_path=str(offload.disk.path) if (is_mooncake and offload.disk is not None) else "",
        kv_offload_device_name=offload.device_name if is_mooncake else "",
        inference_env_vars={**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars},
    )

    if is_disaggregated:
        template_vars.update(
            num_prefill_nodes=config.deployment.num_prefill_nodes,
            num_decode_nodes=config.deployment.num_decode_nodes,
            prefill_nodes_per_replica=config.deployment.prefill_nodes_per_replica,
            decode_nodes_per_replica=config.deployment.decode_nodes_per_replica,
            num_prefill_replicas=config.deployment.num_prefill_replicas,
            num_decode_replicas=config.deployment.num_decode_replicas,
            prefill_port=config.deployment.prefill_port,
            decode_port=config.deployment.decode_port,
            router=config.deployment.router,
            data_parallel_rpc_port=config.data_parallel_rpc_port,
            use_deep_gemm=config.use_deep_gemm,
            prefill_env_vars=config.deployment.prefill_env_vars,
            decode_env_vars=config.deployment.decode_env_vars,
            **role_overrides(config.deployment),
            prefill_vllm_extra_json=vllm_overrides_fragment(config.deployment.prefill_vllm_overrides),
            decode_vllm_extra_json=vllm_overrides_fragment(config.deployment.decode_vllm_overrides),
        )
    elif is_multi_node:
        template_vars.update(
            router=config.deployment.router,
            backend_port=config.deployment.backend_port,
            data_parallel_rpc_port=config.data_parallel_rpc_port,
            enable_expert_parallel=config.enable_expert_parallel,
            infer_nodes_per_replica=config.deployment.num_nodes,
        )

    script = template.render(**template_vars)

    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)


def inference_slurm(config: InferenceConfig):
    """Run inference via SLURM."""
    assert config.slurm is not None

    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)

    artifact_dir = prepare_dry_run_output_dir(config.output_dir) if config.dry_run else config.output_dir
    config_dir = get_config_dir(artifact_dir)
    exclude = (
        {"deployment", "slurm", "dry_run"}
        if config.deployment.type in ("multi_node", "disaggregated")
        else {"slurm", "dry_run"}
    )
    config_path = config_dir / INFERENCE_CONFIG
    write_resolved_config(config, config_path, exclude=exclude)
    logger.info(f"Wrote config to {config_path}")

    script_path = artifact_dir / INFERENCE_SBATCH
    write_slurm_script(config, config_path, script_path)
    logger.info(f"Wrote SLURM script to {script_path}")

    log_dir = get_log_dir(config.output_dir)
    num_nodes = getattr(config.deployment, "num_nodes", 1)
    log_message = format_log_message(log_dir=log_dir, inference=True, job_log=True, num_infer_nodes=num_nodes)

    if config.dry_run:
        logger.success(f"Dry run complete. To submit manually:\n\n  sbatch {script_path}\n\n{log_message}")
        return

    logger.info(f"Submitting: sbatch {script_path}")
    result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"sbatch failed: {result.stderr.strip()}")
        sys.exit(1)

    logger.success(f"{result.stdout.strip()}\n\n{log_message}")


def inference_local(config: InferenceConfig):
    """Run inference locally."""
    logger = setup_logger(config.log.level, json_logging=config.log.json_logging)

    if config.dry_run:
        logger.success("Dry run complete. To start inference locally, remove --dry-run from your command.")
        return

    listener = config.local_listener
    if listener is not None and listener.scheme:
        logger.info(f"Starting inference at {listener.local_client_url()}")
    else:
        logger.info("Starting inference with the configured backend listener")

    # Apply the inference env (defaults + [inference.env_vars]) in-process so a standalone
    # `uv run inference` gets the same environment the rl/SLURM launchers inject into the
    # server subprocess. config.env_vars wins over the defaults; existing os.environ loses.
    os.environ.update({**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars})

    if config.backend == "sglang":
        from prime_rl.inference.sglang.launch import run

        run(config)
        return

    from prime_rl.inference.server import setup_vllm_env

    setup_vllm_env(config)

    from prime_rl.inference.vllm.server import server  # pyright: ignore

    server(config, vllm_extra=config.vllm_extra)


def inference(config: InferenceConfig):
    if config.backend == "sglang":
        from prime_rl.utils.elastic_execution.context import load_context

        config.check_sglang_profile(elastic=load_context("inference") is not None)
        if config.slurm is not None:
            raise ValueError("The standalone inference SLURM launcher cannot launch SGLang")
    if config.slurm is not None:
        inference_slurm(config)
    else:
        inference_local(config)


def main():
    set_proc_title("Inference")
    inference(cli(InferenceConfig))


if __name__ == "__main__":
    main()
