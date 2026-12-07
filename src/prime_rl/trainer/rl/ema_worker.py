"""Dedicated EMA torchrun entry point sharing the policy trainer's resolved config."""

from datetime import timedelta

import torch
import torch.distributed as dist

import prime_rl._compat  # noqa: F401
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.trainer.model import setup_model
from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
from prime_rl.trainer.rl.ema import configure_reference_scoring
from prime_rl.trainer.rl.ema_transport import serve_ema
from prime_rl.trainer.utils import setup_torch_distributed
from prime_rl.utils.config import cli
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.process import set_proc_title


def main():
    set_proc_title("EMA scorer")
    config = cli(TrainerConfig)
    setup_logger(config.log.level, json_logging=config.log.json_logging)
    if not config.dedicated_ema:
        raise ValueError("Dedicated EMA worker requires a dedicated EMA deployment")
    spec = config.loss.resident_reference()  # TrainerConfig validates the selected owner.
    if spec is None:
        raise ValueError("Dedicated EMA worker requires an enabled EMA KL objective")
    setup_torch_distributed(
        timeout=timedelta(seconds=config.dist_timeout_seconds), enable_gloo=config.model.fsdp_cpu_offload
    )
    try:
        model_config = config.ema_model_config()
        resolve_ep(model_config)
        config.validate_ema_kl()
        torch.set_float32_matmul_precision(config.matmul_precision)
        dims = get_parallel_dims(model_config)
        score_fn = None

        def reference_factory(head_backend):
            nonlocal score_fn
            model_config.lm_head_stats_backend = head_backend
            # The trainer supplies every parameter and buffer. Meta-capable
            # models can therefore skip the worker's source-weight load.
            model = setup_model(model_config, dims, loading_from_checkpoint_later=True)
            score_fn = configure_reference_scoring(model, model_config, dims)
            return model

        serve_ema(
            reference_factory,
            decay=spec.decay,
            timeout_seconds=config.dist_timeout_seconds,
            scorer_cp=dims.cp,
            **({"cp_ranks": dims.world_mesh["cp"].mesh.tolist()} if dims.cp_enabled else {}),
            score_fn=lambda model, *args, **kwargs: score_fn(model, *args, **kwargs),
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
