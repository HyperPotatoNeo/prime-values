"""Dedicated EMA torchrun entry point sharing the policy trainer's resolved config."""

from datetime import timedelta

import torch
import torch.distributed as dist

import prime_rl._compat  # noqa: F401
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.trainer.model import setup_model
from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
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
        resolve_ep(config.model)
        config.validate_ema_kl()
        torch.set_float32_matmul_precision(config.matmul_precision)
        dims = get_parallel_dims(config.model)

        def reference_factory():
            # The trainer supplies every parameter and buffer. Meta-capable
            # models can therefore skip the worker's source-weight load.
            return setup_model(config.model, dims, loading_from_checkpoint_later=True)

        serve_ema(reference_factory, decay=spec.decay, timeout_seconds=config.dist_timeout_seconds)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
