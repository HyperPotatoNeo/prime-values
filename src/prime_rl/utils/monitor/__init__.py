import os
from pathlib import Path

from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.shared import PrimeMonitorConfig, WandbWithExtrasConfig
from prime_rl.utils.config import BaseConfig
from prime_rl.utils.logger import get_logger
from prime_rl.utils.monitor.base import Monitor, NoOpMonitor
from prime_rl.utils.monitor.multi import MultiMonitor
from prime_rl.utils.monitor.prime import PrimeMonitor
from prime_rl.utils.monitor.wandb import WandbMonitor

__all__ = [
    "Monitor",
    "WandbMonitor",
    "PrimeMonitor",
    "MultiMonitor",
    "NoOpMonitor",
    "setup_monitor",
    "get_monitor",
]

_MONITOR: Monitor | None = None


def get_monitor() -> Monitor:
    """Returns the global monitor."""
    global _MONITOR
    if _MONITOR is None:
        raise RuntimeError("Monitor not initialized. Please call `setup_monitor` first.")
    return _MONITOR


def setup_monitor(
    wandb_config: WandbWithExtrasConfig | None = None,
    output_dir: Path | None = None,
    tokenizer: PreTrainedTokenizer | None = None,
    run_config: BaseConfig | None = None,
    *,
    prime_config: PrimeMonitorConfig | None = None,
    keep_full_history: bool = True,
    train_env_names: list[str] = [],
    eval_env_names: list[str] = [],
    # Backward compatibility: support old 'config' keyword argument
    config: WandbWithExtrasConfig | None = None,
) -> Monitor:
    """
    Sets up monitors to log metrics.

    `keep_full_history`: when False, monitors retain only the most recent
    metrics dict. The orchestrator passes False outside `--bench` mode to
    avoid an unbounded list growing for the lifetime of the run.
    """
    global _MONITOR
    if _MONITOR is not None:
        raise RuntimeError("Monitor already initialized. Please call `setup_monitor` only once.")

    if config is not None and wandb_config is None:
        wandb_config = config

    monitors: list[Monitor] = []

    # Allocation-owned execution only: rank 0 owns the role's canonical stream. It is opened
    # before any provider so a second writer for this incarnation fails before publishing.
    canonical = None
    if "PRIME_ELASTIC_CONTEXT" in os.environ and int(os.environ.get("RANK", os.environ.get("DP_RANK", "0"))) == 0:
        from prime_rl.utils.elastic_execution.context import load_context
        from prime_rl.utils.elastic_execution.metrics import CanonicalMonitor, CanonicalWriter

        canonical = CanonicalWriter(load_context())

    def add_provider(provider, **kwargs):
        try:
            if canonical is None:
                instance = provider(**kwargs)
            else:
                from prime_rl.utils.elastic_execution.metrics import PROVIDER_INIT_SECONDS, bounded_provider_call

                instance = bounded_provider_call(
                    lambda: provider(**kwargs),
                    context=canonical.context,
                    provider=provider.__name__,
                    phase="init",
                    limit=PROVIDER_INIT_SECONDS,
                    late_result=lambda result: result.close(),
                )
            monitors.append(instance)
        except Exception as error:
            if canonical is None:
                raise
            get_logger().warning(
                f"{provider.__name__} provider unavailable; canonical metrics continue without it ({error!r})"
            )
            canonical.record(
                {},
                step=None,
                kind="diagnostic",
                detail={
                    "reason": "provider_init_failed",
                    "provider": provider.__name__,
                    "error_type": type(error).__name__,
                },
                sync=True,
            )

    if wandb_config is not None:
        add_provider(
            WandbMonitor,
            config=wandb_config,
            output_dir=output_dir,
            tokenizer=tokenizer,
            run_config=run_config,
            keep_full_history=keep_full_history,
            train_env_names=train_env_names,
            eval_env_names=eval_env_names,
            **({"elastic": canonical.context, "resumed": canonical.resumed} if canonical is not None else {}),
        )

    if prime_config is not None:
        add_provider(
            PrimeMonitor,
            config=prime_config,
            output_dir=output_dir,
            tokenizer=tokenizer,
            run_config=run_config,
            keep_full_history=keep_full_history,
        )

    if len(monitors) == 0:
        _MONITOR = NoOpMonitor(keep_full_history=keep_full_history)
    elif len(monitors) == 1:
        _MONITOR = monitors[0]
    else:
        _MONITOR = MultiMonitor(monitors)

    if canonical is not None:
        # Outside MultiMonitor, so a canonical write error is never swallowed with provider errors.
        Monitor.register(CanonicalMonitor)
        _MONITOR = CanonicalMonitor(_MONITOR, canonical, warn=get_logger().warning)

    return _MONITOR
