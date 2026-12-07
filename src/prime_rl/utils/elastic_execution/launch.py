"""Dispatch elastic execution through the configured allocation provider."""

from prime_rl.entrypoints.elastic import launch, result_exit_code

__all__ = ["launch", "result_exit_code"]
