"""Algorithm runtime registry and factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from prime_rl.configs.algorithm import DuelRLAlgoConfig, GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.echo import EchoAlgorithm
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.max_rl import MaxRLAlgorithm
from prime_rl.orchestrator.algo.opd import OPDAlgorithm
from prime_rl.orchestrator.algo.opsd import OPSDAlgorithm
from prime_rl.orchestrator.algo.sft import SFTDistillAlgorithm

if TYPE_CHECKING:
    from prime_rl.configs.algorithm import AlgoConfig
    from prime_rl.configs.value import ValueFunctionConfig
    from prime_rl.duel.algorithm import DuelRLAlgorithm as DuelRLAlgorithm
    from prime_rl.utils.client import InferencePool
    from prime_rl.value.client import ValueEvaluatorClient

    ALGORITHM_CLASSES: dict[str, type[Algorithm]]

# Runtime dispatch is keyed on ``algo.type`` — it names the algorithm, and
# each config class's defaults are its vetted parameterization.
_BUILTIN_CLASSES: dict[str, type[Algorithm]] = {
    "grpo": GRPOAlgorithm,
    "echo": EchoAlgorithm,
    "max_rl": MaxRLAlgorithm,
    "opd": OPDAlgorithm,
    "opsd": OPSDAlgorithm,
    "sft": SFTDistillAlgorithm,
}


def __getattr__(name):
    # Explicit registry inspection exposes the same mutable dictionary of concrete
    # classes as before. Ordinary factory calls need only the built-in classes.
    if name in {"ALGORITHM_CLASSES", "DuelRLAlgorithm"}:
        from prime_rl.duel.algorithm import DuelRLAlgorithm

        if name == "DuelRLAlgorithm":
            return DuelRLAlgorithm
        classes = {"grpo": GRPOAlgorithm, "duel_rl": DuelRLAlgorithm, **_BUILTIN_CLASSES}
        return globals().setdefault("ALGORITHM_CLASSES", classes)
    raise AttributeError(name)


def build_algorithm(
    config: AlgoConfig,
    policy_pool: InferencePool,
    *,
    value_evaluator: ValueEvaluatorClient | None = None,
    value_config: ValueFunctionConfig | None = None,
    policy_seq_len: int | None = None,
) -> Algorithm:
    classes = globals().get("ALGORITHM_CLASSES")
    if classes is None:
        classes = __getattr__("ALGORITHM_CLASSES") if config.type == "duel_rl" else _BUILTIN_CLASSES
    cls = classes[config.type]
    assert cls.action_loss_type == config.action_loss_type  # config and runtime declare in two places
    # The Algorithm is the runtime of the algorithm config's training signal
    # (its sibling Sampler interprets the sampling half). Every algorithm is
    # handed the live policy pool — opsd self-distills against it, others may
    # judge against it or ignore it. Other models (a frozen teacher, a hint
    # renderer) are built from the algorithm's own config in setup().
    if isinstance(config, GRPOAlgoConfig):
        return cls(
            config,
            policy_pool,
            value_evaluator=value_evaluator,
            value_config=value_config,
            policy_seq_len=policy_seq_len,
        )
    if isinstance(config, DuelRLAlgoConfig):
        return cls(config, policy_pool, value_evaluator=value_evaluator, value_config=value_config)
    return cls(config, policy_pool)


# Preserve the exports of this historically public module on explicit wildcard import.
__all__ = [name for name in globals() if not name.startswith("_")] + ["ALGORITHM_CLASSES", "DuelRLAlgorithm"]
