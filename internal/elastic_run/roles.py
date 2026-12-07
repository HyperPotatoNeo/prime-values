"""Validate resolved native role configurations."""

from .profile import ProfileError


def validate_child_config(role, config):
    """Round-trip the actual native child schema before admitting its process."""
    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.trainer import TrainerConfig
    from prime_rl.configs.value import ValueFunctionConfig

    cls = {
        "trainer": TrainerConfig,
        "orchestrator": OrchestratorConfig,
        "inference": InferenceConfig,
        "value_function": ValueFunctionConfig,
    }[role]
    try:
        parsed = cls.model_validate(config, context={"resolved_checkpoint_request": True}).model_dump(mode="json")
    except Exception as error:
        raise ProfileError(f"Emitted {role} config failed native validation: {type(error).__name__}") from error
    if any(key not in parsed or parsed[key] != value for key, value in config.items()):
        raise ProfileError(f"Emitted {role} config changed during native round-trip validation")
