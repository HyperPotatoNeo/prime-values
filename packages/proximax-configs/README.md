# Proximax configuration schemas

This lightweight distribution contributes `prime_rl.configs` to the Python namespace shared with the training engine. Its dependency list excludes the trainer and inference libraries. A full Proximax installation installs it from this checkout. For the config-only environment, build from this directory with the component's native dependency preparation and lock. [Install and check the config wheel](../../skills/install/SKILL.md#isolated-cpu-config-check)

## Usage

The distribution is named `prime-rl-configs`. Import its schemas from `prime_rl.configs`. For example, from the Proximax component directory, resolve the shipped two-GPU recipe with the config package.

```python
from pydantic_config import cli
from prime_rl.configs.rl import RLConfig

config = cli(RLConfig, args=["@", "configs/native/reverse_text_policy.toml"])
```

Other config classes live alongside `RLConfig` under `prime_rl.configs.*` (`sft`, `inference`, `orchestrator`, `trainer`, `env_server`).

Import a concrete submodule such as `prime_rl.configs.rl`. The config package and training engine share the `prime_rl` namespace. [Python namespace packages](https://peps.python.org/pep-0420/)
