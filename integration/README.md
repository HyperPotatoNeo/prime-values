# Source and package layout

Proximax extends Prime Values and Prime Intellect’s PRIME-RL. The public runtime grants the same Apache 2.0 license as the upstream project. Vendored dependencies retain their own notices. [License](../LICENSE) · [Citation](../CITATION.cff) · [Prime Intellect PRIME-RL](https://github.com/PrimeIntellect-ai/prime-rl)

| Component | Location |
| --- | --- |
| Trainer, orchestrator, inference and value workers | [Engine](../src/prime_rl/) |
| Typed configuration and stable plugin identifiers | [Config package](../packages/proximax-configs/) |
| Multi-turn protocols and role-level credit | [Duel extension](../packages/duel_rl/) |
| Proof and Reasoning Gym environments | [Task packages](../tasks/) |
| Fixed recipes and compatibility catalog | [Configs](../configs/) |
| Elastic execution interface | [Operator guide](../internal/elastic_run/README.md) |

The core and extension packages share the `prime_rl` namespace. Package pins, build requirements and dependency sources are recorded in the [project manifest](../pyproject.toml) and [lock](../uv.lock).
