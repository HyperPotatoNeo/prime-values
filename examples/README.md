# Example configurations

Start an ordinary or value-enabled run with the [four native configurations](../configs/native/README.md). For proof training and inference, use the [Nemotron task](../tasks/nemotron/). For a new interaction protocol, start with the [harness contract](../docs/configuration.md#rollout-harnesses). The [Duel package](../packages/duel_rl/) shows how to add role-specific credit when a single reward is insufficient.

The TOML files in this directory preserve upstream model, deployment and training examples. They share the [compatibility inventory](../configs/compatibility.json) with `configs/`. Look up the file before using it.

| Inventory result | Meaning |
| --- | --- |
| `accepted_native` | The native config and task interfaces resolve with the component's locked dependencies. |
| `schema_only` | The configuration schema accepts the file. Model, data, serving and hardware prerequisites still apply. |
| `rejected_legacy` | The example uses the earlier Verifiers environment schema. Use a native task when authoring a new RL run. |
| `unavailable_native` | The example names a native plugin outside the supported install. |

The upstream provenance record identifies the original tutorials. [Provenance](../integration/README.md)
