# DNS inference discovery

For a native run with an existing policy-serving pool, omit the top-level inference table and configure the policy client to discover servers through DNS. Supply a hostname that resolves to the servers from the orchestrator.

```toml
[orchestrator.model.client.elastic]
hostname = "policy-servers"
port = 8000
sync_interval = 5.0
```

The client polls at the configured interval and waits for a ready server before rollouts begin. The included alphabet-sort file illustrates the client table using an older environment configuration. For managed training and GPU layout planning, see the [elastic execution interface](../../internal/elastic_run/README.md).
