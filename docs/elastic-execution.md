# Elastic execution

The distribution includes a layout planner, a provider interface and worker-side protocols for checkpoints, policy publication and recovery. Use the fixed launcher for local or Slurm training. An elastic deployment supplies its own scheduler adapter. [Fixed deployment](scaling.md) · [Provider contract](../internal/elastic_run/README.md)

## Preview a request

From the repository root, inspect the recipe and overlays with the Python standard library.

```sh
python3.12 rl.py @ configs/native/reverse_text_policy.toml --elastic-execution --dry-run
```

The output lists the file hashes and reports `submitted: false`. On a supported Linux host with the package installed, the native command also resolves the typed configuration and computes its GPU layout.

```sh
uv run --locked proximax @ configs/native/reverse_text_policy.toml --elastic-execution --dry-run
```

## Choosing the split

Set GPU counts in the single-node deployment or node counts and `gpus_per_node` in a multi-node deployment. A layout must reserve complete trainer replication groups, serving units and any configured critic or EMA workers. The reported ladder describes structurally feasible placements. Device memory, resources and worker availability are deployment inputs. [Layout planner](../src/prime_rl/entrypoints/elastic_planner.py) · [GPU sizing](../internal/pipeline_sizing/README.md)

The native configuration can carry `target_split`, `lookup_schedule` or `bottleneck` allocation settings. The provider receives them with the resolved config. A provider that implements runtime placement can reuse the [allocation policies](../internal/elastic_run/allocation_policy.py).

## Submit through a provider

Set `PRIME_RL_ELASTIC_PROVIDER` to your installed adapter’s entry point name. Run the same installed command without `--dry-run`. A provider returns a receipt after acceptance. Use the provider’s status interface to verify startup, training progress and eventual release. Without a provider the launcher returns `PROVIDER_REQUIRED`, exits with code 2 and submits nothing. [Python interface](../src/prime_rl/entrypoints/elastic.py)

## Checkpoints and policy publication

The worker protocols track generation identity, policy versions and shard ownership. A compatible provider must fence old writers before replacing them and route to an inference replica only after weight adoption. Offline helpers verify checkpoint evidence and import or export fixed checkpoints. [Worker protocols](../src/prime_rl/utils/elastic_execution/) · [Checkpoint recovery](../internal/elastic_run/recovery.py) · [Operator guide](../internal/elastic_run/README.md)

## Identity and metrics

After recovery, read the logical run with `iter_records(logical_root)`. It returns ancestor records through their recovery cutoffs, then records from the active attempt. It also reports skipped records and labels allocation metrics separately. [Metric reader](../src/prime_rl/utils/elastic_execution/metrics.py)
