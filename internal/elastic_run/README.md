# Elastic execution

Given a resolved RL configuration, the elastic entrypoint computes a structural layout for the policy trainer, policy inference, any independent value roles and dedicated EMA scoring. A single-node request preserves the authored GPU split. For multi-node requests, the planner constructs a minimum layout and a sequence of whole-node additions ending at the requested maximum. The trainer sharding island and inference tensor-parallel unit keep the same sizes throughout. Memory fit, model-specific topology, storage and resource availability require operator validation.

## Preview a request

From a source checkout with Python 3.12, inspect the input files and their hashes without installing the training package.

```sh
python3.12 elastic.py @ configs/native/reverse_text_policy.toml --dry-run
```

In the installed training environment, parse the complete native configuration and print the layout.

```sh
uv run rl @ configs/native/reverse_text_policy.toml --elastic-execution --dry-run
```

Both commands report `UNVERIFIED_PREVIEW` and `submitted: false`. The checkout preview reports filenames and digests. The installed preview additionally resolves resource geometry and prints the growth ladder.

## Submit with a provider

Register a zero-argument provider factory as an entry point in the `prime_rl.elastic_providers` group in your own Python distribution. Select its entry-point name with `PRIME_RL_ELASTIC_PROVIDER`. A programmatic caller can instead pass a provider object to `prime_rl.entrypoints.elastic.launch(config, provider=provider)`.

The factory returns an implementation of `ElasticProvider`. Its `submit(request: ElasticRequest) -> str` method receives the typed configuration, the proposed layout and an optional operation ID. Enabled API graders have a selected model before submission. For recovery, the adapter must compare this selection with the saved run before dispatching a worker. The provider owns admission, placement validation (including model-dependent automatic expert parallelism), resource provisioning, role supervision, credential handling, checkpoint recovery and cleanup. It must enforce the execution time limit and honor the requested allocation policy. It should reject unsupported settings before acquiring resources. For a repeated operation ID, return the same receipt for the same request and reject a changed request.

```sh
PRIME_RL_ELASTIC_PROVIDER=my_provider python3.12 elastic.py @ run.toml --operation-id example-run
```

A successful submission reports `SUBMITTED` with the provider's receipt ID. Consult the provider to check startup and completed updates. A launch without a selected provider returns `PROVIDER_REQUIRED` and exits with code 2. The distribution includes no scheduler implementation.

## Offline checkpoints

The source checkout includes checkpoint file operations usable independently of a provider. `fixed_import.inspect_source` examines a completed ordinary training cut, its optimizer owners, progress and geometry. `fixed_import.snapshot_source` copies and verifies its contents and writes a receipt. `recovery.certify_bundle` binds the trainer, published policy and orchestrator at a matching step. `recovery.select_bundle` checks the relevant release receipts when selecting a completed cut.

`python -m internal.elastic_run.fixed_export export --help` lists the offline export arguments. The exporter requires the bundle digest, release receipts, an unused output directory and CPU validation bounds. Supply `--runtime` with a JSON file containing absolute `python` and `source_root` paths, a `runtime_id`, and a `source_manifest` with the manifest's absolute `path` and `sha256`. The staged source must match that manifest. The exporter verifies the selected assets and runs the ordinary checkpoint consumer on CPU before publishing the output. A compatible Linux/PyTorch environment is required for the CPU consumer.

See the [checkpoint and planning contracts](../ELASTIC_CONTRACTS.md) for the inputs and invariants.
