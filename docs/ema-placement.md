# Where to run the EMA reference

Set `trainer.loss.ema_kl.coefficient` above zero to regularize the policy against an exponential moving average (EMA) of its weights. The reference shares the trainer GPUs by default. If the second weight set leaves too little trainer memory, a dedicated group with its own parallel layout can score the tokens. Both placements use the same objective, update schedule and trainer checkpoint. [EMA KL objective](algorithms.md#reinforce-and-ema-kl)

| | Colocated (default) | Dedicated |
| --- | --- | --- |
| Reference weights | One extra model sharded across the trainer GPUs | One model sharded across the allocated scorer GPUs |
| Each microbatch | The trainer runs the reference forward locally | The scorer processes each distinct trainer record and returns its aligned token scores. The trainer waits for the scores before computing the loss. |
| Each optimizer update | The trainer reads its local policy shards | The trainer sends the policy in serving precision to the ranks that own each reference shard |
| Each full checkpoint | The trainer saves the local reference | Each trainer rank temporarily stages the reference shard in the policy checkpoint layout in host RAM and releases it when the save finishes |

## Select a placement

Keep your chosen default or REINFORCE loss. The example enables EMA KL with coefficient 0.01 and chooses decay 0.99. The defaults are coefficient zero and decay 0.95. Changing placement only requires changing the deployment.

```toml
[trainer.loss.ema_kl]
coefficient = 0.01
decay = 0.99
```

For colocated EMA, use your usual deployment. For dedicated EMA, add one of these layouts to the same config. On one eight-GPU node, this example uses two GPUs for the trainer, two for its EMA and four for rollout inference.

```toml
[deployment]
type = "single_node"
gpus_per_node = 8
num_train_gpus = 2
num_ema_gpus = 2
num_infer_gpus = 4
```

In a multinode deployment config, this example gives each role a full eight-GPU node.

```toml
[deployment]
type = "multi_node"
gpus_per_node = 8
num_train_nodes = 1
num_ema_nodes = 1
num_infer_nodes = 1
```

Zero or omission selects colocation. A positive allocation requires an active EMA coefficient. At equal widths the reference inherits the policy layout. At different widths the dedicated group defaults to one FSDP island, CP1 and automatic EP using the Torch backend. Set `trainer.ema_parallel` to override individual axes. For example, on eight trainer GPUs and four scorer GPUs, this table assigns the scorer two context ranks per record and shards its experts four ways.

```toml
[trainer.ema_parallel]
dp_replicate = 1
cp = 2
cp_style = "ulysses"
ep = 4
ep_comm_backend = "torch"
```

The scorer follows the policy model’s available parallel implementations and head-divisibility requirements. Native FlashAttention decoders use the native Ring kernel. In the pinned Transformers 5.19 environment, the ring-flash-attn 0.1.8 Hugging Face adapter rejects the changed upstream attention signature. This affects policy and reference models that require that adapter. Use a model-supported Ulysses layout for those models. CP must divide each replica’s GPU count. When a record ends between scorer shard boundaries, the worker pads its causal suffix and drops the extra scores. EP above one must divide its FSDP island and expert count and contain whole CP groups. An elastic provider must check model-specific placement against the selected checkpoint configuration. The ordinary launcher checks rank geometry when parsing the request, and each trainer or scorer verifies the expert layers when building the model. The reference can also choose its own DeepEP backend, SM count and token chunk size. The policy keeps its original packing. If its dedicated scorer requires isolated sequences, the scorer evaluates each sequence separately, reassembles the full record, and then aligns predictions. Scorer ranks with fewer sequences repeat their last forward so every rank participates in the same collectives. Scorers that support packing process the complete record in one forward. Each complete record is scored on the reference mesh, with packed boundaries and temperatures preserved. Token scores are gathered before the autoregressive shift, so the prediction at a CP boundary uses the preceding token.

The fixed launcher starts and supervises the scorer. For elastic runs, the provider must reserve the entire scorer group and maintain its mesh as trainer replicas change. Measure per-rank memory for the model, activations and weight staging through a scoring call and an EMA update. [Elastic provider responsibilities](../internal/elastic_run/README.md#submit-with-a-provider)

## What happens on a training step

On a fresh run, the first microbatch uses an EMA initialized from the starting policy in serving precision. Every microbatch in a given optimizer step sees the same reference. On resume, the first batch uses the checkpointed reference. Both placements use the same scoring function with the trainer’s packed boundaries, token positions, prediction rows, labels and temperatures. The frozen reference runs in evaluation mode. The policy keeps its own training settings. An external distillation teacher can supply a separate score stream. [Reference scoring](algorithms.md#reference-scoring)

After the optimizer update and any scheduled publication to rollout inference, the reference advances once. Skipping a publication still advances the reference. The update uses the policy’s serving precision, including per-parameter FP32 exceptions, averages the reference and copies model buffers. BF16 and FP16 reference parameters interpolate in FP32 and round once per update. A change below half a storage unit can still round away. Use FP32 optimization weights when those increments need to accumulate over many steps. Older low-precision checkpoints retain their stored weights and apply single-round interpolation on the next update. In dedicated mode all scorer ranks must finish the update and all trainer ranks must acknowledge it before training can proceed. A lost connection or an uncertain update ends the session. Recovery starts both groups from a complete checkpoint. The elastic provider handles worker replacement and checkpoint selection. [Training loop](../src/prime_rl/trainer/rl/train.py)

## Resume and resource costs

A full trainer checkpoint includes the reference weights, persistent buffers, update count, last update step and decay under `ema_reference`. Resume with the same EMA objective and decay. Either placement can read the other’s checkpoint, and the first resumed batch uses the saved reference. Older publication-driven checkpoints can contain a reference that last changed before the checkpoint step. Resume preserves those exact weights and counters, then applies the next real optimizer update. For a full resume, dedicated workers get their parameters from the saved EMA. Startup transfers the nonpersistent model buffers that the checkpoint omits. Ordinary weight exports contain the published policy weights only. For Elastic recovery, the trainer checkpoint is part of the same verified cut as the rest of the run. [Elastic recovery](../internal/elastic_run/README.md#offline-checkpoints)

Dedicated placement frees trainer GPU memory used by the reference. It adds scorer GPU time, one score request per microbatch and a policy-weight transfer per update. When the scorer can dispatch all records in one wave, its forward can run alongside the policy forward. The trainer waits for the scores before computing the loss. A narrower scorer may process the records in multiple waves. Four billion BF16 parameters alone represent about 8 GB of transfers per update across the group, before replication, buffers and FP32 exceptions. Transfers use bounded GPU staging. At checkpoint time, budget host memory for a local reference shard on each trainer rank as well as the normal checkpoint working set. Compare step time, peak memory and GPU-hours per trained token on your model and network before choosing a placement for throughput.

To compare placements, start both from the same checkpoint. Compare aligned token log probabilities, EMA weights, optimizer state and the first update after switching placements. With context parallelism, include predictions at shard boundaries.
