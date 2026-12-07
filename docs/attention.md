# Attention selection

For a new run, leave `trainer.model.attn = "auto"` unless the experiment requires a specific kernel. The trainer chooses the kernel when it loads the model and logs `Resolved attn='auto' to ...`. The saved configuration keeps `"auto"`. If a comparison or resume must use the original kernel, check that log and pin its value.

## What `auto` selects

| Condition | Kernel |
| --- | --- |
| Qualified dense path, ordinary training at CP1 | `flash_attention_3` |
| Qualified dense path, `qwen3_5_stable_packing = true`, CP1 or packed Ulysses | `flash_attention_4` (HF, `flash-attn-4==4.0.0b40`) |
| Ordinary CP training and other configurations | `flash_attention_2` |

The qualified path is HF dense Qwen3.5: `model_type` `qwen3_5` or
`qwen3_5_text`, text `head_dim == 256`, `impl` `hf`/`auto`, no
`[vlm]`, on an SM90 GPU (H100/H200). Dense Qwen3.5-4B, Qwen3.5-27B and
Qwen3.8-27B meet these geometry requirements. The stable packing profile requires `impl = "hf"`, compilation disabled, a 1,024-token fused head and full-weight text training without FP8, LoRA or expert parallelism. The model validator checks these settings together. [Stable packing requirements](../packages/proximax-configs/src/prime_rl/configs/trainer.py)

Stable packing needs a deterministic backward pass. FA4 supports it at `head_dim = 256`, where FA3 rejects deterministic mode. If FA4 is missing or fails to load, `auto` logs the cause and uses FA2. Check that warning for errors such as a CUDA library `OSError` or `RuntimeError`.

## Explicit values

- Explicit `eager`, `sdpa`, `flash_attention_2` and `flash_attention_3` are used
  as written, including in previously saved configs.
- `flash_attention_4` requires `impl = "hf"` and the qualified dense text path.
  With CP enabled, select `cp_style = "ulysses"`.
- `fa4` (the legacy custom-model kernel) is rejected when the config is
  validated, with any `impl`. This profile never had a working path for it. Use
  `flash_attention_4` or `auto` instead.
- With `cp > 1`, ordinary training uses FA2 under `auto`. Explicit FA3 under CP
  requires the custom implementation.
- Explicit `flash_attention_3` fails at model load if the `flash-attn-3` extra
  is missing (`uv sync --locked --extra flash-attn-3`). Explicit
  `flash_attention_4` fails at model load if flash-attn-4 is missing or fails
  to load, and the error names the cause.
- **Historical TOMLs without `attn`** opt into the new default whenever they
  are read again, including to resume a run (`ckpt.resume_step`). On the
  qualified path that changes the kernel mid-run. To continue on the old kernel,
  pin `attn = "flash_attention_2"` in the TOML.

## Install

Prepare the [supported Linux training environment](../skills/install/SKILL.md#native-training-environment) before running the installer.

`bash scripts/install.sh` (Linux x86_64 only) installs the `flash-attn`,
`flash-attn-3` and `flash-attn-4` extras from the lock; `all` includes all three.
The `flash-attn-4` extra is limited to Linux x86_64. `scripts/check_install.py`
(run by the installer) fails unless FA3 and FA4 are installed at the `uv.lock`
versions. It also requires `flash_attn/cute/interface.py` to match the hash in
flash-attn-4's `RECORD`. At model load, FA4 is used only if its varlen entrypoint
is defined in that recorded file.

## Nemotron runs and resume

The standard and Duel Nemotron builders (`tasks/nemotron/nemotron_rl/make_config.py`,
`tasks/nemotron/nemotron_duel_rl/make_config.py`) emit `attn = "auto"`. Duel's Qwen3.5
stable packing therefore resolves to FA4 on H200.

- **Standard resume:** a fresh `auto` child takes the saved run's recorded
  kernel (FA2 for runs saved before this change). If the saved run itself
  recorded `auto`, the resumed run resolves it again on its own hardware and
  wheels. A different GPU or install can therefore pick a different kernel.
  The resolved kernel is logged, not saved or replayed. To keep one kernel
  across environments, set a concrete `attn` (for example `flash_attention_4`).
- **Duel resume:** this already reuses the saved child configs unchanged.
- **Elastic fixed import:** `auto` is not treated as equal to a saved kernel.
  The import request must name the saved run's kernel explicitly (for example
  `attn = "flash_attention_2"`), because that is the kernel the import launches.
- **CPU fixed-export validation:** the declared configuration, including stable
  packing, is validated as is. The CPU validation model is then
  built with `sdpa`, with the same frozen vision encoder and parameter ownership
  as training. `sdpa` never becomes valid for stable training.

## Validating on H200

Both probes take `--attn`. Use the default FA2 for a baseline and `--attn auto` to exercise training's kernel selection. Read the selected kernel in `runtime.json` and compare it with `requested_attention` in the packing probe output.

Both probes run under a multi-node `torchrun` allocation. Supply a pinned model snapshot and a fresh output directory on shared storage. Set `NODE_NAME` to the physical node name on each worker. The packing probe defaults to two distinct nodes and takes the directory of saved Duel episodes as `--live`. The optimizer probe requires at least two distinct nodes.

For example, append these script arguments to the site's existing multi-node `torchrun` invocation. Run matched variants in separate output directories.

```bash
# Forward/backward packing equivalence
tasks/nemotron/nemotron_duel_rl/check_gpu.py \
  --snapshot "$snapshot" --live "$episodes" --output "$packing_results" \
  --stable-packing --attn auto

# Repeated backward at unchanged weights
tasks/nemotron/nemotron_duel_rl/check_updates.py \
  --snapshot "$snapshot" --output "$repeat_results" --repeat-only --attn auto
```

Use `--attn flash_attention_2` for the explicit baseline and `--attn flash_attention_4` for the FA4 candidate. Omit `--repeat-only` on the optimizer probe to include its checkpoint-resume test.
