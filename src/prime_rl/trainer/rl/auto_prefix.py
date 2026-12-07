"""Runtime enrollment and memory calibration for automatic aligned binary packing."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from prime_rl.trainer.binary_batch import BinaryPrefixBudget
from prime_rl.trainer.token_tiled_linear import STABLE_QWEN3_5_TOKEN_TILE_ROWS

_GIB = 1024**3
# Leave room for a larger shared-prefix wave and transient rank-local allocations.
_EXTRA_HEADROOM = 16 * _GIB
_MIN_PROCESS_CAPACITY = 100 * _GIB + _EXTRA_HEADROOM


def auto_prefix_policy(request, restored: bool, saved: str | None) -> str | None:
    """Restore the saved checkpoint policy or enroll through an explicit auto request."""
    if saved not in (None, "qualified", "auto"):
        raise ValueError(f"Unknown checkpoint binary prefix policy {saved!r}")
    if request is None:
        return saved if restored else None
    return "auto" if request == "auto" else None


def auto_prefix_config(config) -> bool:
    model = config.model
    return (
        model.qwen3_5_stable_packing
        and model.seq_len == 131072
        and config.data.pack_max_tokens in (None, 131072)
        and config.data.fake is None
        and config.max_concurrent_runs == 1
        and config.loss.type == "default"
        and config.optim.type == "adamw"
        and config.rollout_transport.type == "filesystem"
        and model.ac is not None
        and model.ac.mode == "full"
        and model.ac.freq == 1
        and model.ac_offloading is None
        and model.compile is None
        and model.cp == 1
        and model.lm_head_stats_backend == "auto"
        and model.fused_lm_head_token_chunk_size == 1024
        and model.lm_head_fp32_logits
        and model.lm_head_fp32_grad_accumulation
        and model.reshard_after_forward
        and not model.fsdp_cpu_offload
        and not model.optim_cpu_offload
        and model.optimization_dtype == model.reduce_dtype == "float32"
        and not config.enable_token_export
        and not config.enable_router_replay
    )


def qualified_prefix_device(text, head, device: int) -> bool:
    # The native head resolver checks SM90, H200, BF16 tile support and the Triton installation.
    return (
        head.triton_grad_device == device
        and (text.hidden_size, text.intermediate_size, text.vocab_size) == (2560, 9216, 248320)
        and (text.num_attention_heads, text.num_key_value_heads, text.head_dim) == (16, 4, 256)
        and (text.linear_num_key_heads, text.linear_num_value_heads) == (16, 32)
        and (text.linear_key_head_dim, text.linear_value_head_dim, text.linear_conv_kernel_dim) == (128, 128, 4)
        and list(text.layer_types) == (["linear_attention"] * 3 + ["full_attention"]) * 8
    )


def minimum_on_data_ranks(value: int, group) -> int:
    if dist.get_world_size(group) == 1:
        return value
    votes = torch.tensor(value, device="cuda", dtype=torch.int64)
    dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=group)
    return int(votes)


@dataclass
class AutomaticBinaryPrefix:
    budget: BinaryPrefixBudget
    group: object
    ordinary_peak_bytes: int = 0
    ordinary_rows: int = 0

    def observe_ordinary(self, peak: int, rows: int) -> None:
        self.ordinary_peak_bytes = max(self.ordinary_peak_bytes, peak)
        self.ordinary_rows = max(self.ordinary_rows, rows)

    def local_cap(self, available_bytes: int) -> int:
        if not self.ordinary_rows:
            return 0
        tile = STABLE_QWEN3_5_TOKEN_TILE_ROWS
        ordinary_tiles = (self.ordinary_rows + tile - 1) // tile
        full_tiles = (self.budget.physical + tile - 1) // tile
        # Price the ordinary peak (including static model and AdamW state) at the full
        # qualified row ceiling. A small calibration therefore needs more headroom.
        scaled_peak = (self.ordinary_peak_bytes * full_tiles + ordinary_tiles - 1) // ordinary_tiles
        required = max(_MIN_PROCESS_CAPACITY, max(scaled_peak, self.ordinary_peak_bytes) + _EXTRA_HEADROOM)
        return self.budget.physical if available_bytes >= required else 0

    def available_cap(self) -> int:
        free, total = torch.cuda.mem_get_info()
        capacity = min(free + torch.cuda.memory_reserved(), int(total * torch.cuda.get_per_process_memory_fraction()))
        return self.local_cap(capacity)

    def next_budget(self) -> BinaryPrefixBudget | None:
        # Every rank completes the same first ordinary update, including lazy Adam state.
        if not self.ordinary_rows:
            return None
        cap = minimum_on_data_ranks(self.available_cap(), self.group)
        return self.budget if cap == self.budget.physical else None
