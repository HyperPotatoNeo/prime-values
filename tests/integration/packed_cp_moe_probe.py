"""Two-H200 native CP1/CP2 MoE loss, gradient, causal isolation and AdamW comparison."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from packed_cp_probe import LENGTHS, SEAM, VOCAB, PackedRow, _compare, _run
from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig, Qwen3MoeConfig, Qwen3MoeForCausalLM

from prime_rl.trainer.utils import setup_torch_distributed


def checkpoint(path, hybrid):
    if dist.get_rank() == 0:
        torch.manual_seed(1637)
        common = dict(
            vocab_size=VOCAB,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            head_dim=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            moe_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            pad_token_id=0,
            use_cache=False,
        )
        if hybrid:
            cfg = Qwen3_5MoeTextConfig(
                **common,
                shared_expert_intermediate_size=128,
                layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            )
            model = Qwen3_5MoeForCausalLM(cfg)
        else:
            model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**common, norm_topk_prob=True))
        model.save_pretrained(path)
    dist.barrier()


@torch.no_grad()
def check_causality(row, model, group, context):
    base = row.raw_logprobs(model, 2, group, context)
    tokens = row.tokens.clone()
    tokens[:, SEAM - 1] = (tokens[:, SEAM - 1] + 41) % (VOCAB - 1) + 1
    change = (row.raw_logprobs(model, 2, group, context, tokens) - base).abs()
    assert change[:, SEAM : SEAM + 3].max() > 1e-4, "Missing cross-shard conditioning"
    assert change[:, : SEAM - 1].max() < 2e-6, "Future token changed an earlier prediction"
    assert change[:, sum(LENGTHS[:2]) :].max() < 2e-6, "Previous segment changed a sibling prediction"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument(
        "--family", choices=("qwen3_5_moe", "qwen3_moe"), nargs="+", default=["qwen3_5_moe", "qwen3_moe"]
    )
    args = parser.parse_args()
    setup_torch_distributed(timeout=timedelta(minutes=3))
    try:
        assert dist.get_world_size() == 2
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        for family in args.family:
            hybrid = family == "qwen3_5_moe"
            path = args.checkpoint_root / family
            checkpoint(path, hybrid)
            row = PackedRow(device, expects_delta=hybrid)
            options = {
                "config_kwargs": {"impl": "custom", "qwen3_5_stable_packing": False},
                "causality_check": check_causality,
            }
            ref = _run(path, "flash_attention_2", 1, row, **options)
            cp2 = _run(path, "flash_attention_2", 2, row, ref[-1], **options)
            modules = ["self_attn.q_proj", "mlp.router", "mlp.experts"]
            if hybrid:
                modules.extend(["linear_attn.conv1d", "linear_attn.in_proj_qkv", "shared_expert"])
            result = _compare(ref, cp2, row, gradient_modules=modules)
            if dist.get_rank() == 0:
                print(
                    json.dumps({"family": family, "lengths": LENGTHS, "gradient_modules": modules, **result}),
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
