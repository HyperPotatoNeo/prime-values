"""Probe with torchrun --standalone --nproc-per-node=2 tests/integration/packed_cp_probe.py /tmp/packed-cp.

Uses the native model setup, real CUDA kernels, packed policy forward, loss
normalization, FSDP2, and AdamW. Creates deterministic tiny local checkpoints.
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from prime_rl.configs.trainer import AdamWConfig, DefaultLossConfig, ModelConfig
from prime_rl.trainer.model import forward, setup_model
from prime_rl.trainer.optim import setup_optimizer
from prime_rl.trainer.parallel_dims import get_parallel_dims
from prime_rl.trainer.rl.loss import (
    compute_loss,
    setup_rl_loss_fn,
    shift_tensor_left,
    shift_tensor_right,
    split_token_stream,
)
from prime_rl.trainer.rl.normalization import global_loss_scales
from prime_rl.trainer.sft.data import cat_collate
from prime_rl.trainer.sft.train import masked_fused_targets
from prime_rl.trainer.utils import setup_torch_distributed
from prime_rl.utils.cp import (
    configure_context_parallel,
    gather_for_cp,
    gather_for_cp_wo_grad,
    prepare_packed_cp,
    setup_cp_params,
    shard_for_cp,
)
from prime_rl.utils.sequence import prepare_packed_sequence_metadata

VOCAB = 512
LENGTHS = [2047, 7, 2038, 4]
SEAM = sum(LENGTHS) // 2


def _tiny_checkpoint(path):
    if dist.get_rank() == 0:
        torch.manual_seed(1637)
        config = Qwen3_5TextConfig(
            vocab_size=VOCAB,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=256,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            pad_token_id=0,
            use_cache=False,
        )
        Qwen3_5ForCausalLM(config).save_pretrained(path)
    dist.barrier()


class PackedRow:
    def __init__(self, device, *, expects_delta=True):
        self.expects_delta = expects_delta
        self.tokens = torch.randint(1, VOCAB, (1, sum(LENGTHS)), generator=torch.Generator().manual_seed(4748)).to(
            device
        )
        self.labels = shift_tensor_left(self.tokens)
        self.positions = torch.cat([torch.arange(n) for n in LENGTHS]).unsqueeze(0).to(device)
        self.advantages = (
            torch.cat([torch.full((n,), a) for n, a in zip(LENGTHS, [0.8, -1.5, 0.2, 0.0], strict=True)])
            .unsqueeze(0)
            .to(device)
        )
        # The final sequence is physical padding. At the internal rank cut the
        # second sequence starts one token before the cut and remains trainable.
        eligible = self.positions.ne(0) & self.advantages.ne(0)
        self.mask = eligible & (self.positions % 5 < 3)
        self.rl_weights = (self.mask & (self.positions % 7 != 0)).float()
        self.ce_weights = (eligible & (self.positions % 5 == 3)).float() * 0.2
        self.ref_weights = (eligible & (self.positions % 5 == 4)).float() * 0.15
        self.temperature = torch.where(self.advantages > 0, 1.1, 0.9)
        self.metadata = prepare_packed_sequence_metadata(LENGTHS, total_tokens=self.tokens.numel(), device=device)

    def raw_logprobs(self, model, cp, group, context, tokens=None):
        tokens = self.tokens if tokens is None else tokens
        inputs = (tokens, self.positions, self.labels, self.temperature)
        if context is not None:
            rank = dist.get_rank(group)
            inputs = tuple(shard_for_cp(x, rank, cp) for x in inputs)
        output = forward(model, inputs[0], inputs[1], labels=inputs[2], temperature=inputs[3], packed_cp=context)
        selected = output["logprobs"]
        return gather_for_cp(selected, group) if context is not None else selected


def _local(tensor):
    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    return tensor.detach().float().cpu().clone()


def _norms(expected, actual):
    assert expected.keys() == actual.keys()
    first = torch.cat([expected[name].flatten() for name in expected]).double()
    second = torch.cat([actual[name].flatten() for name in expected]).double()
    assert torch.isfinite(first).all() and torch.isfinite(second).all()
    sums = torch.stack(((second - first).square().sum(), first.square().sum(), second.square().sum(), first @ second))
    sums = sums.cuda()
    dist.all_reduce(sums)
    delta_sq, first_sq, second_sq, dot = sums.tolist()
    assert first_sq > 0 and second_sq > 0
    return (delta_sq / first_sq) ** 0.5, dot / (first_sq * second_sq) ** 0.5


@torch.no_grad()
def _check_causality(row, model, group, context):
    delta_projection = model.get_submodule("model.layers.0.linear_attn.out_proj")
    delta_outputs = []

    def capture_delta(_module, _inputs, output):
        delta_outputs.append(output)

    def score(tokens):
        logprobs = row.raw_logprobs(model, 2, group, context, tokens)
        assert len(delta_outputs) == 1
        delta = gather_for_cp_wo_grad(delta_outputs.pop(), 2, group)
        return logprobs, delta

    def changed(start, end):
        tokens = row.tokens.clone()
        tokens[:, start:end] = (tokens[:, start:end] + 41) % (VOCAB - 1) + 1
        return score(tokens)

    with delta_projection.register_forward_hook(capture_delta):
        original, original_delta = score(row.tokens)
        sibling, sibling_delta = changed(0, LENGTHS[0])
        crossing, crossing_delta = changed(SEAM - 1, SEAM)
        future, future_delta = changed(SEAM + 1, SEAM + 2)
    assert (sibling[:, : LENGTHS[0]] - original[:, : LENGTHS[0]]).abs().max() > 0.01
    boundary = sum(LENGTHS[:2])
    for baseline, earlier, seam, later in (
        (original, sibling, crossing, future),
        (original_delta, sibling_delta, crossing_delta, future_delta),
    ):
        torch.testing.assert_close(earlier[:, LENGTHS[0] :], baseline[:, LENGTHS[0] :], rtol=0, atol=2e-6)
        assert (seam[:, SEAM : SEAM + 3] - baseline[:, SEAM : SEAM + 3]).abs().max() > 1e-4
        torch.testing.assert_close(seam[:, boundary:], baseline[:, boundary:], rtol=0, atol=2e-6)
        torch.testing.assert_close(later[:, : SEAM + 1], baseline[:, : SEAM + 1], rtol=0, atol=2e-6)


def _run(path, backend, cp, row, behavior=None, *, config_kwargs=None, causality_check=_check_causality):
    settings = {
        "name": str(path),
        "impl": "hf",
        "seq_len": sum(LENGTHS),
        "cp": cp,
        "cp_style": "ulysses",
        "ep": 1,
        "attn": backend,
        "qwen3_5_stable_packing": True,
        "compile": None,
        "optim_cpu_offload": False,
    }
    config = ModelConfig(**(settings | (config_kwargs or {})))
    dims = get_parallel_dims(config)
    model = setup_model(config, dims)
    configure_context_parallel(model, config, dims)
    group = dims.world_mesh["cp"].get_group() if cp > 1 else None
    context = prepare_packed_cp(model, row.metadata, group) if group is not None else None
    assert (context is not None) == (cp > 1)
    if context is not None:
        assert (context.fla_context is not None) == row.expects_delta
        assert context.global_metadata.offsets == row.metadata.offsets

    named = dict(model.named_parameters())
    initial = {name: _local(p) for name, p in named.items()}
    optimizer = setup_optimizer(AdamWConfig(lr=3e-4, max_norm=None), list(named.items()), dims)
    raw = row.raw_logprobs(model, cp, group, context)
    selected = shift_tensor_right(raw)
    selected.retain_grad()
    if behavior is None:
        behavior = selected.detach() + torch.where(row.positions % 2 == 0, 0.07, -0.05)

    # CP1 sees one physical example, with a dummy loss on the other DP rank.
    # CP2 sees the same example on two CP ranks, and gather backward sums them.
    contributes = cp > 1 or dist.get_rank() == 0
    mask = row.mask & contributes
    rl_weights, ce_weights, ref_weights = (
        weights * contributes for weights in (row.rl_weights, row.ce_weights, row.ref_weights)
    )
    scales = global_loss_scales(
        [{"loss_mask": mask, "rl_weights": rl_weights, "ce_weights": ce_weights, "ref_kl_weights": ref_weights}],
        device=selected.device,
        group=dims.get_mesh("dp_cp").get_group(),
    )
    expected_scales = tuple(cp * int(w.count_nonzero()) for w in (row.rl_weights, row.ce_weights, row.ref_weights))
    assert scales == expected_scales
    streams = [selected, behavior, behavior + 0.2, row.advantages, mask, rl_weights, ce_weights, ref_weights]
    loss, metrics = compute_loss(
        *(split_token_stream(x, LENGTHS) for x in streams),
        setup_rl_loss_fn(DefaultLossConfig()),
        *scales,
    )
    objective = loss.detach().clone()
    dist.all_reduce(objective)
    loss.backward()

    if contributes:
        active = rl_weights.bool()
        assert torch.all(selected.grad[active] * row.advantages[active] < 0)
        assert not selected.grad[~(active | ce_weights.bool() | ref_weights.bool())].count_nonzero()
        assert not metrics["is_masked"].count_nonzero()

    gradients = {}
    for name, parameter in named.items():
        assert parameter.grad is not None, name
        parameter.grad.mul_(dims.fsdp_gradient_divide_factor)
        gradients[name] = _local(parameter.grad)
    optimizer.step()
    updates = {name: _local(parameter) - initial[name] for name, parameter in named.items()}
    first_moments = {name: _local(optimizer.state[parameter]["exp_avg"]) for name, parameter in named.items()}
    if cp == 2 and causality_check is not None:
        # Run after the parameter update to exercise the next forward.
        causality_check(row, model, group, context)
    return selected.detach(), objective.item(), initial, gradients, updates, first_moments, behavior


def _compare(
    reference, candidate, row, *, gradient_modules=("linear_attn.conv1d", "linear_attn.in_proj_qkv", "self_attn.q_proj")
):
    ref_lp, ref_loss, ref_initial, ref_grad, ref_update, ref_moments, _ = reference
    cp_lp, cp_loss, cp_initial, cp_grad, cp_update, cp_moments, _ = candidate
    assert ref_initial.keys() == cp_initial.keys()
    assert all(torch.equal(ref_initial[name], cp_initial[name]) for name in ref_initial)
    active = (row.rl_weights + row.ce_weights + row.ref_weights).bool()
    delta = (cp_lp - ref_lp).abs()[active]
    assert delta.mean() < 0.01 and delta.max() < 0.09
    assert abs(cp_loss - ref_loss) < 0.005
    grad_error, grad_cosine = _norms(ref_grad, cp_grad)
    assert grad_error < 0.05 and grad_cosine > 0.998
    module_errors = {}
    for needle in gradient_modules:
        names = [name for name in ref_grad if needle in name]
        assert names, needle
        error, cos = _norms({name: ref_grad[name] for name in names}, {name: cp_grad[name] for name in names})
        assert error < 0.1 and cos > 0.99, (needle, error, cos)
        module_errors[needle] = {"relative_l2": error, "cosine": cos}
    moment_error, _ = _norms(ref_moments, cp_moments)
    update_error, update_cosine = _norms(ref_update, cp_update)
    assert moment_error < 0.05
    assert update_error < 0.25 and update_cosine > 0.97
    return {
        "mean_abs_logprob_error": delta.mean().item(),
        "max_abs_logprob_error": delta.max().item(),
        "loss_cp1": ref_loss,
        "loss_cp2": cp_loss,
        "gradient_relative_l2": grad_error,
        "gradient_cosine": grad_cosine,
        "module_gradients": module_errors,
        "adam_first_moment_relative_l2": moment_error,
        "adam_update_relative_l2": update_error,
        "adam_update_cosine": update_cosine,
    }


def _sft_step(path, backend, cp, loss_impl):
    # Two sequence starts fall before the seam. Only the continuing part of the
    # second sequence is scored. CP rank zero still needs to run backward.
    batch = cat_collate(
        [
            {
                "input_ids": [2, 7, 8, 9],
                "target_ids": [0, 8, 9, 10],
                "position_ids": [0, 0, 1, 2],
                "loss_mask": [False, False, True, True],
            }
        ],
        with_packing_metadata=True,
    )
    metadata = batch["packing_metadata"]
    assert metadata.offsets == (0, 1, 4)
    config = ModelConfig(
        name=str(path),
        impl="hf",
        seq_len=4,
        cp=cp,
        cp_style="ulysses",
        ep=1,
        attn=backend,
        compile=None,
        optim_cpu_offload=False,
        fused_lm_head_token_chunk_size="disabled",
    )
    dims = get_parallel_dims(config)
    model = setup_model(config, dims, fused_cross_entropy="quack" if loss_impl == "quack" else False)
    assert configure_context_parallel(model, config, dims) == (cp > 1)
    input_ids, position_ids = batch["input_ids"], batch["position_ids"]
    targets, mask = batch["target_ids"], batch["loss_mask"]
    context = None
    if cp > 1:
        mesh = dims.world_mesh["cp"]
        group, rank = mesh.get_group(), mesh.get_local_rank()
        context = prepare_packed_cp(model, metadata, group)
        input_ids, position_ids = setup_cp_params(
            input_ids, position_ids, rank, cp, group, cp_style="ulysses", packing_metadata=context
        )
        targets, mask = shard_for_cp(targets, rank, cp), shard_for_cp(mask, rank, cp)
        assert mask.sum().item() == 2 * rank
    else:
        mask &= dist.get_rank() == 0
    token_count = mask.sum()
    if loss_impl == "quack":
        labels = masked_fused_targets(targets, mask, token_count)
        loss = forward(model, input_ids, position_ids, labels=labels, packed_cp=context)["loss"] * token_count
    else:
        logits = forward(model, input_ids, position_ids, packed_cp=context)["logits"]
        token_losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").reshape_as(targets)
        loss = token_losses[mask].sum()
    assert torch.isfinite(loss), ("all-ignored local fused CE", cp, dist.get_rank(), loss.item())
    if not mask.any():
        assert loss.item() == 0
    total = loss.detach().clone()
    dist.all_reduce(total)
    loss.backward()
    grads = {}
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        grads[name] = _local(parameter.grad * (dims.fsdp_gradient_divide_factor / 2))
    return total.item() / 2, grads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--attention", default="flash_attention_2", choices=["flash_attention_2", "flash_attention_4"])
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--sft", action="store_true", help="also run packed SFT with torch and Quack loss")
    phases.add_argument("--only-sft", action="store_true", help="run only packed SFT with torch and Quack loss")
    args = parser.parse_args()
    setup_torch_distributed(timeout=timedelta(minutes=3))
    try:
        assert dist.get_world_size() == 2
        assert torch.cuda.get_device_capability() == (9, 0)
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        path = args.checkpoint_root / "Qwen3.5-tiny"
        if not args.only_sft:
            _tiny_checkpoint(path)
            row = PackedRow(device)
            reference = _run(path, args.attention, 1, row)
            candidate = _run(path, args.attention, 2, row, reference[-1])
            result = _compare(reference, candidate, row)
            if dist.get_rank() == 0:
                print(json.dumps({"attention": args.attention, "lengths": LENGTHS, **result}), flush=True)
        if args.sft or args.only_sft:
            if args.sft:
                path = args.checkpoint_root / "Qwen3.5-sft-tiny"
            # Quack rounds the 2/4-token matrix to 128 rows, which
            # equals the hidden width and requires its base pipeline.
            _tiny_checkpoint(path)
            reference_losses = {}
            for loss_impl in ("torch", "quack"):
                loss1, grads1 = _sft_step(path, args.attention, 1, loss_impl)
                loss2, grads2 = _sft_step(path, args.attention, 2, loss_impl)
                error, cosine = _norms(grads1, grads2)
                assert abs(loss2 - loss1) < 0.01 and error < 0.05 and cosine > 0.998
                reference_losses[loss_impl] = loss1
                if dist.get_rank() == 0:
                    print(
                        json.dumps(
                            {
                                "phase": "sft",
                                "attention": args.attention,
                                "sft_loss_impl": loss_impl,
                                "loss_cp1": loss1,
                                "loss_cp2": loss2,
                                "gradient_relative_l2": error,
                                "gradient_cosine": cosine,
                            }
                        ),
                        flush=True,
                    )
            # Both CP layouts use padding in Quack. Check its denominator
            # against the independent, unpadded PyTorch loss as well.
            torch.testing.assert_close(reference_losses["quack"], reference_losses["torch"], rtol=0.01, atol=0.001)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
