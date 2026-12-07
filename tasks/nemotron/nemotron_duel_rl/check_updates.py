"""Bounded, isolated optimizer/memory/recovery probe; not a training launcher.

Synthetic groups have explicit controlled labels. Live groups retain their actual
Qwen rewards. This exercises trainer components, not orchestrator restart or
inference weight publication. Run with torchrun on distinct physical nodes.
"""

import argparse
import asyncio
import copy
import gzip
import json
import os
import pickle
import shutil
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import verifiers.v1 as vf
from torchtitan.distributed.utils import clip_grad_norm_
from transformers import AutoTokenizer

from nemotron_duel_rl.check_gpu import fixture, local
from nemotron_duel_rl.protocol import encode, extract_visible
from nemotron_duel_rl.provenance import qualification_episodes, read_saved_episode
from nemotron_duel_rl.taskset import canonical_trace_fields
from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.configs.trainer import AdamWConfig, CheckpointConfig, DefaultLossConfig, ModelConfig
from prime_rl.duel.algorithm import DuelRLAlgorithm
from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.trajectories import materialize_training_data
from prime_rl.trainer.batch import prepare_batch
from prime_rl.trainer.ckpt import CheckpointManager
from prime_rl.trainer.model import forward, reshard_module, setup_model
from prime_rl.trainer.optim import setup_optimizer
from prime_rl.trainer.parallel_dims import get_parallel_dims
from prime_rl.trainer.rl.loss import compute_loss, default_loss_fn, shift_tensor_left, shift_tensor_right
from prime_rl.trainer.rl.normalization import global_loss_scales
from prime_rl.trainer.runs import Progress
from prime_rl.trainer.scheduler import setup_constant_scheduler
from prime_rl.trainer.utils import build_bin_cost, setup_torch_distributed
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.pathing import path_exists_fresh


def group_samples(traces):
    rollouts = []
    for trace in traces:
        r = from_episode(vf.WireEpisode(task=trace.task, traces=[trace], ok=True))
        r.samples = materialize_training_data(r).samples
        rollouts.append(r)
    asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(), None).finalize_group(rollouts))
    samples = []
    for r in rollouts:
        if r.info["prime_rl_duel_rl_exclude"]:
            continue
        for sample in r.samples:
            sample.temperatures = [1.0] * len(sample.token_ids)
            samples.append(sample)
    return samples, [r.rewards for r in rollouts]


def synthetic_group(tokenizer, mode, prefix):
    traces = []
    for i in range(8):
        trace = fixture(tokenizer, mode, prefix if i < 2 else 0)
        # Unequal action lengths and physical inputs across the global group.
        turn = trace.info["duel_rl_transcript"][-1]
        output = (
            turn["output_ids"][:-1]
            + encode(tokenizer, " Integer closure." * i)
            + (encode(tokenizer, "!") if i == 7 else [])
            + turn["output_ids"][-1:]
        )
        turn["output_ids"] = output
        turn["visible_ids"] = extract_visible(tokenizer, output)
        node = trace.nodes[turn["node"]]
        node.token_ids, node.mask, node.logprobs = output, [True] * len(output), [-1.0] * len(output)
        trace.rewards = {"score": vf.Reward(score=float(i % 2 == 0))}
        traces.append(trace)
    return group_samples(traces)[0]


def tensors(batch):
    return {
        "input_ids": torch.tensor([batch.input_ids], device="cuda"),
        "position_ids": torch.tensor([batch.position_ids], device="cuda"),
        "loss_mask": torch.tensor(batch.loss_mask, device="cuda", dtype=torch.bool),
        "advantages": torch.tensor(batch.advantages, device="cuda"),
        "behavior": torch.tensor(batch.inference_logprobs, device="cuda"),
        "rl_weights": None,
        "ce_weights": None,
        "ref_kl_weights": None,
    }


def main(a):
    setup_logger()
    setup_torch_distributed(timeout=timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    nodes = [None] * world
    dist.all_gather_object(nodes, os.environ["NODE_NAME"])
    assert len(set(nodes)) >= 2
    torch.set_num_threads(4)
    if a.deterministic_conv:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(20261110)
    torch.set_float32_matmul_precision("high")
    tokenizer = AutoTokenizer.from_pretrained(a.snapshot)
    cfg = ModelConfig(
        name=str(a.snapshot),
        seq_len=196608,
        impl="hf",
        attn=a.attn,
        compile=None,
        ac_offloading=None,
        optim_cpu_offload=False,
        optimization_dtype="float32",
        reduce_dtype="float32",
        dp_replicate=1,
        ep=1,
        qwen3_5_stable_packing=True,
        reshard_after_forward=not a.keep_unsharded,
    )
    dims = get_parallel_dims(cfg)
    model = setup_model(cfg, dims)
    model.train()
    assert getattr(model.config.get_text_config(), "attention_dropout", 0) == 0
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules())
    opt_cfg = AdamWConfig(lr=1e-6)
    optimizer = None
    scheduler = None
    progress = Progress()
    manager = CheckpointManager(a.output, CheckpointConfig())
    a.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (a.output / "runtime.json").write_text(
            json.dumps(
                {
                    "nodes": nodes,
                    "attention": model.config._attn_implementation,
                    "flash_attention_deterministic": os.environ.get("FLASH_ATTENTION_DETERMINISTIC"),
                    "cudnn_deterministic": torch.backends.cudnn.deterministic,
                    "counter_scope": "probe counts sampled actions and eight episodes per update",
                    "torch": torch.__version__,
                    "model": cfg.model_dump(mode="json"),
                    "optimizer": opt_cfg.model_dump(mode="json"),
                    "scope": "bounded component updates; no inference publication or orchestrator resume",
                },
                indent=2,
            )
        )

    def await_checkpoint(path):
        # DCP completion is a writer-side guarantee. Newly created paths can
        # still be hidden by another node's filesystem metadata cache.
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if path_exists_fresh(path / ".metadata"):
                try:
                    # Trusted checkpoint produced by this isolated probe.
                    with (path / ".metadata").open("rb") as handle:
                        metadata = pickle.load(handle)
                    chunks = metadata.storage_data.values()
                    if all(
                        path_exists_fresh(path / c.relative_path)
                        and (path / c.relative_path).stat().st_size >= c.offset + c.length
                        for c in chunks
                    ):
                        return
                except (FileNotFoundError, EOFError):
                    pass
            time.sleep(0.2)
        raise TimeoutError(f"Checkpoint not visible on rank {rank}: {path}")

    def probabilities(b):
        ids = b["input_ids"]
        out = forward(
            model,
            ids,
            b["position_ids"],
            labels=shift_tensor_left(ids),
            temperature=torch.ones_like(ids, dtype=torch.float32),
        )
        return shift_tensor_right(out["logprobs"]).flatten()

    def pack(samples, workers=world, capacity=None):
        capacity = capacity or cfg.seq_len
        if any(len(s.token_ids) > capacity for s in samples):
            raise ValueError("Packing probe cannot truncate an exact physical sequence")
        if any(len(s.token_ids) > cfg.seq_len for s in samples):
            raise ValueError("Exact physical prefix exceeds trainer capacity; truncation is forbidden")
        if any(s.rl_weights is not None or s.ce_weights is not None or s.ref_kl_weights is not None for s in samples):
            raise ValueError("This Duel RL probe does not support auxiliary component weight streams")
        packed = prepare_batch(
            copy.deepcopy(samples),
            capacity,
            workers,
            [0] * len(samples),
            1,
            build_bin_cost(model.config),
            pad_to_multiple_of=1,
        )
        assert sum(sum(b.loss_mask) for bs in packed for b in bs) == sum(sum(s.mask) for s in samples)
        return packed[rank if workers > 1 else 0]

    def same_tensor(actual, expected):
        actual = local(actual).detach().cpu()
        return (
            actual.dtype == expected.dtype
            and actual.shape == expected.shape
            and torch.equal(
                actual.contiguous().reshape(-1).view(torch.uint8),
                expected.contiguous().reshape(-1).view(torch.uint8),
            )
        )

    def parameter_state():
        return {n: local(p).detach().cpu().clone() for n, p in model.named_parameters()}

    def same_parameters(expected):
        return all(same_tensor(p, expected[n]) for n, p in model.named_parameters())

    def parameter_groups():
        names = {id(p): n for n, p in model.named_parameters()}
        return [
            {k: [names[id(p)] for p in v] if k == "params" else copy.deepcopy(v) for k, v in group.items()}
            for group in optimizer.param_groups
        ]

    def same_state(expected):
        if parameter_groups() != expected["parameter_groups"] or not same_parameters(expected["parameters"]):
            return False
        for name, parameter in model.named_parameters():
            state = optimizer.state.get(parameter, {})
            reference = expected["optimizer"][name]
            if state.keys() != reference.keys():
                return False
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    if not same_tensor(value, reference[key]):
                        return False
                elif value != reference[key]:
                    return False
        return scheduler.state_dict() == expected["scheduler"] and progress.checkpoint_fields() == expected["progress"]

    def cpu_state():
        return {
            "parameters": {n: local(p).detach().cpu().clone() for n, p in model.named_parameters()},
            "optimizer": {
                n: {
                    k: local(v).detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                    for k, v in optimizer.state.get(p, {}).items()
                }
                for n, p in model.named_parameters()
            },
            "parameter_groups": parameter_groups(),
            "scheduler": copy.deepcopy(scheduler.state_dict()),
            "progress": progress.checkpoint_fields(),
        }

    def restore_cpu(state):
        reshard_module(model)
        with torch.no_grad():
            for n, p in model.named_parameters():
                local(p).copy_(state["parameters"][n])
                for k, v in state["optimizer"][n].items():
                    if isinstance(v, torch.Tensor):
                        local(optimizer.state[p][k]).copy_(v)
                    else:
                        optimizer.state[p][k] = copy.deepcopy(v)
        for group, saved_group in zip(optimizer.param_groups, state["parameter_groups"], strict=True):
            for k, v in saved_group.items():
                if k != "params":
                    group[k] = copy.deepcopy(v)
        scheduler.load_state_dict(state["scheduler"])
        for k, v in state["progress"].items():
            setattr(progress, k, v)

    def compare_tensors(actual, expected):
        dot = na = nb = diff = maximum = 0.0
        exact = True
        assert actual.keys() == expected.keys()
        for name, tensor in actual.items():
            reference = expected[name]
            exact &= torch.equal(tensor, reference)
            error = tensor.float() - reference.float()
            dot += float((tensor * reference).sum(dtype=torch.float64))
            na += float(tensor.square().sum(dtype=torch.float64))
            nb += float(reference.square().sum(dtype=torch.float64))
            diff += float(error.square().sum(dtype=torch.float64))
            maximum = max(maximum, float(error.abs().max()))
        stats = torch.tensor([dot, na, nb, diff], device="cuda", dtype=torch.float64)
        dist.all_reduce(stats)
        dot, na, nb, diff = stats.cpu().tolist()
        return {
            "exact_local": exact,
            "relative_l2": (diff / max(nb, 1e-300)) ** 0.5,
            "cosine": dot / max((na * nb) ** 0.5, 1e-300),
            "max_abs_local": maximum,
        }

    def run_step(name, batches, stamp_behavior=False, capture_gradient=False, update=True):
        before_parameters = parameter_state()
        bs = [tensors(b) for b in batches]
        # Only synthetic controls use trainer probabilities as their behavior.
        # Keep the same frozen behavior tensor for repeated/resumed updates.
        if stamp_behavior:
            with torch.no_grad():
                for b, source in zip(bs, batches, strict=True):
                    b["behavior"] = probabilities(b).detach()
                    source.inference_logprobs = b["behavior"].cpu().tolist()
        scales = global_loss_scales(bs, device="cuda", group=dims.get_mesh("dp_cp").get_group())
        local_count = sum(int(b["loss_mask"].sum()) for b in bs)
        counts = [None] * world
        dist.all_gather_object(counts, local_count)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        total_loss = 0
        masked_tokens = 0.0
        action_logprobs = []
        for b in bs:
            lp = probabilities(b)
            if capture_gradient:
                action_logprobs.append(lp[b["loss_mask"]].detach().cpu())
            loss, loss_metrics = compute_loss(
                [lp],
                [b["behavior"]],
                None,
                [b["advantages"]],
                [b["loss_mask"]],
                None,
                None,
                None,
                lambda x: default_loss_fn(x, DefaultLossConfig()),
                *scales,
            )
            masked_tokens += float(loss_metrics["is_masked"].mean()) * int(b["loss_mask"].sum())
            assert torch.isfinite(loss)
            loss.backward()
            total_loss += float(loss.detach())
        torch.cuda.synchronize()
        backward_end = time.perf_counter()
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(dims.fsdp_gradient_divide_factor)
        capture_start = time.perf_counter()
        gradient = (
            {n: local(p.grad).detach().float().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}
            if capture_gradient
            else None
        )
        capture_seconds = time.perf_counter() - capture_start
        optimizer_start = time.perf_counter()
        norm = clip_grad_norm_(model.parameters(), max_norm=opt_cfg.max_norm, ep_enabled=False)
        assert torch.isfinite(local(norm)).all() and float(local(norm)) > 0
        if update:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if update:
            scheduler.step()
        torch.cuda.synchronize()
        end = time.perf_counter()
        if update:
            progress.step += 1
            progress.total_tokens += scales[0]
            progress.total_samples += 8
        states = [
            local(v)
            for s in optimizer.state.values()
            for k, v in s.items()
            if isinstance(v, torch.Tensor) and k != "step"
        ]
        assert states and all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in states)
        assert any(bool(local(s["exp_avg"]).count_nonzero()) for s in optimizer.state.values())
        assert (not same_parameters(before_parameters)) is update
        del before_parameters
        metrics = {
            "name": name,
            "optimizer_updated": update,
            "instrumented_capture": capture_gradient,
            "rank": rank,
            "action_tokens_by_rank": counts,
            "global_rl_scale": scales[0],
            "dppo_masked_fraction": masked_tokens / max(local_count, 1),
            "physical_lengths": [len(b.input_ids) for b in batches],
            "loss": total_loss,
            "gradient_norm": float(local(norm)),
            "forward_backward_seconds": backward_end - start,
            "clip_optimizer_seconds": end - optimizer_start,
            "gradient_capture_seconds": capture_seconds,
            "step_seconds": end - start - capture_seconds,
            "instrumented_step_seconds": end - start,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "optimizer_state_gib": sum(v.numel() * v.element_size() for v in states) / 2**30,
            "progress": progress.checkpoint_fields(),
        }
        with (a.output / f"rank-{rank}.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        if rank == 0:
            print(json.dumps(metrics), flush=True)
        return gradient, torch.cat(action_logprobs) if capture_gradient else None

    # get_state_dict with an empty Adam optimizer initializes it by a dummy
    # step. Save ONLY weights here; construct fresh Adam for each history mode.
    initial = a.output / "initial"
    manager.save_to_path(initial, model, [], None, progress)
    for mode in a.modes:
        optimizer = None
        scheduler = None
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        await_checkpoint(initial)
        manager.load_from_path(initial, model, [], None, progress)
        optimizer = setup_optimizer(opt_cfg, list(model.named_parameters()), dims)
        scheduler = setup_constant_scheduler(optimizer)
        assert not optimizer.state
        if a.live:
            paths = qualification_episodes(a.live, mode, 8, exact=True)
            traces = []
            for path in paths:
                with gzip.open(path, "rt") as f:
                    episode = read_saved_episode(f.read())
                assert episode.ok and len(episode.traces) == 1, path
                trace = episode.traces[0]
                canonical_trace_fields(trace)
                assert trace.ok and trace.info["prime_rl_duel_rl"]["history_mode"] == mode, path
                assert episode.task.data.problem_uuid == trace.task.data.problem_uuid, path
                traces.append(trace)
            assert len({t.task.data.problem_uuid for t in traces}) == 1, "Mixed-question group"
            samples, _ = group_samples(traces)
            if not samples or not any(v for s in samples for v in s.advantages):
                if rank == 0:
                    print(json.dumps({"mode": mode, "skipped": "no real reward variation"}), flush=True)
                continue
        else:
            samples = synthetic_group(tokenizer, mode, a.prefix_tokens)
        batches = pack(samples)
        run_step(mode + "-warmup", batches, stamp_behavior=not a.live)
        step1 = cpu_state()
        if a.packing_abba:
            assert a.modes == ["full"] and not a.keep_unsharded
            smaller = pack(samples, capacity=131072)
            reference, reference_lp = run_step("packing-reference", batches, capture_gradient=True)
            restore_cpu(step1)
            candidate, _ = run_step("packing-candidate", smaller, capture_gradient=True)
            # Physical sample order/rank assignment differs; compare the full
            # globally reduced parameter gradient, not concatenated local LPs.
            equivalence = compare_tensors(candidate, reference)
            (a.output / f"packing-equivalence-rank{rank}.json").write_text(json.dumps(equivalence, indent=2))
            assert equivalence["relative_l2"] < 0.05 and equivalence["cosine"] > 0.998, equivalence
            del reference, reference_lp, candidate
            for arm, use_smaller in enumerate([False, True, True, False]):
                restore_cpu(step1)
                run_step(
                    f"packing-abba-{arm}-limit-{131072 if use_smaller else cfg.seq_len}",
                    smaller if use_smaller else batches,
                )
            del step1
            continue
        if a.resharding_abba:
            from torch.distributed.fsdp import FSDPModule

            assert a.modes == ["full"] and not a.keep_unsharded
            assert model.config.tie_word_embeddings
            # This text-only tied-head model shards decoder blocks plus root.
            # FSDP keeps root unsharded after lazy init; preserve that behavior.
            blocks = [m for m in model.modules() if m is not model and isinstance(m, FSDPModule)]
            assert len(blocks) == model.config.get_text_config().num_hidden_layers

            def reshard_after_forward(enabled):
                for block in blocks:
                    block.set_reshard_after_forward(enabled, recurse=False)

            reference, reference_lp = run_step("reshard-reference", batches, capture_gradient=True)
            restore_cpu(step1)
            reshard_after_forward(False)
            candidate, candidate_lp = run_step("keep-unsharded-check", batches, capture_gradient=True)
            equivalence = compare_tensors(candidate, reference)
            equivalence["logprob_max_abs_local"] = float((reference_lp - candidate_lp).abs().max())
            (a.output / f"resharding-equivalence-rank{rank}.json").write_text(json.dumps(equivalence, indent=2))
            assert equivalence["relative_l2"] < 0.05 and equivalence["cosine"] > 0.998, equivalence
            assert equivalence["logprob_max_abs_local"] < 0.03
            del reference, reference_lp, candidate, candidate_lp
            for arm, enabled in enumerate([True, False, False, True]):
                restore_cpu(step1)
                reshard_after_forward(enabled)
                run_step(f"abba-{arm}-reshard-{enabled}", batches)
            reshard_after_forward(True)
            del step1
            continue
        if a.export_weights and mode == "full":
            from transformers.core_model_loading import revert_weight_conversion

            from prime_rl.trainer.weights import gather_weights_on_master, save_state_dict

            started = time.perf_counter()
            state = gather_weights_on_master(model, is_master=rank == 0)
            if rank == 0:
                state = revert_weight_conversion(model, state)
                destination = a.output / "weights-after-first-update"
                save_state_dict(state, destination)
                # Preserve the inference architecture/configuration. Trainer
                # setup mutates dtype/use_cache fields; serializing that config
                # changes fresh-server numerics relative to a weight reload.
                shutil.copy2(a.snapshot / "config.json", destination / "config.json")
                tokenizer.save_pretrained(destination)
                # A fresh vLLM Qwen conditional-model loader also requires
                # processor metadata, even for this text-only validation.
                for processor_config in a.snapshot.glob("*processor*.json"):
                    shutil.copy2(processor_config, destination / processor_config.name)
                (a.output / "weight-export.json").write_text(
                    json.dumps(
                        {
                            "path": str(destination),
                            "seconds": time.perf_counter() - started,
                            "source": "first real update" if a.live else "synthetic diagnostic update",
                        }
                    )
                )
            dist.barrier()
        saved = a.output / (mode + "-step1")
        t = time.perf_counter()
        if not a.repeat_only:
            manager.save_to_path(saved, model, [optimizer], scheduler, progress)
        save_seconds = time.perf_counter() - t
        unchanged_a, lp_a = run_step(mode + "-unchanged-a", batches, capture_gradient=True, update=False)
        unchanged_b, lp_b = run_step(mode + "-unchanged-b", batches, capture_gradient=True, update=False)
        unchanged_stats = compare_tensors(unchanged_b, unchanged_a)
        unchanged_lp_max = float((lp_a - lp_b).abs().max())
        repeat_result = {"gradient": unchanged_stats, "logprob_max_abs_local": unchanged_lp_max}
        (a.output / f"{mode}-repeat-rank{rank}.json").write_text(json.dumps(repeat_result, indent=2))
        if rank == 0:
            print(json.dumps(repeat_result), flush=True)
        del unchanged_a, unchanged_b, lp_a, lp_b
        if a.repeat_only:
            assert unchanged_stats["relative_l2"] < 0.05 and unchanged_stats["cosine"] > 0.998, repeat_result
            continue
        reference_gradient, reference_lp = run_step(mode + "-resident", batches, capture_gradient=True)
        expected_state = cpu_state()
        expected_parameters = expected_state["parameters"]
        # This control precedes DCP reload so checkpoint-induced storage/layout
        # changes cannot contaminate both sides of the comparison.
        restore_cpu(step1)
        assert same_state(step1)
        control_gradient, control_lp = run_step(mode + "-memory-replay", batches, capture_gradient=True)
        control_stats = compare_tensors(control_gradient, reference_gradient)
        control_lp_max = float((reference_lp - control_lp).abs().max())
        del control_gradient, control_lp
        t = time.perf_counter()
        await_checkpoint(saved)
        manager.load_from_path(saved, model, [optimizer], scheduler, progress)
        load_seconds = time.perf_counter() - t
        assert same_state(step1), "Checkpoint did not restore exact model/Adam/scheduler/progress bytes"
        resumed_gradient, resumed_lp = run_step(mode + "-resumed", batches, capture_gradient=True)
        post_update_state_exact = same_state(expected_state)
        resumed_stats = compare_tensors(resumed_gradient, reference_gradient)
        expected_delta = {n: p - step1["parameters"][n] for n, p in expected_parameters.items()}
        actual_delta = {n: local(p).detach().cpu() - step1["parameters"][n] for n, p in model.named_parameters()}
        update_stats = compare_tensors(actual_delta, expected_delta)
        del actual_delta, expected_delta, expected_parameters, expected_state, resumed_gradient
        result = {
            "mode": mode,
            "rank": rank,
            "checkpoint_state_exact": True,
            "post_update_state_exact": post_update_state_exact,
            "resumed_gradient": resumed_stats,
            "memory_replay_gradient": control_stats,
            "resumed_update_delta": update_stats,
            "unchanged_weights_gradient": unchanged_stats,
            "unchanged_weights_logprob_max_abs_local": unchanged_lp_max,
            "memory_replay_logprob_max_abs_local": control_lp_max,
            "resumed_logprob_max_abs_local": float((resumed_lp - reference_lp).abs().max()),
            "save_seconds": save_seconds,
            "load_seconds": load_seconds,
            "credit": "actual frozen Qwen" if a.live else "synthetic alternating 1/0 group of eight",
        }
        (a.output / f"{mode}-resume-rank{rank}.json").write_text(json.dumps(result, indent=2))
        for stats in (resumed_stats, control_stats, update_stats, unchanged_stats):
            assert stats["relative_l2"] < 0.05 and stats["cosine"] > 0.998, result
        assert max(unchanged_lp_max, control_lp_max, result["resumed_logprob_max_abs_local"]) < 0.03
        # Performance claims use these separate, uninstrumented repetitions.
        for repeat in range(a.benchmark_repeats):
            restore_cpu(step1)
            run_step(f"{mode}-benchmark-{repeat}", batches)
        del step1, reference_gradient, reference_lp, resumed_lp
    dist.barrier()
    if rank == 0:
        (a.output / "DONE").write_text("Bounded optimizer component checks completed.\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--live", type=Path)
    p.add_argument("--prefix-tokens", type=int, default=0)
    p.add_argument("--keep-unsharded", action="store_true")
    p.add_argument(
        "--attn",
        choices=["auto", "flash_attention_2", "flash_attention_4"],
        default="flash_attention_2",
        help="Stable-packing kernel; FA2 is the matched baseline, FA4 the SM90 candidate; "
        "auto exercises production selection (resolved kernel recorded in runtime.json)",
    )
    p.add_argument("--repeat-only", action="store_true", help="Diagnostic duplicate backward; omits recovery")
    p.add_argument("--deterministic-conv", action="store_true", help="Diagnostic cuDNN backward ablation")
    p.add_argument(
        "--packing-abba", action="store_true", help="Full-mode panel-only packing-size comparison; rejects truncation"
    )
    p.add_argument("--export-weights", action="store_true")
    p.add_argument("--benchmark-repeats", type=int, default=0)
    p.add_argument(
        "--resharding-abba", action="store_true", help="Full-mode paired execution benchmark; no resume test"
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["full", "visible_only", "own_thinking"],
        default=["full", "visible_only", "own_thinking"],
    )
    args = p.parse_args()
    if sum([args.repeat_only, args.resharding_abba, args.packing_abba]) > 1:
        p.error("Choose one of repeat-only, resharding-abba, or packing-abba")
    if (args.resharding_abba or args.packing_abba) and (args.modes != ["full"] or args.keep_unsharded):
        p.error("ABBA probes require --modes full and the standard reshard baseline")
    if args.packing_abba and not args.live:
        p.error("Packing ABBA requires --live so both layouts retain identical sampled behavior probabilities")
    main(args)
