"""Multi-node Qwen forward/backward validation, without optimizer updates.

Compare the actual materializer/packer with independent physical call branches.
Synthetic fixtures test numerical invariants, not generated proof quality.
"""

import argparse
import asyncio
import copy
import gzip
import json
import os
import socket
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import verifiers.v1 as vf
from transformers import AutoTokenizer
from verifiers.v1.configs.agent import WireAgentConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import ModelCall

from nemotron_duel_rl.protocol import Turn, base_prompt, encode, extract_visible, turn_prefix
from nemotron_duel_rl.provenance import qualification_episodes, read_saved_episode
from nemotron_duel_rl.taskset import canonical_trace_fields
from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.configs.trainer import DefaultLossConfig, ModelConfig
from prime_rl.duel.algorithm import DuelRLAlgorithm
from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.trajectories import materialize_training_data
from prime_rl.trainer.batch import pad_micro_batch, prepare_batch, prepare_sample
from prime_rl.trainer.model import forward, setup_model
from prime_rl.trainer.parallel_dims import get_parallel_dims
from prime_rl.trainer.rl.loss import LossInputs, default_loss_fn, shift_tensor_left, shift_tensor_right
from prime_rl.trainer.utils import build_bin_cost, setup_torch_distributed
from prime_rl.utils.logger import setup_logger


def fixture(tokenizer, mode, length=0):
    base = base_prompt(tokenizer, "Prove that the sum of two even integers is even.")
    if length:
        padding = encode(tokenizer, "Auxiliary mathematical context: every even integer equals twice an integer.\n")
        base += (padding * (length // len(padding) + 1))[:length]
    turns, nodes, calls = [], [], []
    texts = [
        "Let the integers be 2a and 2b. Their sum is 2(a+b).\n</think>\nWrite the integers as 2a and 2b with a,b integers. Their sum is 2(a+b), hence even.<|im_end|>",
        "Check the closure of integers under addition. No gap is present.\n</think>\nThe proof uses that a+b is an integer. This is valid; I find no counterexample.<|im_end|>",
        "The critic confirms closure; state the complete proof.\n</think>\nFor integers a,b, 2a+2b=2(a+b). Since a+b is an integer, the sum is even.<|im_end|>",
    ]
    for role, text in zip(["proposer", "adversary", "proposer"], texts, strict=True):
        prompt = turn_prefix(tokenizer, base, turns, role, mode)
        output = encode(tokenizer, text)
        n = len(nodes)
        nodes += [
            MessageNode(
                message=vf.UserMessage(content="exact physical prefix"), token_ids=prompt, mask=[False] * len(prompt)
            ),
            MessageNode(
                parent=n,
                message=vf.AssistantMessage(content=text),
                token_ids=output,
                mask=[True] * len(output),
                logprobs=[-1.0] * len(output),
                sampled=True,
            ),
        ]
        turns.append(Turn(role, prompt, output, extract_visible(tokenizer, output), n + 1))
        calls.append(ModelCall(node=n + 1))
    return vf.WireTrace(
        task=vf.TraceTask(type="numerical-fixture", data=vf.WireTaskData(idx=0)),
        agent=vf.AgentInfo(config=WireAgentConfig(), trainable=True),
        nodes=nodes,
        calls=calls,
        ok=True,
        rewards={"score": vf.Reward(score=1)},
        info={
            "duel_rl_transcript": [asdict(t) for t in turns],
            "prime_rl_duel_rl": {
                "version": 1,
                "history_mode": mode,
                "resolved": True,
                "turns": [{"node": t.node, "role": t.role} for t in turns],
            },
        },
    )


def samples(trace):
    diagnostic = trace.model_copy(deep=True)
    diagnostic.rewards = {"score": vf.Reward(score=1)}
    diagnostic.info["prime_rl_duel_rl"]["resolved"] = True
    r = from_episode(vf.WireEpisode(task=diagnostic.task, traces=[diagnostic], ok=True))
    r.samples = materialize_training_data(r).samples
    other = copy.deepcopy(r)
    other.rewards = {"score": vf.Reward(score=0)}
    # Use an explicit mixed-reward diagnostic group, never replace live verdicts.
    asyncio.run(DuelRLAlgorithm(DuelRLAlgoConfig(), None).finalize_group([r, other]))
    assert any(v for s in r.samples for v in s.advantages)
    separate = materialize_training_data(trace).samples
    for sample, turn in zip(separate, trace.info["duel_rl_transcript"], strict=True):
        sample.advantages = [(0.5 if turn["role"] == "proposer" else -0.5) if keep else 0 for keep in sample.mask]
    assert sum(sum(s.mask) for s in r.samples) == sum(sum(s.mask) for s in separate)
    for sample in r.samples + separate:
        sample.temperatures = [1.0] * len(sample.token_ids)  # TrainSink stamps the environment temperature.
    return r.samples, separate


def local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def global_stats(values):
    tensor = torch.tensor(values, device="cuda", dtype=torch.float64)
    dist.all_reduce(tensor)
    return tensor.cpu().tolist()


def main(a):
    setup_logger()
    setup_torch_distributed(timeout=timedelta(minutes=30))
    rank = dist.get_rank()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(20261110)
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
        qwen3_5_stable_packing=a.stable_packing,
        # Keep the unstable baseline on stable packing's qualified head, not the 4096 default.
        fused_lm_head_token_chunk_size=1024,
        reshard_after_forward=not a.keep_unsharded,
    )
    model = setup_model(cfg, get_parallel_dims(cfg))
    model.train()
    node_name = os.environ.get("NODE_NAME")
    if not node_name and "KUBERNETES_SERVICE_HOST" in os.environ:
        raise ValueError("Set NODE_NAME from Kubernetes spec.nodeName; pod hostnames do not prove distinct nodes")
    nodes = [None] * dist.get_world_size()
    dist.all_gather_object(nodes, node_name or socket.gethostname())
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=True)
        (a.output / "runtime.json").write_text(
            json.dumps(
                {
                    "world_size": dist.get_world_size(),
                    "nodes": nodes,
                    "torch": torch.__version__,
                    "attention": model.config._attn_implementation,
                    "model_config": cfg.model_dump(mode="json"),
                },
                indent=2,
            )
        )
    assert len(set(nodes)) >= a.min_nodes, "Insufficient distinct worker hosts for requested validation"

    def evaluate(batch, baseline=None, backward=False, denom=1, advantage_sign=1, regularization=0.001):
        ids = torch.tensor([batch.input_ids], device="cuda")
        positions = torch.tensor([batch.position_ids], device="cuda")
        out = forward(
            model, ids, positions, labels=shift_tensor_left(ids), temperature=torch.ones_like(ids, dtype=torch.float32)
        )
        lp = shift_tensor_right(out["logprobs"]).flatten()
        mask = torch.tensor(batch.loss_mask, device="cuda", dtype=torch.bool)
        advantage = torch.tensor(batch.advantages, device="cuda") * advantage_sign
        behavior = lp.detach() if baseline is None else baseline.to("cuda")
        loss = (
            default_loss_fn(
                LossInputs(lp, behavior, None, advantage, mask), DefaultLossConfig(kl_tau=regularization)
            ).loss
            / denom
        )
        if backward:
            loss.backward()
        return lp.detach().cpu(), float(loss.detach())

    def gradients():
        return {
            n: local(p.grad).detach().float().cpu().clone() for n, p in model.named_parameters() if p.grad is not None
        }

    def compare(name, trace, live=False, shape_control=False):
        if rank == 0:
            print(json.dumps({"starting": name}), flush=True)
        started = time.monotonic()
        materialized, physical = samples(trace)
        long_case = name.startswith("long-")
        full_mode = trace.info["prime_rl_duel_rl"]["history_mode"] == "full"
        if long_case and not full_mode:
            # Long transformed-prefix stress uses the complete third physical
            # call, including its entire prefix. All-turn ownership/credit is
            # separately exercised by short and generated episode comparisons.
            materialized = materialized[-1:]
            physical = physical[-1:]
        if long_case:
            extra = materialize_training_data(fixture(tokenizer, "visible_only")).samples[0]
            extra.advantages = [0.5 if m else 0 for m in extra.mask]
            extra.temperatures = [1.0] * len(extra.token_ids)
            materialized.append(copy.deepcopy(extra))
            physical.append(extra)
        max_length = max(sum(len(s.token_ids) for s in materialized), 196608)
        # Short branches are packed together. Long branches keep their complete
        # prefixes and are placed in independent bins by the production packer.
        packed = prepare_batch(
            materialized,
            min(max_length, 196608),
            1,
            [0] * len(materialized),
            1,
            build_bin_cost(model.config),
            pad_to_multiple_of=1,
        )[0]
        separate = [prepare_sample(copy.deepcopy(s), max_length) for s in physical]
        if shape_control:
            target = max(len(b.input_ids) for b in packed)
            separate = [pad_micro_batch(b, target) for b in separate]
        denom = sum(sum(s.mask) for s in physical)
        refs = []
        with torch.no_grad():
            for b in separate:
                refs.append(evaluate(b)[0])
        baseline_actions = torch.cat([lp[torch.tensor(b.loss_mask)] for lp, b in zip(refs, separate, strict=True)])
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        for b, lp in zip(separate, refs, strict=True):
            evaluate(b, lp, True, denom)
        expected = gradients()
        model.zero_grad(set_to_none=True)
        actual_actions = []
        expected_actions = []
        physical_refs = [lp[torch.tensor(b.loss_mask)] for lp, b in zip(refs, separate, strict=True)]
        action_refs = (
            ([torch.cat(physical_refs[:-1]), physical_refs[-1]] if long_case else [baseline_actions])
            if full_mode
            else physical_refs
        )
        for b in packed:
            # Align independent reference probabilities by exact action order.
            keep = torch.tensor(b.loss_mask)
            reference = torch.zeros(len(b.input_ids))
            offset = 0
            action_segments = []
            for length in b.sequence_lengths:
                ids = b.input_ids[offset : offset + length]
                match = next(i for i, s in enumerate(materialized) if s.token_ids == ids)
                action_segments.append(action_refs[match])
                offset += length
            aligned = torch.cat(action_segments)
            reference[keep] = aligned
            expected_actions.append(aligned)
            lp, _ = evaluate(b, reference, True, denom)
            actual_actions.append(lp[keep])
        actual = {n: local(p.grad).detach().float() for n, p in model.named_parameters() if p.grad is not None}
        assert expected.keys() == actual.keys()
        dot = norm_a = norm_b = diff = 0.0
        for n, g in actual.items():
            ref = expected[n].to(g.device)
            assert torch.isfinite(g).all() and torch.isfinite(ref).all(), n
            dot += float((g * ref).sum(dtype=torch.float64))
            norm_a += float(g.square().sum(dtype=torch.float64))
            norm_b += float(ref.square().sum(dtype=torch.float64))
            diff += float((g - ref).square().sum(dtype=torch.float64))
        dot, norm_a, norm_b, diff = global_stats([dot, norm_a, norm_b, diff])
        cosine = dot / (norm_a * norm_b) ** 0.5
        relative = (diff / norm_b) ** 0.5
        delta = torch.cat(actual_actions) - torch.cat(expected_actions)
        result = {
            "name": name,
            "attention": model.config._attn_implementation,
            "requested_attention": a.attn,
            "stable_packing": a.stable_packing,
            "long_prefix_tokens": a.long_prefix_tokens if name.startswith("long-") else None,
            "synthetic": not live,
            "credit": "diagnostic resolved 1/0 pair; source verdicts preserved",
            "action_tokens": denom,
            "physical_lengths": [len(b.input_ids) for b in separate],
            "packed_lengths": [len(b.input_ids) for b in packed],
            "logprob_mean_abs": float(delta.abs().mean()),
            "logprob_max_abs": float(delta.abs().max()),
            "gradient_relative_l2": relative,
            "gradient_cosine": cosine,
            "gradient_norm": norm_a**0.5,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "seconds": time.monotonic() - started,
        }
        if live:
            behavior = torch.tensor([v for s in physical for v, m in zip(s.logprobs, s.mask, strict=True) if m])
            mismatch = baseline_actions - behavior
            result.update(
                behavior_logprob_mean_abs=float(mismatch.abs().mean()),
                behavior_logprob_p99_abs=float(mismatch.abs().quantile(0.99)),
                behavior_logprob_max_abs=float(mismatch.abs().max()),
            )
        if name.startswith("short-"):
            # Direct derivative check on full-model probabilities: role PG signs
            # oppose, while the squared-log-ratio regularizer has one direction.
            lp = baseline_actions.clone().to("cuda").requires_grad_()
            adv = torch.tensor(
                [v for s in physical for v, m in zip(s.advantages, s.mask, strict=True) if m], device="cuda"
            )
            inputs = LossInputs(lp, lp.detach(), None, adv, torch.ones_like(lp, dtype=torch.bool))
            pg = default_loss_fn(inputs, DefaultLossConfig(kl_tau=0)).loss
            grad = torch.autograd.grad(pg, lp)[0]
            assert (grad[adv > 0] < 0).all() and (grad[adv < 0] > 0).all()
            shifted = lp.detach() - 0.1
            inputs.inference_logprobs = shifted
            inputs.advantages = torch.zeros_like(adv)
            reg = default_loss_fn(inputs, DefaultLossConfig(kl_tau=0.001)).loss
            reg_grad = torch.autograd.grad(reg, lp)[0]
            assert (reg_grad > 0).all()
            result["both_role_gradient_signs_and_regularization"] = "passed"
        result["acceptance"] = (
            "passed"
            if relative < 0.05 and cosine > 0.998 and delta.abs().mean() < 0.03 and delta.abs().max() < 0.5
            else "outside_initial_tolerance"
        )
        result["shape_control"] = shape_control
        if rank == 0:
            print(json.dumps(result), flush=True)
            (a.output / f"{name}.json").write_text(json.dumps(result, indent=2))
        # Preserve failures against the original tolerances and complete the
        # remaining comparisons; never relabel an out-of-tolerance case as passed.
        model.zero_grad(set_to_none=True)
        del expected, actual
        return result

    if not a.long_only:
        for mode in ["full", "visible_only", "own_thinking"]:
            compare("short-" + mode, fixture(tokenizer, mode))
    if a.short_only:
        if rank == 0:
            (a.output / "DONE").write_text(
                "Short numerical preflight completed; inspect per-case acceptance. No optimizer updates.\n"
            )
        dist.barrier()
        dist.destroy_process_group()
        return
    if not a.long_only:
        for mode in ["full", "visible_only", "own_thinking"]:
            compare("short-" + mode + "-shape-control", fixture(tokenizer, mode), shape_control=True)
    # Deliberately synthetic long conditioning: all three history modes retain
    # their exact renderer semantics. Long prefix size is not a rollout claim.
    for mode in ["full", "visible_only", "own_thinking"]:
        compare("long-" + mode, fixture(tokenizer, mode, a.long_prefix_tokens))
    if a.long_only:
        if rank == 0:
            (a.output / "DONE").write_text("Long comparisons completed; inspect per-case acceptance. No updates.\n")
        dist.barrier()
        dist.destroy_process_group()
        return
    # Real generated calls: no cropping, padding substitute, or verdict edits.
    for mode in ["full", "visible_only", "own_thinking"]:
        deadline = time.monotonic() + 7200
        while True:
            try:
                (path,) = qualification_episodes(a.live, mode, 1)
                break
            except FileNotFoundError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out waiting for a {mode} episode")
                time.sleep(10)
        with gzip.open(path, "rt") as f:
            episode = read_saved_episode(f.read())
        assert episode.ok
        canonical_trace_fields(episode.traces[0])
        compare("generated-" + mode, episode.traces[0], live=True)
    if rank == 0:
        (a.output / "DONE").write_text(
            "All numerical comparisons completed; inspect per-case acceptance. No optimizer updates.\n"
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["snapshot", "output", "live"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--min-nodes", type=int, default=2)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--short-only", action="store_true")
    scope.add_argument("--long-only", action="store_true")
    p.add_argument("--long-prefix-tokens", type=int, default=130400)
    p.add_argument("--stable-packing", action="store_true", help="Validate the opt-in Qwen3.5 numerical fix")
    p.add_argument("--keep-unsharded", action="store_true", help="Validate reshard_after_forward=False execution")
    p.add_argument(
        "--attn",
        choices=["auto", "flash_attention_2", "flash_attention_3", "flash_attention_4"],
        default="flash_attention_2",
        help="FA2 is the matched baseline, FA4 the stable-packing candidate (SM90); "
        "auto exercises production selection (resolved kernel recorded in runtime.json and results)",
    )
    args = p.parse_args()
    if args.stable_packing and args.attn == "flash_attention_3":
        p.error("--stable-packing requires a deterministic backward: use flash_attention_2 or flash_attention_4")
    if not 0 < args.long_prefix_tokens <= 195800:
        p.error("--long-prefix-tokens must be in 1..195800 (196608-token trainer capacity with fixture headroom)")
    main(args)
