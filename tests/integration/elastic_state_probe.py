"""GPU-only 4→8-rank DCP/packing probe; does not launch cluster resources.

Run save with four ranks (one shard4 island), restore with eight (two islands),
then compare the saved CPU results. Both use the same encoded heterogeneous batch
and the production packer/loss/normalization/AppState/EMA implementations. The tiny
model exercises generic state mechanics, not the restricted Qwen4B EMA-loss path
or end-to-end serving; those remain separate real-training acceptance cases.

``--intent planned`` (default) restores the way a reshape does: a later generation
loading the elastic-certified checkpoint natively. ``--intent recovery`` restores
the way a recovery branch starts: a later generation with an explicit CONTINUATION
intent and the ordinary cold loader, every one-time manual flag off (the context
roles.py builds). Both compare the next update against the saving run; give each
intent its own --output (one save per output directory).
"""

import argparse
import json
import os
import time
from pathlib import Path

import msgspec
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from prime_rl.configs.trainer import DefaultLossConfig
from prime_rl.trainer.batch import prepare_batch
from prime_rl.trainer.ckpt import AppState
from prime_rl.trainer.rl.ema import EMAReference
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn
from prime_rl.trainer.rl.normalization import global_loss_scales
from prime_rl.trainer.runs import Progress
from prime_rl.trainer.utils import TensorSummaries, setup_torch_distributed
from prime_rl.trainer.world import get_world
from prime_rl.transport.types import TrainingBatch, TrainingSample
from prime_rl.utils.elastic_execution.storage import atomic_json
from prime_rl.utils.elastic_execution.trainer import ONE_TIME_RESTORE_FLAGS, TrainerContext, TrainerLifecycle


def canonical_batch():
    return TrainingBatch(
        step=1,
        examples=[
            TrainingSample(
                [1, 2, 3, 4, 5],
                [False, True, True, False, True],
                [-2.0] * 5,
                [1.0] * 5,
                "alpha",
                ref_logprobs=[-2.1] * 5,
                advantages=[0, 1, -1, 0, 0.5],
                rl_weights=[0, 1, 0, 0, 0.5],
                ce_weights=[0, 0, 1, 0, 0],
                ref_kl_weights=[0] * 5,
            ),
            TrainingSample(
                [2, 3, 4, 5, 6],
                [False, True, True, True, False],
                [-2.2] * 5,
                [1.0] * 5,
                "alpha",
                ref_logprobs=[-1.8] * 5,
                advantages=[0, -0.5, 0.75, 0, 0],
                rl_weights=[0, 0, 1, 0, 0],
                ce_weights=[0, 1, 0, 0, 0],
                ref_kl_weights=[0, 0, 0, 1, 0],
            ),
            TrainingSample(
                [3, 4, 5, 6, 7],
                [False, True, False, True, True],
                [-1.9] * 5,
                [1.0] * 5,
                "beta",
                ref_logprobs=[-2.3] * 5,
                advantages=[0, 0.25, 0, -1, 0],
                rl_weights=[0, 1, 0, 0, 0],
                ce_weights=[0, 0, 0, 1, 0],
                ref_kl_weights=[0, 0, 0, 0, 1],
            ),
        ],
    )


class AdaptiveState:
    def __init__(self):
        self.updates = 0
        self.coefficient = 0.25

    def state_dict(self):
        return {"updates": self.updates, "coefficient": self.coefficient}

    def load_state_dict(self, state):
        self.updates, self.coefficient = state["updates"], state["coefficient"]


def cpu(value):
    if isinstance(value, DTensor):
        return value.to("cuda").full_tensor().detach().cpu().clone()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu(item) for item in value)
    return value


def setup(args):
    world = get_world()
    if world.world_size not in (4, 8):
        raise ValueError("This probe validates only shard4 with DP replication1/2")
    setup_torch_distributed()
    torch.manual_seed(13)
    mesh = init_device_mesh("cuda", (world.world_size // 4, 4), mesh_dim_names=("dp_replicate", "dp_shard"))
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 8)).cuda().float()
    reference = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 8)).cuda().float()
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model, mesh=mesh, mp_policy=policy)
    fully_shard(reference, mesh=mesh, mp_policy=policy)
    ema = EMAReference(reference, model, 0.8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    generation = 0 if args.phase == "save" else 1 if args.intent == "planned" else 2
    recovery = (
        {
            "restore_intent": "CONTINUATION",
            "cold_resume_restore": {
                "schema_version": 1,
                "checkpoint_config": dict.fromkeys(ONE_TIME_RESTORE_FLAGS, False),
            },
        }
        if generation == 2
        else {}
    )
    context = TrainerContext(
        {
            "schema_version": 1,
            "run_uid": "state-probe",
            "attempt_uid": "probe-attempt",
            "term": 1,
            "generation": generation,
            "slot_uid": f"node-{world.rank // world.local_world_size}",
            "pod_uid": f"pod-{world.rank // world.local_world_size}",
            "incarnation": f"process-{world.rank}",
            "role": "trainer",
            "control_dir": str(args.output / "control"),
            "canonical_dir": str(args.output / "canonical"),
            "scratch_dir": str(args.output / f"scratch-{generation}"),
            "checkpoint_dir": str(args.output / "checkpoints"),
            "orchestrator_config": str(args.output / "unused.json"),
            "restored_step": 0 if generation == 0 else 3,
            "seed": 42,
            "deadline": time.time() + 1800,
            **({"resume_checkpoint": str(args.output / "checkpoints/generation_0/probe")} if generation else {}),
            **recovery,
        }
    )
    lifecycle = TrainerLifecycle(context, rank=world.rank, world_size=world.world_size)
    adaptive = AdaptiveState()
    lifecycle.registry.register("ema_reference", ema)
    lifecycle.registry.register_callable("adaptive", adaptive)
    return model, optimizer, scheduler, ema, adaptive, lifecycle


def update(model, optimizer, scheduler, ema, adaptive, progress, batch):
    world = get_world()
    grid = prepare_batch(
        batch.examples,
        seq_len=8,
        pad_to_multiple_of=1,
        num_train_workers=world.world_size,
        idxs=[0, 0, 0],
        num_loras=1,
        bin_cost=lambda lengths: sum(lengths),
    )
    local = grid[world.rank]
    tensor = lambda values, dtype=torch.float32: torch.tensor(values, dtype=dtype, device="cuda")
    optional_tensor = lambda values: None if values is None else tensor(values)
    normalization = [
        {
            "loss_mask": tensor(m.loss_mask, torch.bool),
            "rl_weights": optional_tensor(m.rl_weights),
            "ce_weights": optional_tensor(m.ce_weights),
            "ref_kl_weights": optional_tensor(m.ref_kl_weights),
        }
        for m in local
    ]
    scales = global_loss_scales(normalization, device="cuda")
    assert scales == (4, 3, 2), scales
    objective = torch.zeros((), device="cuda", dtype=torch.float64)
    populations = TensorSummaries()
    for m, masks in zip(local, normalization, strict=True):
        ids = tensor(m.input_ids, torch.long)
        logits = model(F.one_hot(ids, 8).float()).float()
        logprobs = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        loss, _ = compute_loss(
            trainer_logprobs=[logprobs],
            inference_logprobs=[tensor(m.inference_logprobs)],
            ref_logprobs=[optional_tensor(m.ref_logprobs)],
            advantages=[tensor(m.advantages)],
            loss_mask=[masks["loss_mask"]],
            rl_weights=[masks["rl_weights"]],
            ce_weights=[masks["ce_weights"]],
            ref_kl_weights=[masks["ref_kl_weights"]],
            rl_loss_fn=setup_rl_loss_fn(DefaultLossConfig()),
            rl_scale=scales[0],
            ce_scale=scales[1],
            ref_kl_scale=scales[2],
        )
        loss.backward()
        objective += loss.detach().double()
        for env in ("alpha", "beta"):
            populations.add(
                env, torch.ones_like(logprobs), masks["loss_mask"] & tensor([n == env for n in m.env_names], torch.bool)
            )
    for parameter in model.parameters():
        parameter.grad.mul_(world.world_size)
    gradients = {name: cpu(parameter.grad) for name, parameter in model.named_parameters()}
    dist.all_reduce(objective)
    population_metrics = populations.compute_stats()
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()
    adaptive.updates += 1
    adaptive.coefficient += 0.125
    ema.update(model, progress.step)
    progress.total_tokens += sum(scales)
    progress.total_samples += 3
    return {
        "objective": cpu(objective),
        "gradients": gradients,
        "populations": population_metrics,
        "state": cpu(
            AppState(model, [optimizer], scheduler, progress, {"ema_reference": ema, "adaptive": adaptive}).state_dict()
        ),
    }


def compare(actual, expected, *, rtol, atol, path="root"):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, msg=lambda message: f"{path}\n{message}")
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            compare(actual[key], expected[key], rtol=rtol, atol=atol, path=f"{path}/{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, rtol=rtol, atol=atol, path=f"{path}/{index}")
    else:
        assert actual == expected, (path, actual, expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("save", "restore", "compare"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rtol", type=float, default=0)
    parser.add_argument("--atol", type=float, default=0)
    parser.add_argument("--intent", choices=("planned", "recovery"), default="planned")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.phase != "restore" and args.intent != "planned":
        raise ValueError("--intent selects only how the restore phase loads the saved checkpoint")
    if args.phase == "compare":
        compare(
            torch.load(args.output / "restore.pt", weights_only=False),
            torch.load(args.output / "save.pt", weights_only=False),
            rtol=args.rtol,
            atol=args.atol,
        )
        print(json.dumps({"result": "passed", "rtol": args.rtol, "atol": args.atol}))
        return
    model, optimizer, scheduler, ema, adaptive, lifecycle = setup(args)
    world = get_world()
    payload_path = args.output / "batch.bin"
    if world.is_master:
        if args.phase == "save":
            args.output.mkdir(parents=True, exist_ok=True)
            payload_path.write_bytes(msgspec.msgpack.encode(canonical_batch()))
        (args.output / "rank-observations" / args.phase).mkdir(parents=True, exist_ok=True)
    dist.barrier()
    batch = msgspec.msgpack.decode(payload_path.read_bytes(), type=TrainingBatch)
    progress = Progress()
    if args.phase == "save":
        for step in (1, 2, 3):
            progress.step = step
            update(model, optimizer, scheduler, ema, adaptive, progress, batch)
        lifecycle.completed_step = 3
        lifecycle.completed_batch = {"step": 3, "fixture": str(payload_path)}
        lifecycle.save_full(model, optimizer, scheduler, progress, "probe")
    else:
        lifecycle.restore(model, optimizer, scheduler, progress)
        assert (ema.updates, ema.last_publication, adaptive.updates, adaptive.coefficient) == (3, 3, 3, 0.625)
    progress.step = 4
    result = update(model, optimizer, scheduler, ema, adaptive, progress, batch)
    assert (ema.updates, ema.last_publication, adaptive.updates) == (4, 4, 4)
    if world.is_master:
        torch.save(result, args.output / f"{args.phase}.pt")
    atomic_json(
        args.output / "rank-observations" / args.phase / f"rank_{dist.get_rank()}.json",
        {
            "schema_version": 1,
            "phase": args.phase,
            "rank": dist.get_rank(),
            "world_size": dist.get_world_size(),
            "local_rank": world.local_rank,
            "local_world_size": int(os.environ["LOCAL_WORLD_SIZE"]),
            "pod_uid": os.environ.get("POD_UID"),
            "node_name": os.environ.get("NODE_NAME"),
            "cuda_device": torch.cuda.current_device(),
        },
        immutable=True,
    )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
