"""Test distinct-replica contributions and same-island recovery for a tiny Qwen3-MoE.

Run 'two' under two GPU ranks and 'four' under four, sequentially on one node.
Run 'check' on CPU against the same root. Each phase binds the recorded plan.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from torch.distributed.tensor import DTensor

from internal.elastic_run.fixed_export import _equal_state, _read_full_dcp
from prime_rl.trainer.model import setup_model
from prime_rl.trainer.optim import setup_optimizer
from prime_rl.trainer.parallel_dims import get_parallel_dims
from prime_rl.trainer.runs import Progress
from prime_rl.trainer.scheduler import setup_scheduler
from prime_rl.trainer.utils import setup_torch_distributed
from prime_rl.utils.elastic_execution.storage import atomic_json, read_json, sha256_file
from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle
from prime_rl.utils.logger import setup_logger
from tests.integration.elastic_moe_checkpoint_probe import checkpoint_ref, config, cut, expert_names


def model_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if isinstance(tensor, DTensor):
            tensor = tensor.full_tensor()
        tensor = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.view(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def observe(root, name, local):
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, {"rank": dist.get_rank(), **local})
    if dist.get_rank() == 0:
        atomic_json(root / "observations" / f"{name}.json", {"observations": reports}, immutable=True)
        print(json.dumps({"event": name, "observations": reports}), flush=True)


def update(model, optimizer, scheduler, lifecycle, progress, batch_path, assignments, included_rows):
    batch = read_json(batch_path)
    rank_rows = assignments[dist.get_rank()]
    objective_rows = []
    # FSDP averages over ranks. Scale each equal-length row by world_size /
    # intended_rows and keep the denominator fixed in the dropped-replica control.
    row_weight = dist.get_world_size() / included_rows
    for index in rank_rows:
        ids = torch.tensor([batch["rows"][index]], device="cuda")
        result = model(
            input_ids=ids,
            labels=ids.roll(-1, 1),
            position_ids=torch.arange(ids.shape[1], device="cuda").unsqueeze(0),
            temperature=torch.ones_like(ids, dtype=torch.float32),
        )
        loss = -result["logprobs"][:, :-1].mean()
        assert loss.isfinite()
        (loss * row_weight).backward()
        objective_rows.append({"row": index, "loss": loss.item()})
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()
    progress.step = batch["step"]
    progress.total_tokens += included_rows * len(batch["rows"][0])
    progress.total_samples += included_rows
    dist.barrier()
    lifecycle.mark_completed(
        progress.step,
        {"step": progress.step, "path": str(batch_path), "sha256": sha256_file(batch_path)},
    )
    return {"rows": objective_rows, "row_weight": row_weight, "intended_rows": included_rows}


def train_case(root, plan, case, *, restore=False):
    geometry, variant = case.split("/")
    experiment = root / case
    gen = int(restore)
    rank, world = dist.get_rank(), dist.get_world_size()
    wide = geometry == "wide"
    cfg = config(root, 1 if wide else world // 2)
    cfg.model.name = plan["model"]
    dims = get_parallel_dims(cfg.model)
    assert dims.ep == 2 and dims.dp_shard == (4 if wide else 2)
    model = setup_model(cfg.model, dims, loading_from_checkpoint_later=restore)
    optimizer = setup_optimizer(cfg.optim, list(model.named_parameters()), dims)
    scheduler = setup_scheduler(optimizer, cfg.scheduler, cfg.max_steps, cfg.optim.lr)
    progress = Progress()
    lifecycle = TrainerLifecycle(
        TrainerContext(
            dict(
                schema_version=1,
                run_uid=f"replica-audit-{geometry}",
                attempt_uid="replica-audit",
                term=1,
                generation=gen,
                slot_uid="audit-slot",
                pod_uid="audit-pod",
                incarnation=f"process-{rank}",
                role="trainer",
                control_dir=str(experiment / "control"),
                canonical_dir=str(root / "canonical"),
                scratch_dir=str(experiment / "scratch"),
                checkpoint_dir=str(experiment / "checkpoints"),
                orchestrator_config=str(experiment / "unused.json"),
                restored_step=gen,
                seed=127,
                deadline=time.time() + 600,
                resume_checkpoint=str(cut(root / geometry / "control", 0, "original")) if restore else None,
            )
        ),
        rank=rank,
        world_size=world,
    )
    if restore:
        lifecycle.restore(model, optimizer, scheduler, progress)
        assert progress.step == 2 and lifecycle.completed_step == 1
    else:
        assignments = plan["rank_assignments"]["wide_each_step" if wide else "narrow_control_step_1"]
        evidence = update(
            model, optimizer, scheduler, lifecycle, progress, root / "canonical/step_1.json", assignments, world
        )
        observe(experiment, "step-1", evidence)
        lifecycle.save_full(model, optimizer, scheduler, progress, "original")

    observe(experiment, "before-step-2", {"model_digest": model_digest(get_model_state_dict(model))})
    if restore and variant == "restored":
        lifecycle.save_full(model, optimizer, scheduler, progress, "reloaded")
    assignments = plan["rank_assignments"]["wide_each_step" if wide else f"narrow_{variant}_step_2"]
    evidence = update(
        model, optimizer, scheduler, lifecycle, progress, root / "canonical/step_2.json", assignments, included_rows=4
    )
    observe(experiment, "step-2", evidence)
    lifecycle.save_full(model, optimizer, scheduler, progress, "next")


def train(root, phase, plan):
    setup_torch_distributed()
    try:
        assert dist.get_world_size() == (2 if phase == "two" else 4)
        if dist.get_rank() == 0 and phase == "two":
            for step in plan["steps"]:
                rows = [
                    [(slope * i + bias) % 127 for i in range(plan["sequence_length"])]
                    for slope, bias in plan["rows"][str(step)]
                ]
                assert len({tuple(row) for row in rows}) == 4
                atomic_json(root / f"canonical/step_{step}.json", {"step": step, "rows": rows}, immutable=True)
        dist.barrier()
        if phase == "two":
            train_case(root, plan, "narrow/control")
            train_case(root, plan, "narrow/dropped", restore=True)
        else:
            train_case(root, plan, "narrow/restored", restore=True)
            train_case(root, plan, "wide/control")
            train_case(root, plan, "wide/restored", restore=True)
    finally:
        dist.destroy_process_group()


def read_state(root, generation, operation):
    ref, _ = checkpoint_ref(root, generation, operation)
    return _read_full_dcp(Path(ref["path"]) / "dcp", 1 << 30)[0]


def normalized_errors(before, reference, candidate):
    expert_keys = expert_names(before)
    assert expert_keys

    def slot(state, key, name, field):
        if field == "weight":
            return state["model"][name].double()
        return state["optimizers"]["0"]["state"][key][field].double()

    metrics = {}
    for field in ("weight", "exp_avg", "exp_avg_sq"):
        squared_reference = squared_error = 0.0
        for key, name in expert_keys.items():
            start, expected, actual = (slot(state, key, name, field) for state in (before, reference, candidate))
            delta = expected - start
            assert torch.isfinite(delta).all() and torch.isfinite(actual).all(), (name, field)
            assert (delta != 0).flatten(1).any(dim=1).all(), (name, field)
            squared_reference += delta.square().sum().item()
            squared_error += (actual - expected).square().sum().item()
        assert squared_reference > 0
        metrics[field] = {
            "relative_l2": math.sqrt(squared_error / squared_reference),
            "reference_delta_l2": math.sqrt(squared_reference),
        }
    return metrics


def read_observations(case, event):
    return read_json(case / "observations" / f"{event}.json")["observations"]


def check_geometry(root, geometry, plan):
    wide = geometry == "wide"
    reference, restored = (root / geometry / phase for phase in ("control", "restored"))
    before = read_state(reference, 0, "original")
    expected = read_state(reference, 0, "next")
    actual = read_state(restored, 1, "next")

    _equal_state(before, read_state(restored, 1, "reloaded"))
    canonical_digest = model_digest(before["model"])
    for case, ranks in ((reference, 4 if wide else 2), (restored, 4)):
        reports = read_observations(case, "before-step-2")
        assert reports == [{"rank": rank, "model_digest": canonical_digest} for rank in range(ranks)], case

    def losses(case, variant):
        reports = read_observations(case, "step-2")
        assignments = plan["rank_assignments"]["wide_each_step" if wide else f"narrow_{variant}_step_2"]
        assert [report["rank"] for report in reports] == list(range(len(assignments)))
        assert [[item["row"] for item in report["rows"]] for report in reports] == assignments
        assert all(report["row_weight"] == len(assignments) / 4 and report["intended_rows"] == 4 for report in reports)
        return {item["row"]: item["loss"] for report in reports for item in report["rows"]}

    reference_losses = losses(reference, "control")
    restored_losses = losses(restored, "restored")
    assert set(reference_losses) == set(restored_losses) == set(range(4))
    row_loss_diff = max(abs(reference_losses[row] - restored_losses[row]) for row in reference_losses)

    for label in ("progress", "scheduler", "optimizer_codec"):
        _equal_state(expected[label], actual[label])
    expected_opt, actual_opt = (state["optimizers"]["0"] for state in (expected, actual))
    _equal_state(expected_opt["param_groups"], actual_opt["param_groups"])
    for key, slots in before["optimizers"]["0"]["state"].items():
        assert (
            actual_opt["state"][key]["step"].item()
            == expected_opt["state"][key]["step"].item()
            == slots["step"].item() + 1
        )

    metrics = normalized_errors(before, expected, actual)
    gates = plan["numerical_gates"]
    report = {
        "geometry": geometry,
        "row_loss_max_abs_difference": row_loss_diff,
        "rank_model_digest": canonical_digest,
        "immediate_full_state_equal": True,
        "update_errors": metrics,
    }
    if wide:
        print(json.dumps(report), flush=True)
        assert row_loss_diff <= gates["row_loss_max_abs_difference"]
        _equal_state(expected, actual, path="wide_next_update")
    else:
        drop = root / geometry / "dropped"
        dropped = read_state(drop, 1, "next")
        assert losses(drop, "dropped").keys() == {0, 1}
        assert read_observations(drop, "before-step-2") == [
            {"rank": rank, "model_digest": canonical_digest} for rank in range(2)
        ]
        negative = normalized_errors(before, expected, dropped)
        report["dropped_replica_errors"] = negative
        print(json.dumps(report), flush=True)
        assert row_loss_diff <= gates["row_loss_max_abs_difference"]
        for field, limit in gates["resume_max_relative_l2"].items():
            assert metrics[field]["relative_l2"] <= limit, (field, metrics[field], limit)
            assert negative[field]["relative_l2"] > gates["negative_min_relative_l2_each"], (field, negative[field])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("two", "four", "check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    setup_logger("warning")
    root = args.root.resolve()
    plan = read_json(root / "preregistered.json")
    print(
        json.dumps({"phase": args.phase, "preregistered_sha256": sha256_file(root / "preregistered.json")}), flush=True
    )
    if args.phase == "check":
        torch.set_num_threads(1)
        for geometry in ("narrow", "wide"):
            check_geometry(root, geometry, plan)
    else:
        train(root, args.phase, plan)


if __name__ == "__main__":
    main()
