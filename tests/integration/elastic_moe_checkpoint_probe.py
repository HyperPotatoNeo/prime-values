"""Qualify the EP2 full-model checkpoint across a change in data-parallel replication.

Use an empty shared directory. Run 'save' under two GPU ranks and 'restore' under
four GPU ranks, then 'check' with CUDA hidden. Both train a small Qwen3-MoE with
AdamW. 'check' compares the resumed update with the same examples under two
ranks and exports the managed cut to a sibling directory for ordinary CPU resume.
Run 'wide-save' on four GPU ranks and 'wide-check' on CPU with a separate empty
directory to exercise FSDP sharding inside a single four-rank island with EP2.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch.distributed.checkpoint import FileSystemReader
from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM

from internal.elastic_run.assets import materialize_model
from internal.elastic_run.fixed_export import OrdinaryConsumer, _equal_state, _read_full_dcp, consume_trainer_checkpoint
from internal.elastic_run.planner import semantic_fingerprint
from internal.elastic_run.profile import EXECUTION_LEAVES, asset_bindings
from internal.elastic_run.recovery import _dcp, _ref, certify_bundle, export_fixed
from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.orchestrator.ckpt import CheckpointManager as OrchCheckpointManager
from prime_rl.orchestrator.types import Progress as OrchProgress
from prime_rl.trainer.model import setup_model
from prime_rl.trainer.models import PreTrainedModelPrimeRL
from prime_rl.trainer.optim import setup_optimizer
from prime_rl.trainer.parallel_dims import get_parallel_dims
from prime_rl.trainer.runs import Progress
from prime_rl.trainer.scheduler import setup_scheduler
from prime_rl.trainer.serving_weights import checkpoint_state_dict
from prime_rl.trainer.utils import setup_torch_distributed
from prime_rl.trainer.weights import gather_weights_on_master, save_state_dict
from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, read_json, sha256_file
from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle
from prime_rl.utils.logger import setup_logger


def config(root, replicas):
    return TrainerConfig(
        output_dir=root,
        max_steps=3,
        optim=dict(type="adamw", lr=0.003),
        model=dict(
            name=str(root / "model"),
            impl="custom",
            attn="flash_attention_2",
            ep=2,
            dp_replicate=replicas,
            optim_cpu_offload=False,
            ac=None,
            ac_offloading=None,
            compile=None,
        ),
        ckpt=dict(interval=None),
    )


def cut(root, generation, operation):
    return root / "checkpoints" / f"generation_{generation}" / operation


def train(root, phase):
    setup_torch_distributed()
    rank = dist.get_rank()
    world = dist.get_world_size()
    wide = phase == "wide-save"
    assert world == (2 if phase == "save" else 4)
    if phase != "restore" and rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(127)
        tiny = Qwen3MoeConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=256,
            tie_word_embeddings=False,
            sliding_window=None,
            pad_token_id=0,
        )
        Qwen3MoeForCausalLM(tiny).save_pretrained(root / "model")
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                WordLevel({"<unk>": 0, **{str(i): i for i in range(1, 128)}}, unk_token="<unk>")
            ),
            unk_token="<unk>",
        )
        tokenizer.save_pretrained(root / "model")
        for step in (1, 2):
            batch_path = root / "canonical" / f"step_{step}" / "examples.json"
            batch_path.parent.mkdir(parents=True)
            batch_path.write_text(json.dumps([[(i + 13 * row + step) % 127 for i in range(64)] for row in (0, 1)]))
    dist.barrier()
    cfg = config(root, 1 if wide else world // 2)
    dims = get_parallel_dims(cfg.model)
    assert dims.ep == 2 and dims.dp_shard == (4 if wide else 2)
    model = setup_model(cfg.model, dims, loading_from_checkpoint_later=phase == "restore")
    opt = setup_optimizer(cfg.optim, list(model.named_parameters()), dims)
    sched = setup_scheduler(opt, cfg.scheduler, cfg.max_steps, cfg.optim.lr)
    cursor = Progress(step=0)
    generation = int(phase == "restore")
    lifecycle = TrainerLifecycle(
        TrainerContext(
            dict(
                schema_version=1,
                run_uid="moe-ep2-probe",
                attempt_uid="probe-attempt",
                term=1,
                generation=generation,
                slot_uid="probe-slot",
                pod_uid="probe-pod",
                incarnation=f"process-{rank}",
                role="trainer",
                control_dir=str(root / "control"),
                canonical_dir=str(root / "canonical"),
                scratch_dir=str(root / f"scratch-{generation}"),
                checkpoint_dir=str(root / "checkpoints"),
                orchestrator_config=str(root / "unused.json"),
                restored_step=generation,
                seed=127,
                deadline=time.time() + 600,
                resume_checkpoint=str(cut(root, 0, "original")) if generation else None,
            )
        ),
        rank=rank,
        world_size=world,
    )
    if phase == "restore":
        lifecycle.restore(model, opt, sched, cursor)
        assert cursor.step == 2 and lifecycle.completed_step == 1
        lifecycle.save_full(model, opt, sched, cursor, "restored")
    for step in range(lifecycle.completed_step + 1, 2 if wide else 3):
        # Duplicate the same two source-rank rows on the added replica.
        batch_path = root / "canonical" / f"step_{step}" / "examples.json"
        examples = json.loads(batch_path.read_text())
        ids = torch.tensor([examples[rank % 2]], device="cuda")
        output = model(
            input_ids=ids,
            labels=ids.roll(-1, 1),
            position_ids=torch.arange(64, device="cuda").unsqueeze(0),
            temperature=torch.ones_like(ids, dtype=torch.float32),
        )
        loss = -output["logprobs"][:, :-1].mean()
        assert loss.isfinite()
        loss.backward()
        opt.step()
        opt.zero_grad()
        sched.step()
        cursor.step = step
        cursor.total_tokens += 128
        cursor.total_samples += 2
        dist.barrier()
        lifecycle.mark_completed(step, {"step": step, "path": str(batch_path), "sha256": sha256_file(batch_path)})
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        phase=phase,
                        step=step,
                        loss=loss.item(),
                        ranks=world,
                        ep=dims.ep,
                        replicas=dims.dp_replicate,
                        shard=dims.dp_shard,
                        ac=cfg.model.ac is not None,
                        lr=cfg.optim.lr,
                    )
                ),
                flush=True,
            )
        if step == 1:
            state = gather_weights_on_master(model, is_master=rank == 0, for_serving=True)
            if rank == 0:
                prime = isinstance(model, PreTrainedModelPrimeRL) and model.is_prime_state_dict(state)
                state = checkpoint_state_dict(model, state, prime)
                path = root / "policy" / "step_1"
                path.mkdir(parents=True)
                save_state_dict(state, path, "safetensors", False)
                lifecycle.publish_artifact(path, step=step, kind="full", base_model=str(root / "model"))
            dist.barrier()
        target = "original" if step == 1 else f"{phase}-next"
        lifecycle.save_full(model, opt, sched, cursor, target)
    dist.destroy_process_group()


def checkpoint_ref(root, generation, operation):
    ref = read_json(root / "control" / "trainer" / f"generation_{generation}" / f"checkpoint_{operation}.json")
    assert Path(ref["path"]) == cut(root, generation, operation)
    manifest = _ref(ref)
    path, _ = _dcp(Path(ref["path"]), manifest)
    assert path == Path(ref["path"]) / "dcp"
    return ref, manifest


def expert_names(state):
    parameters = json.loads(state["optimizer_codec"])["optimizers"][0]["parameters"]
    return {
        key: next(name for name in value["canonical_names"] if ".experts." in name)
        for key, value in parameters.items()
        if any(".experts." in name for name in value["canonical_names"])
    }


def compare_updates(original, control, resumed):
    # Inputs are duplicated across data replicas on the same hardware. Require the
    # observed exact result for this fixture, including tiny Adam second moments.
    _equal_state(control, resumed, path="resumed_update")
    before, continued, reloaded = (cut["optimizers"]["0"] for cut in (original, control, resumed))
    assert all(torch.isfinite(tensor).all() for tensor in resumed["model"].values())
    experts = expert_names(original)
    assert experts
    for key, name in experts.items():
        for field, old, new in (
            ("weight", original["model"][name], resumed["model"][name]),
            ("exp_avg", before["state"][key]["exp_avg"], reloaded["state"][key]["exp_avg"]),
            ("exp_avg_sq", before["state"][key]["exp_avg_sq"], reloaded["state"][key]["exp_avg_sq"]),
        ):
            # Dimension zero indexes experts. Every routed expert must actually change.
            assert torch.isfinite(new).all() and (old != new).flatten(1).any(dim=1).all(), (name, field)
    for key, slots in before["state"].items():
        assert reloaded["state"][key]["step"].item() == slots["step"].item() + 1, key
    return {
        "updated_expert_tensors_and_moments": len(experts),
        "next_model_max_abs_diff": max(
            (tensor - resumed["model"][name]).abs().max().item() for name, tensor in control["model"].items()
        ),
        "next_expert_moment_max_abs_diff": {
            field: max(
                (continued["state"][key][field] - reloaded["state"][key][field]).abs().max().item() for key in experts
            )
            for field in ("exp_avg", "exp_avg_sq")
        },
    }


def fixed_export(root, trainer_ref, trainer_manifest, cfg):
    step = trainer_manifest["step"]
    model = str(root / "model")
    config = RLConfig.model_validate(
        {
            "output_dir": str(root),
            "max_steps": cfg.max_steps,
            "tokenizer": {"name": model},
            "trainer": cfg.model_dump(mode="json"),
            "deployment": {"type": "single_node", "num_train_gpus": 2, "num_infer_gpus": 0},
            "orchestrator": {
                "model": {"name": model},
                "renderer": {"name": "default"},
                "output_dir": str(root / "run_default"),
                "batch_size": 2,
                "group_size": 2,
                "ckpt": {"interval": None},
                "algo": {"type": "grpo", "baseline": {"type": "mean"}},
                "train": {"env": []},
            },
            "inference": None,
        }
    )
    request = config.model_dump(mode="json")
    identity = {key: trainer_manifest["identity"][key] for key in ("run_uid", "attempt_uid", "term", "generation")}
    orch = OrchCheckpointManager(root / "run_default", config.orchestrator.ckpt)
    orch.save(OrchProgress(step=step + 1, total_tokens=128, total_samples=2), step, algorithm_states={})
    orch_path = orch.get_ckpt_path(step)
    orch_manifest = orch_path / "manifest.json"
    atomic_json(
        orch_manifest,
        artifact_manifest(
            orch_path, ["progress.pt"], identity={**identity, "step": step, "shipped_step": step, "next_step": step + 1}
        ),
        immutable=True,
    )
    site = {
        "python": sys.executable,
        "source_root": str(Path(__file__).resolve().parents[2]),
        "model_paths": {model: model},
        "trusted_read_roots": [str(root.parent)],
        "limits": {"storage_reserve_bytes": 0},
    }
    asset = materialize_model(model, logical_root=root / "pinned", site=site, identity=identity)
    site.update(
        model_artifacts={model: asset},
        model_paths={model: asset["path"]},
        model_identities={model: asset["content_sha256"]},
    )
    certificate = certify_bundle(
        root,
        trainer_ref=trainer_ref,
        orchestrator_ref={
            "path": str(orch_path),
            "manifest_path": str(orch_manifest),
            "sha256": sha256_file(orch_manifest),
        },
        policy_ref=trainer_manifest["publication"],
        science_fingerprint=semantic_fingerprint(request, EXECUTION_LEAVES),
        request=request,
        value_selection={"mode": "fresh"},
        branch_id=identity["attempt_uid"],
        expected_inventory=trainer_manifest["inventory"],
        execution_leaves=EXECUTION_LEAVES,
        asset_bindings=asset_bindings(request, site),
    )

    # The probe runs after both torchrun phases exit. It supplies orchestrator and
    # closure fixtures alongside a real trainer checkpoint and policy publication.
    def closed(run, attempt):
        assert (run, attempt) == (identity["run_uid"], identity["attempt_uid"])
        return {
            "schema_version": 1,
            "run_uid": run,
            "attempt_uid": attempt,
            "outcome": {"status": "RUN_COMPLETE"},
            "cleanup": {
                "status": "RELEASED",
                "proof": dict.fromkeys(
                    (
                        "all_creators_fenced",
                        "all_intents_settled",
                        "no_live_processes",
                        "no_reservations",
                        "no_unresolved_resources",
                    ),
                    True,
                ),
            },
        }

    destination = root.with_name(f"{root.name}-ordinary")
    result = export_fixed(
        {"path": certificate["path"], "sha256": certificate["sha256"]},
        destination,
        request,
        OrdinaryConsumer(destination, site=site, max_state_bytes=1 << 30, timeout_seconds=120),
        source_proof_resolver=closed,
    )
    assert result["disposition"] == "CHECKPOINT_RESUME_READY"
    report = result["consumer_validation"]
    assert report["validated"] and report["full_state_verified"] and report["optimizer_updates"] == 0
    assert report["trainer"]["step"] == step and report["orchestrator"]["step"] == step + 1
    assert read_json(result["request_path"])["trainer"]["model"]["ep"] == 2
    _equal_state(
        _read_full_dcp(Path(trainer_ref["path"]) / "dcp", 1 << 30)[0],
        _read_full_dcp(destination / "checkpoints" / f"step_{step}" / "trainer", 1 << 30)[0],
    )
    return result["disposition"]


def check(root, *, wide):
    cfg = config(root, 1)
    ref, manifest = checkpoint_ref(root, 0, "original")
    assert manifest["optimizer_state_empty"] == [False] and manifest["publication"]["step"] == 1
    path = Path(ref["path"]) / "dcp"
    receipt = consume_trainer_checkpoint(
        path,
        cfg,
        max_state_bytes=1 << 30,
        expected_step=1,
        expected_inventory=[],
        native_checkpoint=ref,
    )

    def read(generation, name):
        reference, _ = checkpoint_ref(root, generation, name)
        return _read_full_dcp(Path(reference["path"]) / "dcp", 1 << 30)[0]

    original = read(0, "original")
    experts = expert_names(original)
    assert experts
    metadata = FileSystemReader(path).read_metadata()
    tensor_chunks = {
        tuple(parts): len(metadata.state_dict_metadata[key].chunks)
        for key, parts in metadata.planner_data.items()
        if hasattr(metadata.state_dict_metadata[key], "chunks")
    }
    expected_chunks = 4 if wide else 2
    for key, name in experts.items():
        assert tensor_chunks["app", "model", name] == expected_chunks, name
        slots = original["optimizers"]["0"]["state"][key]
        assert slots["step"].item() == 1
        for field in ("exp_avg", "exp_avg_sq"):
            assert tensor_chunks["app", "optimizers", "0", "state", key, field] == expected_chunks, (name, field)
            assert slots[field].shape == original["model"][name].shape
            assert slots[field].isfinite().all() and slots[field].count_nonzero() > 0

    result = dict(
        cpu_receipt=receipt, expert_tensors=len(experts), expert_chunks_per_tensor=expected_chunks, wide_island=wide
    )
    if not wide:
        _equal_state(original, read(1, "restored"))
        control, resumed = read(0, "save-next"), read(1, "restore-next")
        metrics = compare_updates(original, control, resumed)
        result.update(
            exact_restored_state=True,
            next_step=control["progress"],
            fixed_export=fixed_export(root, ref, manifest, cfg),
            **metrics,
        )
    print(
        json.dumps(result),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("save", "restore", "check", "wide-save", "wide-check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    setup_logger("warning")
    root = args.root.resolve()
    if args.phase in {"check", "wide-check"}:
        with tempfile.TemporaryDirectory(prefix="ep2-probe-") as directory:
            dist.init_process_group("gloo", init_method=(Path(directory) / "store").as_uri(), rank=0, world_size=1)
            try:
                check(root, wide=args.phase == "wide-check")
            finally:
                dist.destroy_process_group()
    else:
        train(root, args.phase)
