"""Actual tiny normal-encoding CPU restore/export probe; no training forward/update.

Run from the component in the pinned Linux training runtime:

    uv run --locked python -m tests.integration.fixed_export_probe --output /path/to/new/probe
Synthetic nonzero fixture state tests consumption; this is not a training-quality
or GPU serving/numerical experiment.

--declared-attention names the attention kernel the requests carry (a real GPU run
names a flash kernel). The fixture state is always written with the CPU kernel: the
kernel owns no state, so the saved bytes are what such a run would have saved.
--moe uses a four-expert CPU fixture with an EP2 training request to exercise
full, adapter, and independent value exports. The source weights are unsharded.
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--declared-attention", default="sdpa")
    parser.add_argument("--moe", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import torch.distributed as dist
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    import prime_rl._compat  # noqa: F401
    from internal.elastic_run.assets import materialize_model
    from internal.elastic_run.fixed_export import (
        OrdinaryConsumer,
        consume_trainer_checkpoint,
        estimate_export_state,
    )
    from internal.elastic_run.planner import semantic_fingerprint
    from internal.elastic_run.profile import EXECUTION_LEAVES, asset_bindings
    from internal.elastic_run.recovery import certify_bundle, export_fixed
    from prime_rl.configs.orchestrator import CheckpointConfig as OrchestratorCheckpointConfig
    from prime_rl.configs.rl import RLConfig
    from prime_rl.configs.trainer import CheckpointConfig, WeightCheckpointConfig
    from prime_rl.orchestrator.ckpt import CheckpointManager as OrchCheckpointManager
    from prime_rl.orchestrator.types import Progress as OrchProgress
    from prime_rl.trainer.ckpt import CheckpointManager, WeightCheckpointManager
    from prime_rl.trainer.model import setup_checkpoint_validation_model
    from prime_rl.trainer.optim import setup_optimizer
    from prime_rl.trainer.parallel_dims import ParallelDims
    from prime_rl.trainer.rl.ema import EMAReference
    from prime_rl.trainer.runs import Progress, setup_multi_run_manager
    from prime_rl.trainer.scheduler import setup_scheduler
    from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, sha256_file
    from prime_rl.utils.elastic_execution.trainer import StateRegistry
    from prime_rl.utils.logger import setup_logger
    from prime_rl.value.math import value_head_output_size

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    setup_logger("warning")

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU fixture/validation attempted an optimizer or GPU update")

    dist.init_process_group("gloo", init_method=(root / "gloo-store").as_uri(), rank=0, world_size=1)
    base = root / ("Qwen3-MoE-cpu-fixture" if args.moe else "Qwen3-4B-cpu-fixture")
    base.mkdir()
    config_cls, model_cls, expert_options = Qwen3Config, Qwen3ForCausalLM, {}
    if args.moe:
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        config_cls, model_cls = Qwen3MoeConfig, Qwen3MoeForCausalLM
        expert_options = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, sliding_window=None)
    hf = model_cls(
        config_cls(
            **expert_options,
            vocab_size=8,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=128,
            tie_word_embeddings=False,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            attn_implementation="sdpa",
        )
    )
    with torch.no_grad():
        for parameter in hf.parameters():
            parameter.fill_(0.125)
    hf.save_pretrained(base)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "a": 4, "b": 5, "c": 6, "d": 7}, unk_token="<unk>"
            )
        ),
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(base)
    del hf
    source_identity = {"run_uid": "run", "attempt_uid": "A", "term": 1, "generation": 0}
    results = {}

    def config_for(case, stage, attention="sdpa"):
        model = {
            "name": str(base),
            "impl": "custom",
            "attn": attention,
            "seq_len": 128,
            "optimization_dtype": "float32",
            "reduce_dtype": "float32",
            "ep": 2 if args.moe else 1,
            "ac": None,
            "compile": None,
            "optim_cpu_offload": False,
        }
        if case == "lora":
            model["lora"] = {"rank": 2, "alpha": 4, "target_modules": ["q_proj", "v_proj"]}
        raw = {
            "output_dir": str(stage),
            "max_steps": 4,
            "seq_len": 128,
            "tokenizer": {"name": str(base)},
            "trainer": {
                "model": model,
                "output_dir": str(stage),
                "ckpt": None if case == "full_empty" else {"interval": None, "resume_step": 3},
                "loss": {"type": "reinforce"},
            },
            "orchestrator": {
                "model": {"name": str(base)},
                "renderer": {"name": "default"},
                "output_dir": str(stage / "run_default"),
                "batch_size": 2,
                "group_size": 2,
                "ckpt": None if case == "full_empty" else {"interval": None, "resume_step": 3},
                "algo": {"type": "grpo", "baseline": {"type": "mean"}},
                "train": {"env": []},
            },
            "inference": None,
        }
        if args.moe:
            raw["deployment"] = {"type": "single_node", "num_train_gpus": 2}
        if case == "ema_value":
            raw["trainer"]["loss"]["ema_kl"] = {"coefficient": 0.05, "decay": 0.9}
        if case in {"value", "ema_value"}:
            if args.moe:
                raw["deployment"]["num_value_train_gpus"] = 2
            raw["value_function"] = {
                "model": copy.deepcopy(model),
                "output_dir": str(stage / "value"),
                "batch_size": 2,
                "ckpt": {"resume_step": 2, "interval": None},
                "warmup_updates": 0,
            }
            raw["orchestrator"]["algo"]["baseline"] = {"type": "tether", "adaptive": None}
            raw["orchestrator"]["train"]["env"] = [
                {
                    "name": "static_tether",
                    "env": {
                        "taskset": {"id": "reverse-text"},
                        "agent": {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}},
                    },
                }
            ]
        return RLConfig.model_validate(raw)

    def make_state(config, output, *, step, run_config=None, ema=False, value_loss=None, empty=False):
        dims = ParallelDims(dp_replicate=1, dp_shard=1, cp=1, pp=1, ep=1, world_size=1, mesh_device_type="cpu")
        runs = setup_multi_run_manager(output, 1, torch.device("cpu"), config.model.lora)
        model = setup_checkpoint_validation_model(
            config.model,
            max_bytes=1 << 28,
            value_head_output_size=None if value_loss is None else value_head_output_size(value_loss),
        )
        if config.model.lora is not None:
            runs._create_run_data("run_default", 0, run_config)
            runs._create_run_hooks(0, "run_default")
        with torch.no_grad():
            for index, parameter in enumerate(model.parameters()):
                parameter.fill_((index + 1) / 64)
        registry = StateRegistry()
        if ema:
            reference = setup_checkpoint_validation_model(config.model, max_bytes=1 << 28)
            state = EMAReference(reference, model, config.loss.ema_kl.decay)
            with torch.no_grad():
                for parameter in reference.parameters():
                    parameter.fill_(0.375)
            state.updates, state.last_publication = 2, step
            registry.register("ema_reference", state)
        optimizer = setup_optimizer(
            config.optim, list(model.named_parameters()), dims, lora=config.model.lora is not None
        )
        for group in [] if empty else optimizer.param_groups:
            for parameter in group["params"]:
                optimizer.state[parameter] = {
                    "step": torch.tensor(float(step)),
                    "exp_avg": torch.full_like(parameter, 0.25),
                    "exp_avg_sq": torch.full_like(parameter, 0.5),
                }
        scheduler = setup_scheduler(optimizer, config.scheduler, config.max_steps, config.optim.lr)
        scheduler.last_epoch = step
        optimizer.register_step_pre_hook(forbidden)
        progress = Progress(step=step, total_tokens=123, total_samples=17)
        manager = CheckpointManager(output, CheckpointConfig(interval=None, resume_step=step))
        manager.bind_state_registry(registry)
        from torch.distributed.checkpoint import save

        from prime_rl.trainer.ckpt import AppState

        # The ordinary value trainer writes legacy optimizer state.
        state = AppState(
            model,
            [optimizer],
            scheduler,
            progress,
            registry.states,
            managed_checkpoint=not (args.moe and value_loss is not None),
        )
        save(
            {"app": state},
            checkpoint_id=manager.get_ckpt_path(step),
        )
        return model, manager.get_ckpt_path(step), registry

    try:
        for case in ("full", "full_empty", "lora", "value" if args.moe else "ema_value"):
            print(json.dumps({"case": case, "stage": "fixture"}), flush=True)
            stage = root / case / "source"
            stage.mkdir(parents=True)
            config = config_for(case, stage)
            model, trainer_path, registry = make_state(
                config.trainer,
                stage,
                step=3,
                run_config=config.orchestrator,
                ema=case == "ema_value",
                empty=case == "full_empty",
            )
            weights = WeightCheckpointManager(
                stage,
                WeightCheckpointConfig(save_sharded=False, save_adapter_separately=case == "lora"),
                lora_config=config.trainer.model.lora,
            )
            weights.save(3, model, tokenizer)
            policy_path = weights.get_step_path(3)
            if case == "lora":
                policy_path /= "lora_adapters"
            # The snapshot fixture also covers runs with both periodic checkpoint owners disabled.
            orch = OrchCheckpointManager(
                stage / "run_default", config.orchestrator.ckpt or OrchestratorCheckpointConfig()
            )
            orch.save(
                OrchProgress(
                    step=3 if case == "full_empty" else 4, total_tokens=123, total_samples=17, total_problems=5
                ),
                3,
                algorithm_states={},
            )
            bundle = {
                "step": 3,
                "next_step": 4,
                "trainer_inventory": registry.inventory(),
                "value_selection": {"mode": "fresh"},
            }
            if config.value_function is not None:
                _, value_path, _ = make_state(
                    config.value_function, stage / "value", step=2, value_loss=config.value_function.loss
                )
                bundle["value_selection"] = {"mode": "checkpoint", "version": 2}
            # From here on the request is what the run declared; only the fixture above used the CPU kernel.
            config = config_for(case, stage, args.declared_attention)
            request = config.model_dump(mode="json")
            site = {
                "python": sys.executable,
                "source_root": str(Path(__file__).resolve().parents[2]),
                "model_paths": {str(base): str(base)},
                "trusted_read_roots": [str(root)],
                "limits": {"storage_reserve_bytes": 0},
            }
            asset = materialize_model(
                str(base), logical_root=stage.parent / "pinned", site=site, identity=source_identity
            )
            site["model_artifacts"] = {str(base): asset}
            site["model_paths"][str(base)] = asset["path"]
            site["model_identities"] = {str(base): asset["content_sha256"]}
            assets = asset_bindings(request, site)
            policy_manifest = artifact_manifest(
                policy_path,
                sorted(
                    file.relative_to(policy_path).as_posix()
                    for file in policy_path.rglob("*")
                    if file.is_file() and file.name != "STABLE"
                ),
                identity={
                    **source_identity,
                    "step": 3,
                    "kind": "lora" if case == "lora" else "full",
                    "base_model": asset["path"],
                },
            )
            policy_manifest_path = stage / "policy-manifest.json"
            atomic_json(policy_manifest_path, policy_manifest, immutable=True)
            policy_ref = {
                "path": str(policy_path),
                "manifest_path": str(policy_manifest_path),
                "sha256": sha256_file(policy_manifest_path),
                "step": 3,
            }
            trainer_manifest = {
                "schema_version": 1,
                "identity": source_identity,
                "step": 3,
                "next_step": 4,
                "dcp_subdir": ".",
                "inventory": registry.inventory(),
                "state_layouts": registry.layouts(),
                "publication": policy_ref,
                "artifacts": artifact_manifest(
                    trainer_path,
                    sorted(
                        file.relative_to(trainer_path).as_posix() for file in trainer_path.rglob("*") if file.is_file()
                    ),
                    identity={**source_identity, "step": 3},
                ),
            }
            trainer_manifest_path = trainer_path / "elastic_manifest.json"
            atomic_json(trainer_manifest_path, trainer_manifest, immutable=True)
            trainer_ref = {
                "path": str(trainer_path),
                "manifest_path": str(trainer_manifest_path),
                "sha256": sha256_file(trainer_manifest_path),
            }
            orch_path = orch.get_ckpt_path(3)
            orch_manifest_path = orch_path / "manifest.json"
            atomic_json(
                orch_manifest_path,
                artifact_manifest(
                    orch_path,
                    ["progress.pt"],
                    identity={**source_identity, "step": 3, "shipped_step": 3, "next_step": 4},
                ),
                immutable=True,
            )
            selection = {"mode": "fresh"}
            if config.value_function is not None:
                value_manifest_path = value_path / "value_manifest.json"
                atomic_json(
                    value_manifest_path,
                    {
                        "schema_version": 1,
                        "owner": "value_trainer",
                        "identity": source_identity,
                        "version": 2,
                        "branch_id": "A",
                        "source_policy_lower_bound": None,
                        "source_policy_bounds": "unknown",
                        "dcp_subdir": ".",
                        "artifacts": artifact_manifest(
                            value_path,
                            sorted(
                                file.relative_to(value_path).as_posix()
                                for file in value_path.rglob("*")
                                if file.is_file()
                            ),
                            identity={**source_identity, "version": 2},
                        ),
                    },
                    immutable=True,
                )
                selection = {
                    "mode": "checkpoint",
                    "version": 2,
                    "branch_id": "A",
                    "ref": {
                        "path": str(value_path),
                        "manifest_path": str(value_manifest_path),
                        "sha256": sha256_file(value_manifest_path),
                    },
                }
            certified = certify_bundle(
                stage,
                trainer_ref=trainer_ref,
                orchestrator_ref={
                    "path": str(orch_path),
                    "manifest_path": str(orch_manifest_path),
                    "sha256": sha256_file(orch_manifest_path),
                },
                policy_ref=policy_ref,
                science_fingerprint=semantic_fingerprint(request, EXECUTION_LEAVES),
                request=request,
                value_selection=selection,
                branch_id="A",
                expected_inventory=registry.inventory(),
                execution_leaves=EXECUTION_LEAVES,
                asset_bindings=assets,
            )
            source_hash = sha256_file(trainer_path / ".metadata")
            # Native cuts have owner metadata in their certified manifest, not an exported sidecar.
            assert not (trainer_path / "state-owners.json").exists()
            demand = estimate_export_state(certified["bundle"])
            direct = consume_trainer_checkpoint(
                trainer_path,
                config.trainer,
                max_state_bytes=demand["max_state_bytes"],
                expected_step=3,
                expected_inventory=bundle["trainer_inventory"],
                run_config=config.orchestrator,
                native_checkpoint=certified["bundle"]["trainer"],
            )
            assert direct["state_bytes_bound"] == 4 * demand["checkpoint_bytes"]["trainer"]
            try:
                consume_trainer_checkpoint(
                    trainer_path,
                    config.trainer,
                    max_state_bytes=1 << 30,
                    expected_step=4,
                    expected_inventory=bundle["trainer_inventory"],
                    native_checkpoint=certified["bundle"]["trainer"],
                )
            except ValueError as error:
                assert "selected cut" in str(error)
            else:
                raise AssertionError("Native checkpoint metadata accepted a different selected cut")
            assert direct["full_state_verified"] and not direct["optimizer_reset"] and not direct["optimizer_updates"]
            assert direct["validation_attention"] == "sdpa"
            assert config.trainer.model.attn == args.declared_attention and config.model_dump(mode="json") == request
            print(json.dumps({"case": case, "stage": "direct_consumer_passed"}), flush=True)
            destination = root / case / "fixed"
            closed = {
                "schema_version": 1,
                "run_uid": "run",
                "attempt_uid": "A",
                "outcome": {"status": "RUN_COMPLETE"},
                "cleanup": {
                    "status": "RELEASED",
                    "proof": {
                        key: True
                        for key in (
                            "all_creators_fenced",
                            "all_intents_settled",
                            "no_live_processes",
                            "no_reservations",
                            "no_unresolved_resources",
                        )
                    },
                },
            }
            exported = export_fixed(
                {"path": certified["path"], "sha256": certified["sha256"]},
                destination,
                request,
                OrdinaryConsumer(
                    destination, site=site, max_state_bytes=demand["max_state_bytes"], timeout_seconds=600
                ),
                source_proof_resolver=lambda run, attempt: closed,
            )
            assert exported["disposition"] == "CHECKPOINT_RESUME_READY"
            assert sha256_file(trainer_path / ".metadata") == source_hash
            assert exported["consumer_validation"]["full_state_verified"]
            report = exported["consumer_validation"]
            assert report["validated"] and report["optimizer_updates"] == 0
            assert direct == {**report["trainer"], "state_bytes_bound": direct["state_bytes_bound"]}
            assert report["trainer"]["step"] == 3 and report["orchestrator"]["step"] == 4
            if config.value_function is not None:
                assert report["value"]["step"] == 2
            assert not (trainer_path / "state-owners.json").exists()
            report["export"] = {
                "validated": True,
                "disposition": exported["disposition"],
                "demand": demand,
                "source_hash_unchanged": True,
            }
            results[case] = report
            atomic_json(root / "progress.json", {"schema_version": 1, "completed": list(results)})
            print(
                json.dumps({"case": case, "validated": True, "optimizer_updates": report["optimizer_updates"]}),
                flush=True,
            )
        assert not torch.cuda.is_initialized()
        atomic_json(
            root / "result.json",
            {
                "schema_version": 1,
                "validated": True,
                "declared_attention": args.declared_attention,
                "expert_parallel_degree": 2 if args.moe else 1,
                "cases": results,
                "gpu_initialized": False,
                "optimizer_updates": sum(report["optimizer_updates"] for report in results.values()),
            },
            immutable=True,
        )
    finally:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
