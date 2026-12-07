"""Exercise public reset/fork flags and the multi-tenant restore boundary on CPU."""

import os
import shutil
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from prime_rl.configs.orchestrator import CheckpointConfig
from prime_rl.configs.sft import SFTConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.orchestrator.ckpt import CheckpointManager as OrchestratorCheckpoint
from prime_rl.orchestrator.ckpt import save_progress
from prime_rl.orchestrator.types import Progress as OrchestratorProgress
from prime_rl.trainer.multi_ckpt import MultiCheckpointManager, admit_adapter_checkpoint
from prime_rl.trainer.sft.checkpoint import (
    resolve_sft_checkpoint,
    restart_sft_scheduler,
    validate_retained_sft_scheduler,
)
from prime_rl.utils.pathing import resolve_orchestrator_latest, select_adapter_checkpoint


def _save_sft_cut(root, step):
    from torch.distributed.checkpoint import save

    directory = root / f"checkpoints/step_{step}/trainer"
    (directory / "dataloader").mkdir(parents=True)
    torch.save({}, directory / "dataloader/rank_0.pt")
    save(
        {
            "app": {
                "model": {"w": torch.ones(1)},
                "optimizers": {"param_groups": [1]},
                "progress": {"step": step},
                "scheduler": {"last_epoch": step},
            }
        },
        checkpoint_id=directory,
        no_dist=True,
    )
    return directory


@pytest.mark.parametrize("reset_progress", [False, True])
def test_sft_resolved_latest_and_changed_peak(tmp_path, reset_progress):
    source = tmp_path / "original"
    cut = _save_sft_cut(source, 7)
    cfg = SFTConfig.model_validate(
        {
            "output_dir": str(tmp_path / "fork"),
            "max_steps": 12,
            "ckpt": {
                "resume_step": -1,
                "resume_from": str(source),
                "skip_progress": reset_progress,
                "skip_scheduler": True,
            },
            "optim": {"lr": 0.003},
            "scheduler": {"type": "cosine", "warmup_steps": 0},
        }
    )
    step, selected = resolve_sft_checkpoint(cfg)
    assert (step, selected) == (7, cut)
    optimizer = torch.optim.AdamW(torch.nn.Linear(1, 1).parameters(), lr=0.1)
    optimizer.param_groups[0]["initial_lr"] = 0.2
    schedule = restart_sft_scheduler(optimizer, cfg, step)
    assert optimizer.param_groups[0]["lr"] == 0.003
    assert schedule.T_max == (12 if reset_progress else 5)
    for _ in range(schedule.T_max):
        optimizer.step()
        schedule.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)
    (cfg.output_dir / "weights/step_1").mkdir(parents=True)
    with pytest.raises(ValueError, match="remove ckpt.resume_from"):
        resolve_sft_checkpoint(cfg)
    assert cut.is_dir()


def test_sft_in_place_history_and_final_cut(tmp_path):
    cfg = SFTConfig.model_validate({"output_dir": str(tmp_path), "max_steps": 10, "ckpt": {"resume_step": -1}})
    assert resolve_sft_checkpoint(cfg) == (None, None)
    _save_sft_cut(tmp_path, 10)
    with pytest.raises(ValueError, match="already reaches"):
        resolve_sft_checkpoint(cfg)
    cfg.ckpt.skip_progress = True
    with pytest.raises(ValueError, match="distinct"):
        resolve_sft_checkpoint(cfg)
    assert (tmp_path / "checkpoints/step_10/trainer").is_dir()


@pytest.mark.parametrize("flag", ["skip_scheduler", "skip_progress", "skip_dataloader"])
def test_rl_rejects_sft_only_flags_but_reads_saved_payload(flag):
    payload = {"ckpt": {"resume_step": 7, flag: True}}
    with pytest.raises(ValueError, match="SFT-only"):
        TrainerConfig.model_validate(payload)
    assert getattr(TrainerConfig.model_validate(payload, context={"resolved_checkpoint_request": True}).ckpt, flag)
    assert getattr(SFTConfig.model_validate(payload).ckpt, flag)


def test_multirun_restore_stable_complete_rank_set_and_rewind(tmp_path):
    root = tmp_path / "checkpoints"
    assert select_adapter_checkpoint(tmp_path, -1, 2) is None
    step = root / "step_3"
    trainer = step / "trainer"
    trainer.mkdir(parents=True)
    with pytest.raises(ValueError, match="STABLE"):
        select_adapter_checkpoint(tmp_path, 3, 2)
    (step / "STABLE").touch()
    save_progress(step / "orchestrator", OrchestratorProgress(step=3))
    (trainer / "rank_0.pt").touch()
    with pytest.raises(ValueError, match="one saved rank"):
        select_adapter_checkpoint(tmp_path, -1, 2)
    (trainer / "rank_1.pt").touch()
    assert select_adapter_checkpoint(tmp_path, -1, 2) == 3
    orphan = root / "step_4/weight"
    orphan.mkdir(parents=True)
    (orphan / "partial").write_bytes(b"old")
    assert select_adapter_checkpoint(tmp_path, -1, 2) == 3 and orphan.is_dir()
    assert resolve_orchestrator_latest(root) == 3
    (root / "step_4/STABLE").touch()
    save_progress(root / "step_4/orchestrator", OrchestratorProgress(step=4))
    with pytest.raises(ValueError, match="extends past"):
        select_adapter_checkpoint(tmp_path, 3, 2)


@pytest.mark.parametrize("max_steps", [7, 8])
def test_multirun_shared_latest_resolves_initial_tenants_own_cut(tmp_path, monkeypatch, max_steps):
    from prime_rl.configs.rl import RLConfig
    from prime_rl.entrypoints import rl as entry

    raw = tomllib.loads((Path(__file__).parents[3] / "configs/native/reverse_text_policy.toml").read_text())
    raw.update(
        max_steps=max_steps,
        output_dir=str(tmp_path),
        dry_run=True,
        ckpt={"interval": 2, "keep_last": 3, "resume_step": -1},
    )
    raw["trainer"].update(max_concurrent_runs=2)
    for role in ("trainer", "orchestrator"):
        raw[role].pop("wandb", None)
    cfg = RLConfig.model_validate(raw)
    step_dir = cfg.orchestrator.output_dir / "checkpoints/step_7"
    (step_dir / "trainer").mkdir(parents=True)
    (step_dir / "trainer/rank_0.pt").touch()
    (step_dir / "STABLE").touch()
    save_progress(step_dir / "orchestrator", OrchestratorProgress(step=7))
    monkeypatch.setattr(entry, "rl_local", lambda config: config)
    if max_steps == 7:
        with pytest.raises(ValueError, match="Checkpoint step 7 already reaches max_steps=7"):
            entry.rl_fixed(cfg)
        return
    assert entry.rl_fixed(cfg).orchestrator.ckpt.resume_step == 7
    assert cfg.trainer.ckpt.resume_step == cfg.ckpt.resume_step == 7
    assert (step_dir / "STABLE").is_file()


def test_corrupt_multirun_checkpoint_cannot_start_a_fresh_adapter(tmp_path):
    ckpt = MultiCheckpointManager.__new__(MultiCheckpointManager)
    ckpt.multi_run_manager = Mock(
        config={0: SimpleNamespace(ckpt=SimpleNamespace(resume_step=7))}, idx_2_id={0: "adapter"}, progress={0: None}
    )
    ckpt.multi_run_manager.get_named_parameters_for_run.return_value = []
    ckpt.managers = [Mock()]
    ckpt.managers[0].get_ckpt_path.return_value = tmp_path
    ckpt.logger = Mock()
    ckpt.world = SimpleNamespace(rank=0, world_size=1)
    (tmp_path / "rank_0.pt").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="Failed to restore run adapter at step 7: rank 0"):
        ckpt.load_run(0, SimpleNamespace(optimizers=[None]), SimpleNamespace(schedulers=[None]))


def _rank_restore(rank, root):
    from datetime import timedelta

    from torch import distributed as dist

    dist.init_process_group(
        "gloo", init_method=(root / "gloo").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        ckpt = MultiCheckpointManager.__new__(MultiCheckpointManager)
        ckpt.multi_run_manager = Mock(
            config={0: SimpleNamespace(ckpt=SimpleNamespace(resume_step=7))},
            idx_2_id={0: "adapter"},
            progress={0: None},
        )
        parameter = torch.zeros(1)
        ckpt.multi_run_manager.get_named_parameters_for_run.return_value = [("adapter", parameter)]
        ckpt.managers = [Mock()]
        ckpt.managers[0].get_ckpt_path.return_value = root
        ckpt.world = SimpleNamespace(rank=rank, world_size=2)
        ckpt.logger = Mock()
        with pytest.raises(RuntimeError, match="Failed to restore run adapter at step 7: rank 1"):
            ckpt.load_run(0, SimpleNamespace(optimizers=[None]), SimpleNamespace(schedulers=[None]))

        from torch.distributed.tensor import DTensor, Replicate, init_device_mesh

        from prime_rl.trainer.multi_ckpt import validate_adapter_checkpoint
        from prime_rl.trainer.runs import Progress

        mesh = init_device_mesh("cpu", (2,))
        adapter = DTensor.from_local(torch.ones(1), mesh, (Replicate(),))
        local_file = root / f"dtensor_{rank}.pt"
        torch.save({"model": {"adapter": adapter}, "optimizer": {}, "scheduler": {}}, local_file)
        validate_adapter_checkpoint(local_file, {"adapter": adapter})

        # Master preflights before packing. The creation hook only hydrates the agreed metadata.
        run_dir = root / "service/run_adapter"
        ckpt.world.is_master = rank == 0
        tenant = ckpt.multi_run_manager
        tenant.config[0].ckpt = CheckpointConfig(interval=7, keep_last=1)
        tenant.get_run_dir.return_value = run_dir
        tenant.progress[0] = Progress(step=8)
        tenant.used_idxs = [0]

        cut = run_dir / "checkpoints/step_7"
        if rank == 0:
            run_dir.mkdir(parents=True)
            orch = OrchestratorCheckpoint(run_dir, tenant.config[0].ckpt)
            orch.register_attempt()
            orch.save(OrchestratorProgress(step=8), 7)
            lease, admission = admit_adapter_checkpoint(run_dir, tenant.config[0].ckpt, 2, {"adapter": parameter})
        prepared = [(tenant.config[0].ckpt, admission) if rank == 0 else None]
        dist.broadcast_object_list(prepared, src=0)
        tenant.config[0].ckpt, admission = prepared[0]
        tenant.adapter_admissions = {0: admission}
        ckpt._run_creation_hook(0, "run_adapter")
        # The missing broadcast fails rank zero's copy. Its peer leaves the save
        # with the same outcome and can retry against the untouched progress file.
        opt, sched = SimpleNamespace(optimizers=[None]), SimpleNamespace(schedulers=[None])
        ckpt.save(opt, sched)
        assert not (cut / "STABLE").exists() and ckpt.managers[0].ckpt_steps == []
        if rank == 0:
            (run_dir / "broadcasts/step_7").mkdir(parents=True)
            (run_dir / "broadcasts/step_7/adapter").write_bytes(b"weights")
        dist.barrier()
        ckpt.save(opt, sched)
        assert (cut / "STABLE").is_file() and ckpt.managers[0].last_adapter_step == 7
        assert (cut / "weight/adapter").read_bytes() == b"weights"
        # The next tenant update advances only a sibling. Master has pruned
        # this tenant's save from disk, and both ranks must skip its collective.
        tenant.config[0].ckpt.interval = 1
        ckpt.managers[0].config.keep_last = None
        ckpt.managers[0].config.keep_interval = 10
        tenant.progress[0].step = 9
        if rank == 0:
            orch.save(OrchestratorProgress(step=9), 8)
            shutil.copytree(run_dir / "broadcasts/step_7", run_dir / "broadcasts/step_8")
        dist.barrier()
        ckpt.save(opt, sched)
        assert ckpt.managers[0].last_adapter_step == 8
        if rank == 0:
            assert not (run_dir / "checkpoints/step_8/STABLE").exists()
        ckpt.save(opt, sched)
        dist.barrier()
        if rank == 0:
            lease.close()
    finally:
        dist.destroy_process_group()


def test_one_bad_rank_aborts_the_packed_restore_on_every_rank(tmp_path):
    torch.save({"model": {"adapter": torch.ones(1)}}, tmp_path / "rank_0.pt")
    (tmp_path / "rank_1.pt").write_bytes(b"corrupt")
    torch.multiprocessing.spawn(_rank_restore, (tmp_path,), nprocs=2, join=True)


def test_incomplete_multi_first_cut_and_ordinary_orchestrator_compatibility(tmp_path):
    root = tmp_path / "checkpoints"
    partial = root / "step_2/orchestrator"
    partial.mkdir(parents=True)
    assert resolve_orchestrator_latest(root) == 2
    (root.parent / ".adapter-rank-checkpoints").touch()
    assert resolve_orchestrator_latest(root) is None
    assert select_adapter_checkpoint(tmp_path, -1, 2) is None
    assert partial.is_dir()  # admission cannot rename the running producer's directory


def test_sft_incomplete_latest_archived_before_in_place_writes(tmp_path):
    cfg = SFTConfig.model_validate({"output_dir": str(tmp_path), "max_steps": 10, "ckpt": {"resume_step": -1}})
    source = _save_sft_cut(tmp_path, 4)
    broken = _save_sft_cut(tmp_path, 8)
    shard = next(broken.glob("*.distcp"))
    shard.write_bytes(b"partial")
    assert resolve_sft_checkpoint(cfg) == (4, source)
    assert broken.is_dir()
    assert resolve_sft_checkpoint(cfg, archive_incomplete=True) == (4, source)
    assert next((tmp_path / "checkpoints/fixed-history").glob("*/step_8/trainer/*.distcp")).read_bytes() == b"partial"
    assert not broken.exists()


@pytest.mark.parametrize("warmup", [0, 3])
def test_reset_progress_keeps_only_remaining_cosine_horizon(warmup):
    from prime_rl.trainer.scheduler import setup_cosine_scheduler

    opt = torch.optim.AdamW(torch.nn.Linear(1, 1).parameters(), lr=0.03)
    schedule = setup_cosine_scheduler(opt, 12, warmup, 0.03, 0.0)
    for _ in range(7):
        opt.step()
        schedule.step()
    validate_retained_sft_scheduler(schedule, 5)
    with pytest.raises(ValueError, match="5 updates left"):
        validate_retained_sft_scheduler(schedule, 12)
    validate_retained_sft_scheduler(torch.optim.lr_scheduler.ConstantLR(opt), 2000)


def test_discovery_retries_filesystem_and_keeps_incompatible_tenant_out_of_batch(tmp_path, monkeypatch):
    from prime_rl.trainer import multi_ckpt
    from prime_rl.trainer.runs import MultiRunManager

    manager = MultiRunManager.__new__(MultiRunManager)
    manager.output_dir = tmp_path
    manager.world = SimpleNamespace(is_master=True, world_size=1)
    manager.elastic_lifecycle = None
    manager.max_runs = 3
    manager._discovered_hooks = []
    manager._forgotten_hooks = []
    manager.logger = Mock()
    manager.unused_idxs = {0, 1, 2}
    manager.id_2_idx = {}
    manager.idx_2_id = {}
    manager.progress = {}
    manager.config = {}
    manager._checkpoint_leases = {}
    manager.adapter_admissions = {}
    configs = {}
    manager.get_orchestrator_config = lambda run: SimpleNamespace(ckpt=configs[run])
    manager.get_named_parameters_for_run = lambda _: [("adapter", torch.zeros(1))]
    producers = []
    for tenant, shape in (("healthy", 1), ("retry", 1), ("incompatible", 2)):
        step = tmp_path / f"run_{tenant}/checkpoints/step_4"
        (step / "trainer").mkdir(parents=True)
        configs[f"run_{tenant}"] = CheckpointConfig(resume_step=-1)
        orch = OrchestratorCheckpoint(step.parent.parent, configs[f"run_{tenant}"])
        orch.register_attempt()
        producers.append(orch)
        torch.save(
            {"model": {"adapter": torch.ones(shape)}, "optimizer": {}, "scheduler": {}}, step / "trainer/rank_0.pt"
        )
        (step / "STABLE").touch()
        save_progress(step / "orchestrator", OrchestratorProgress(step=4))
    validate = multi_ckpt.validate_adapter_checkpoint

    def transient(path, current):
        if "run_retry" in path.parts:
            raise OSError("temporary filesystem outage")
        return validate(path, current)

    monkeypatch.setattr(multi_ckpt, "validate_adapter_checkpoint", transient)
    manager.discover_runs()
    assert set(manager.id_2_idx) == {"run_healthy"}
    assert "incompatible shape" in (tmp_path / "run_incompatible/control/evicted.txt").read_text()
    assert not (tmp_path / "run_retry/control/evicted.txt").exists()
    monkeypatch.setattr(multi_ckpt, "validate_adapter_checkpoint", validate)
    manager.discover_runs()
    assert set(manager.id_2_idx) == {"run_retry", "run_healthy"}
    for lease in manager._checkpoint_leases.values():
        lease.close()


def test_sft_finishes_interrupted_rewind_before_new_writes(tmp_path, monkeypatch):
    cfg = SFTConfig.model_validate({"output_dir": str(tmp_path), "max_steps": 10, "ckpt": {"resume_step": -1}})
    _save_sft_cut(tmp_path, 3)
    (tmp_path / "checkpoints/step_4/trainer").mkdir(parents=True)
    marker = tmp_path / "checkpoints/.fixed-policy-rewind.json"
    unlink = Path.unlink
    with monkeypatch.context() as patch:

        def power_loss(path, *args, **kwargs):
            if path == marker:
                raise InterruptedError("lost power before marker unlink")
            return unlink(path, *args, **kwargs)

        patch.setattr(Path, "unlink", power_loss)
        with pytest.raises(InterruptedError):
            resolve_sft_checkpoint(cfg, archive_incomplete=True)
    assert marker.is_file() and not (tmp_path / "checkpoints/step_4/trainer").exists()
    assert resolve_sft_checkpoint(cfg, archive_incomplete=True)[0] == 3 and not marker.exists()
    _save_sft_cut(tmp_path, 5)
    assert resolve_sft_checkpoint(cfg, archive_incomplete=True)[0] == 5


def test_relocated_sft_validates_same_length_record_damage_without_the_original(tmp_path):
    original = tmp_path / "original"
    cut = _save_sft_cut(original, 4)
    restored = tmp_path / "restored"
    dest = restored / cut.relative_to(original)
    shutil.copytree(cut, dest, copy_function=shutil.copyfile)
    shutil.rmtree(original)
    shard = next(dest.glob("*.distcp"))
    new_time = (dest / ".metadata").stat().st_mtime_ns + 10_000_000
    os.utime(shard, ns=(new_time, new_time))
    cfg = SFTConfig.model_validate({"output_dir": str(restored), "max_steps": 10, "ckpt": {"resume_step": 4}})
    assert resolve_sft_checkpoint(cfg) == (4, dest)
    # Change one float32 tensor value; all shard extents and the cursor still agree.
    import struct

    from torch.distributed.checkpoint import FileSystemReader

    metadata = FileSystemReader(dest).read_metadata()
    item = next(value for key, value in metadata.storage_data.items() if key.fqn == "app.model.w")
    data = shard.read_bytes()
    index = data.index(struct.pack("<f", 1.0), item.offset, item.offset + item.length)
    with shard.open("r+b") as stream:
        stream.seek(index)
        stream.write(struct.pack("<f", 2.0))
    os.utime(shard, ns=(new_time, new_time))
    with pytest.raises(ValueError, match="relocated SFT shard"):
        resolve_sft_checkpoint(cfg)


def test_shared_adapter_hot_restart_evicts_one_tenant_and_fork_restores_its_cut(tmp_path, monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import tomli_w
    import torch.distributed as dist

    from prime_rl.configs.shared import FileSystemTransportConfig
    from prime_rl.trainer import runs
    from prime_rl.trainer.rl.packer import setup_packer
    from prime_rl.transport.filesystem import FileSystemTrainingBatchSender
    from prime_rl.transport.types import TrainingBatch, TrainingSample
    from prime_rl.utils.pathing import adapter_checkpoint_lock

    def start(run_name):
        run = tmp_path / run_name
        cfg = CheckpointConfig(interval=1, keep_last=1, resume_step=-1)
        orch = OrchestratorCheckpoint(run, cfg)
        discovery = {
            "model": {"name": "test-model"},
            "renderer": {"name": "default"},
            "batch_size": 2,
            "group_size": 1,
            "train": {
                "env": [
                    {
                        "name": "test-env",
                        "env": {"taskset": {"id": "reverse-text"}, "agent": {"harness": {"id": "null"}}},
                    }
                ]
            },
            "ckpt": {"interval": 1, "keep_last": 1, "resume_step": -1, "attempt_id": orch.attempt_id},
        }
        orch.register_attempt(tomli_w.dumps(discovery).encode())
        return orch

    def ship(name, step):
        sample = TrainingSample(
            token_ids=[1, 2],
            mask=[False, True],
            logprobs=[0.0, -0.1],
            temperatures=[1.0, 1.0],
            advantages=[0.0, 1.0],
            env_name="test-env",
        )
        asyncio.run(FileSystemTrainingBatchSender(tmp_path / name).send(TrainingBatch(examples=[sample], step=step)))

    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        manager = runs.MultiRunManager(tmp_path, 3)
        monkeypatch.setattr(runs, "_MULTI_RUN_MANAGER", manager)
        trainer = MultiCheckpointManager(tmp_path)
        params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
        manager.get_named_parameters_for_run = lambda idx: [("adapter", params[idx])]
        opts = SimpleNamespace(optimizers=[None] * 3)
        scheds = SimpleNamespace(schedulers=[None] * 3)

        def initialize(idx, _run):
            params[idx].data.zero_()
            opts.optimizers[idx] = torch.optim.AdamW([params[idx]])
            scheds.schedulers[idx] = torch.optim.lr_scheduler.ConstantLR(opts.optimizers[idx])
            trainer.load_run(idx, opts, scheds)

        manager.register_creation_hook(initialize)
        packer = setup_packer(1, 4, 1, FileSystemTransportConfig(), sum)
        a, b = start("run_a"), start("run_b")
        with pytest.raises(ValueError, match="Another live orchestrator"):
            start("run_a")  # No trainer lease yet. The original producer keeps ownership.
        assert not (tmp_path / "run_a/control/evicted.txt").exists()
        # An incomplete old producer cannot silently train without checkpointing.
        old = tmp_path / "run_old/control"
        old.mkdir(parents=True)
        old_config = tomllib.loads((tmp_path / "run_a/control/orch.toml").read_text())
        old_config["ckpt"].pop("attempt_id")
        (old / "orch.toml").write_text(tomli_w.dumps(old_config))
        from prime_rl.configs.orchestrator import OrchestratorConfig
        from prime_rl.orchestrator.orchestrator import Orchestrator

        def standalone(name):
            cfg = OrchestratorConfig.model_validate(
                {**old_config, "model": {"name": "test-model", "lora": {"rank": 1}}, "output_dir": tmp_path / name}
            )
            shell = Orchestrator.__new__(Orchestrator)
            shell.config, shell.execution_context = cfg, None
            shell.ckpt_manager = OrchestratorCheckpoint(cfg.output_dir, cfg.ckpt)
            shell.publish_discovery()
            return shell.ckpt_manager

        # An ordinary standalone LoRA resumes its own progress without making
        # its directory look like a shared rank checkpoint. Historical shared
        # adapters can instead be recognized by rank files before any marker exists.
        ordinary = tmp_path / "ordinary/checkpoints/step_6"
        save_progress(ordinary / "orchestrator", OrchestratorProgress(step=6))
        ordinary_control = tmp_path / "ordinary/control"
        ordinary_control.mkdir()
        (ordinary_control / "config_validation_error.txt").write_text("previously rejected config")
        ordinary_owner = standalone("ordinary")
        assert not ordinary_owner.registered_attempt
        ordinary_owner.check_admission()
        assert not (tmp_path / "ordinary/.adapter-rank-checkpoints").exists()
        assert resolve_orchestrator_latest(ordinary.parent) == 6
        historical = tmp_path / "historical/checkpoints/step_6"
        shutil.copytree(ordinary, historical)
        (historical / "trainer").mkdir()
        (historical / "trainer/rank_0.pt").touch()
        (historical / "STABLE").touch()
        upgraded = standalone("historical")
        assert upgraded.registered_attempt and resolve_orchestrator_latest(historical.parent) == 6
        upgraded.close()

        def pack_and_save(names, step):
            for name in names:
                ship(name, step)
            packer.pack()
            manager.synchronize_state()
            for idx in manager.ready_to_update_idxs:
                params[idx].data.add_(1)
                dst = manager.get_run_dir(idx) / "broadcasts" / f"step_{step}"
                dst.mkdir(parents=True)
                (dst / "adapter.bin").write_bytes(b"serving")
                manager.ready_to_update[idx] = False
            trainer.save(opts, scheds)

        a.save(OrchestratorProgress(step=2), 1)  # ahead of admission
        a.save(OrchestratorProgress(step=1), 1)  # repeated final save reuses the first progress
        ship("run_a", 1)

        async def drain_short_tenant():
            shell = Orchestrator.__new__(Orchestrator)
            shell.ckpt_manager, shell.execution_context = a, None
            shell.stopped, shell.draining = asyncio.Event(), True
            shell.dispatcher = SimpleNamespace(is_idle=True, out_q=asyncio.Queue())
            shell._required_broadcasts_adopted = lambda: True
            task = asyncio.create_task(shell.main_loop())
            await asyncio.sleep(0)
            assert not task.done() and not a.trainer_admitted()
            manager.discover_runs()
            await asyncio.wait_for(task, timeout=3)
            assert a.trainer_admitted() and shell.stopped.is_set()

        asyncio.run(drain_short_tenant())
        pack_and_save(["run_b"], 1)
        assert not (tmp_path / "run_b/checkpoints/step_1/STABLE").exists()
        b.save(OrchestratorProgress(step=2), 1)  # trainer finished first
        assert (tmp_path / "run_a/checkpoints/step_1/STABLE").is_file()
        assert (tmp_path / "run_b/checkpoints/step_1/STABLE").is_file()
        saved = OrchestratorProgress()
        a.load(saved, 1)
        assert saved.step == 2
        assert "matching orchestrator" in (old / "config_validation_error.txt").read_text()
        assert not (old / "evicted.txt").exists()
        mode = (tmp_path / "run_a/broadcasts/step_1/adapter.bin").stat().st_mode
        for artifact in (
            "control/orch.toml",
            "checkpoints/step_1/orchestrator/progress.pt",
            "checkpoints/step_1/trainer/READY",
        ):
            assert (tmp_path / "run_a" / artifact).stat().st_mode == mode
        saving, release = Event(), Event()

        def slow_progress(*args, **kwargs):
            saving.set()
            assert release.wait(10)
            save_progress(*args, **kwargs)

        # Hold the orchestrator's actual save lock throughout the trainer's
        # staging, publication and attempted retention. The final cut must survive.
        with ThreadPoolExecutor() as pool, monkeypatch.context() as patch:
            patch.setattr("prime_rl.orchestrator.ckpt.save_progress", slow_progress)
            future = pool.submit(b.save, OrchestratorProgress(step=3), 2)
            try:
                assert saving.wait(10)
                pack_and_save(["run_b"], 2)
                assert (tmp_path / "run_b/checkpoints/step_2/trainer/READY").is_file()
            finally:
                release.set()
            future.result(timeout=10)
        assert resolve_orchestrator_latest(tmp_path / "run_a/checkpoints") == 1
        assert resolve_orchestrator_latest(tmp_path / "run_b/checkpoints") == 2
        a.close()  # producer crash, but its admitted trainer and queued rows survive
        with pytest.raises(ValueError, match="still admitted"):
            start("run_a")
        assert "fresh run_" in (tmp_path / "run_a/control/evicted.txt").read_text()
        with pytest.raises(RuntimeError, match="Trainer rejected"):
            a.check_admission()
        with pytest.raises(BlockingIOError, match="superseded"):
            a.save(OrchestratorProgress(step=3), 2)

        # A stuck control lock on an unrelated joining tenant cannot stall B.
        busy = start("run_busy")
        with adapter_checkpoint_lock(tmp_path / "run_busy") as held:
            assert held is not None
            b.save(OrchestratorProgress(step=4), 3)
            pack_and_save(["run_b"], 3)
            assert set(manager.id_2_idx) == {"run_b"}
        assert (tmp_path / "run_b/checkpoints/step_3/STABLE").is_file()
        # Carry only the certified joint cut to a clean tenant so stale queues and
        # broadcasts in A cannot be mistaken for the fork's next update.
        fork = tmp_path / "run_fork"
        shutil.copytree(tmp_path / "run_a/checkpoints/step_1", fork / "checkpoints/step_1")
        c = start("run_fork")
        c.save(OrchestratorProgress(step=3), 2)
        pack_and_save(["run_fork"], 2)
        state = torch.load(fork / "checkpoints/step_2/trainer/rank_0.pt", weights_only=False)
        assert state["model"]["adapter"].item() == 2
        assert resolve_orchestrator_latest(fork / "checkpoints") == 2
        # An exceptional stuck exclusive owner cannot hang all tenants or
        # silently drop the last requested checkpoint of a still-running tenant.
        c.save(OrchestratorProgress(step=4), 3)
        with adapter_checkpoint_lock(fork):
            pack_and_save(["run_fork"], 3)
        assert "Timed out acquiring" in (fork / "control/evicted.txt").read_text()
        with pytest.raises(RuntimeError, match="Timed out acquiring"):
            c.check_admission()
        b.save(OrchestratorProgress(step=5), 4)
        pack_and_save(["run_b"], 4)
        # Coordinated shutdown releases the OS lease. Restart the same quiescent B
        # at its retained joint cut; no previous producer or buffered batches survive.
        for lease in manager._checkpoint_leases.values():
            lease.close()
        for orch in (b, c, busy):
            orch.close()
        new_manager = runs.MultiRunManager(tmp_path, 3)
        new_manager.get_named_parameters_for_run = manager.get_named_parameters_for_run
        new_manager.discover_runs()  # trainer first: dead discovery cannot claim the slot
        assert not new_manager.id_2_idx
        ship("run_b", 5)
        abandoned_weights = tmp_path / "run_b/broadcasts/step_5"
        abandoned_weights.mkdir()
        cold = start("run_b")
        assert not (tmp_path / "run_b/rollouts/step_5").exists() and not abandoned_weights.exists()
        assert (tmp_path / "run_b/broadcasts/step_4").is_dir()
        new_manager.discover_runs()
        assert set(new_manager.id_2_idx) == {"run_b"}
        assert cold.load(OrchestratorProgress(), 4) == {}
        new_manager._checkpoint_leases["run_b"].close()
        # A replacement trainer cannot rewind under a still-live producer,
        # regardless of whether it initially requested fresh training or latest.
        for selector in (None, -1):
            cold.config.resume_step = selector
            with pytest.raises(ValueError, match="previous shared trainer already admitted"):
                admit_adapter_checkpoint(tmp_path / "run_b", cold.config, 1, {"adapter": torch.zeros(1)})
        upgraded_old = start("run_old")
        assert not (old / "config_validation_error.txt").exists() and upgraded_old.registered_attempt
    finally:
        dist.destroy_process_group()


def test_copied_relative_sft_output_keeps_same_name_under_another_cwd(tmp_path, monkeypatch):
    original, copy = tmp_path / "source", tmp_path / "new-machine"
    original.mkdir()
    monkeypatch.chdir(original)
    cut = _save_sft_cut(Path("outputs"), 4)
    shutil.copytree(original / "outputs", copy / "outputs", copy_function=shutil.copyfile)
    monkeypatch.chdir(copy)
    shard = next(cut.glob("*.distcp"))
    timestamp = (cut / ".metadata").stat().st_mtime_ns + 10_000_000
    os.utime(shard, ns=(timestamp, timestamp))
    cfg = SFTConfig.model_validate({"output_dir": "outputs", "max_steps": 10, "ckpt": {"resume_step": -1}})
    assert resolve_sft_checkpoint(cfg) == (4, cut)
