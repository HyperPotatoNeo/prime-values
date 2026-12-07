"""One rank of a CPU Gloo weight publication, launched by test_cooperative_broadcast.py."""

import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

UNSUPPORTED = 77


def build_model(scenario: str = "fixed") -> nn.Module:
    """A two-layer model carrying a real Transformers conversion declaration."""
    from transformers.core_model_loading import Chunk, WeightConverter, WeightRenaming

    torch.manual_seed(0)
    model = nn.Module()
    model.embed = nn.Embedding(16, 8)
    model.layers = nn.ModuleList(nn.Linear(8, 8) for _ in range(2))
    model.norm = nn.LayerNorm(8)
    if scenario.startswith("tied"):
        model.head = nn.Linear(8, 16, bias=False)
        model.head.weight = model.embed.weight
    model.config = SimpleNamespace()
    if scenario == "fallback":
        # Saving concatenates two layers' weights into one tensor, which no single-layer owner can do.
        model._weight_conversions = [
            WeightConverter(
                source_patterns="layers.0.packed",
                target_patterns=["layers.0.weight", "layers.1.weight"],
                operations=[Chunk(dim=0)],
            )
        ]
    else:
        model._weight_conversions = [WeightRenaming(source_patterns="blocks", target_patterns="layers")]
    return model


class Runs(SimpleNamespace):
    @property
    def ready_to_update_idxs(self):
        return [idx for idx, ready in enumerate(self.ready_to_update) if ready]


def main() -> None:
    rank, world_size, port = (int(value) for value in sys.argv[1:4])
    root, scenario = Path(sys.argv[4]), sys.argv[5]
    topology = {"RANK": rank, "WORLD_SIZE": world_size, "LOCAL_RANK": rank, "LOCAL_WORLD_SIZE": world_size}
    os.environ.update({key: str(value) for key, value in topology.items()})

    import torch.distributed as dist
    from huggingface_hub import split_torch_state_dict_into_shards

    from prime_rl.configs.trainer import FileSystemWeightBroadcastConfig
    from prime_rl.trainer.rl.broadcast import cooperative, filesystem
    from prime_rl.utils.logger import setup_logger

    setup_logger("debug")
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    model = build_model(scenario)
    if scenario.endswith("dtensor"):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        owner = model.embed if scenario == "tied_dtensor" else model.layers[1]
        try:
            mesh = init_device_mesh("cpu", (world_size,))
            weight = distribute_tensor(owner.weight.detach().clone(), mesh, [Shard(0)])
            weight.to(torch.bfloat16).full_tensor()
        except Exception:
            sys.exit(UNSUPPORTED)
        owner.weight = nn.Parameter(weight)
        if scenario == "tied_dtensor":
            model.head.weight = owner.weight

    events = {"written": [], "raised": [], "installs": [], "markers": [], "published": [], "broadcasts": []}
    events.update(writes=[], gathers=[])  # per publication: shards written so far; which ones gathered
    events["readbacks"] = []  # Full-file digests of shards taken in this trainer process.
    faults = {"write": False, "certify": False}  # injected at the I/O and certifier boundaries only
    broadcasts = root / "run" / "broadcasts"
    run_dirs = [root / "run"]  # Sibling scenarios append further runs.
    faults.update(convert=False, install=False)  # rank 1's conversion; rank zero's install

    class Lifecycle:
        def broadcast(self, decision):
            payload = [decision if rank == 0 else None]
            dist.broadcast_object_list(payload, src=0)
            return payload[0]

        def publish_artifact_async(self, path, *, step, kind, base_model, written_shards=None):
            if faults["certify"]:
                raise OSError("injected certifier crash")
            record = {"step": step, "kind": kind, "base_model": base_model, "files": sorted(os.listdir(path))}
            # The real receipt check, after the rename: it raises if a file's identity changed.
            receipts = {name: shard.digest_at(path / name)[1] for name, shard in (written_shards or {}).items()}
            events["published"].append({**record, "receipts": receipts})
            (path / "STABLE").write_text("{}")

    runs = Runs(
        elastic_lifecycle=Lifecycle() if scenario in ("elastic", "elastic_fresh") else None,
        ready_to_update=[True],
        config={0: SimpleNamespace(model=SimpleNamespace(name="test"))},
        progress={0: SimpleNamespace(step=2)},
        get_run_dir=lambda idx: run_dirs[idx],
        idx_2_id={0: "run"},
        get_orchestrator_config=lambda _: True,
    )
    filesystem.get_multi_run_manager = lambda: runs
    # Small shards, so every owner writes several files.
    cooperative.split_torch_state_dict_into_shards = lambda state, **kwargs: split_torch_state_dict_into_shards(
        state, max_shard_size=200, **kwargs
    )

    save_file = cooperative.save_file

    def recording_save(tensors, path, **kwargs):
        if faults["write"] and rank == 1 and events["written"]:
            raise OSError("injected shard write failure")
        save_file(tensors, path, **kwargs)
        events["written"].append(Path(path).name)

    install = cooperative.install_export

    def recording_install(reports, staging, save_dir, total):
        if faults["install"]:
            raise OSError("injected install failure: no space left on device")
        record = {"staged": sorted(os.listdir(staging)), "target_existed": save_dir.exists()}
        events["installs"].append(record)
        displaced = install(reports, staging, save_dir, total)
        record["installed"] = sorted(os.listdir(save_dir))
        return displaced

    notify = filesystem.FileSystemWeightBroadcast._notify_orchestrator

    def recording_notify(self, save_dir):
        events["markers"].append(sorted(os.listdir(save_dir)))
        notify(self, save_dir)

    gather = cooperative.gather_owned_weights

    def recording_gather(*args, **kwargs):
        events["gathers"].append(len(events["broadcasts"]))  # Index of the publication in progress.
        return gather(*args, **kwargs)

    cooperative.gather_owned_weights = recording_gather
    from prime_rl.utils.elastic_execution import storage as elastic_storage

    readback = elastic_storage._digest

    def recording_readback(path):
        if str(path).endswith(".safetensors"):
            events["readbacks"].append(os.path.basename(path))
        return readback(path)

    elastic_storage._digest = recording_readback
    convert = cooperative.convert_owned_weights

    def faulty_convert(*args, **kwargs):
        if faults["convert"] and rank == 1:
            raise OSError("injected conversion failure")
        return convert(*args, **kwargs)

    cooperative.convert_owned_weights = faulty_convert
    cooperative.save_file = recording_save
    cooperative.install_export = recording_install
    filesystem.FileSystemWeightBroadcast._notify_orchestrator = recording_notify
    writer = filesystem.FileSystemWeightBroadcast(root, FileSystemWeightBroadcastConfig(save_sharded=True))

    def publish(step):
        runs.ready_to_update = [True] * len(run_dirs)
        runs.progress = {idx: SimpleNamespace(step=step + 1) for idx in range(len(run_dirs))}
        try:
            writer.broadcast_weights(model, step=step)
            events["raised"].append(None)
        except RuntimeError as error:
            events["raised"].append(str(error))
        events["broadcasts"].append(sorted(os.listdir(broadcasts)) if broadcasts.exists() else [])
        events["writes"].append(len(events["written"]))

    def train():
        with torch.no_grad():
            model.embed.weight.add_(1)

    if scenario == "elastic":
        faults["write"] = True
        publish(1)  # Rank 1 fails mid-write: nothing is installed.
        faults.update(write=False, certify=True)
        publish(1)  # Installed, then the certifier dies before STABLE.
        faults["certify"] = False
        train()
        publish(1)  # The unadvertised directory is another attempt's: refused, untouched.
        publish(2)
        train()
        publish(2)  # Equal retry of an advertised version: re-attested, bytes unchanged.
    elif scenario == "fixed_failures":
        faults["convert"] = True
        publish(1)  # Rank 1's conversion fails before any write: every rank raises, as the old gather did.
        faults.update(convert=False, write=True)
        publish(1)  # Rank 1 fails mid-write: nothing is installed and every rank raises.
        faults.update(write=False, install=True)
        publish(1)  # Only rank zero sees its install fail; rank 1 raises too.
        faults["install"] = False
        publish(1)  # The failures left nothing behind, so the same version now publishes.
        train()
        publish(1)  # Advertised: preserved without a gather.
        if rank == 0:
            (broadcasts / "step_2").mkdir()
            (broadcasts / "step_2" / "foreign").write_text("another attempt")
        dist.barrier()
        publish(2)  # The only run's target cannot be overwritten: every rank raises, nothing is touched.
    elif scenario == "fixed_siblings":
        run_dirs.append(root / "gone")  # A run whose directory was removed.
        publish(1)  # The removed run is skipped, its healthy sibling is published, nothing is raised.
        run_dirs.append(root / "blocked")
        if rank == 0:
            (root / "blocked" / "broadcasts" / "step_2").mkdir(parents=True)
            (root / "blocked" / "broadcasts" / "step_2" / "foreign").write_text("another attempt")
        dist.barrier()
        train()
        publish(2)  # The healthy sibling is published; the blocked live run is logged and nothing is raised.
        if rank == 0:
            for target in (broadcasts / "step_3", root / "blocked" / "broadcasts" / "step_3"):
                target.mkdir()
                (target / "foreign").write_text("another attempt")
        dist.barrier()
        publish(3)  # Every live run fails and the removed run is no sibling: every rank raises.
        del run_dirs[2]
        faults["convert"] = True
        publish(4)  # A failure before any write raises on every rank, however many runs there are.
    elif scenario == "elastic_fresh":
        # Native generation's scratch output directory: rollouts/ exists, run_default does not.
        run_dirs[0] = root / "absent" / "run_default"
        publish(1)  # No output directory: fails closed, and nothing is created above the run.
        run_dirs[0] = root / "output" / "run_default"
        broadcasts = run_dirs[0] / "broadcasts"
        events["fresh"] = not run_dirs[0].exists()
        dist.barrier()  # Every rank saw it absent before rank zero stages anything.
        faults["write"] = True
        publish(1)  # Rank zero creates the run directory, then rank 1's write fails: nothing is installed.
        faults["write"] = False
        publish(1)  # The retry finds the run directory already there and publishes.
    else:
        publish(1)
    if scenario == "fixed":
        train()
        publish(1)  # The advertised snapshot is preserved.
        publish(2)
        if rank == 0:
            (broadcasts / "step_3").mkdir()
            (broadcasts / "step_3" / "foreign").write_text("another attempt")
        dist.barrier()
        publish(3)  # Another attempt's unadvertised directory: every rank raises, left intact.
        if rank == 0:
            (broadcasts / "step_4").mkdir()
            (broadcasts / "step_4" / "STABLE").touch()
        dist.barrier()
        publish(4)  # A marker with no checkpoint: every rank raises, the directory is left intact.

    (root / f"rank{rank}.json").write_text(json.dumps(events))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
