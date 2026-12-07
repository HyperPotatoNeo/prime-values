"""A paired DCP/HF save commits both outputs in order, or reports the fault on every rank."""

import os
import threading
from datetime import timedelta
from unittest.mock import patch

import pytest


def _save_rank(rank, root):
    import torch
    import torch.distributed as dist
    from tokenizers import Tokenizer, models
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from prime_rl.configs.trainer import CheckpointConfig, WeightCheckpointConfig
    from prime_rl.trainer.ckpt import CheckpointManager, WeightCheckpointManager
    from prime_rl.trainer.runs import Progress
    from prime_rl.utils.elastic_execution import storage
    from prime_rl.utils.elastic_execution.trainer import TrainerContext, TrainerLifecycle

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2")
    dist.init_process_group(
        "gloo", init_method=(root / "gloo").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        torch.manual_seed(37)
        model = LlamaForCausalLM(
            LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)
        )
        optimizer = torch.optim.AdamW(model.parameters())
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        )
        ctx = TrainerContext(
            dict(
                run_uid="r",
                attempt_uid="a",
                generation=0,
                term=1,
                slot_uid="slot",
                pod_uid="pod",
                incarnation="trainer",
                role="trainer",
                restored_step=0,
                control_dir=str(root / "control"),
                scratch_dir=str(root / "scratch"),
                canonical_dir=str(root / "canonical"),
            )
        )
        life = TrainerLifecycle(ctx, rank=rank, world_size=2)
        dcp = CheckpointManager(root, CheckpointConfig())
        hf = WeightCheckpointManager(root, WeightCheckpointConfig())
        dcp.elastic_lifecycle = hf.elastic_lifecycle = life
        for step, case in enumerate(("success", "rank zero write", "rank one read"), start=1):
            life.current_batch = {"step": step}
            path, dest = dcp.get_ckpt_path(step), hf.get_step_path(step)
            ref = ctx.control / f"checkpoint_periodic_{step}.json"
            started, gathered = threading.Event(), threading.Event()
            digest, serialize, mark = storage.artifact_digest, hf.save_to_path, hf.mark_stable

            def read_shard(base, name):
                if base == path and name.endswith(".distcp"):
                    assert threading.current_thread() is not threading.main_thread()
                    started.set()
                    assert gathered.wait(15)
                    if case == "rank one read" and rank == 1:
                        raise OSError(case)
                return digest(base, name)

            def write_weights(*args):
                assert threading.current_thread() is threading.main_thread() and started.wait(15)
                assert not ref.exists() and not (dest / "STABLE").exists()
                gathered.set()
                if case == "rank zero write" and rank == 0:
                    raise OSError(case)
                return serialize(*args)

            def mark_stable(step):
                assert ref.is_file()
                mark(step)

            with (
                patch.object(storage, "artifact_digest", read_shard),
                patch.object(hf, "save_to_path", write_weights),
                patch.object(hf, "mark_stable", mark_stable),
            ):
                if case == "success":
                    dcp.save(step, model, [optimizer], None, Progress(step=step), portable_weights=(hf, tokenizer))
                else:
                    with pytest.raises(RuntimeError, match=case):
                        dcp.save(step, model, [optimizer], None, Progress(step=step), portable_weights=(hf, tokenizer))
            assert ref.exists() == (case == "success")
            assert (dest / "STABLE").exists() == (case == "success")
            dist.barrier()
            assert dest.exists() == (case == "success")
            if case == "success":
                manifest = storage.read_json(storage.read_json(ref)["manifest_path"])
                storage.verify_artifact_manifest(path, manifest["artifacts"])
                restored = LlamaForCausalLM.from_pretrained(dest)
                torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

        # A fixed run resumed from a portable checkpoint writes the owner sidecar
        # on rank zero. Both ranks must receive a disk failure before returning.
        dcp.elastic_lifecycle = None
        dcp.portable_registry = life.registry
        with patch("prime_rl.trainer.checkpoint_owners.save_checkpoint_owners", side_effect=OSError("disk full")):
            with pytest.raises(RuntimeError, match="sidecar write failed: OSError: disk full"):
                dcp.save_to_path(root / "fixed-resave", model, [optimizer], None, Progress(step=4))
        dist.barrier()

        # A failed model collective cannot exchange a local-I/O error on the
        # same group. Rank one unwinds; its peer observes group teardown.
        model_group = dist.new_group(timeout=timedelta(seconds=2))

        def interrupted_gather():
            if rank == 1:
                raise LookupError("model gather interrupted")
            dist.barrier(group=model_group)
            pytest.fail("The peer left the model collective")

        with patch.object(dist, "all_gather_object", side_effect=AssertionError("unexpected error collective")):
            with pytest.raises(LookupError if rank == 1 else RuntimeError):
                storage.distributed_artifact_inventory(
                    path, rank=rank, world_size=2, prepare_local_write=interrupted_gather
                )
    finally:
        dist.destroy_process_group()


def test_paired_checkpoint_preserves_outputs_and_propagates_either_io_failure(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_save_rank, args=(tmp_path,), nprocs=2)
