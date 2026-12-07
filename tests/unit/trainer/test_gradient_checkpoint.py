"""Checkpoint compatibility of the effective gradient-clipping threshold (Linux, CPU only).

Every cut is written by the real CheckpointManager DCP writer, and the oracle reads the committed
`training_config.gradient_clipping` leaf back independently of the guard under test.
"""

import json

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint import FileSystemReader

from prime_rl.configs.sft import SFTCheckpointConfig, SFTConfig
from prime_rl.configs.trainer import AdamWConfig, CheckpointConfig, ModelConfig, TrainerConfig
from prime_rl.configs.value import ValueCheckpointConfig, ValueFunctionConfig
from prime_rl.trainer.ckpt import CheckpointManager
from prime_rl.trainer.distributed.grad_norm import clip_grad_norm_
from prime_rl.trainer.gradient_checkpoint import check_checkpoint_gradient_clipping
from prime_rl.trainer.parallel_dims import ParallelDims
from prime_rl.trainer.rl.head_checkpoint import bind_fixed_head
from prime_rl.trainer.runs import Progress
from prime_rl.trainer.sft.checkpoint import resolve_sft_checkpoint
from prime_rl.value.trainer import ValueTrainerRuntime

LEAF = "training_config.gradient_clipping"
STEP = 5
LEGACY = None  # a cut written with CheckpointManager.gradient_clipping left at its opted-out default


class SetupReached(Exception):
    """Raised by the patched setup_value_model; deliberately not a ValueError."""


def dims():
    return ParallelDims(world_size=2, ep=2, pp=1, dp_shard=2, dp_replicate=1, cp=1, mesh_device_type="cpu")


def deepep_model():
    return ModelConfig(ep=2, ep_comm_backend="deepep")


def write_cut(root, step, clipping):
    manager = CheckpointManager(root, CheckpointConfig(weights=None))
    manager.gradient_clipping = clipping
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    path = manager.get_ckpt_path(step)
    manager.save_to_path(path, model, [optimizer], scheduler, Progress(step=step))
    manager.mark_stable(step)
    return path


def committed_clipping(path):
    if LEAF not in FileSystemReader(path).read_metadata().state_dict_metadata:
        return LEGACY
    state = {"training_config": {"gradient_clipping": b""}}
    dcp.load(state, storage_reader=FileSystemReader(path), no_dist=True)
    return json.loads(state["training_config"]["gradient_clipping"])


@pytest.mark.parametrize("clipping", [LEGACY, ("deepep", 0.0), ("deepep", None), ("torch", 1.0)])
def test_real_writer_commits_exact_record(tmp_path, clipping):
    saved = committed_clipping(write_cut(tmp_path, STEP, clipping))
    if clipping is LEGACY:
        assert saved is LEGACY
    else:
        assert saved == {"backend": clipping[0], "max_norm": clipping[1]}
        assert (saved["max_norm"] is None) == (clipping[1] is None)  # zero and disabled stay distinct


GUARD_MATRIX = [
    # saved record, destination backend, destination max_norm, accepted
    (LEGACY, "deepep", None, True),
    (LEGACY, "deepep", 1.0, False),
    (LEGACY, "deepep", 0.0, False),
    (LEGACY, "torch", 1.0, True),
    (LEGACY, "torch", None, True),
    (("deepep", 1.0), "deepep", 1.0, True),
    (("deepep", 1.0), "deepep", 2.0, False),
    (("deepep", 1.0), "deepep", None, False),
    (("deepep", 0.0), "deepep", 0.0, True),
    (("deepep", 0.0), "deepep", None, False),
    (("deepep", None), "deepep", None, True),
    (("deepep", None), "deepep", 0.0, False),
    (("deepep", 1.0), "torch", 1.0, True),
    (("deepep", 1.0), "torch", 2.0, False),
    (("torch", 1.0), "deepep", 1.0, True),
    (("torch", 1.0), "deepep", 0.5, False),
    (("torch", 1.0), "torch", 0.5, True),
    (("torch", 1.0), "torch", None, True),
]


@pytest.mark.parametrize("saved, backend, max_norm, accepted", GUARD_MATRIX)
def test_guard_matrix(tmp_path, saved, backend, max_norm, accepted):
    path = write_cut(tmp_path, STEP, saved)
    reader = FileSystemReader(path)
    for extra in ({}, {"reader": reader, "metadata": reader.read_metadata()}):
        if accepted:
            check_checkpoint_gradient_clipping(path, backend, max_norm, **extra)
        else:
            with pytest.raises(ValueError, match="null" if saved is LEGACY else None):
                check_checkpoint_gradient_clipping(path, backend, max_norm, **extra)


ENTRY_CASES = [
    # saved record, explicit optimizer kwargs ({} means the serialized default 1.0), accepted
    pytest.param(LEGACY, {}, False, id="legacy-default-blocked"),
    pytest.param(LEGACY, {"max_norm": None}, True, id="legacy-null-accepted"),
    pytest.param(("deepep", 0.0), {"max_norm": None}, False, id="tagged-zero-is-not-null"),
    pytest.param(("torch", 1.0), {}, True, id="tagged-torch-to-deepep-match"),
]


def launched_json(config, optim_kwargs):
    """What a parent launcher hands the worker: resolved JSON with defaults written out."""
    payload = config.model_dump_json()
    assert json.loads(payload)["optim"]["max_norm"] == optim_kwargs.get("max_norm", 1.0)
    return payload


def rl_config(root, optim_kwargs, resume_step=STEP):
    config = TrainerConfig(
        model=deepep_model(),
        optim=AdamWConfig(**optim_kwargs),
        ckpt=CheckpointConfig(resume_step=resume_step, weights=None),
        output_dir=root,
    )
    return TrainerConfig.model_validate_json(launched_json(config, optim_kwargs))


def sft_config(root, optim_kwargs, resume_step=STEP):
    config = SFTConfig(
        model=deepep_model(),
        optim=AdamWConfig(**optim_kwargs),
        ckpt=SFTCheckpointConfig(resume_step=resume_step, skip_dataloader=True),
        output_dir=root,
    )
    return SFTConfig.model_validate_json(launched_json(config, optim_kwargs))


def value_config(root, optim_kwargs, resume_step=STEP):
    config = ValueFunctionConfig(
        model=deepep_model(),
        optim=AdamWConfig(**optim_kwargs),
        ckpt=ValueCheckpointConfig(resume_step=resume_step),
        output_dir=root,
    )
    return ValueFunctionConfig.model_validate_json(launched_json(config, optim_kwargs))


@pytest.fixture
def value_setup_calls(monkeypatch):
    calls = []

    def reached(*args, **kwargs):
        calls.append(args)
        raise SetupReached

    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    monkeypatch.setattr("prime_rl.value.trainer.setup_value_model", reached)
    return calls


@pytest.mark.parametrize("saved, optim_kwargs, accepted", ENTRY_CASES)
def test_rl_bind_fixed_head(tmp_path, saved, optim_kwargs, accepted):
    write_cut(tmp_path, STEP, saved)
    trainer = rl_config(tmp_path, optim_kwargs)
    if accepted:
        assert bind_fixed_head({"trainer": trainer}, trainer) == STEP
    else:
        with pytest.raises(ValueError, match="null" if saved is LEGACY else None):
            bind_fixed_head({"trainer": trainer}, trainer)


@pytest.mark.parametrize("saved, optim_kwargs, accepted", ENTRY_CASES)
def test_sft_resolve_checkpoint(tmp_path, saved, optim_kwargs, accepted):
    path = write_cut(tmp_path, STEP, saved)
    config = sft_config(tmp_path, optim_kwargs)
    if accepted:
        assert resolve_sft_checkpoint(config) == (STEP, path)
    else:
        with pytest.raises(ValueError, match="null" if saved is LEGACY else None):
            resolve_sft_checkpoint(config)


@pytest.mark.parametrize("saved, optim_kwargs, accepted", ENTRY_CASES)
def test_value_runtime_checks_before_model_setup(tmp_path, value_setup_calls, saved, optim_kwargs, accepted):
    write_cut(tmp_path, STEP, saved)
    config = value_config(tmp_path, optim_kwargs)
    if accepted:
        with pytest.raises(SetupReached):
            ValueTrainerRuntime(config, dims())
        assert len(value_setup_calls) == 1
    else:
        with pytest.raises(ValueError, match="null" if saved is LEGACY else None):
            ValueTrainerRuntime(config, dims())
        assert value_setup_calls == []


def test_fresh_runs_with_default_clipping_are_unaffected(tmp_path, value_setup_calls):
    trainer = rl_config(tmp_path / "rl", {}, resume_step=-1)
    assert bind_fixed_head({"trainer": trainer}, trainer) is None
    assert resolve_sft_checkpoint(sft_config(tmp_path / "sft", {}, resume_step=-1)) == (None, None)
    with pytest.raises(SetupReached):
        ValueTrainerRuntime(value_config(tmp_path / "value", {}, resume_step=-1), dims())


def test_sft_clipping_rejection_preserves_newer_checkpoint(tmp_path):
    selected = write_cut(tmp_path, STEP, LEGACY)
    # Newer incomplete role path: an interrupted shard only, no .metadata or STABLE,
    # so _resolve_step(-1) skips it and falls back to the last complete older step.
    newer = tmp_path / "checkpoints" / f"step_{STEP + 2}" / "trainer"
    newer.mkdir(parents=True)
    (newer / "shard_0.interrupted").write_bytes(b"interrupted")
    before = sorted((p.relative_to(newer), p.stat().st_size) for p in newer.rglob("*") if p.is_file())
    with pytest.raises(ValueError, match="null"):
        resolve_sft_checkpoint(sft_config(tmp_path, {}, resume_step=-1), archive_incomplete=True)
    assert sorted((p.relative_to(newer), p.stat().st_size) for p in newer.rglob("*") if p.is_file()) == before
    # Control: the same call with a compatible threshold does archive the newer trainer path, so the check ran first.
    accepted = resolve_sft_checkpoint(sft_config(tmp_path, {"max_norm": None}, resume_step=-1), archive_incomplete=True)
    assert accepted == (STEP, selected)
    assert not newer.exists()


def test_deepep_clipping_rejects_non_default_process_group(monkeypatch):
    module = nn.Linear(2, 2)
    for parameter in module.parameters():
        parameter.grad = torch.full_like(parameter, 100.0)

    def forbidden(*args, **kwargs):
        raise AssertionError("all_reduce was reached before the process group check")

    monkeypatch.setattr(dist, "get_world_size", lambda *args, **kwargs: 4)
    monkeypatch.setattr(dist, "all_reduce", forbidden)
    with pytest.raises(ValueError, match="default process group"):
        clip_grad_norm_(module.parameters(), 1.0, parallel_dims=dims(), ep_comm_backend="deepep")
    assert all(torch.equal(p.grad, torch.full_like(p, 100.0)) for p in module.parameters())
