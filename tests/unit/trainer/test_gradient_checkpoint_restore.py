from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from prime_rl.configs.trainer import CheckpointConfig
from prime_rl.trainer.ckpt import setup_ckpt_managers
from prime_rl.trainer.gradient_checkpoint import encode_gradient_clipping
from prime_rl.trainer.multi_ckpt import MultiCheckpointManager
from prime_rl.trainer.runs import Progress

SAVED_GRADIENT_CLIPPING = ("deepep", None)
REQUESTED_GRADIENT_CLIPPING = ("deepep", 1.0)
RESUME_STEP = 7


def _warmed_linear(
    weight_value: float, bias_value: float
) -> tuple[nn.Linear, torch.optim.AdamW, torch.optim.lr_scheduler.StepLR]:
    """Build a deterministically initialized model whose AdamW state is non-empty."""
    model = nn.Linear(4, 4)
    with torch.no_grad():
        model.weight.fill_(weight_value)
        model.bias.fill_(bias_value)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    model(torch.ones(2, 4)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    return model, optimizer, scheduler


def test_checkpoint_manager_load_from_path_guards_gradient_clipping(tmp_path: Path) -> None:
    output_dir = tmp_path / "direct_load"

    save_manager, _ = setup_ckpt_managers(output_dir, CheckpointConfig(weights=None))
    assert save_manager is not None
    save_manager.gradient_clipping = SAVED_GRADIENT_CLIPPING

    save_model, save_optimizer, save_scheduler = _warmed_linear(0.5, 0.25)
    save_scheduler.step()
    saved_weight = save_model.weight.detach().clone()
    saved_bias = save_model.bias.detach().clone()

    step_dir = output_dir / "checkpoints" / "step_3"
    trainer_dir = step_dir / "trainer"
    trainer_dir.mkdir(parents=True, exist_ok=True)
    save_manager.save_to_path(trainer_dir, save_model, [save_optimizer], save_scheduler, Progress(step=3))
    (step_dir / "STABLE").touch()

    load_manager, _ = setup_ckpt_managers(output_dir, CheckpointConfig(weights=None))
    assert load_manager is not None

    load_model, load_optimizer, load_scheduler = _warmed_linear(-0.5, -0.25)
    with torch.no_grad():
        load_model.weight.zero_()
        load_model.bias.zero_()
    before_weight = load_model.weight.detach().clone()
    before_bias = load_model.bias.detach().clone()
    assert not torch.equal(before_weight, saved_weight)
    assert not torch.equal(before_bias, saved_bias)

    load_progress = Progress(step=0)
    before_step = load_progress.step
    assert before_step == 0

    # Requested threshold differs from the saved one: the load must be refused
    # before any model or progress state is touched.
    load_manager.gradient_clipping = REQUESTED_GRADIENT_CLIPPING
    with pytest.raises(ValueError, match=r"optim\.max_norm=None"):
        load_manager.load_from_path(trainer_dir, load_model, [load_optimizer], load_scheduler, load_progress)
    assert torch.equal(load_model.weight, before_weight)
    assert torch.equal(load_model.bias, before_bias)
    assert load_progress.step == before_step
    assert load_progress.step == 0

    # Requested threshold matches the saved one: the same checkpoint is admitted.
    load_manager.gradient_clipping = SAVED_GRADIENT_CLIPPING
    load_manager.load_from_path(trainer_dir, load_model, [load_optimizer], load_scheduler, load_progress)
    assert torch.equal(load_model.weight, saved_weight)
    assert torch.equal(load_model.bias, saved_bias)
    assert load_progress.step == 3


def _rank_restore_gradient_clipping(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(root / "gloo").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        before_progress = Progress(step=0)
        ckpt = MultiCheckpointManager.__new__(MultiCheckpointManager)
        ckpt.gradient_clipping = REQUESTED_GRADIENT_CLIPPING
        ckpt.multi_run_manager = Mock(
            config={
                0: SimpleNamespace(
                    ckpt=SimpleNamespace(resume_step=RESUME_STEP),
                    model=SimpleNamespace(ep=2, ep_comm_backend="deepep"),
                    optim=SimpleNamespace(max_norm=1.0),
                )
            },
            idx_2_id={0: "adapter"},
            progress={0: before_progress},
        )
        param = torch.zeros(1)
        ckpt.multi_run_manager.get_named_parameters_for_run.return_value = [("adapter", param)]
        ckpt.managers = [Mock(gradient_clipping=REQUESTED_GRADIENT_CLIPPING)]
        ckpt.managers[0].get_ckpt_path.return_value = root
        ckpt.world = SimpleNamespace(rank=rank, world_size=2)
        ckpt.logger = Mock()

        # Every rank must surface the same rank-0 failure, not its own local view.
        with pytest.raises(RuntimeError, match=r"rank 0: ValueError:.*optim.max_norm=None"):
            ckpt.load_run(0, SimpleNamespace(optimizers=[None]), SimpleNamespace(schedulers=[None]))

        assert torch.equal(param, torch.zeros(1))
        assert ckpt.multi_run_manager.progress[0] is before_progress
        assert before_progress.step == 0
    finally:
        dist.destroy_process_group()


def test_multi_checkpoint_manager_load_run_guards_gradient_clipping_gloo(tmp_path: Path) -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is not available")

    encoded = encode_gradient_clipping(*SAVED_GRADIENT_CLIPPING)
    for rank in range(2):
        torch.save(
            {
                "model": {"adapter": torch.ones(1)},
                "optimizer": None,
                "scheduler": None,
                "progress": Progress(step=RESUME_STEP),
                "gradient_clipping": encoded,
            },
            tmp_path / f"rank_{rank}.pt",
        )

    mp.spawn(_rank_restore_gradient_clipping, args=(tmp_path,), nprocs=2, join=True)
