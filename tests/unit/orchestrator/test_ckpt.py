import pytest
import torch

from prime_rl.configs.orchestrator import CheckpointConfig
from prime_rl.orchestrator.ckpt import CheckpointManager
from prime_rl.orchestrator.types import Progress
from prime_rl.utils.pathing import open_adapter_lease


@pytest.mark.parametrize(
    ("selector", "target", "error"),
    [
        (7, 5, "step 7 has no completed STABLE cut"),
        (7, 10, "step 7 has no completed STABLE cut"),
        (2, 2, "Checkpoint step 2 already reaches max_steps=2"),
        (-1, 2, "Checkpoint step 2 already reaches max_steps=2"),
    ],
)
def test_shared_registration_validates_committed_cut_before_fencing(tmp_path, selector, target, error):
    previous = CheckpointManager(tmp_path, CheckpointConfig())
    previous.register_attempt(b"previous discovery")
    trainer = tmp_path / "checkpoints/step_2/trainer"
    trainer.mkdir(parents=True)
    (trainer / "READY").write_text(previous.attempt_id)
    previous.save(Progress(step=3), 2)
    assert (trainer.parent / "STABLE").is_file()
    # Historical trainers could write STABLE before the orchestrator finished its half.
    unfinished = tmp_path / "checkpoints/step_7"
    unfinished.mkdir()
    (unfinished / "STABLE").touch()
    previous.close()
    queued = tmp_path / "rollouts/step_3"
    queued.mkdir(parents=True)
    candidate = CheckpointManager(tmp_path, CheckpointConfig(resume_step=selector))
    with open_adapter_lease(tmp_path), pytest.raises(ValueError, match=error):
        candidate.register_attempt(b"replacement discovery", max_steps=target)
    assert (tmp_path / ".checkpoint-attempt").read_text() == previous.attempt_id
    assert (tmp_path / "control/orch.toml").read_bytes() == b"previous discovery"
    assert not (tmp_path / "control/evicted.txt").exists()
    assert queued.is_dir()


def test_orchestrator_checkpoint_round_trips_algorithm_state(tmp_path):
    manager = CheckpointManager(tmp_path, CheckpointConfig())
    progress = Progress(step=3, total_tokens=17)
    algorithm_states = {"train": {"adaptive_baseline": {"rho": 0.4}}}
    manager.save(progress, 3, algorithm_states=algorithm_states)

    restored = Progress()
    loaded_states = manager.load(restored, 3)

    assert restored == progress
    assert loaded_states == algorithm_states


def test_skip_progress_still_restores_algorithm_state(tmp_path):
    manager = CheckpointManager(tmp_path, CheckpointConfig(skip_progress=True))
    algorithm_states = {"train": {"adaptive_baseline": {"rho": 0.2}}}
    manager.save(Progress(step=8), 8, algorithm_states=algorithm_states)

    restored = Progress(step=1)
    assert manager.load(restored, 8) == algorithm_states
    assert restored.step == 1


def test_legacy_progress_only_checkpoint_loads_with_empty_algorithm_state(tmp_path):
    manager = CheckpointManager(tmp_path, CheckpointConfig())
    path = manager.get_ckpt_path(4)
    path.mkdir(parents=True)
    with open(path / "progress.pt", "wb") as handle:
        torch.save({"progress": Progress(step=4, total_samples=9)}, handle)

    restored = Progress()
    assert manager.load(restored, 4) == {}
    assert restored.step == 4
    assert restored.total_samples == 9


def test_failed_save_preserves_previous_progress_and_algorithm_state(tmp_path):
    manager = CheckpointManager(tmp_path, CheckpointConfig())
    manager.save(Progress(step=3), 3, algorithm_states={"train": {"rho": 0.4}})
    path = manager.get_ckpt_path(3) / "progress.pt"
    original = path.read_bytes()
    # A real serialization failure after opening the output must not truncate
    # the previous checkpoint, including its adaptive controller state.
    with pytest.raises((AttributeError, TypeError)):
        manager.save(Progress(step=9), 3, algorithm_states={"train": {"unserializable": lambda: None}})
    assert path.read_bytes() == original
    assert list(path.parent.glob("*.tmp")) == []
    restored = Progress()
    assert manager.load(restored, 3) == {"train": {"rho": 0.4}}
    assert restored.step == 3
