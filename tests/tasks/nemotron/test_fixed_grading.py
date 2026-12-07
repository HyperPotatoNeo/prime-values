import tomllib

import pytest
import tomli_w

from prime_rl.configs.orchestrator import OrchestratorConfig


def config(root, **task):
    return OrchestratorConfig(
        output_dir=root,
        batch_size=8,
        group_size=8,
        ckpt={"resume_step": -1},
        train={"env": [{"env": {"taskset": {"id": "nemotron_rl", "dataset_path": "train.jsonl", "task": task}}}]},
    )


def grading(document):
    return document["train"]["env"][0]["env"]["taskset"]["task"]


@pytest.mark.parametrize("shared", [False, True])
def test_standalone_resolves_actual_checkpoint_before_overwriting_grading(tmp_path, shared):
    from prime_rl.orchestrator.ckpt import CheckpointManager, save_progress
    from prime_rl.orchestrator.orchestrator import Orchestrator
    from prime_rl.orchestrator.types import Progress

    source = config(tmp_path).model_dump(mode="json", exclude_none=True)
    del grading(source)["sol_reasoning_effort"]
    path = tmp_path / "control/orch.toml"
    path.parent.mkdir()
    path.write_text(tomli_w.dumps(source))

    def start(**task):
        candidate = config(tmp_path, **task)
        candidate.ckpt.shared_adapter = shared
        runtime = Orchestrator.__new__(Orchestrator)
        runtime.config, runtime.execution_context = candidate, None
        runtime.ckpt_manager = CheckpointManager(tmp_path, candidate.ckpt)
        try:
            runtime.publish_discovery()
        finally:
            runtime.ckpt_manager.close()
        return grading(tomllib.loads(path.read_text()))["sol_reasoning_effort"]

    assert start() == "medium"  # -1 with no cut is fresh even if the directory has old discovery.
    path.write_text(tomli_w.dumps(source))
    cut = tmp_path / "checkpoints/step_4"
    save_progress(cut / "orchestrator", Progress(step=4))
    if shared:
        (cut / "STABLE").touch()
        (cut / "trainer").mkdir()
        (cut / "trainer/rank_0.pt").touch()
    with pytest.raises(ValueError, match="effort"):
        start(sol_reasoning_effort="medium")
    assert "sol_reasoning_effort" not in grading(tomllib.loads(path.read_text()))
    assert start() == "high"
    path.unlink()
    with pytest.raises(ValueError, match="explicitly"):
        start()
    assert start(sol_reasoning_effort="low") == "low"
