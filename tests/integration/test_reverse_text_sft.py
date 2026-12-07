import re
import tomllib
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch.distributed.checkpoint import load

pytestmark = [pytest.mark.slow, pytest.mark.gpu]


def assert_loss_decreases(trainer_log: Path):
    text = re.sub(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])", "", trainer_log.read_text())
    losses = [
        float(match[1])
        for line in text.splitlines()
        if "SUCCESS" in line and "Step" in line and (match := re.search(r"Loss:?\s+(\d+\.\d{4})", line))
    ]
    assert len(losses) >= 2, f"Need at least two logged step losses in {trainer_log}, found {losses}"
    assert losses[-1] < losses[0], f"Loss changed from {losses[0]} to {losses[-1]} in {trainer_log}"


def assert_adapter_checkpoint(adapter_dir: Path):
    assert (adapter_dir / "adapter_config.json").is_file()
    state_dict = {}
    for shard in adapter_dir.glob("*.safetensors"):
        state_dict.update(load_file(shard, device="cpu"))
    assert state_dict
    assert all(".0.weight" not in key for key in state_dict)
    assert any(key.endswith("lora_A.weight") for key in state_dict)
    assert all(key.startswith("base_model.model.") for key in state_dict)


def assert_checkpoint_progress(directory: Path, step: int, data: dict):
    checkpoint = directory / f"checkpoints/step_{step}/trainer"
    state = {"app": {"progress": {"step": 0, "total_tokens": 0, "total_samples": 0}}}
    load(state, checkpoint_id=checkpoint, no_dist=True)
    # Every data rank visits its own residue class of source rows before packing.
    cursors = sorted((checkpoint / "dataloader").glob("rank_*.pt"))
    assert len(cursors) == 2
    entries = 0
    for rank, cursor in enumerate(cursors):
        row = torch.load(cursor, weights_only=False)["dataset_state"]["dataset"]["step"]
        entries += (row + 1 - rank) // 2
    assert state["app"]["progress"] == {
        "step": step,
        "total_tokens": step * data["batch_size"] * data["seq_len"],
        "total_samples": entries,
    }


@pytest.mark.parametrize("workload", ["reverse_text_sft", "reverse_text_sft_lora"])
def test_train_and_resume(workload, branch_name, wandb_project, output_dir: Path, run_process, subtests):
    directory = output_dir / workload
    name = f"test-{workload.replace('_', '-')}:{branch_name}"

    for stage, step in (("start", 5), ("resume", 10)):
        config = Path(f"configs/ci/integration/{workload}/{stage}.toml")
        command = [
            "uv",
            "run",
            "--locked",
            "sft",
            "@",
            str(config),
            "--deployment.num-gpus",
            "2",
            "--wandb.project",
            wandb_project,
            "--wandb.name",
            name if stage == "start" else f"{name}-resume",
            "--output-dir",
            str(directory),
        ]
        if stage == "start":
            command.append("--clean-output-dir")
            if workload == "reverse_text_sft":
                command.extend(["--ckpt.interval", "4"])
        result = run_process(command, timeout=300)
        assert result.returncode == 0, f"{workload} {stage} exited {result.returncode}. See {directory}"
        with subtests.test(stage=stage, check="loss"):
            assert_loss_decreases(directory / "logs/trainer.log")
        if workload == "reverse_text_sft":
            data = tomllib.loads(config.read_text())["data"]
            for cut in (4, step) if stage == "start" else (step,):
                with subtests.test(stage=stage, checkpoint=cut):
                    assert_checkpoint_progress(directory, cut, data)
        if workload == "reverse_text_sft_lora":
            with subtests.test(stage=stage, check="adapter checkpoint"):
                assert_adapter_checkpoint(directory / f"weights/step_{step}/lora_adapters")
