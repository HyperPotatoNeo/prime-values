# Adapt a task with Reasoning Gym

Does a correctly formatted puzzle answer earn reward if the answer is wrong? To find out, adapt the RG mix recipe to a small dataset and score two candidates on CPU. The task supplies five puzzle families and a grader for each. Start at the repository root with Proximax's locked environment installed. [Native installation](../../skills/install/SKILL.md#native-training-environment) · [RG mix policy recipe](../../configs/native/rg_mix_policy.toml)

## Generate a small dataset

Use a fresh directory for this exercise. These commands generate 16 training puzzles and four held-out puzzles with a fixed seed.

```bash
mkdir -p outputs/rg-tutorial
cp configs/native/rg_mix_policy.toml outputs/rg-tutorial/run.toml
uv run --locked --no-sync python tasks/rg_mix/generate_rg_mix_dataset.py \
  --output outputs/rg-tutorial/data --num-train 16 --num-test 4 --seed 42 --workers 2
```

The generator writes the questions to `dataset/` and their puzzle families and private scoring data to `metadata.json`. It also prints how many puzzles it generated in each family. The generator seed determines which questions enter the dataset. Reuse these files to compare experiments on identical problems. [Dataset definition](../../tasks/rg_mix/rg_mix_shared.py)

In your copy of `run.toml`, replace the existing taskset table with the following block. Substitute the absolute path of the directory you just generated for `dataset_path`.

```toml
[orchestrator.train.env.env.taskset]
id = "rg-mix-v1"
dataset_path = "/absolute/path/to/outputs/rg-tutorial/data"
split = "train"
num_train_examples = 16
num_eval_examples = 4
prompt_text = "Solve the puzzle. Put your final answer inside <answer> and </answer>."
```

Check how the launcher reads your edit.

```bash
uv run --locked proximax @ outputs/rg-tutorial/run.toml --dry-run \
  --output-dir outputs/rg-tutorial/preview
```

Open `orchestrator.json` in the printed config directory. The training environment should select `rg-mix-v1` with your path and prompt. At runtime the taskset loads the first 16 rows. The policy sees the system prompt and puzzle. The task worker keeps the scoring entry private. An evaluation environment can use `split = "eval"` with the same counts to select the last four rows. [Taskset and reward functions](../../tasks/rg_mix/rg_mix_v1/taskset.py)

## Score two answers to the same puzzle

The seeded mix includes cryptarithms. Try the stored solution and a malformed mapping on the first one. Both answers have the requested tags. Predict their scores before running the code.

```bash
uv run --locked --no-sync python - <<'PY'
import json
from pathlib import Path

import reasoning_gym as rg
from rg_mix_v1.scoring import format_reward, response_for_scoring

metadata = json.loads(Path("outputs/rg-tutorial/data/metadata.json").read_text())
row = next(i for i, (variant, _) in enumerate(metadata["entry_map"]) if variant == "cryptarithm")
entry = metadata["entries_cache"][str(row)]
scorer = rg.create_dataset("cryptarithm", seed=1, size=1)
for candidate in (entry["answer"], "?"):
    messages = [{"role": "assistant", "content": f"<answer>{candidate}</answer>"}]
    reward = scorer.score_answer(answer=response_for_scoring(messages), entry=entry)
    print(f"format={format_reward(messages):.1f}, correctness={reward:.1f}")
PY
```

The stored solution scores `1.0` for correctness and the malformed mapping scores `0.0`. Both score `1.0` for format. The task assigns weight one to correctness and zero to format, so the scalar training rewards are one and zero. This exercise uses the same answer extractor and family scorer as the one-turn task. [Answer extraction](../../tasks/rg_mix/rg_mix_v1/scoring.py)

The policy template has been checked for configuration compatibility. For a training run, its 128-token answer budget matters. If all eight answers to a hard puzzle earn the same reward, the group-mean baseline gives all eight zero advantage. Check both the reward distribution and how many samples reach the trainer. [Native RG qualification](../../configs/native/README.md#model-and-dataset) · [From rewards to updates](../learning/from-rewards-to-updates.md) · [Read a run](../experiments/read-a-run.md)
