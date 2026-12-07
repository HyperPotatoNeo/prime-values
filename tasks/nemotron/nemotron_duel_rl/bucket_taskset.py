"""IID bucket draws with distinct group identities and the Duel RL protocol."""

from pathlib import Path

import verifiers.v1 as vf
from nemotron_rl.buckets import WEIGHTS, draws, membership
from nemotron_rl.dataset import load_full_dataset
from verifiers.v1.task import TaskTimeout

from .taskset import DuelRLData, DuelRLTask, DuelRLTasksetConfig


class DuelBucketConfig(DuelRLTasksetConfig):
    membership_path: Path
    membership_sha256: str
    seed: int
    weights: tuple[float, float, float, float, float] = WEIGHTS


class DuelBucketTaskset(vf.Taskset[DuelRLTask, DuelBucketConfig]):
    INFINITE = True

    def load(self):
        pools = membership(
            self.config.membership_path,
            self.config.membership_sha256,
            load_full_dataset(self.config.dataset_path, self.config.dataset_sha256),
        )
        for draw, (bucket, row) in enumerate(draws(pools, self.config.seed, self.config.weights)):
            yield DuelRLTask(
                DuelRLData(
                    idx=draw,
                    id=f"{row['problem_uuid']}:draw-{draw}",
                    problem=row["problem"],
                    problem_uuid=row["problem_uuid"],
                    prompt=row["prompt"],
                    difficulty_bucket=bucket,
                    timeout=TaskTimeout(agent=7200 * len(self.config.task.duel_rl.roles), scoring=7200),
                ),
                self.config.task,
            )
