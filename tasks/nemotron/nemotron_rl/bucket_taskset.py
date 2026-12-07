"""Infinite native taskset: every group starts with a fresh IID question draw."""

from pathlib import Path

import verifiers.v1 as vf
from pydantic import Field
from verifiers.v1.task import TaskTimeout

from .buckets import WEIGHTS, draws, membership
from .dataset import load_full_dataset
from .taskset import ProofConfig, ProofData, ProofDatasetConfig, ProofTask


class BucketConfig(ProofDatasetConfig):
    membership_path: Path
    membership_sha256: str
    seed: int
    weights: tuple[float, float, float, float, float] = WEIGHTS
    task: ProofConfig = Field(default_factory=ProofConfig)


class BucketTaskset(vf.Taskset[ProofTask, BucketConfig]):
    INFINITE = True

    def load(self):
        pools = membership(
            self.config.membership_path,
            self.config.membership_sha256,
            load_full_dataset(self.config.dataset_path, self.config.dataset_sha256),
        )
        for draw, (bucket, row) in enumerate(draws(pools, self.config.seed, self.config.weights)):
            yield ProofTask(
                ProofData(
                    idx=draw,
                    proof_attempt_id="" if self.config.task.sol_reward_probability else None,
                    id=f"{row['problem_uuid']}:draw-{draw}",
                    timeout=TaskTimeout(agent=7200, scoring=7200),
                    problem=row["problem"],
                    problem_uuid=row["problem_uuid"],
                    prompt=row["prompt"],
                    difficulty_bucket=bucket,
                ),
                self.config.task,
            )
