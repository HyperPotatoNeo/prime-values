"""Check tokens, sampling masks and log probabilities for saved single-branch native text episodes."""

import argparse
import json
from pathlib import Path

import verifiers.v1 as vf

from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.trajectories import materialize_training_data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    files = sorted(a.episodes.glob("episode-*.json"))
    if not files:
        p.error("No saved episodes")
    rows = []
    for path in files:
        episode = vf.WireEpisode.model_validate_json(path.read_text())
        assert episode.ok and len(episode.traces) == 1
        source = episode.traces[0]
        rollout = from_episode(episode)
        materialized = materialize_training_data(rollout, capture_sampled_masks=True, capture_policy_versions=True)
        assert len(materialized.samples) == len(source.branches) == 1
        sample, branch = materialized.samples[0], source.branches[0]
        assert sample.token_ids == branch.token_ids
        assert sample.mask == branch.sampled_mask
        assert sample.logprobs == branch.logprobs
        assert sample.mm_kwargs is None and sample.mm_token_type_ids is None
        rows.append(dict(file=path.name, tokens=len(sample.token_ids), sampled_tokens=sum(sample.mask)))
    result = dict(episodes=len(rows), sampled_tokens=sum(r["sampled_tokens"] for r in rows), rows=rows)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))


if __name__ == "__main__":
    main()
