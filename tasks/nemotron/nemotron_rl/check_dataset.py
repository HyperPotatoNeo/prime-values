"""Check every ordinary Nemotron proof prompt against a local Qwen3.5 tokenizer and training budget."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from .dataset import SHA256, load_full_dataset


def check_dataset(
    dataset: Path, snapshot: Path, output_tokens: int, sequence_length: int, sha256: str | None = None
) -> dict:
    from renderers.qwen35 import Qwen35Renderer
    from transformers import AutoTokenizer

    from .taskset import NemotronTaskset, ProofConfig, ProofTasksetConfig

    if output_tokens < 1 or sequence_length < 1:
        raise ValueError("Output token budget and sequence length must both be positive")
    if not snapshot.is_dir():
        raise ValueError(f"Expected a local tokenizer snapshot directory: {snapshot}")
    rows = load_full_dataset(dataset, sha256)
    tasks = NemotronTaskset(
        ProofTasksetConfig(
            dataset_path=dataset, dataset_sha256=SHA256 if sha256 is None else sha256, task=ProofConfig(sol_mode="off")
        )
    ).load()
    prompts = {row["problem_uuid"]: row["prompt"] for row in rows}
    if len(tasks) != len(rows) or {task.data.id for task in tasks} != prompts.keys():
        raise ValueError("Task IDs differ from the pinned problem set")

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    renderer = Qwen35Renderer(tokenizer)
    total_tokens = max_tokens = 0
    longest = None
    for task in tasks:
        data = task.data
        if (data.timeout.agent, data.timeout.scoring) != (7200, 7200):
            raise ValueError(f"Unexpected task timeouts for {data.id}")
        expected = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompts[data.id]}],
            tokenize=True,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        if isinstance(expected, Mapping):
            expected = expected["input_ids"]
        actual = renderer.render([{"role": "user", "content": data.prompt}], add_generation_prompt=True).token_ids
        if list(actual) != list(expected):
            raise ValueError(f"Native prompt differs from Qwen's thinking template for {data.id}")
        total_tokens += len(actual)
        if len(actual) > max_tokens:
            max_tokens, longest = len(actual), data.id

    required = max_tokens + output_tokens
    if required > sequence_length:
        raise ValueError(
            f"Problem {longest} needs {max_tokens} prompt tokens + {output_tokens} output tokens = {required}, "
            f"exceeding the sequence length {sequence_length} by {required - sequence_length}"
        )
    return {
        "rows": len(rows),
        "native_prompt_matches": len(tasks),
        "max_prompt_tokens": max_tokens,
        "mean_prompt_tokens": total_tokens / len(rows),
        "longest_problem_uuid": longest,
        "output_tokens": output_tokens,
        "max_with_output_budget": required,
        "trainer_sequence_length": sequence_length,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--dataset-sha256", help="Expected SHA-256 of the JSONL input")
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output-tokens", required=True, type=int)
    parser.add_argument("--sequence-length", required=True, type=int)
    args = parser.parse_args()
    try:
        result = check_dataset(
            args.dataset, args.snapshot, args.output_tokens, args.sequence_length, args.dataset_sha256
        )
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
