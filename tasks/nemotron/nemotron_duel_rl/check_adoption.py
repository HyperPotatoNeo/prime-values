"""Isolated between-turn weight adoption and versioned-prefix-cache audit.

Requires an idle owned native base-model server with versioned caching enabled.
This does not exercise the orchestrator's automatic dispatch/restart lifecycle.
"""

import argparse
import asyncio
import gzip
import json
import time
from dataclasses import asdict
from pathlib import Path

import httpx
from nemotron_rl.dataset import load_full_dataset
from renderers.configs import Qwen35RendererConfig
from renderers.qwen35 import Qwen35Renderer
from transformers import AutoTokenizer

from nemotron_duel_rl.protocol import Turn, base_prompt, extract_visible, turn_prefix
from prime_rl.utils.client import update_weights


async def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(a.snapshot)
    renderer = Qwen35Renderer(tokenizer, Qwen35RendererConfig(enable_thinking=True))
    rows = load_full_dataset(a.dataset, a.dataset_sha256)
    if not 0 <= a.question_index < len(rows):
        raise ValueError("Question index is outside the pinned proof dataset")
    task = rows[a.question_index]
    base = base_prompt(tokenizer, task["prompt"])
    rows = []
    async with httpx.AsyncClient(base_url=a.url, timeout=7200) as client:
        response = await client.get("/weight_info")
        response.raise_for_status()
        initial = response.json()["weight_version"]
        step = 0 if initial == "default" else int(initial)

        async def adopt(path):
            nonlocal step
            step += 1
            started = time.monotonic()
            # The production client never retries an ambiguous reload and only
            # resumes after successful adoption. Leave a failed receiver paused.
            await update_weights([client], weight_dir=path, step=step)
            response = await client.get("/weight_info")
            response.raise_for_status()
            assert response.json()["weight_version"] == str(step)
            return {"path": str(path), "version": step, "seconds": time.monotonic() - started}

        async def generate(name, prompt, salt, budget=65536):
            request = {
                "model": str(a.snapshot),
                "token_ids": prompt,
                "cache_salt": salt,
                "stream": False,
                "sampling_params": {
                    "temperature": 1,
                    "top_p": 1,
                    "top_k": -1,
                    "min_p": 0,
                    "presence_penalty": 0,
                    "frequency_penalty": 0,
                    "repetition_penalty": 1,
                    "max_tokens": budget,
                    "seed": 2026111120,
                    "logprobs": 1,
                    "skip_special_tokens": False,
                    "stop_token_ids": renderer.get_stop_token_ids(),
                },
            }
            assert len(prompt) + budget <= 196608
            with gzip.open(a.output / f"{name}-request.json.gz", "wt") as f:
                json.dump(request, f)
            response = await client.post("/inference/v1/generate", json=request)
            response.raise_for_status()
            raw = response.json()
            with gzip.open(a.output / f"{name}-response.json.gz", "wt") as f:
                json.dump(raw, f)
            return raw

        def cached(raw):
            return (raw["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)

        for mode in ("full", "visible_only", "own_thinking"):
            if mode != "full":
                await adopt(a.snapshot)
            turns = []
            salt = "surviving-duel-group-" + mode
            adoption = None
            for i, role in enumerate(("proposer", "adversary", "proposer")):
                prompt = turn_prefix(tokenizer, base, turns, role, mode)
                if i == 1:
                    # Explicit one-token cache probes, not RL actions. Populate
                    # the exact next-turn prefix under the old weights.
                    await generate(mode + "-cache-prime", prompt, salt, budget=1)
                    warm = await generate(mode + "-cache-warm", prompt, salt, budget=1)
                    assert cached(warm) > 0, "Probe did not establish old-version prefix reuse"
                    adoption = await adopt(a.updated_weights)
                raw = await generate(f"{mode}-turn-{i}", prompt, salt)
                choice = raw["choices"][0]
                output = choice["token_ids"]
                assert output and len(output) <= 65536
                spans = choice["weight_versions"]
                assert spans and all(
                    s["version"] == (initial if i == 0 and mode == "full" else str(step)) for s in spans
                )
                turns.append(Turn(role, prompt, output, extract_visible(tokenizer, output), i))
                if i == 1:
                    assert cached(raw) == 0, "New turn reused a prefix from older weights"
                    cold = await generate(mode + "-cold-reference", prompt, salt + "-cold", budget=1)
                    assert cached(cold) == 0
                    first = cold["choices"][0]
                    assert first["token_ids"][0] == output[0], "Matched cold-cache first token differs"
                    delta = abs(
                        first["logprobs"]["content"][0]["logprob"] - choice["logprobs"]["content"][0]["logprob"]
                    )
                    assert delta < 0.03, delta
                    adoption.update(
                        old_cached_tokens=cached(warm),
                        new_cached_tokens=cached(raw),
                        cold_first_token_logprob_abs=delta,
                    )
            row = {
                "mode": mode,
                "problem": task["problem"],
                "adoption": adoption,
                "turns": [asdict(t) for t in turns],
                "visible": [tokenizer.decode(t.visible_ids, skip_special_tokens=False) for t in turns],
            }
            with gzip.open(a.output / f"{mode}-episode.json.gz", "wt") as f:
                json.dump(row, f)
            rows.append(
                {
                    "mode": mode,
                    "adoption": adoption,
                    "input_lengths": [len(t.prompt_ids) for t in turns],
                    "output_lengths": [len(t.output_ids) for t in turns],
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    (a.output / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "dataset", "updated-weights", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--dataset-sha256", help="Expected SHA-256 (defaults to the public NVIDIA train split)")
    p.add_argument("--question-index", type=int, default=14, help="Zero-based proof index for the adoption check")
    p.add_argument("--url", required=True)
    asyncio.run(main(p.parse_args()))
