"""Paired native inference concurrency probe using captured physical prefixes.

Run only against an idle, owned policy endpoint. Prefixes are explicitly warmed
before measurement. Ancestral sampling and full 64K measured reservations are
unchanged; unequal generated lengths are reported, never discarded.
"""

import argparse
import asyncio
import gzip
import hashlib
import json
import time
from pathlib import Path

import httpx
from renderers.configs import Qwen35RendererConfig
from renderers.qwen35 import Qwen35Renderer
from transformers import AutoTokenizer

from nemotron_duel_rl.provenance import qualification_episodes


async def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    renderer = Qwen35Renderer(AutoTokenizer.from_pretrained(a.snapshot), Qwen35RendererConfig(enable_thinking=True))
    native_response = {"stop_token_ids": renderer.get_stop_token_ids(), "logprobs": 1, "skip_special_tokens": False}
    cases = []
    for mode in ("full", "visible_only", "own_thinking"):
        for path in qualification_episodes(a.live, mode, 2):
            with gzip.open(path, "rt") as f:
                episode = json.load(f)
            assert episode["ok"] and len(episode["traces"]) == 1
            trace = episode["traces"][0]
            turns = trace["info"]["duel_rl_transcript"]
            assert len(turns) == 3 and turns[-1]["role"] == "proposer"
            cases.append(
                {
                    "source": str(path),
                    "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "mode": mode,
                    "token_ids": turns[-1]["prompt_ids"],
                }
            )
    # Eight independent seeds, fixed inputs/order across the ABBA arms.
    cases += [dict(cases[0]), dict(cases[2])]
    assert 1 <= min(a.concurrency) <= max(a.concurrency) <= a.cases
    cases = [dict(cases[i % len(cases)]) for i in range(a.cases)]
    with gzip.open(a.output / "inputs.json.gz", "wt") as f:
        json.dump(cases, f)
    summaries = []
    async with httpx.AsyncClient(timeout=7200) as client:
        response = await client.get(a.url + "/weight_info")
        response.raise_for_status()
        weights = response.json()
        (a.output / "settings.json").write_text(
            json.dumps(
                {
                    "weights": weights,
                    "native_response": native_response,
                    "sampling": "ancestral",
                    "measured_budget": 65536,
                    "warmup_budget": 1,
                },
                indent=2,
            )
        )
        # A one-token cache-priming probe is not an RL turn or a quality sample.
        # All measured requests below retain the complete 65536-token budget.
        for i, case in enumerate(cases):
            response = await client.post(
                a.url + "/inference/v1/generate",
                json={
                    "model": str(a.snapshot),
                    "token_ids": case["token_ids"],
                    "stream": False,
                    "sampling_params": {
                        "temperature": 1,
                        "top_p": 1,
                        "top_k": -1,
                        "min_p": 0,
                        "presence_penalty": 0,
                        "frequency_penalty": 0,
                        "repetition_penalty": 1,
                        "max_tokens": 1,
                        "seed": 2026111100 + i,
                        **native_response,
                    },
                },
            )
            response.raise_for_status()
            (a.output / f"warmup-{i}.json").write_text(response.text)
        low, high = a.concurrency
        for arm, concurrency in enumerate((low, high, high, low)):
            out = a.output / f"arm-{arm}-concurrency-{concurrency}"
            out.mkdir()
            metrics = await client.get(a.url + "/metrics")
            metrics.raise_for_status()
            (out / "metrics-before.txt").write_text(metrics.text)
            semaphore = asyncio.Semaphore(concurrency)
            started = time.monotonic()

            async def run(i, case):
                queued = time.monotonic()
                async with semaphore:
                    dispatched = time.monotonic()
                    request = {
                        "model": str(a.snapshot),
                        "token_ids": case["token_ids"],
                        "stream": False,
                        "sampling_params": {
                            "temperature": 1,
                            "top_p": 1,
                            "top_k": -1,
                            "min_p": 0,
                            "presence_penalty": 0,
                            "frequency_penalty": 0,
                            "repetition_penalty": 1,
                            "max_tokens": 65536,
                            "seed": 2026111100 + i,
                            **native_response,
                        },
                    }
                    response = await client.post(a.url + "/inference/v1/generate", json=request)
                    response.raise_for_status()
                    ended = time.monotonic()
                    raw = response.json()
                    with gzip.open(out / f"response-{i:02d}.json.gz", "wt") as f:
                        json.dump(raw, f)
                    choice = raw["choices"][0]
                    return {
                        "case": i,
                        "mode": case["mode"],
                        "input_tokens": len(case["token_ids"]),
                        "output_tokens": len(choice["token_ids"]),
                        "finish_reason": choice["finish_reason"],
                        "client_queue_seconds": dispatched - queued,
                        "service_seconds": ended - dispatched,
                        "weight_versions": choice.get("weight_versions"),
                        "usage": raw.get("usage"),
                    }

            rows = await asyncio.gather(*(run(i, case) for i, case in enumerate(cases)))
            elapsed = time.monotonic() - started
            metrics = await client.get(a.url + "/metrics")
            metrics.raise_for_status()
            (out / "metrics-after.txt").write_text(metrics.text)
            response = await client.get(a.url + "/weight_info")
            response.raise_for_status()
            assert response.json() == weights, "Weights changed during paired benchmark"
            tokens = sum(r["output_tokens"] for r in rows)
            summary = {
                "arm": arm,
                "concurrency": concurrency,
                "seconds": elapsed,
                "cache_condition": "same prefixes explicitly warmed before ABBA; inspect cache metrics",
                "output_tokens": tokens,
                "output_tokens_per_second": tokens / elapsed,
                "rows": rows,
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
    (a.output / "summary.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("live", "snapshot", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--cases", type=int, default=8)
    p.add_argument("--concurrency", type=int, nargs=2, default=[4, 8])
    asyncio.run(main(p.parse_args()))
