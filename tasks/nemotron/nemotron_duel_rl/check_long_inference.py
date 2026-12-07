"""Synthetic 131072-token prefills with a full 65536-token output reservation."""

import argparse
import asyncio
import gzip
import json
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer

from nemotron_duel_rl.capacity import capacity_reason
from nemotron_duel_rl.protocol import DuelRLSettings, Turn, base_prompt, encode, extract_visible, turn_prefix


async def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(a.snapshot)
    base = base_prompt(
        tokenizer, "Prove that the sum of two even integers is even. The auxiliary context is irrelevant."
    )
    pad = encode(tokenizer, "An even integer is an integer multiple of two.\n")
    results = []
    async with httpx.AsyncClient(timeout=7200) as client:
        for mode in ("full", "visible_only", "own_thinking"):
            turns = []
            for role, text in [
                ("proposer", "Use parity.\n</think>\nIf a=2m and b=2n, a+b=2(m+n), hence even.<|im_end|>"),
                ("adversary", "Integer closure holds.\n</think>\nThe reasoning is valid; I find no flaw.<|im_end|>"),
            ]:
                output = encode(tokenizer, text)
                turns.append(Turn(role, [], output, extract_visible(tokenizer, output), len(turns)))
            short = turn_prefix(tokenizer, base, turns, "proposer", mode)
            extra = 131072 - len(short)
            # Explicit synthetic filler follows the closed task message; it is
            # recorded exactly and is not claimed to be a natural trajectory.
            long_base = base + (pad * (extra // len(pad) + 1))[:extra]
            prompt = turn_prefix(tokenizer, long_base, turns, "proposer", mode)
            assert len(prompt) == 131072
            request = {
                "model": str(a.snapshot),
                "token_ids": prompt,
                "sampling_params": {
                    "temperature": 1,
                    "top_p": 1,
                    "top_k": -1,
                    "min_p": 0,
                    "repetition_penalty": 1,
                    "presence_penalty": 0,
                    "frequency_penalty": 0,
                    "max_tokens": 65536,
                    "seed": 20261110,
                    "logprobs": 0,
                    "detokenize": False,
                },
                "stream": False,
            }
            with gzip.open(a.output / f"{mode}-request.json.gz", "wt") as f:
                json.dump(request, f)
            started = time.monotonic()
            response = await client.post(a.url + "/inference/v1/generate", json=request)
            response.raise_for_status()
            raw = response.json()
            with gzip.open(a.output / f"{mode}-response.json.gz", "wt") as f:
                json.dump(raw, f)
            choice = raw["choices"][0]
            ids = choice["token_ids"]
            assert ids and len(ids) <= 65536
            row = {
                "mode": mode,
                "input_tokens": len(prompt),
                "output_tokens": len(ids),
                "output_budget": 65536,
                "seconds": time.monotonic() - started,
                "finish_reason": choice["finish_reason"],
                "visible": tokenizer.decode(extract_visible(tokenizer, ids)),
                "usage": raw.get("usage"),
            }
            results.append(row)
            print(json.dumps(row), flush=True)
        request["token_ids"] = prompt + [pad[0]]
        response = await client.post(a.url + "/inference/v1/generate", json=request)
        (a.output / "overflow-response.json").write_text(
            json.dumps({"status": response.status_code, "body": response.text})
        )
        # vLLM may accept requests that will hit its context ceiling before
        # max_tokens. The producer must reject these before sending the call.
        assert (
            capacity_reason(
                DuelRLSettings(proposer_turns=2), len(request["token_ids"]), {"qwen": 0, "sol": 0}, before_turn=True
            )
            == "inference"
        )
        results.append(
            {"over_capacity_http_status": response.status_code, "duel_rl_preflight": "producer_preflight_would_reject"}
        )
    (a.output / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--url", required=True)
    asyncio.run(main(p.parse_args()))
