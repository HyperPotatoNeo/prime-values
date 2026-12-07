"""One frozen Qwen draw with the shared J0 prompt, sampling and grading rule."""

import asyncio
import fcntl
import hashlib
import json

from httpx import ConnectError, ConnectTimeout
from nemotron_rl.judges import matching_judge_spec, tokenizer_record, transient
from nemotron_rl.qwen_verdict import read_tag
from nemotron_rl.sol_batch import immutable_json
from openai import APIConnectionError, APIStatusError

from prime_rl.duel.trajectory import sampled_turn_calls

from .shared_judge import judge_messages, judge_slot_seed, prefix_sha256

SAMPLING_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "skip_special_tokens": False,
}
# Native bookkeeping and per-policy-version cache isolation do not transfer to the frozen server.
POLICY_ONLY_FIELDS = {"max_tokens", "seed", "cache_salt", "logprobs", "return_token_ids"}
TRANSPORT_ATTEMPTS = 3


def frozen_sampling(sampling):
    unknown = sampling.keys() - SAMPLING_DEFAULTS.keys() - POLICY_ONLY_FIELDS
    if unknown:
        raise ValueError(f"Frozen J0 has no verified translation for policy sampling fields: {sorted(unknown)}")
    return {name: sampling.get(name, default) for name, default in SAMPLING_DEFAULTS.items()}


def actor_sampling(trace):
    return sampled_turn_calls(trace.calls)[0].sampling.model_dump(exclude_none=True)


class FrozenDuelJudge:
    def __init__(self, config, tokenizer, client):
        self.config = config
        self.tokenizer = tokenizer
        self.client = client
        self.semaphore = asyncio.Semaphore(config.judge_concurrency)
        self.tokenizer_record = tokenizer_record(tokenizer, (config.model_snapshot, config.model_revision))

    def input(self, game, turns):
        messages = judge_messages(self.config, game, turns)
        return messages, game.render(messages)

    def _request(self, game, prefix, identity, sampling):
        params = frozen_sampling(sampling)
        return {
            "model": self.config.qwen_model,
            "prompt": prefix,
            "max_tokens": self.config.duel_rl.judge_output_tokens,
            "seed": judge_slot_seed(identity, 0),
            "temperature": params.pop("temperature"),
            "top_p": params.pop("top_p"),
            "presence_penalty": params.pop("presence_penalty"),
            "frequency_penalty": params.pop("frequency_penalty"),
            "extra_body": {
                **params,
                "stop_token_ids": game.renderer.get_stop_token_ids(),
                "return_token_ids": True,
            },
        }

    def _record(self, identity, game, messages, prefix, sampling):
        return {
            "identity": identity,
            "judge_parser": "single_shot_tag_v1",
            "judge_profile": self.config.judge_profile,
            "messages": messages,
            "prefix_sha256": prefix_sha256(prefix),
            "tokenizer": self.tokenizer_record,
            "request": self._request(game, prefix, identity, sampling),
        }

    def _root(self, identity):
        return self.config.journal_dir / hashlib.sha256(identity.encode()).hexdigest() / "qwen"

    async def judge(self, identity, game, messages, prefix, sampling):
        record = self._record(identity, game, messages, prefix, sampling)
        request = record["request"]
        root = self._root(identity)
        root.mkdir(parents=True, exist_ok=True)
        with (root / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            immutable_json(root / "input.json", record)
            outcome = await self._draw(root, request)
            result = self._score(outcome, request)
            immutable_json(root / "result.json", result)
            return result

    @staticmethod
    def _attempt_paths(root, attempt):
        stem = f"sample-0-attempt-{attempt}"
        return root / f"{stem}-intent.json", root / f"{stem}-outcome.json"

    @staticmethod
    def _read_attempt(intent, response, request):
        if not (intent.exists() or response.exists()):
            return None
        matching_judge_spec(request, json.loads(intent.read_bytes()))
        # A worker can die after the server sampled. Never repeat a possibly issued J0.
        return json.loads(response.read_bytes()) if response.exists() else {"error": "unfinished_intent"}

    def verify(self, identity, game, messages, prefix, sampling):
        """Reconstruct the recorded grade from the original response without a client."""
        root = self._root(identity)
        record = self._record(identity, game, messages, prefix, sampling)
        matching_judge_spec(record, json.loads((root / "input.json").read_bytes()))
        request = record["request"]
        for attempt in range(TRANSPORT_ATTEMPTS):
            outcome = self._read_attempt(*self._attempt_paths(root, attempt), request)
            if outcome is None:
                raise ValueError("Frozen J0 result lacks its corresponding intent")
            if not outcome.get("confirmed_unsent"):
                break
        result = self._score(outcome, request)
        if json.loads((root / "result.json").read_bytes()) != result:
            raise ValueError("Frozen J0 grade differs from its journaled response")
        return result

    async def _draw(self, root, request):
        for attempt in range(TRANSPORT_ATTEMPTS):
            intent, response = self._attempt_paths(root, attempt)
            outcome = self._read_attempt(intent, response, request)
            if outcome is None:
                async with self.semaphore:
                    immutable_json(intent, request)
                    try:
                        raw = await self.client.completions.create(**request)
                        outcome = {"raw": raw.model_dump(mode="json")}
                    except (APIConnectionError, APIStatusError) as error:
                        outcome = {
                            "error": type(error).__name__,
                            "confirmed_unsent": isinstance(error.__cause__, (ConnectError, ConnectTimeout)),
                            "status_code": error.status_code if isinstance(error, APIStatusError) else None,
                            "permanent": isinstance(error, APIStatusError) and not transient(error),
                        }
                    immutable_json(response, outcome)
            if not outcome.get("confirmed_unsent"):
                return outcome
            if attempt + 1 < TRANSPORT_ATTEMPTS:
                await asyncio.sleep(2**attempt)
        return outcome

    def _score(self, outcome, request):
        result = {"score": None, "status": "unresolved_verdict", "samples": 1, "followups": 0}
        if "error" in outcome:
            if outcome.get("permanent"):
                raise RuntimeError(f"Frozen J0 request rejected with HTTP {outcome['status_code']}")
            return {**result, "status": "transport_exhausted", "error": outcome["error"]}
        raw = outcome["raw"]
        choices = raw.get("choices", [])
        if raw.get("model") != request["model"] or len(choices) != 1:
            raise ValueError("Frozen J0 response must identify the configured model and one physical completion")
        choice = choices[0]
        if choice.get("prompt_token_ids") != request["prompt"]:
            raise ValueError("Frozen J0 response did not confirm its physical prompt")
        ids = choice.get("token_ids")
        finish = choice.get("finish_reason")
        if (
            not ids
            or len(ids) > request["max_tokens"]
            or any(type(t) is not int or not 0 <= t < len(self.tokenizer) for t in ids)
        ):
            raise ValueError("Frozen J0 response lacks valid physical completion tokens")
        if finish not in ("stop", "length"):
            raise ValueError("Frozen J0 response lacks a completed text response")
        parsed, error = read_tag(self.tokenizer.decode(ids, skip_special_tokens=False), finish, followup=False)
        if parsed is None:
            return {**result, "parse_error": error, "finish_reason": finish}
        verdict = parsed["verdict"]
        score = self.config.judge_profile.score(verdict)
        return {**result, "verdict": verdict, "score": score, "status": "resolved", "finish_reason": finish}
