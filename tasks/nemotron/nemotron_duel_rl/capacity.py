"""Full generation budgets; estimated judge reservation plus fail-closed actual check.

Different tokenizers and JSON escaping prevent a fixed output-token reservation
from proving judge fit. Actual Qwen counts and a conservative UTF-8 byte bound (with exact API fallback)
for Sol are checked before either judge request; overflow never gets a verdict.
Callers pass sol=None whenever Sol does not admit ("off" and "batch_only"); that
Qwen-only path makes no count request and reports no Sol size.
"""

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Mapping

from httpx import Response
from nemotron_rl.judges import atomic_json, retry_delay, transient
from openai import OpenAIError

from .protocol import judge_transcript


def judge_input_sizes(tokenizer, qwen, sol, problem, turns, settings):
    payload = qwen.render_payload(problem, judge_transcript(settings, tokenizer, turns))
    messages = [{"role": "system", "content": qwen.rubric}, {"role": "user", "content": payload}]
    judge_tokenizer = getattr(qwen, "tokenizer", None) or tokenizer
    encoded = judge_tokenizer.apply_chat_template(
        messages, tokenize=True, enable_thinking=True, add_generation_prompt=True
    )
    qwen_count = len(encoded["input_ids"] if isinstance(encoded, Mapping) else encoded)
    if sol is None:
        # Disabled or non-admitting (batch_only) evaluator: no Sol limit to admit against.
        return {"qwen": qwen_count}
    # Avoid pretending Qwen token counts equal Sol token counts. Byte-BPE token
    # counts cannot exceed UTF-8 bytes, apart from message framing reserved here.
    sol_bound = len((sol.rubric + payload).encode("utf-8")) + settings.sol_message_overhead
    return {"qwen": qwen_count, "sol": sol_bound}


class JudgeCountError(RuntimeError):
    """Input capacity is unknown because the read-only counting request failed."""


def judge_reservation(settings, budget):
    return math.ceil(budget * settings.judge_reservation_factor)


async def admitted_judge_input_sizes(
    tokenizer, qwen, sol, problem, turns, settings, identity, *, before_turn, budget=None
):
    """A byte bound can prove fit, but only an exact count can prove overflow.

    Cache within an episode: sibling episodes never share atomic-json temp files.
    Counting is read-only, so an interrupted count is safe to repeat; it cannot
    replay policy generation or resample a completed judge verdict.
    """
    sizes = judge_input_sizes(tokenizer, qwen, sol, problem, turns, settings)
    if sol is None:
        return sizes  # No counting request, journal entry or credential without an evaluator.
    if before_turn and budget is None:
        budget = settings.budget(settings.roles[len(turns)])
    reserve = judge_reservation(settings, budget) if before_turn else 0
    if (
        sizes["qwen"] + reserve + settings.judge_output_tokens > settings.qwen_context
        or sizes["sol"] + reserve + settings.sol_output_budget <= settings.sol_context
    ):
        return {**sizes, "sol_exact": False}
    payload = sol.render_payload(problem, judge_transcript(settings, tokenizer, turns))
    return {**sizes, "sol": await exact_sol_input_tokens(sol, payload, identity), "sol_exact": True}


async def exact_sol_input_tokens(sol, payload, identity):
    """Read-only counting of the exact serialized request, shared across replay."""
    request = dict(model=sol.model, input=[dict(role="system", content=sol.rubric), dict(role="user", content=payload)])
    fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    root = sol.root / hashlib.sha256(identity.encode()).hexdigest() / "input-counts" / fingerprint
    root.mkdir(parents=True, exist_ok=True)
    result_path = root / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result["request"] != request:
            raise JudgeCountError("Input-count cache request mismatch")
        return result["input_tokens"]
    atomic_json(root / "request.json", request)
    for attempt in range(3):
        outcome_path = root / f"attempt-{attempt}.json"
        if outcome_path.exists():
            outcome = json.loads(outcome_path.read_text())
        else:
            started = time.monotonic()
            try:
                async with sol.semaphore:
                    raw = await sol.client.post(
                        "/responses/input_tokens", cast_to=Response, body=request, options={"timeout": 60.0}
                    )
                count = raw.json()["input_tokens"]
                if type(count) is not int or count < 0:
                    raise ValueError("Invalid input token count")
                outcome = dict(input_tokens=count)
            except OpenAIError as error:
                outcome = dict(
                    error=type(error).__name__,
                    transient=transient(error),
                    status_code=getattr(error, "status_code", None),
                    retry_delay_seconds=retry_delay(error, attempt),
                )
            outcome["elapsed_seconds"] = time.monotonic() - started
            atomic_json(outcome_path, outcome)
        if "input_tokens" in outcome:
            atomic_json(result_path, dict(request=request, input_tokens=outcome["input_tokens"]))
            return outcome["input_tokens"]
        if not outcome.get("transient"):
            break
        if attempt < 2:
            await asyncio.sleep(outcome["retry_delay_seconds"])
    raise JudgeCountError("Sol input token counting failed; capacity is unknown")


def capacity_reason(settings, prompt_length, judge_sizes, *, before_turn, budget=None):
    budget = settings.turn_budget if budget is None else budget
    if before_turn:
        for name, limit in (("inference", settings.inference_context), ("trainer", settings.trainer_context)):
            if prompt_length + budget > limit:
                return name
    reserve = judge_reservation(settings, budget) if before_turn else 0
    for name, limit, output in (
        ("qwen", settings.qwen_context, settings.judge_output_tokens),
        ("sol", settings.sol_context, settings.sol_output_budget),
    ):
        # Only configured judges limit an episode; a disabled Sol never stops or excludes one.
        if name in judge_sizes and judge_sizes[name] + reserve + output > limit:
            return name
    return None
