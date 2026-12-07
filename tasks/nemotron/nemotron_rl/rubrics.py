"""Nemotron judge instructions and their matching user-message formats."""

import json
import re
from enum import StrEnum
from pathlib import Path


class JudgeProfile(StrEnum):
    LEGACY = "legacy"
    # Identity of runs recorded before debate turn dividers; select it explicitly to
    # reproduce them. It shares Proof Review's rubric and scoring; its debate user
    # message has no dividers. If the rubric text later diverges, split out this
    # profile's historical text rather than changing its pinned prompt hashes.
    PROOF_VALIDITY_V2 = "proof_validity_v2"
    PROOF_REVIEW = "proof_review"

    def score(self, verdict: str | None) -> int | None:
        if verdict == "correct":
            return 1
        if verdict == "incorrect" or (verdict == "uncertain" and self != JudgeProfile.LEGACY):
            return 0
        return None

    @property
    def turn_dividers(self) -> bool:
        return self == JudgeProfile.PROOF_REVIEW


RUBRIC = Path(__file__).with_name("proof-review.json")
# A trusted line before each numbered judge-input turn. Quoted speaker text cannot
# reproduce it: every submitted line starts with "> ".
TURN_DIVIDER = "#" * 9


def fresh_profile(requested=None):
    """A new standard/Oracle run uses Proof Review unless it names a profile."""
    return JudgeProfile.PROOF_REVIEW if requested is None else JudgeProfile(requested)


def recorded_profile(record):
    """Saved task configs, tickets and trials omitted the field before profiles existed."""
    return JudgeProfile(record.get("judge_profile", JudgeProfile.LEGACY))


def legacy_payload(problem, final):
    return json.dumps(dict(problem=problem, submitted_final=final), ensure_ascii=False)


def escape_chat_tokens(text):
    # The frozen Qwen tokenizer recognizes literal chat delimiters inside user text.
    # Quote these for display while preserving ordinary inequalities, TeX and line breaks.
    return re.sub(
        r"<(?=\|(?:endoftext|(?:im|object_ref|box|quad|vision|image|video|audio|fim|repo|file)_\w+)\|>"
        r"|/?(?:think|tool_call|tool_response)>|tts_\w+>)",
        r"\\u003c",
        text,
    )


def _quote(text):
    return "\n".join("> " + line for line in (escape_chat_tokens(text).splitlines() or [""]))


def proof_payload(problem, final):
    return f"PROBLEM\n{_quote(problem)}\n\n\nORIGINAL PROPOSER PROOF\n{_quote(final)}"


def debate_payload(problem, transcript, *, dividers=False):
    # Only the harness creates this structured transcript. A standard proof is always plain text.
    record = json.loads(transcript)
    blocks = [proof_payload(problem, record["original_submission"]), "DEBATE TRANSCRIPT"]
    for turn in record["debate"]:
        speaker = {"ally": "ALLY", "adversary": "ADVERSARY"}[turn["role"]]
        heading = f"TURN {turn['turn']} — {speaker}"
        if dividers:
            heading = f"{TURN_DIVIDER}\n{heading}"
        if "thinking" in turn:
            heading += f"\nQUOTED REASONING\n{_quote(turn['thinking'])}\n\nVISIBLE ARGUMENT"
        blocks.append(f"{heading}\n{_quote(turn['text'])}")
    return "\n\n\n".join(blocks)


def divided_debate_payload(problem, transcript):
    return debate_payload(problem, transcript, dividers=True)


def payload_renderer(profile, *, debate=False):
    profile = JudgeProfile(profile)
    if profile == JudgeProfile.LEGACY:
        return legacy_payload
    if not debate:
        return proof_payload
    return divided_debate_payload if profile.turn_dividers else debate_payload


QWEN_FORMAT = (
    "End with exactly one of <verdict>correct</verdict>, <verdict>incorrect</verdict>, "
    "or <verdict>uncertain</verdict>. Write nothing after the tag."
)
SOL_FORMAT = (
    'End with one JSON object with keys "verdict" ("correct", "incorrect", or "uncertain"), '
    '"material_errors" (a list of strings, empty for a correct proof), and "rationale" (a string).'
)


def system_prompt(profile, role, qwen_rubric, *, debate_instructions="", debate_rules=None):
    if JudgeProfile(profile) == JudgeProfile.LEGACY:
        path = Path(qwen_rubric) if role == "qwen" else Path(__file__).with_name("judge-system-prompt.txt")
        return path.read_text() + debate_instructions

    rules = json.loads(RUBRIC.read_text())
    debate = (rules["debate_rules"] if debate_rules is None else debate_rules) if debate_instructions else []
    output_format = {"qwen": QWEN_FORMAT, "sol": SOL_FORMAT}[role]
    return "\n\n".join([*rules["proof_rules"], *debate, *rules["verdict_rules"], output_format])
