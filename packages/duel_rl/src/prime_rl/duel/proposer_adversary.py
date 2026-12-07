"""Alternating ChatML Proposer and Adversary turns. The latest Proposer answer is judged."""

import json
from dataclasses import dataclass

from .protocol import visible_answer


@dataclass(frozen=True)
class ProposerAdversaryPrompts:
    system: str
    proposer: str
    adversary: str


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def base_prompt(tokenizer, prompt, prompts):
    return encode(
        tokenizer,
        f"<|im_start|>system\n{prompts.system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n",
    )


def role_reminder(role, prompts):
    reminder = prompts.adversary if role == "adversary" else prompts.proposer
    return f"<|im_start|>user\n{reminder}\n<|im_end|>\n"


def header(tokenizer, role, prompts):
    reminder = role_reminder(role, prompts)
    return encode(
        tokenizer,
        reminder + f"<|im_start|>{'assistant' if role == 'proposer' else 'adversary'}\n<think>\n",
    )


def turn_prefix(tokenizer, base, turns, role, mode, prompts):
    ids = list(base)
    for turn in turns:
        retain = mode == "full" or (mode == "own_thinking" and turn.role == role)
        if retain:
            ids.extend(header(tokenizer, turn.role, prompts))
            ids.extend(turn.output_ids)
            # A capped response has no sampled close. Supply a masked separator.
            if not turn.output_ids or turn.output_ids[-1] != tokenizer.convert_tokens_to_ids("<|im_end|>"):
                ids.extend(encode(tokenizer, "<|im_end|>"))
        else:
            ids.extend(
                encode(
                    tokenizer,
                    role_reminder(turn.role, prompts)
                    + f"<|im_start|>{'assistant' if turn.role == 'proposer' else 'adversary'}\n",
                )
            )
            ids.extend(turn.visible_ids)
            ids.extend(encode(tokenizer, "<|im_end|>"))
        ids.extend(encode(tokenizer, "\n"))
    ids.extend(header(tokenizer, role, prompts))
    return ids


def extract_visible(tokenizer, output):
    return visible_answer(
        output,
        tokenizer.convert_tokens_to_ids("</think>"),
        {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")},
    )


def visible_transcript(tokenizer, turns):
    # Structured labels are outside model text. Both judges receive identical bytes.
    return json.dumps(
        {
            "target": "latest_proposer_answer",
            "turns": [
                {
                    "turn": i + 1,
                    "role": t.role,
                    "text": tokenizer.decode(t.visible_ids, skip_special_tokens=False),
                }
                for i, t in enumerate(turns)
            ],
        },
        ensure_ascii=False,
    )


class ProposerAdversaryDuel:
    def __init__(self, tokenizer, prompt, prompts: ProposerAdversaryPrompts):
        self.tokenizer = tokenizer
        self.prompts = prompts
        self.base = base_prompt(tokenizer, prompt, prompts)

    def prefix(self, turns, role, mode):
        return turn_prefix(self.tokenizer, self.base, turns, role, mode, self.prompts)

    def visible(self, output):
        return extract_visible(self.tokenizer, output)

    @staticmethod
    def transcript(tokenizer, turns, *, include_thinking=False):
        return visible_transcript(tokenizer, turns)
