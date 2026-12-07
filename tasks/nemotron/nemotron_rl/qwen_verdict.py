"""Qwen's second user turn when its initial proof judgment has no finished verdict."""

from .protocol import parse_tag_verdict
from .rubrics import escape_chat_tokens

FINAL_REQUEST = "Thinking time is up. Give your verdict now. Reply with just the verdict tag from the instructions."
FINAL_TOKENS = 2048
DEFAULT_CONTEXT = 262144


def completion_text(text):
    while text.endswith(("<|im_end|>", "<|endoftext|>")):
        text = text.rsplit("<|", 1)[0]
    return text


def read_historical_tag(text):
    """Original single-turn parser, including its acceptance of a terminal tag at the token limit."""
    return parse_tag_verdict(completion_text(text.partition("</think>")[2]))


def read_tag(text, finish_reason, *, followup):
    # The initial prefill opens thinking. The follow-up prefill has already closed it.
    # In both cases inspect only the newly generated completion.
    if not followup and finish_reason == "length":
        return None, "truncated"
    text = completion_text(text)
    if not followup or "</think>" in text or "<think>" in text:
        _, closed, text = text.partition("</think>")
        if not closed or "<think>" in text or "</think>" in text:
            return None, "unfinished_thinking"
    return parse_tag_verdict(text)


def final_turn(tokenizer, messages, previous, context):
    # The native Qwen template drops historical reasoning when a new user speaks.
    # Carry the judge's own working as text in its prior assistant message.
    draft = escape_chat_tokens(completion_text(previous).replace("</think>", "\n\n", 1))

    def render(working):
        return tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": working}, {"role": "user", "content": FINAL_REQUEST}],
            tokenize=True,
            return_dict=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )

    prompt = render(draft)
    if len(prompt) + FINAL_TOKENS > context:
        empty = render("")
        available = context - len(empty)
        if available <= 0:
            return None
        keep = max(0, available - FINAL_TOKENS)
        if keep:
            tail = tokenizer.encode(draft, add_special_tokens=False)[-keep:]
            prompt = render(tokenizer.decode(tail, skip_special_tokens=False))
        else:
            prompt = empty
    return prompt, min(FINAL_TOKENS, context - len(prompt))
