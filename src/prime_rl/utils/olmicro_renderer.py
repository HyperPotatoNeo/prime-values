"""Proximax's text-only chat convention for AllenAI's Olmicro base checkpoints."""

from renderers.base import (
    ParsedResponse,
    RenderedTokens,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import BaseRendererConfig


class OlmicroRenderer:
    """Use the tokenizer's role delimiters and preserve sampled IDs across turns."""

    config_class = BaseRendererConfig
    supports_tools = False
    is_prefix_stable = True
    use_rendered_sft_targets = True

    def __init__(self, tokenizer, config):
        self._tokenizer = tokenizer
        self.config = config
        self.effective_thinking_retention = resolve_thinking_retention(config, "all")
        self._start, self._end = (tokenizer.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>"))
        if (
            None in (self._start, self._end, tokenizer.eos_token_id)
            or len({self._start, self._end, tokenizer.eos_token_id}) != 3
        ):
            raise ValueError("Olmicro chat requires distinct im_start, im_end and EOS tokens")
        self._headers = {
            role: [self._start, *tokenizer.encode(role + "\n", add_special_tokens=False)]
            for role in ("system", "user", "assistant")
        }

    def get_stop_token_ids(self):
        return [self._end, self._tokenizer.eos_token_id]

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        if tools:
            raise ValueError("Olmicro chat supports text messages without tools")
        token_ids, indices, sampled, content_mask = [], [], [], []

        def append(tokens, index, *, action=False, body=False):
            token_ids.extend(tokens)
            indices.extend([index] * len(tokens))
            sampled.extend([action] * len(tokens))
            content_mask.extend([body] * len(tokens))

        roles = []
        for index, message in enumerate(messages):
            role, content = message.get("role"), message.get("content")
            if (
                role not in self._headers
                or message.get("tool_calls")
                or message.get("reasoning")
                or message.get("reasoning_content")
            ):
                raise ValueError("Olmicro chat accepts plain system, user and assistant turns")
            if isinstance(content, list):
                if any(
                    not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str)
                    for part in content
                ):
                    raise ValueError("Olmicro chat accepts only text content")
                content = "".join(part["text"] for part in content)
            if not isinstance(content, str):
                raise ValueError("Olmicro chat requires text content in each turn")
            roles.append(role)
            assistant = role == "assistant"
            append(self._headers[role], index)
            # A quoted chat delimiter in user text is content, not a turn boundary.
            body_ids = self._tokenizer.encode(content, add_special_tokens=False, split_special_tokens=True)
            append(body_ids, index, action=assistant, body=True)
            append([self._end], index, action=assistant, body=assistant)
        if add_generation_prompt:
            append(self._headers["assistant"], -1)
        return RenderedTokens(
            token_ids=token_ids,
            message_indices=indices,
            message_roles=roles,
            sampled_mask=sampled,
            is_content=content_mask,
        )

    def render_ids(self, messages, **kwargs):
        return self.render(messages, **kwargs).token_ids

    def parse_response(self, token_ids, *, tools=None, prompt_ids=None):
        ids = list(token_ids)
        if ids and ids[-1] in self.get_stop_token_ids():
            ids.pop()
        return ParsedResponse(content=self._tokenizer.decode(ids, skip_special_tokens=False))

    def bridge_to_next_turn(self, previous_prompt_ids, previous_completion_ids, new_messages, *, tools=None):
        if not previous_prompt_ids or not new_messages or any(m["role"] == "assistant" for m in new_messages):
            return None
        if should_rerender_for_thinking_retention(self.effective_thinking_retention, new_messages):
            return None
        prefix = trim_to_turn_close(
            previous_prompt_ids, previous_completion_ids, set(self.get_stop_token_ids()), synthesize_close=self._end
        )
        extension = self.render(new_messages, tools=tools, add_generation_prompt=True)
        return RenderedTokens(
            token_ids=prefix + extension.token_ids,
            message_indices=[-1] * len(prefix) + extension.message_indices,
            message_roles=extension.message_roles,
            sampled_mask=[False] * (len(prefix) + len(extension.token_ids)),
            is_content=[False] * len(prefix) + extension.is_content,
        )
