"""Exact physical-token envelopes through the native intercepted train client."""

import json

from renderers import RenderedTokens, RendererConfig, create_renderer
from renderers.configs import BaseRendererConfig, Qwen35RendererConfig

DEFAULT_STANDARD_RENDERER = Qwen35RendererConfig(enable_thinking=True)


class DuelRLRendererConfig(BaseRendererConfig):
    standard_renderer: RendererConfig = DEFAULT_STANDARD_RENDERER
    _internal_fields = frozenset({"standard_renderer"})


class DuelRLRenderer:
    config_class = DuelRLRendererConfig
    supports_tools = False

    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        self.native = create_renderer(tokenizer, config.standard_renderer)

    def get_value_context_renderer(self):
        """Render plain critic messages with the underlying chat template."""
        return self.native

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        if tools or len(messages) != 1 or messages[0].get("role") != "user":
            raise ValueError("duel_rl renderer requires one tool-free token envelope")
        data = json.loads(messages[0]["content"])
        ids = data.get("prompt_ids")
        if data.get("version") != 1 or not isinstance(ids, list) or not ids:
            raise ValueError("invalid duel_rl token envelope")
        if any(type(t) is not int or not 0 <= t < len(self.tokenizer) for t in ids):
            raise ValueError("invalid duel_rl physical token id")
        return RenderedTokens(token_ids=ids, message_indices=[0] * len(ids), message_roles=["user"])

    def render_ids(self, messages, **kwargs):
        return self.render(messages, **kwargs).token_ids

    def bridge_to_next_turn(self, *args, **kwargs):
        return None

    def parse_response(self, *args, **kwargs):
        return self.native.parse_response(*args, **kwargs)

    def get_stop_token_ids(self):
        return self.native.get_stop_token_ids()
