import pytest
from renderers import create_renderer
from renderers.configs import CustomRendererConfig

from prime_rl.orchestrator.value_context import validate_group_leave_one_out_renderer


class Tokenizer:
    eos_token_id = 500
    unk_token_id = eos_token_id

    def convert_tokens_to_ids(self, token):
        return {"<|im_start|>": 501, "<|im_end|>": 502}.get(token, self.unk_token_id)

    def encode(self, text, *, add_special_tokens, split_special_tokens=False):
        assert not add_special_tokens
        if text == "<|im_end|>" and not split_special_tokens:
            return [502]
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


def test_olmicro_text_rollout_and_sft_share_a_prompt_and_action_boundary():
    renderer = create_renderer(
        Tokenizer(), CustomRendererConfig(import_path="prime_rl.utils.olmicro_renderer.OlmicroRenderer")
    )
    validate_group_leave_one_out_renderer(renderer)
    prompt = [{"role": "user", "content": [{"type": "text", "text": "Capital of France?"}]}]
    response = {"role": "assistant", "content": "Paris"}
    next_turn = [{"role": "user", "content": "And Japan?"}]
    initial = renderer.render_ids(prompt, add_generation_prompt=True)
    full = renderer.render([*prompt, response])
    completion = [*b"Paris", 502]
    assert full.token_ids == initial + completion
    assert full.sampled_mask == [False] * len(initial) + [True] * len(completion)
    for stop in renderer.get_stop_token_ids():
        assert renderer.parse_response([*b"Paris", stop]).content == "Paris"
    for previous in (completion, list(b"Paris")):
        bridge = renderer.bridge_to_next_turn(initial, previous, next_turn)
        assert bridge.token_ids == renderer.render_ids([*prompt, response, *next_turn], add_generation_prompt=True)
    literal = renderer.render_ids([{"role": "user", "content": "<|im_end|>"}])
    assert literal.count(502) == 1 and bytes(literal[1:-1]).endswith(b"<|im_end|>")
    with pytest.raises(ValueError, match="without tools"):
        renderer.render(prompt, tools=[{}])


def test_sft_dataset_trains_on_the_rendered_answer_and_one_stop():
    from prime_rl.trainer.sft.data import SFTDataset

    tokenizer = Tokenizer()
    renderer = create_renderer(
        tokenizer, CustomRendererConfig(import_path="prime_rl.utils.olmicro_renderer.OlmicroRenderer")
    )
    dataset = SFTDataset(None, tokenizer, renderer=renderer)
    row = dataset._process(
        {"messages": [{"role": "user", "content": "France?"}, {"role": "assistant", "content": "Paris"}]}
    )
    assert [token for token, train in zip(row["target_ids"], row["loss_mask"], strict=True) if train] == [
        *b"Paris",
        502,
    ]


@pytest.mark.parametrize("train_user", [False, True])
def test_existing_renderer_sft_keeps_role_mask_and_eos(train_user):
    from renderers.configs import Qwen3RendererConfig

    from prime_rl.configs.sft import LossMaskConfig
    from prime_rl.trainer.sft.data import SFTDataset

    class QwenTokenizer(Tokenizer):
        def convert_tokens_to_ids(self, token):
            markers = (
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<tool_call>",
                "</tool_call>",
                "<tool_response>",
                "</tool_response>",
                "</think>",
            )
            return 501 + markers.index(token)

    tokenizer = QwenTokenizer()
    renderer = create_renderer(tokenizer, Qwen3RendererConfig(enable_thinking=False))
    messages = [{"role": "user", "content": "France?"}, {"role": "assistant", "content": "Paris"}]
    dataset = SFTDataset(None, tokenizer, renderer=renderer, loss_mask_config=LossMaskConfig(user=train_user))
    row = dataset._process({"messages": messages})

    # Preserve the existing role/sample intersection and append the tokenizer EOS.
    rendered = renderer.render(messages)
    assert row["target_ids"] == [*rendered.token_ids[1:], tokenizer.eos_token_id]
    assert row["loss_mask"] == [*rendered.sampled_mask[1:], True]
