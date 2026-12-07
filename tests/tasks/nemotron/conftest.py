import os

import pytest


@pytest.fixture(scope="module")
def native_tokenizer():
    from transformers import AutoTokenizer

    path = os.environ.get("DUEL_RL_TOKENIZER")
    if not path:
        pytest.skip("set DUEL_RL_TOKENIZER to a pinned local Qwen3.5 tokenizer for native CPU checks")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


@pytest.fixture(autouse=True)
def example_api_judge(monkeypatch):
    monkeypatch.setenv("NEMOTRON_SOL_MODEL", "fixture-judge")
