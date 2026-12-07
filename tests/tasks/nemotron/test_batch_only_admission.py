"""A long Qwen-valid episode can be admitted and queued without cloud credentials."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from nemotron_duel_rl import taskset
from nemotron_duel_rl.capacity import admitted_judge_input_sizes, capacity_reason
from nemotron_duel_rl.taskset import DuelRLTaskConfig, admission_sol
from transformers import AutoTokenizer

from .test_capacity import Tokenizer, settings


@pytest.mark.parametrize("mode", ["batch_only", "batch", "sync"])
def test_async_admission_and_delivery_depend_on_mode(tmp_path, monkeypatch, mode):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    if mode != "batch_only":
        monkeypatch.setenv("OPENAI_API_KEY", "unused-in-offline-test")
    cfg = settings().model_copy(update={"sol_context": 1})
    config = DuelRLTaskConfig(
        journal_dir=tmp_path,
        sol_mode=mode,
        sol_model="test-oracle",
        duel_rl=cfg,
        qwen_output_tokens=cfg.judge_output_tokens,
    )
    problem = "A long input. " * 100
    with (
        patch.object(AutoTokenizer, "from_pretrained", return_value=Tokenizer()),
        patch.object(taskset, "AsyncOpenAI") as remote_client,
    ):
        tokenizer, qwen, sol = taskset.judges(config.model_dump_json())

    if mode != "batch_only":
        remote_client.assert_called_once()
        assert admission_sol(config, sol) is sol
        if mode == "batch":
            assert "batch_only" not in sol._ticket("episode", problem, "proof")[2]
        return

    remote_client.assert_not_called()
    assert sol.client is None
    for before_turn in (True, False):
        sizes = asyncio.run(
            admitted_judge_input_sizes(
                tokenizer, qwen, admission_sol(config, sol), problem, [], cfg, "episode", before_turn=before_turn
            )
        )
        assert sizes == {"qwen": 8}
        assert capacity_reason(cfg, 1, sizes, before_turn=before_turn) is None
        assert capacity_reason(cfg, 1, {**sizes, "sol": 8}, before_turn=before_turn) == "sol"
    trace = SimpleNamespace(info={}, to_record=lambda **_: {"id": "episode"})
    asyncio.run(sol.capture(trace, "episode", problem, "proof"))
    assert asyncio.run(sol.judge("episode", problem, "proof"))["status"] == "pending"
    marker = trace.info["sol_batch"]
    ticket = json.loads((tmp_path / "sol-batch" / "pending" / (marker["key"] + ".json")).read_text())
    assert ticket["batch_only"] is True and ticket["request_sha256"] == marker["request_sha256"]
