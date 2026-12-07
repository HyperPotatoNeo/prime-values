"""End-to-end Sol evaluator selection regressions: CLI entry, combined-phase key placement, Batch cache guard."""

import json
import sys

import pytest
from nemotron_duel_rl import make_config
from nemotron_duel_rl.protocol import DuelRLSettings
from nemotron_duel_rl.taskset import DuelRLTaskConfig, judges
from nemotron_rl import sol_batch_worker

from .test_sol_batch_study import NoProvider, completed_batch, publish, response_row


def child_task(root):
    task = json.loads((root / "orchestrator.json").read_text())["train"]["env"][0]["env"]["taskset"]["task"]
    return {k: task[k] for k in ("sol_mode", "sol_model", "sol_reasoning_effort") if k in task}


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], {"sol_mode": "batch_only", "sol_model": "fixture-judge", "sol_reasoning_effort": "medium"}),
        (
            ["--sol-mode", "batch"],
            {"sol_mode": "batch", "sol_model": "fixture-judge", "sol_reasoning_effort": "medium"},
        ),
        (["--sol-mode", "off"], {"sol_mode": "off"}),
        (
            ["--sol-reasoning-effort", "low"],
            {"sol_mode": "batch_only", "sol_model": "fixture-judge", "sol_reasoning_effort": "low"},
        ),
        (
            ["--sol-model", "fixture-judge"],
            {"sol_mode": "batch_only", "sol_model": "fixture-judge", "sol_reasoning_effort": "medium"},
        ),
    ],
)
def test_make_config_cli_selects_sol_evaluator(tmp_path, monkeypatch, flags, expected):
    paths = ["--snapshot", "/m", "--dataset", "/d", "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["make_config", *paths, "--qwen-url", "http://q/v1", *flags])
    make_config.main()
    assert child_task(tmp_path) == expected


def envelope_task(tmp_path, settings, sol_mode=None):
    config = make_config.candidate(
        "/m", "/d", tmp_path / "judges", tmp_path / "run", qwen_url="http://q/v1", settings=settings, sol_mode=sol_mode
    )
    return config["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]


def envelope_judges(task, monkeypatch):
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: None)
    judges.cache_clear()
    return judges(DuelRLTaskConfig.model_validate(task).model_dump_json())


@pytest.mark.parametrize("sol_mode", ["batch_only", "sync", "off"])
def test_separate_sol_output_cap_reaches_sol_judge_only(tmp_path, monkeypatch, sol_mode):
    monkeypatch.setenv("OPENAI_API_KEY", "test")  # Placeholder; sync constructs a client without calling it.
    settings = DuelRLSettings(judge_output_tokens=32768, sol_output_tokens=65536)
    task = envelope_task(tmp_path, settings, sol_mode)
    assert task["qwen_output_tokens"] == task["duel_rl"]["judge_output_tokens"] == 32768
    assert task["duel_rl"]["sol_output_tokens"] == 65536
    _, qwen, sol = envelope_judges(task, monkeypatch)
    assert qwen.output_budget == 32768
    if sol_mode == "off":
        assert sol is None
    else:
        assert sol.output_budget == 65536
        assert (sol.client is None) == (sol_mode == "batch_only")
    if sol_mode == "batch_only":
        # The actual Batch ticket (rendered locally under tmp, no client) carries the separate cap.
        from prime_rl.duel.protocol import submission_transcript

        _, directory, ticket = sol._ticket("identity", "problem", submission_transcript("proof", []))
        assert directory.is_relative_to(tmp_path)
        assert ticket["request"]["max_output_tokens"] == 65536
        assert ticket["request"]["model"] == task["sol_model"] == sol.model
        assert ticket["batch_only"] is True


def test_saved_settings_without_sol_cap_keep_shared_budget(tmp_path, monkeypatch):
    # Parsed directly, never through candidate(): saved settings are not re-defaulted.
    monkeypatch.setenv("OPENAI_API_KEY", "test")  # Placeholder; sync constructs a client without calling it.
    for saved in (
        {"proposer_turns": 1, "adversary_turns": 1, "judge_output_tokens": 32768},  # Historical.
        {"protocol": "proposer_first_duel", "ally_turns": 1, "judge_output_tokens": 32768},  # Earlier 1/1.
    ):
        settings = DuelRLSettings.model_validate(saved)
        assert "sol_output_tokens" not in settings.model_dump()
        assert settings.sol_output_budget == 32768
        task = DuelRLTaskConfig(
            journal_dir=tmp_path, qwen_output_tokens=32768, duel_rl=settings, sol_mode="sync"
        ).model_dump(mode="json")
        _, qwen, sol = envelope_judges(task, monkeypatch)
        assert qwen.output_budget == sol.output_budget == 32768


def test_historical_child_keeps_shared_budget(tmp_path, monkeypatch):
    historical = DuelRLSettings.model_validate(
        {"proposer_turns": 1, "adversary_turns": 1, "judge_output_tokens": 32768}
    )
    task = envelope_task(tmp_path, historical)
    assert "sol_output_tokens" not in task["duel_rl"]
    _, qwen, sol = envelope_judges(task, monkeypatch)
    assert qwen.output_budget == sol.output_budget == 32768


def cli_task(tmp_path, monkeypatch, *flags):
    paths = ["--snapshot", "/m", "--dataset", "/d", "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["make_config", *paths, "--qwen-url", "http://q/v1", *flags])
    make_config.main()
    task = json.loads((tmp_path / "orchestrator.json").read_text())["train"]["env"][0]["env"]["taskset"]["task"]
    saved = json.loads((tmp_path / "duel_rl.json").read_text())
    for key in ("judge_output_tokens", "sol_output_tokens"):
        assert saved.get(key) == task["duel_rl"].get(key)
    return task


@pytest.mark.parametrize(
    "flags,qwen,sol",
    [
        ([], 8192, 65536),  # Fresh proposer-first 1/1 defaults.
        (["--sol-output-tokens", "131072"], 8192, 131072),
        (["--judge-output-tokens", "16384"], 16384, 65536),  # Qwen-only override keeps the Sol default.
        (["--judge-output-tokens", "16384", "--sol-output-tokens", "32768"], 16384, 32768),
    ],
)
def test_make_config_cli_output_caps(tmp_path, monkeypatch, flags, qwen, sol):
    task = cli_task(tmp_path, monkeypatch, *flags)
    assert task["qwen_output_tokens"] == task["duel_rl"]["judge_output_tokens"] == qwen
    assert task["duel_rl"]["sol_output_tokens"] == sol
    _, qwen_judge, sol_judge = envelope_judges(task, monkeypatch)
    assert (qwen_judge.output_budget, sol_judge.output_budget) == (qwen, sol)


@pytest.mark.parametrize(
    "settings",
    [
        DuelRLSettings(adversary_turns=2, ally_turns=1),
        DuelRLSettings(adversary_turns=2, ally_turns=2),
        DuelRLSettings(proposer_turns=1, adversary_turns=1),  # Historical proposer/adversary.
    ],
)
def test_fresh_caps_only_for_proposer_first_one_one(tmp_path, settings):
    task = envelope_task(tmp_path, settings)
    assert task["qwen_output_tokens"] == task["duel_rl"]["judge_output_tokens"] == 65536
    assert "sol_output_tokens" not in task["duel_rl"]


def test_standard_rejects_debate_output_caps(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        cli_task(tmp_path, monkeypatch, "--adversary-turns", "0", "--judge-output-tokens", "8192")
    settings = DuelRLSettings(adversary_turns=0, sol_output_tokens=65536)
    with pytest.raises(ValueError, match="sol_output_tokens caps the Duel RL evaluator"):
        make_config.candidate("/m", "/d", tmp_path / "j", tmp_path / "r", qwen_url="http://q/v1", settings=settings)


def test_batch_only_json_blocks_reported_cache_writes(tmp_path):
    worker = sol_batch_worker.Worker(tmp_path, NoProvider())
    ticket, directory = publish(worker, verdict_format="json", batch_only=True)
    folder = worker.create([ticket])
    verdict = json.dumps({"verdict": "correct", "material_errors": [], "rationale": "ok"})
    usage = {"input_tokens": 4096, "input_tokens_details": {"cache_write_tokens": 2048}}
    batch = completed_batch(folder, response_row(verdict, usage=usage))
    with pytest.raises(sol_batch_worker.ObserverBlocked):
        worker.finish(folder, batch)
    assert sol_batch_worker.read(folder / "cache-writes.json") == {ticket["key"]: 2048}
    assert not (directory / "result.json").exists()
