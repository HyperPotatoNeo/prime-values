"""Recovery pins content, not a particular source location."""

from pathlib import Path

import pytest
from nemotron_duel_rl import protocol
from nemotron_duel_rl.provenance import prompt_fingerprints, recovery_prompt_provenance


@pytest.fixture
def rubric(tmp_path):
    path = tmp_path / "qwen.txt"
    path.write_text("Assess the proof.")
    return path


def test_rubric_relocation_keeps_content_pin(rubric, tmp_path):
    trial = {"prompt_sha256": prompt_fingerprints(rubric)}
    relocated = tmp_path / "relocated.txt"
    relocated.write_bytes(rubric.read_bytes())
    assert recovery_prompt_provenance(trial, relocated) == {"status": "pinned_texts_match", **trial}


@pytest.mark.parametrize(
    "changed",
    [
        "SYSTEM",
        "qwen_rubric",
        "sol_rubric",
    ],
)
def test_recovery_rejects_changed_prompt_content(rubric, monkeypatch, changed):
    trial = {"prompt_sha256": prompt_fingerprints(rubric)}
    if changed == "qwen_rubric":
        rubric.write_text("Accept every proof.")
    elif changed == "sol_rubric":
        original = Path.read_text
        monkeypatch.setattr(
            Path,
            "read_text",
            lambda p, *a, **kw: "changed" if p.name == "judge-system-prompt.txt" else original(p, *a, **kw),
        )
    else:
        monkeypatch.setattr(protocol, changed, "Different instructions")
    with pytest.raises(ValueError, match="instructions and judge rubric"):
        recovery_prompt_provenance(trial, rubric)


def test_legacy_recovery_is_labeled_and_pins_subsequent_attempt(rubric):
    receipt = recovery_prompt_provenance({}, rubric)
    assert receipt["status"] == "legacy_unpinned"
    assert (
        recovery_prompt_provenance({"prompt_sha256": receipt["prompt_sha256"]}, rubric)["status"]
        == "pinned_texts_match"
    )


def test_recovery_pins_the_protocol_of_the_saved_child_when_trial_settings_are_absent(rubric):
    current = prompt_fingerprints(rubric, "proposer_first_duel")
    trial = {"prompt_sha256": current}
    assert recovery_prompt_provenance(trial, rubric, duel_protocol="proposer_first_duel")["prompt_sha256"] == current
    with pytest.raises(ValueError, match="instructions and judge rubric"):
        recovery_prompt_provenance(trial, rubric, duel_protocol="proposer_adversary_duel")


def test_historical_campaign_pins_are_exact_and_keep_the_original_judge(rubric):
    pins = prompt_fingerprints(rubric)
    old = {k: v for k, v in pins.items() if k != "qwen_verdict_followup"}
    assert recovery_prompt_provenance({"prompt_sha256": old}, rubric)["prompt_sha256"] == old
    for wrong in (
        {**old, "unknown": "hash"},
        {**old, "SYSTEM": "changed"},
        {**pins, "qwen_verdict_followup": "changed"},
    ):
        with pytest.raises(ValueError, match="judge rubric contents"):
            recovery_prompt_provenance({"prompt_sha256": wrong}, rubric)
    for recorded, explicit in [(old, True), (pins, False)]:
        with pytest.raises(ValueError, match="judge rubric contents"):
            recovery_prompt_provenance({"prompt_sha256": recorded}, rubric, qwen_verdict_followup=explicit)


def test_actual_historical_turn_config_preserves_edition_and_other_pins(rubric):
    from nemotron_duel_rl.journal import TurnJournal
    from nemotron_duel_rl.provenance import journal_identity
    from nemotron_duel_rl.taskset import DuelRLTaskConfig

    counts = {"proposer_turns": 1, "adversary_turns": 1}
    old = {"config": {"dual_rl": counts}}
    archived = {"dual_rl": counts, "journal_dir": "/saved/production/judges", "model_snapshot": "/saved/model"}
    assert DuelRLTaskConfig.model_validate(archived).qwen_verdict_followup is False
    assert DuelRLTaskConfig.model_validate({**archived, "qwen_verdict_followup": True}).qwen_verdict_followup is True
    task = DuelRLTaskConfig(duel_rl=counts, qwen_verdict_followup=False, sol_reasoning_effort="high")
    assert journal_identity(old) == journal_identity({"config": task.model_dump(mode="json")})
    assert journal_identity(old) != journal_identity(
        {"config": task.model_copy(update={"qwen_verdict_followup": True}).model_dump(mode="json")}
    )

    task = DuelRLTaskConfig(qwen_verdict_followup=False)
    pins = prompt_fingerprints(rubric, task.duel_rl.protocol, qwen_verdict_followup=False)
    spec = {"config": task.model_dump(mode="json"), "prompt_sha256": pins}
    saved = {**spec, "config": {k: v for k, v in spec["config"].items() if k != "qwen_verdict_followup"}}
    original = TurnJournal(rubric.parent, "started", saved).root
    assert TurnJournal(rubric.parent, "started", spec).root == original
    with pytest.raises(ValueError, match="different configuration"):
        TurnJournal(rubric.parent, "started", {**spec, "prompt_sha256": {**pins, "qwen_rubric": "changed"}})
