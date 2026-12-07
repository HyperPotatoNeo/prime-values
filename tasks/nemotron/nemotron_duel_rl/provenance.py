"""Content pins for the policy instructions and both visible-debate rubrics."""

import hashlib
import json
from pathlib import Path

from nemotron_rl.dataset import SUFFIX
from nemotron_rl.judges import saved_sol_task
from nemotron_rl.qwen_verdict import FINAL_REQUEST
from nemotron_rl.rubrics import TURN_DIVIDER, JudgeProfile, system_prompt

from prime_rl.duel import DuelProtocol
from prime_rl.duel.wire import canonical_duel_fields

from . import protocol

RETIRED_RENDERER = "nemotron_dual_rl.renderer.DualRLRenderer"
CURRENT_RENDERER = "prime_rl.duel.renderer.DuelRLRenderer"


def read_saved_episode(raw):
    """Validate a saved WireEpisode (JSON str or bytes) with the native schema.

    Validation imports each trace's custom renderer, and pre-rename episodes name the
    retired module. Only that exact import path in a trace's renderer config is
    respelled in memory. Other fields, including recorded text with old names, are kept.
    """
    from verifiers.v1 import WireEpisode

    try:
        return WireEpisode.model_validate_json(raw)
    except ModuleNotFoundError as exc:
        if exc.name not in {"nemotron_dual_rl", "nemotron_dual_rl.renderer"}:
            raise
    episode = json.loads(raw)
    for trace in episode.get("traces") or ():
        agent = trace.get("agent") or {}
        client = (agent.get("config") or {}).get("client") or {}
        renderer = client.get("renderer")
        if (
            isinstance(renderer, dict)
            and renderer.get("name") == "custom"
            and renderer.get("import_path") == RETIRED_RENDERER
        ):
            renderer["import_path"] = CURRENT_RENDERER
    return WireEpisode.model_validate_json(json.dumps(episode))


def canonical_protocol_settings(settings):
    """Translate only an explicit protocol ID, retaining every other saved field."""
    if "protocol" not in settings:
        return settings
    return {**settings, "protocol": DuelProtocol(settings["protocol"]).value}


def canonical_task_record(record, task_key):
    """Spell a saved record's task fields canonically for identity comparison only.

    The saved file is not rewritten. Field names (dual_rl -> duel_rl) and an explicit
    protocol ID are translated; a record with conflicting spellings is rejected.
    """
    task = record.get(task_key)
    if not isinstance(task, dict):
        return record
    task = canonical_duel_fields(task)
    if "duel_rl" not in task:
        return record if task is record[task_key] else {**record, task_key: task}
    # Native v3 journals and manifests initially omitted the Proof Review override.
    if (
        task.get("shared_policy_judge") is True
        and task.get("judge_profile") == JudgeProfile.PROOF_REVIEW
        and task.get("shared_judge_profile") in (None, JudgeProfile.PROOF_REVIEW)
        and record.get("shared_judge_profile") in (None, JudgeProfile.PROOF_REVIEW)
    ):
        task = {key: value for key, value in task.items() if key != "shared_judge_profile"}
        record = {key: value for key, value in record.items() if key != "shared_judge_profile"}
    # Untagged turn journals used the same count-based convention as task configs.
    settings = protocol.DuelRLSettings.historical_counts(task["duel_rl"])
    return {**record, task_key: {**task, "duel_rl": canonical_protocol_settings(settings)}}


def journal_identity(spec):
    """Earlier proposer/adversary journals omitted defaults and uniform per-role caps."""
    raw_task = canonical_duel_fields(spec.get("config", {}))
    raw_settings = raw_task.get("duel_rl", {})
    spec = canonical_task_record(spec, "config")
    if "config" not in spec:
        return spec
    task = saved_sol_task(spec["config"])
    spec = {**spec, "config": task}
    if "duel_rl" in task and "qwen_verdict_followup" not in task:
        if "prompt_sha256" in spec:
            followup = "qwen_verdict_followup" in spec["prompt_sha256"]
        else:
            followup = "protocol" in raw_settings
        task = {**task, "qwen_verdict_followup": followup}
        spec = {**spec, "config": task}
    if task.get("duel_rl", {}).get("protocol") != DuelProtocol.PROPOSER_ADVERSARY_DUEL:
        return spec
    from .taskset import DuelRLTaskConfig

    config = DuelRLTaskConfig.model_validate(task)
    resolved = config.model_dump(mode="json")
    for role in ("proposer", "adversary"):
        resolved["duel_rl"][f"{role}_budget"] = config.duel_rl.budget(role)
    return {**spec, "config": resolved}


def prompt_fingerprints(
    qwen_rubric,
    duel_protocol=DuelProtocol.PROPOSER_ADVERSARY_DUEL,
    judge_profile=JudgeProfile.LEGACY,
    *,
    qwen_verdict_followup=True,
    shared_proof_only=False,
    shared_audit=False,
    shared_qwen_system=None,
    shared_judge_profile=None,
):
    if DuelProtocol(duel_protocol) == DuelProtocol.PROPOSER_FIRST_DUEL:
        # These keys identify prompt digests in immutable manifests and journals.
        texts = {
            "FIXED_SYSTEM": protocol.PROPOSER_FIRST_SYSTEM,
            "ALLY_REMINDER": protocol.ALLY_REMINDER,
            "FIXED_ADVERSARY_REMINDER": protocol.PROPOSER_FIRST_ADVERSARY_REMINDER,
            "FIXED_JUDGE_INSTRUCTIONS": protocol.PROPOSER_FIRST_JUDGE_INSTRUCTIONS,
        }
    else:
        names = ("SYSTEM", "PROPOSER_REMINDER", "ADVERSARY_REMINDER", "JUDGE_INSTRUCTIONS")
        texts = {name: getattr(protocol, name) for name in names}
    texts["problem_suffix"] = SUFFIX
    if qwen_verdict_followup:
        texts["qwen_verdict_followup"] = FINAL_REQUEST
    instructions = ""
    judge_profile = JudgeProfile(judge_profile)
    if judge_profile != JudgeProfile.LEGACY:
        if DuelProtocol(duel_protocol) != DuelProtocol.PROPOSER_FIRST_DUEL:
            raise ValueError("The Proof Review debate rubric grades a fixed original submission")
        # Frozen manifests pin the old addendum separately. Proof Review pins each complete, active system prompt.
        instructions = texts.pop("FIXED_JUDGE_INSTRUCTIONS")
    weak_profile = JudgeProfile(shared_judge_profile) if shared_judge_profile is not None else judge_profile
    if weak_profile.turn_dividers:
        # Historical Proof Review manifests also pinned the divider constant for proof-only runs.
        texts["judge_turn_divider"] = TURN_DIVIDER
    for role in ("qwen", "sol"):
        addendum = "" if shared_proof_only or (shared_audit and role == "sol") else instructions
        texts[f"{role}_rubric"] = (
            shared_qwen_system
            if role == "qwen" and shared_qwen_system is not None
            else system_prompt(judge_profile, role, qwen_rubric, debate_instructions=addendum)
        )
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()}


def recovery_prompt_provenance(
    trial, qwen_rubric, *, duel_protocol=None, judge_profile=JudgeProfile.LEGACY, qwen_verdict_followup=None
):
    if duel_protocol is None:
        duel_protocol = trial.get("settings", {}).get("protocol", DuelProtocol.PROPOSER_ADVERSARY_DUEL)
    previous = trial.get("prompt_sha256")
    if qwen_verdict_followup is None:
        qwen_verdict_followup = previous is not None and "qwen_verdict_followup" in previous
    current = prompt_fingerprints(
        qwen_rubric, duel_protocol, judge_profile, qwen_verdict_followup=qwen_verdict_followup
    )
    if previous is not None and previous != current:
        raise ValueError("Recovery must preserve policy instructions and judge rubric contents")
    # Old trials have no content pin. Preserve their recovery compatibility,
    # explicitly record that limitation, and pin this attempt for later resumes.
    return {
        "status": "pinned_texts_match" if previous is not None else "legacy_unpinned",
        "prompt_sha256": current,
    }


def qualification_episodes(directory, history_mode, count, *, exact=False):
    """Select native inference outputs captured under each history mode."""
    folder = Path(directory) / history_mode
    paths = sorted(folder.glob("question-*-candidate-*.json.gz"))
    if exact and len(paths) != count:
        raise ValueError(f"{folder} needs exactly {count} completed native inference episodes")
    if len(paths) < count:
        raise FileNotFoundError(f"{folder} needs at least {count} completed native inference episodes")
    return paths[:count]
