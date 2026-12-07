"""New Duel RL runs use one spelling; saved data from before the rename stays readable.

Executable configs, plugins and new journal roots exist only under the duel name.
Archived traces, metrics, recorded specs and journals are read at their boundary
(dual_rl* -> duel_rl*, earlier protocol IDs), a record carrying two disagreeing
spellings is rejected, and no saved file or directory is rewritten or renamed.
"""

import asyncio
import copy
import fcntl
import gzip
import hashlib
import importlib.util
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import verifiers.v1 as vf
from nemotron_duel_rl import journal as journal_module
from nemotron_duel_rl import provenance
from nemotron_duel_rl.infer import archived_trace_fields, saved_manifest
from nemotron_duel_rl.journal import TurnJournal
from nemotron_duel_rl.protocol import DuelRLSettings
from nemotron_duel_rl.provenance import RETIRED_RENDERER, canonical_task_record, journal_identity, read_saved_episode
from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask, DuelRLTaskConfig
from pydantic import ValidationError
from verifiers.v1.configs.agent import WireAgentConfig
from verifiers.v1.utils.loaders import environment_class, harness_class, taskset_class

from prime_rl.duel import DuelProtocol

PROPOSER_FIRST = {"protocol": "fixed_submission", "adversary_turns": 1, "ally_turns": 1}
HISTORICAL_NAMES = ("dual_rl", "nemotron_dual", "DualRL", "visible_dual")


def test_verifiers_loads_only_the_canonical_plugins():
    import nemotron_duel_rl
    from nemotron_duel_rl.bucket_taskset import DuelBucketTaskset
    from nemotron_duel_rl.env import DuelEnv
    from nemotron_duel_rl.harness import DuelRLHarness
    from nemotron_duel_rl.taskset import DuelRLTaskset

    assert harness_class("nemotron_duel_rl") is DuelRLHarness
    assert taskset_class("nemotron_duel_rl") is DuelRLTaskset
    assert taskset_class("nemotron_duel_buckets") is DuelBucketTaskset
    for plugin in ("nemotron_duel_rl", "nemotron_duel_buckets"):
        assert environment_class(plugin, plugin) is environment_class(plugin) is DuelEnv
    assert sorted(nemotron_duel_rl.__all__) == ["DuelEnv", "DuelRLHarness", "DuelRLTaskset"]
    # The pre-rename plugin IDs are not importable; their configs run on pinned older source.
    for archived in ("nemotron_dual_rl", "nemotron_dual_buckets"):
        assert importlib.util.find_spec(archived) is None


def run_make_config(tmp_path, monkeypatch, *extra):
    from nemotron_duel_rl import make_config

    args = ["make_config", "--snapshot", "policy", "--dataset", "data", "--qwen-url", "http://local"]
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(tmp_path), *extra])
    make_config.main()
    return {path.name: path.read_text() for path in tmp_path.glob("*.json")}


@pytest.mark.parametrize(
    "extra,protocol",
    [((), "proposer_first_duel"), (("--protocol", "proposer_adversary_duel"), "proposer_adversary_duel")],
)
def test_make_config_writes_only_canonical_names(tmp_path, monkeypatch, extra, protocol):
    from prime_rl.configs.orchestrator import OrchestratorConfig

    written = run_make_config(tmp_path, monkeypatch, *extra)
    assert sorted(written) == ["duel_rl.json", "inference.json", "orchestrator.json", "trainer.json"]
    assert json.loads(written["duel_rl.json"])["protocol"] == protocol
    orchestrator = OrchestratorConfig.model_validate_json(written["orchestrator.json"])
    assert [env.algo.type for env in orchestrator.train.env] == ["duel_rl"]
    env = json.loads(written["orchestrator.json"])["train"]["env"][0]["env"]
    assert env["id"] == env["taskset"]["id"] == "nemotron_duel_rl"
    assert env["taskset"]["task"]["duel_rl"]["protocol"] == protocol
    for name, text in written.items():
        assert not any(old in text for old in HISTORICAL_NAMES), name


def legacy_spelling(mapping):
    renamed = {}
    for key, value in mapping.items():
        if key == "duel_rl" or key.startswith("duel_rl_"):
            key = "dual_rl" + key[len("duel_rl") :]
        elif key.startswith("prime_rl_duel_rl"):
            key = "prime_rl_dual_rl" + key[len("prime_rl_duel_rl") :]
        renamed[key] = value
    return renamed


ARCHIVED_PROTOCOL_IDS = {"proposer_first_duel": "fixed_submission", "proposer_adversary_duel": "revisable_answer"}


def legacy_config(config, *, count_only=False):
    """A task config as an earlier producer saved it: dual_rl key and initial protocol IDs."""
    old = legacy_spelling(config)
    settings = dict(old["dual_rl"])
    if count_only:
        # Count-only archives predate the protocol tag and every Ally field.
        for key in ("protocol", "ally_turns", "ally_budget"):
            del settings[key]
    else:
        settings["protocol"] = ARCHIVED_PROTOCOL_IDS[settings["protocol"]]
    return {**old, "dual_rl": settings}


# Task config and task data


@pytest.mark.parametrize(
    "settings,protocol",
    [
        (PROPOSER_FIRST, DuelProtocol.PROPOSER_FIRST_DUEL),
        ({**PROPOSER_FIRST, "protocol": "proposer_first_debate"}, DuelProtocol.PROPOSER_FIRST_DUEL),
        ({"protocol": "revisable_answer"}, DuelProtocol.PROPOSER_ADVERSARY_DUEL),
        ({"protocol": "proposer_adversary_debate"}, DuelProtocol.PROPOSER_ADVERSARY_DUEL),
        # Count-only archives predate the protocol tag.
        ({"proposer_turns": 2, "adversary_turns": 1}, DuelProtocol.PROPOSER_ADVERSARY_DUEL),
    ],
)
def test_task_config_reads_dual_rl_and_serializes_canonically(settings, protocol):
    original = {"dual_rl": dict(settings)}
    saved = copy.deepcopy(original)
    config = DuelRLTaskConfig.model_validate(saved)
    assert saved == original  # the saved mapping is read, never rewritten
    assert config == DuelRLTaskConfig.model_validate({"duel_rl": settings})
    assert not hasattr(config, "dual_rl")
    assert config.duel_rl.protocol == protocol
    dumped = config.model_dump(mode="json")
    assert "dual_rl" not in dumped and dumped["duel_rl"]["protocol"] == protocol.value
    assert DuelRLTaskConfig.model_validate_json(config.model_dump_json()) == config


def test_task_config_rejects_disagreeing_spellings_instead_of_choosing_one():
    with pytest.raises(ValidationError, match="Conflicting Duel RL fields"):
        DuelRLTaskConfig.model_validate({"dual_rl": PROPOSER_FIRST, "duel_rl": {**PROPOSER_FIRST, "ally_turns": 0}})
    # Identical duplicates carry no ambiguity.
    both = DuelRLTaskConfig.model_validate({"dual_rl": PROPOSER_FIRST, "duel_rl": PROPOSER_FIRST})
    assert both == DuelRLTaskConfig.model_validate({"duel_rl": PROPOSER_FIRST})


def test_task_data_reads_dual_rl_attempt_id():
    row = dict(idx=0, problem="p", problem_uuid="u", prompt="p")
    data = DuelRLData.model_validate({**row, "dual_rl_attempt_id": "group:3"})
    assert not hasattr(data, "dual_rl_attempt_id")
    assert data.duel_rl_attempt_id == "group:3"
    assert "dual_rl_attempt_id" not in data.model_dump() and data.model_dump()["duel_rl_attempt_id"] == "group:3"
    with pytest.raises(ValidationError, match="Conflicting Duel RL fields"):
        DuelRLData.model_validate({**row, "dual_rl_attempt_id": "group:3", "duel_rl_attempt_id": "group:4"})


# Scoring an archived trace


def legacy_trace(data, *, conflicting=False):
    trace = vf.Trace(
        task=vf.TraceTask(type="DuelRLTask", data=data), agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True)
    )
    trace.info["prime_rl_dual_rl"] = {"version": 1}
    trace.info["dual_rl_attempt_id"] = "archived-group:1"
    trace.info["dual_rl_transcript"] = [
        dict(role=role, prompt_ids=[1], output_ids=[2], visible_ids=[2], node=i)
        for i, role in enumerate(["proposer", "adversary"])
    ]
    trace.metrics["dual_rl_requested_turns"] = 2
    if conflicting:
        trace.info["duel_rl_attempt_id"] = "another-group:1"
    return trace


@pytest.mark.parametrize("conflicting", [False, True])
def test_archived_trace_scores_under_its_original_identity(conflicting):
    data = DuelRLData(idx=0, problem="p", problem_uuid="id", prompt="p")
    task = DuelRLTask(data, DuelRLTaskConfig(duel_rl=DuelRLSettings(protocol="proposer_adversary_debate")))
    trace = legacy_trace(data, conflicting=conflicting)
    info = trace.info
    q = SimpleNamespace(judge=AsyncMock(return_value=dict(score=1, status="resolved", samples=1)))
    s = SimpleNamespace(judge=AsyncMock(return_value=dict(score=0, status="resolved", samples=1)))
    with (
        patch("nemotron_duel_rl.taskset.validate_judged_turns"),
        patch("nemotron_duel_rl.taskset.judges", return_value=(None, q, s)),
        patch("nemotron_duel_rl.protocol.NemotronProposerAdversaryDuel.transcript", return_value="visible"),
        patch("nemotron_duel_rl.capacity.judge_input_sizes", return_value={"qwen": 5, "sol": 5}),
    ):
        if conflicting:
            with pytest.raises(ValueError, match="Conflicting Duel RL fields"):
                asyncio.run(task.duel_rl_reward(trace))
            q.judge.assert_not_called()
            assert info["dual_rl_attempt_id"] == "archived-group:1"
            return
        assert asyncio.run(task.duel_rl_reward(trace)) == 1
    assert trace.info is info
    assert not any(k.startswith(("dual_rl", "prime_rl_dual_rl")) for k in [*trace.info, *trace.metrics])
    assert trace.info["prime_rl_duel_rl"]["resolved"] is True
    assert trace.info["proof_journal_id"] == "archived-group:1"
    assert q.judge.call_args.args[0] == s.judge.call_args.args[0] == "archived-group:1"
    assert trace.metrics["duel_rl_requested_turns"] == 2
    assert trace.metrics["duel_rl_sol_adversary_win"] == 1.0


# Turn journal


def spec(**settings):
    return {"config": DuelRLTaskConfig(duel_rl=DuelRLSettings(**settings)).model_dump(mode="json"), "model": "m"}


def legacy_journal(root, identity, saved):
    directory = root / "dual_rl-turns" / hashlib.sha256(identity.encode()).hexdigest()
    directory.mkdir(parents=True)
    (directory / "spec.json").write_text(json.dumps(saved))
    return directory


def legacy_spec(*, count_only=False, **settings):
    saved = spec(**settings)
    return {**saved, "config": legacy_config(saved["config"], count_only=count_only)}


def layout(root):
    """Every entry under a journal root, with links shown by their target."""
    return sorted(
        (str(path.relative_to(root)), str(path.readlink()) if path.is_symlink() else None) for path in root.rglob("*")
    )


def test_fresh_root_has_only_the_canonical_journal_directory(tmp_path):
    journal = TurnJournal(tmp_path, "fresh", spec(**PROPOSER_FIRST))
    assert journal.root.parent == tmp_path / "duel_rl-turns"
    assert [path.name for path in tmp_path.iterdir()] == ["duel_rl-turns"]
    legacy = tmp_path / "dual_rl-turns"
    assert not legacy.exists() and not legacy.is_symlink()
    with (journal.root / "lock").open("a") as other_worker:
        fcntl.flock(other_worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            TurnJournal(tmp_path, "fresh", spec(**PROPOSER_FIRST))
    saved = json.loads((journal.root / "spec.json").read_text())
    assert "dual_rl" not in saved["config"] and saved["config"]["duel_rl"]["protocol"] == "proposer_first_duel"
    # A second attempt and a reopened attempt add no other name.
    assert TurnJournal(tmp_path, "second", spec(**PROPOSER_FIRST)).root.parent == journal.root.parent
    assert TurnJournal(tmp_path, "fresh", spec(**PROPOSER_FIRST)).root == journal.root
    assert [path.name for path in tmp_path.iterdir()] == ["duel_rl-turns"]


@pytest.mark.parametrize("settings", [PROPOSER_FIRST, {"proposer_turns": 1, "adversary_turns": 1}])
def test_recovered_attempt_keeps_its_legacy_lock_intents_and_spec(tmp_path, settings):
    saved = legacy_spec(count_only="protocol" not in settings, **settings)
    del saved["config"]["sol_reasoning_effort"]
    directory = legacy_journal(tmp_path, "attempt", saved)
    (directory / "turn-000000-intent.json").write_text(json.dumps({"prompt_ids": [1]}))
    archived = (directory / "spec.json").read_bytes()
    requested = spec(**settings)
    with pytest.raises(ValueError, match="different configuration"):
        TurnJournal(tmp_path, "attempt", requested)
    requested["config"]["sol_reasoning_effort"] = "high"
    journal = TurnJournal(tmp_path, "attempt", requested)
    assert journal.root == directory
    assert (directory / "spec.json").read_bytes() == archived
    assert not (tmp_path / "duel_rl-turns").exists()  # no duplicate attempt under the new name
    with pytest.raises(RuntimeError, match="Ambiguous"):
        journal.begin(0, [1])
    # Every existing mismatch guard still applies to the legacy record.
    with pytest.raises(ValueError, match="different configuration"):
        TurnJournal(tmp_path, "attempt", spec(**{**settings, "history_mode": "full"}))
    with pytest.raises(ValueError, match="different configuration"):
        TurnJournal(tmp_path, "attempt", {**spec(**settings), "model": "other"})


def test_new_attempt_in_a_pre_rename_root_shares_its_single_directory(tmp_path):
    # Pre-rename workers in this root lock and intend under dual_rl-turns only.
    directory = legacy_journal(tmp_path, "attempt", legacy_spec(**PROPOSER_FIRST))
    journal = TurnJournal(tmp_path, "another", spec(**PROPOSER_FIRST))
    assert journal.root.parent == directory.parent
    assert [path.name for path in tmp_path.iterdir()] == ["dual_rl-turns"]
    with (journal.root / "lock").open("a") as legacy_worker:
        fcntl.flock(legacy_worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            TurnJournal(tmp_path, "another", spec(**PROPOSER_FIRST))


def test_legacy_and_current_operators_lock_the_same_file(tmp_path):
    directory = legacy_journal(tmp_path, "attempt", legacy_spec(**PROPOSER_FIRST))
    with (directory / "lock").open("w") as legacy_operator:
        fcntl.flock(legacy_operator, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            TurnJournal(tmp_path, "attempt", spec(**PROPOSER_FIRST))
    assert not (tmp_path / "duel_rl-turns").exists()
    assert TurnJournal(tmp_path, "attempt", spec(**PROPOSER_FIRST)).root / "lock" == directory / "lock"


@pytest.mark.parametrize("target", ["duel_rl-turns", "absolute"])
def test_transitional_link_layout_uses_the_canonical_directory(tmp_path, target):
    # The transitional release stored journals in duel_rl-turns behind a dual_rl-turns link.
    current = tmp_path / "duel_rl-turns"
    current.mkdir()
    link = tmp_path / "dual_rl-turns"
    link.symlink_to(current if target == "absolute" else current.name, target_is_directory=True)
    started = link / hashlib.sha256(b"attempt").hexdigest()
    started.mkdir()
    (started / "spec.json").write_text(json.dumps(spec(**PROPOSER_FIRST)))
    (started / "turn-000000-intent.json").write_text(json.dumps({"prompt_ids": [1]}))
    before = layout(tmp_path)
    journal = TurnJournal(tmp_path, "attempt", spec(**PROPOSER_FIRST))
    assert journal.root == current / started.name
    with pytest.raises(RuntimeError, match="Ambiguous"):
        journal.begin(0, [1])
    with (started / "lock").open("a") as transitional_worker:
        fcntl.flock(transitional_worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            TurnJournal(tmp_path, "attempt", spec(**PROPOSER_FIRST))
    # The link is kept as-is; a new attempt also goes to the canonical directory.
    assert TurnJournal(tmp_path, "new", spec(**PROPOSER_FIRST)).root.parent == current
    assert link.is_symlink() and {path.name for path in tmp_path.iterdir()} == {"duel_rl-turns", "dual_rl-turns"}
    after = {entry for entry in layout(tmp_path) if not entry[0].startswith("dual_rl-turns/")}
    assert {entry for entry in before if not entry[0].startswith("dual_rl-turns/")} <= after


def test_two_real_journal_roots_are_never_resolved_silently(tmp_path):
    legacy = legacy_journal(tmp_path, "attempt", legacy_spec(**PROPOSER_FIRST))
    current = tmp_path / "duel_rl-turns" / legacy.name
    current.mkdir(parents=True)
    (current / "turn-000000-intent.json").write_text(json.dumps({"prompt_ids": [2]}))
    before = layout(tmp_path)
    # Neither the shared attempt nor an attempt that exists in only one root is chosen.
    for identity in ("attempt", "elsewhere"):
        with pytest.raises(ValueError, match="both"):
            TurnJournal(tmp_path, identity, spec(**PROPOSER_FIRST))
    assert layout(tmp_path) == before


def unexpected_layout(root, case):
    current, legacy = root / "duel_rl-turns", root / "dual_rl-turns"
    if case == "link_elsewhere":
        (root / "other").mkdir()
        current.mkdir()
        legacy.symlink_to("other", target_is_directory=True)
    elif case == "dangling_link":
        legacy.symlink_to("duel_rl-turns", target_is_directory=True)
    elif case == "legacy_file":
        legacy.write_text("")
    elif case == "current_link":
        legacy.mkdir()
        current.symlink_to(legacy.name, target_is_directory=True)


@pytest.mark.parametrize("case", ["link_elsewhere", "dangling_link", "legacy_file", "current_link"])
def test_unexpected_journal_roots_fail_closed_without_changes(tmp_path, case):
    unexpected_layout(tmp_path, case)
    before = layout(tmp_path)
    with pytest.raises(ValueError, match="reconcile"):
        TurnJournal(tmp_path, "attempt", spec(**PROPOSER_FIRST))
    assert layout(tmp_path) == before


def test_root_created_by_a_pre_rename_worker_while_opening_is_refused(tmp_path, monkeypatch):
    def racing_flock(handle, flags):
        (tmp_path / "dual_rl-turns").mkdir(exist_ok=True)
        fcntl.flock(handle, flags)

    locks = SimpleNamespace(flock=racing_flock, LOCK_EX=fcntl.LOCK_EX, LOCK_NB=fcntl.LOCK_NB)
    monkeypatch.setattr(journal_module, "fcntl", locks)
    with pytest.raises(ValueError, match="both"):
        TurnJournal(tmp_path, "fresh", spec(**PROPOSER_FIRST))
    assert not list(tmp_path.rglob("spec.json"))


def test_identity_normalizes_spelling_only():
    current, old = spec(**PROPOSER_FIRST), legacy_spec(**PROPOSER_FIRST)
    assert journal_identity(old) == journal_identity(current)
    assert canonical_task_record(old, "config") == canonical_task_record(current, "config")
    changed = legacy_spec(**{**PROPOSER_FIRST, "history_mode": "full"})
    assert journal_identity(changed) != journal_identity(current)
    both = {**old, "config": {**old["config"], "duel_rl": {**old["config"]["dual_rl"], "ally_turns": 0}}}
    with pytest.raises(ValueError, match="Conflicting Duel RL fields"):
        journal_identity(both)


# Inference archives


def test_inference_manifest_reads_old_task_config_but_not_changed_sources():
    task_config = spec(**PROPOSER_FIRST)["config"]
    manifest = {"version": 2, "implementation_sha256": {"taskset.py": "a" * 64}, "task_config": task_config}
    archived = {**manifest, "task_config": legacy_config(task_config)}
    assert canonical_task_record(archived, "task_config") == manifest
    changed = {**archived, "implementation_sha256": {"taskset.py": "b" * 64}}
    assert canonical_task_record(changed, "task_config") != manifest
    unknown = {**archived, "implementation_sha256": {**manifest["implementation_sha256"], "debate.py": "c" * 64}}
    assert canonical_task_record(unknown, "task_config") != manifest
    rejudged = {**archived, "prompts": {"qwen_rubric": "d" * 64}}
    assert canonical_task_record(rejudged, "task_config") != manifest


@pytest.mark.parametrize("as_dict", [False, True])
def test_archived_episode_fields_read_from_models_or_dictionaries(as_dict):
    from .test_duel_rl import physical_trace

    trace = physical_trace()
    trace.info = legacy_spelling({**trace.info, "duel_rl_transcript": []})
    trace.metrics.update(dual_rl_sol_verdict_valid=1.0)
    source = json.loads(trace.model_dump_json()) if as_dict else trace
    original = copy.deepcopy(source if as_dict else (trace.info, trace.metrics))
    info, metrics = archived_trace_fields(source)
    assert info["prime_rl_duel_rl"]["version"] == 1 and info["duel_rl_transcript"] == []
    assert metrics["duel_rl_sol_verdict_valid"] == 1.0
    assert (source if as_dict else (trace.info, trace.metrics)) == original
    trace.metrics["duel_rl_sol_verdict_valid"] = 0.0
    with pytest.raises(ValueError, match="Conflicting Duel RL fields"):
        archived_trace_fields(trace)


# Archived episode and configuration recovery


def recorded_gpu_episode(proof):
    """A saved GPU episode as JSON: the pre-rename env and harness IDs and a train-client renderer."""
    from .test_duel_rl import physical_trace

    trace = physical_trace()
    trace.nodes[1].message.content = proof
    client = {
        "type": "train",
        "base_url": "http://unused/v1",
        "renderer_model_name": "unused",
        "renderer": {"name": "custom", "import_path": provenance.CURRENT_RENDERER},
    }
    config = WireAgentConfig.model_validate({"client": client, "harness": {"id": "nemotron_dual_rl"}})
    trace.agent = vf.AgentInfo(config=config, trainable=True)
    episode = vf.WireEpisode(task=trace.task, env=vf.EnvInfo(id="nemotron_dual_rl"), traces=[trace], ok=True)
    return episode.model_dump_json(context={"float_decimals": None})


def test_archived_episode_reads_without_importing_the_retired_renderer(monkeypatch):
    monkeypatch.setitem(sys.modules, "nemotron_dual_rl", None)  # the deleted package cannot be imported
    proof = f"As {RETIRED_RENDERER} did in nemotron_dual_rl, a dual_rl proof keeps every old name."
    canonical = recorded_gpu_episode(proof)
    record = json.loads(canonical)
    record["traces"][0]["agent"]["config"]["client"]["renderer"]["import_path"] = RETIRED_RENDERER
    archived = gzip.compress(json.dumps(record).encode())
    with pytest.raises((ValidationError, ImportError)):
        vf.WireEpisode.model_validate_json(gzip.decompress(archived))
    episode = read_saved_episode(gzip.decompress(archived))
    assert episode == vf.WireEpisode.model_validate_json(canonical)
    assert episode.env.id == "nemotron_dual_rl" and episode.traces[0].nodes[1].message.content == proof
    assert json.loads(episode.model_dump_json())["traces"][0]["agent"]["config"]["harness"]["id"] == "nemotron_dual_rl"
    assert read_saved_episode(canonical) == episode  # recorded text alone is never rewritten
    # A canonical episode goes straight to native JSON validation.
    monkeypatch.setattr(provenance, "json", None)
    ordinary = recorded_gpu_episode("An ordinary nemotron_dual_rl proof.")
    assert read_saved_episode(ordinary) == vf.WireEpisode.model_validate_json(ordinary)


# Native full-state resume reads the saved task, standard or Duel


@pytest.mark.parametrize("saved_task", [{"dual_rl": {"qwen_context": 4096}}, {"qwen_context": 4096}])
def test_native_resume_recognizes_an_archived_duel_task(tmp_path, saved_task):
    pytest.importorskip("torch")
    from nemotron_rl.resume import prepare_resume

    source = tmp_path / "old"
    source.mkdir()
    (source / "trainer-metrics.jsonl").write_text(json.dumps({"step": 2, "metrics": {"time/step": 1}}) + "\n")
    (source / "trainer.json").write_text(json.dumps({"model": {}, "optim": {}, "output_dir": str(source / "run")}))
    taskset = {"seed": 42, "task": saved_task}
    (source / "orchestrator.json").write_text(
        json.dumps({"output_dir": str(source / "run"), "train": {"env": [{"env": {"taskset": taskset}}]}})
    )
    new_task = {"duel_rl": {"qwen_context": 4096}} if "dual_rl" in saved_task else {}
    configs = {
        "trainer": {"max_steps": 10, "model": {}, "optim": {}, "ckpt": {}, "output_dir": str(tmp_path / "new/run")},
        "orchestrator": {
            "ckpt": {},
            "output_dir": str(tmp_path / "new/run"),
            "train": {"env": [{"env": {"taskset": {"seed": 42, "task": new_task}}}]},
        },
    }
    phase = tmp_path / "new/production"
    phase.mkdir(parents=True)
    request = {"resume_from": str(source), "resume_step": 1, "resume_bucket_seed": 7, "qwen_context": 8192}
    # Past the context check, the missing checkpoint stops the prepared resume.
    with pytest.raises((ValueError, OSError)) as error:
        prepare_resume(request, configs, phase, copy_inference_export=False)
    # The standard guard still holds; a Duel task's context belongs to its own settings.
    context_guard = "preserve the frozen Qwen judge context" in str(error.value)
    assert context_guard == ("dual_rl" not in saved_task)
    assert "qwen_context" not in configs["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]
    assert json.loads((source / "orchestrator.json").read_text())["train"]["env"][0]["env"]["taskset"] == taskset


@pytest.mark.parametrize("followup", [False, True])
def test_infer_recovers_the_pinned_judge_edition_without_rewriting_the_manifest(tmp_path, followup):
    path = tmp_path / "manifest.json"
    pins = {"qwen_rubric": "before"}
    if followup:
        pins["qwen_verdict_followup"] = "deadline"
    record = {
        "implementation_sha256": {"harness.py": "before"},
        "task_config": {"dual_rl": PROPOSER_FIRST},
        "prompts": pins,
    }
    original = json.dumps(record)
    path.write_text(original)
    saved = saved_manifest(tmp_path)
    assert saved["task_config"]["qwen_verdict_followup"] is followup
    assert saved["prompts"] == pins and saved["implementation_sha256"] == record["implementation_sha256"]
    assert path.read_text() == original
    record["task_config"]["qwen_verdict_followup"] = not followup
    path.write_text(json.dumps(record))
    assert saved_manifest(tmp_path)["task_config"]["qwen_verdict_followup"] is not followup


@pytest.mark.asyncio
async def test_infer_reentry_uses_the_recorded_effort(tmp_path, monkeypatch):
    from nemotron_duel_rl import infer

    args = infer.argument_parser().parse_args(
        "--snapshot policy --dataset data --policy-url http://policy/v1 --qwen-url http://judge/v1 --questions 0".split()
        + ["--output", str(tmp_path)]
    )
    args.dataset = tmp_path / "proofs.jsonl"
    args.dataset.write_text('{"uuid":"q","problem":"Prove 2=2."}\n')
    args.sol_model = "fixture-judge"
    efforts = []

    def capture(env):
        efforts.append(env.taskset.task.sol_reasoning_effort)
        raise RuntimeError("Captured task")

    monkeypatch.setattr(infer, "load_environment", capture)
    with pytest.raises(RuntimeError, match="Captured task"):
        await infer.run(args)
    path = tmp_path / "manifest.json"
    path.write_text('{"task_config": {}}')
    with pytest.raises(RuntimeError, match="Captured task"):
        await infer.run(args)
    assert efforts == ["medium", "high"]
    args.sol_reasoning_effort = "medium"
    with pytest.raises(ValueError, match="different Sol reasoning effort"):
        await infer.run(args)
    assert path.read_text() == '{"task_config": {}}'
