import io
import json

import pytest
from nemotron_rl import native_sol_lifecycle as lifecycle

COMPLETE = {"status": "RUN_COMPLETE", "reason": "TARGET_REACHED"}
STATUS = dict(run_uid="run-1", attempt_uid="att-2", owns_attempt=True, outcome=COMPLETE, cleanup="RELEASED")
STATUS.update(attempt_cleanup="RELEASED", outcome_pending=False, evidence_pending=False)
ZEROS = dict(pending=0, active_batches=0, fast_api_outstanding=0, errors=[])


def native(journal, **extra):
    task = {"sol_mode": "batch_only", "journal_dir": str(journal), **extra}
    env = {"id": "nemotron_duel_rl", "taskset": {"id": "nemotron_duel_buckets", "task": task}}
    return {"orchestrator": {"train": {"env": [{"env": env}]}}}


@pytest.fixture(params=[{}, {"attempt_uid": "att-2"}], ids=["single", "branch"])
def run(request, tmp_path):
    key = "att-2.b1" if request.param else "att-2"  # a derived branch row names its physical attempt
    for attempt in ("att-1", "att-2", "foreign"):
        (tmp_path / attempt / "sol-batch").mkdir(parents=True)
        launch = tmp_path / "logical" / "attempts" / attempt / "launch"
        launch.mkdir(parents=True)
        (launch / "native-original.json").write_text(json.dumps(native(tmp_path / attempt)))
    rows = {"att-1": {"branch_id": "att-1"}, key: {"branch_id": key, **request.param}}
    descriptor = dict(schema_version=1, run_uid="run-1", active_attempt=key, attempts=rows)
    (tmp_path / "logical" / "logical-run.json").write_text(json.dumps(descriptor))
    return tmp_path


def close(root, journal="att-2", retire=False, **changes):
    return lifecycle.close({**STATUS, **changes}, str(root / "logical"), str(root / journal), retire)


CANCELLED = [{"status": "RUN_CANCELLED", "reason": reason} for reason in ("USER_PAUSE", "CANCEL")]


@pytest.mark.parametrize("outcome", CANCELLED, ids=["user_pause", "cancel"])
def test_retire_closes_explicit_cancellation(run, outcome):
    stopped = dict(outcome=outcome, pause_ready=True)  # the real Standard142 final status shape
    with pytest.raises(ValueError):
        close(run, **stopped)  # no automatic closure without the operator assertion
    assert close(run, retire=True, **stopped)["result"] == "CLOSED"
    assert close(run, retire=True, **stopped)["result"] == "CLOSED"  # an equal retry
    spool = run / "att-2" / "sol-batch"
    marker = json.loads((spool / "producer-closed.json").read_text())
    assert marker["retired"] is True and "success" not in marker and marker["reason"] == outcome["reason"]
    with pytest.raises(FileExistsError):
        close(run)  # a conflicting completion retry cannot relabel the evidence
    for name in ("status.json", "complete.json"):
        (spool / name).write_text(json.dumps(ZEROS))
    assert lifecycle.drained(str(run / "att-2")) == {"result": "DRAINED"}


@pytest.mark.parametrize(
    "journal, changes",
    [
        ("att-2", dict(outcome=COMPLETE)),  # completion uses the normal close
        ("att-2", dict(outcome={"status": "RUN_EXPIRED", "reason": "CANCEL"})),
        ("att-2", dict(outcome={"status": "RUN_FAILED", "reason": "USER_PAUSE"})),
        ("att-2", dict(outcome={"status": "RUN_CANCELLED", "reason": "EVICTION"})),
        ("att-2", dict(outcome=CANCELLED[0], cleanup="PENDING")),
        ("att-2", dict(outcome=CANCELLED[1], attempt_uid="att-1")),
        ("att-1", dict(outcome=CANCELLED[0])),
    ],
)
def test_retire_refused(run, journal, changes):
    with pytest.raises(ValueError):
        close(run, journal, retire=True, **changes)
    assert not list(run.glob("*/sol-batch/producer-closed.json"))


def test_close_is_idempotent_and_never_clobbers(run):
    marker = run / "att-2" / "sol-batch" / "producer-closed.json"
    assert close(run)["result"] == "CLOSED"
    published = marker.read_bytes()
    assert json.loads(published)["attempt_uid"] == "att-2"
    assert close(run)["result"] == "CLOSED"  # an equal retry
    assert marker.read_bytes() == published
    marker.unlink()
    marker.write_text(json.dumps({"run_uid": "other"}))
    conflicting = marker.read_bytes()
    with pytest.raises(FileExistsError):
        close(run)
    assert marker.read_bytes() == conflicting
    assert [p.name for p in marker.parent.iterdir()] == ["producer-closed.json"]


def test_close_refuses_descriptor_changed_before_publication(run, monkeypatch):
    descriptor = run / "logical" / "logical-run.json"
    resolve = lifecycle.journals

    def resumed(config):  # another operator moves the active attempt mid-close
        descriptor.write_text(json.dumps({**json.loads(descriptor.read_text()), "active_attempt": "att-1"}))
        return resolve(config)

    monkeypatch.setattr(lifecycle, "journals", resumed)
    with pytest.raises(ValueError):
        close(run)
    assert not list(run.glob("*/sol-batch/producer-closed.json"))


@pytest.mark.parametrize(
    "journal, changes",
    [
        ("att-2", dict(outcome={"status": "RUN_CANCELLED", "reason": "USER_PAUSE"})),  # paused
        ("att-2", dict(cleanup="PENDING")),
        ("att-2", dict(attempt_cleanup="PENDING")),
        ("att-2", dict(outcome_pending=True)),
        ("att-2", dict(evidence_pending=True)),
        ("att-2", dict(owns_attempt=1)),  # ownership and pending evidence are exact booleans
        ("att-2", dict(outcome_pending=0)),
        ("att-2", dict(evidence_pending=None)),
        ("att-2", dict(owns_attempt=False, selection=STATUS)),  # only top-level manage fields count
        ("att-2", dict(owns_attempt=False)),  # read-only attachment
        ("att-2", dict(attempt_uid="att-1")),  # previous attempt's owner
        ("att-2", dict(attempt_uid="att-2.b1")),  # branch key is not the physical attempt
        ("att-1", {}),  # previous attempt's journal
        ("foreign", {}),
    ],
)
def test_close_refused(run, journal, changes):
    with pytest.raises(ValueError):
        close(run, journal, **changes)
    assert not list(run.glob("*/sol-batch/producer-closed.json"))


@pytest.mark.parametrize(
    "bad", [{}, dict(pending=1), dict(active_batches=1), dict(fast_api_outstanding=1), dict(errors=[{}])]
)
def test_drained_requires_closure_and_drain(run, bad):
    spool = run / "att-2" / "sol-batch"
    (spool / "status.json").write_text(json.dumps({**ZEROS, **bad}))
    (spool / "complete.json").write_text(json.dumps(ZEROS))
    with pytest.raises(OSError):
        lifecycle.drained(str(run / "att-2"))  # producer still open
    close(run)
    if bad:
        with pytest.raises(ValueError):
            lifecycle.drained(str(run / "att-2"))
    else:
        assert lifecycle.drained(str(run / "att-2")) == {"result": "DRAINED"}


def standard(journal, taskset="nemotron_buckets", **task):
    """The Standard Oracle shape: `nemotron_rl` bucket tasks in both train and eval."""
    env = {"id": "nemotron_rl", "taskset": {"id": taskset, "task": {"journal_dir": str(journal), **task}}}
    return {"orchestrator": {section: {"env": [{"env": env}]} for section in ("train", "eval")}}


QWEN = dict(secondary_judge="qwen", reward_judge="sol")
SECONDARY_ZEROS = dict(pending=0, inflight=0, errors=[])


@pytest.mark.parametrize(
    "shape",
    [
        lambda j: native(j, **QWEN),
        lambda j: standard(j, **QWEN),
        lambda j: standard(j, "nemotron_rl", **QWEN),
    ],
    ids=["duel", "standard_buckets", "standard_rl"],
)
def test_secondary_lane_closes_and_drains_its_own_spool(run, shape):
    spool, journal = run / "att-2" / "qwen-secondary", str(run / "att-2")
    spool.mkdir()
    with pytest.raises(ValueError):  # the active attempt declares no secondary lane for this journal
        lifecycle.close(STATUS, str(run / "logical"), journal, lane="secondary")
    launch = run / "logical" / "attempts" / "att-2" / "launch" / "native-original.json"
    launch.write_text(json.dumps(shape(run / "att-2")))
    assert lifecycle.close(STATUS, str(run / "logical"), journal, lane="secondary")["result"] == "CLOSED"
    assert (spool / "producer-closed.json").exists()
    assert not (run / "att-2" / "sol-batch" / "producer-closed.json").exists()  # lanes close separately
    refused = [
        ZEROS,  # Sol counters are not the secondary contract
        dict(pending=0, in_flight=0, errors=[]),  # not the worker's counter name
        dict(pending=0, inflight=0),  # errors must be present and empty
        *({**SECONDARY_ZEROS, **change} for change in (dict(pending=1), dict(inflight=1), dict(inflight=0.0))),
        {**SECONDARY_ZEROS, "errors": [{}]},
    ]
    for bad in refused:
        (spool / "complete.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            lifecycle.drained(journal, lane="secondary")
    (spool / "complete.json").write_text(json.dumps(SECONDARY_ZEROS))
    assert lifecycle.drained(journal, lane="secondary") == {"result": "DRAINED"}


def test_standard_without_secondary_is_not_a_secondary_journal(run):
    (run / "att-2" / "qwen-secondary").mkdir()
    launch = run / "logical" / "attempts" / "att-2" / "launch" / "native-original.json"
    launch.write_text(json.dumps(standard(run / "att-2")))
    with pytest.raises(ValueError):
        lifecycle.close(STATUS, str(run / "logical"), str(run / "att-2"), lane="secondary")
    launch.write_text(json.dumps(standard(run / "att-2", sol_mode="batch_only")))
    assert close(run)["result"] == "CLOSED"
    assert list(run.glob("att-2/*/producer-closed.json")) == [run / "att-2" / "sol-batch" / "producer-closed.json"]


def test_cli(run, monkeypatch, capsys):
    args = ["close", "--logical-root", str(run / "logical"), "--journal", str(run / "att-2")]
    for status, code in ((dict(STATUS, cleanup="PENDING"), 1), (STATUS, 0)):
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(status)))
        assert lifecycle.main(args) == code
    assert [json.loads(line)["result"] for line in capsys.readouterr().out.splitlines()] == ["REFUSED", "CLOSED"]
    with pytest.raises(SystemExit):
        lifecycle.main(["drained", "--logical-root", str(run / "logical"), "--journal", str(run / "att-2")])
    with pytest.raises(SystemExit):
        lifecycle.main(["drained", "--retire", "--journal", str(run / "att-2")])
