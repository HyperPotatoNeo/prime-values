import asyncio
import json
import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from prime_rl.orchestrator import observations
from prime_rl.orchestrator.observations import ObservationWindow
from prime_rl.orchestrator.records import public_rollout_record


def test_native_journal_preserves_snapshot_bytes_and_projection_clock(tmp_path, monkeypatch):
    payloads = [
        {"id": "prefix", "info": {"text": 'λ\x00"prime_rl_observation"', "prime_rl_observation": 2**100, "tail": 3}},
        {"id": "final", "task": {"idx": 5, "value_function_prompt": "private"}},
        {"id": "scoring", "metrics": {"score": 1}, "info": {"sol_batch": {"key": "pending"}}},
    ]
    rows = [SimpleNamespace(to_record=lambda row=row: deepcopy(row)) for row in payloads]
    direct, native = ObservationWindow(), ObservationWindow()
    native.id = direct.id
    events = []

    def clock():
        events.append("clock")
        return 77.25

    monkeypatch.setattr(observations, "time", SimpleNamespace(time=clock))
    direct.record(
        [public_rollout_record(row) for row in rows],
        tmp_path / "direct",
        step=1,
        reason="shipment",
        keep_for_cohort=True,
    )
    events.clear()
    monkeypatch.setattr(observations, "_SPOOL_MEMORY_LIMIT", 1)  # exercise a disk-backed prefix

    def track(method):
        def wrapped(*args, **kwargs):
            events.append(method.__name__)
            return method(*args, **kwargs)

        return wrapped

    for owner, name in (
        (observations.orjson, "dumps"),
        (observations.SpooledTemporaryFile, "write"),
        (observations.SpooledTemporaryFile, "seek"),
        (Path, "open"),
    ):
        monkeypatch.setattr(owner, name, track(getattr(owner, name)))

    async def write():
        loop = asyncio.get_running_loop()
        ready, updated = asyncio.Event(), threading.Event()

        async def score():
            await ready.wait()
            payloads[-1]["metrics"]["score"] = 2
            updated.set()

        def final_projection():
            loop.call_soon_threadsafe(ready.set)
            assert updated.wait(5)
            events.append("final projection")
            return deepcopy(payloads[1])

        rows[1].to_record = final_projection
        scorer = asyncio.create_task(score())
        try:
            await native.record_rollouts(
                rows,
                tmp_path / "native",
                step=1,
                reason="shipment",
                keep_for_cohort=True,
                scoring_tasks={id(rows[-1]): scorer},
            )
        finally:
            ready.set()
            await scorer

    asyncio.run(write())
    assert events.count("clock") == 1 and events[events.index("final projection") + 1] == "clock"
    assert payloads[-1]["metrics"]["score"] == 2
    assert native.path.read_bytes() == direct.path.read_bytes()
    assert native.observer_rows == direct.observer_rows


@pytest.mark.parametrize("prior", [False, True])
def test_failed_journal_close_rolls_back_and_allows_one_retry(tmp_path, monkeypatch, prior):
    window = ObservationWindow()
    if prior:
        window.record([{"id": "prior"}], tmp_path, step=1, reason="discarded", keep_for_cohort=True)
    path = tmp_path / f"train_rollouts.{window.id}.open.jsonl"
    previous = path.read_bytes() if prior else None
    open_path = Path.open

    @contextmanager
    def failed_close(path, *args, **kwargs):
        with open_path(path, *args, **kwargs) as handle:
            yield handle
        raise OSError("buffered write failed")

    with monkeypatch.context() as fault, pytest.raises(OSError, match="buffered write"):
        fault.setattr(Path, "open", failed_close)
        window.record([{"id": "new"}], tmp_path, step=1, reason="shipment", keep_for_cohort=True)
    assert (path.read_bytes() if path.exists() else None) == previous
    assert window.parts == window.rows == int(prior)
    window.record([{"id": "new"}], tmp_path, step=1, reason="shipment", keep_for_cohort=True)
    expected = (["prior"] if prior else []) + ["new"]
    assert [row["id"] for row in window.observer_rows] == expected
    assert [json.loads(line)["id"] for line in path.read_bytes().splitlines()] == expected


@pytest.mark.parametrize("failure", ["append", "append_and_seal", "link"])
def test_cancelled_journal_failure_preserves_window_disposition_and_tail(tmp_path, monkeypatch, failure):
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.orchestrator import orchestrator as runtime

    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    for name in ("setup_logger", "intercept_vf_logging", "prepare_rollout_file_limit"):
        monkeypatch.setattr(runtime, name, Mock())
    orch = runtime.Orchestrator(OrchestratorConfig(output_dir=tmp_path))
    orch.sender = SimpleNamespace(send=AsyncMock(), close=AsyncMock())

    def row(name):
        return SimpleNamespace(
            kind="train", is_trainable=True, num_total_tokens=3, group_id="g", to_record=lambda: {"id": name}
        )

    orch.train_sink = SimpleNamespace(scoring_tasks={}, pending_rollouts=[row("pending")], stop=AsyncMock())
    step = runtime.get_step_path(runtime.get_rollout_dir(tmp_path), 1)
    step.mkdir(parents=True)
    canonical = step / "train_rollouts.jsonl"
    canonical.write_bytes(b"previously selected shipment\n")

    window = orch.observation_window
    accepted = failure == "link"
    if not accepted:
        window.record([{"id": "prior"}], step, step=1, reason="discarded")

    async def run():
        entered, release = threading.Event(), threading.Event()

        def fail(*args):
            entered.set()
            assert release.wait(5)
            raise OSError("late journal failure")

        if accepted:
            monkeypatch.setattr(runtime.os, "link", fail)
        else:
            original_open = Path.open

            @contextmanager
            def fail_append(path, mode="r", **kwargs):
                with original_open(path, mode, **kwargs) as handle:
                    yield handle
                if path == window.path and mode == "ab":
                    fail()

            monkeypatch.setattr(Path, "open", fail_append)
            if failure == "append_and_seal":
                monkeypatch.setattr(window, "finish", Mock(side_effect=OSError("interrupted seal failed")))
        batch = SimpleNamespace(samples=[object()], rollouts=[row("batch")])
        shipment = asyncio.create_task(orch.finalize_train_batch(batch))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            shipment.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(shipment, timeout=1)
        finally:
            release.set()
        with pytest.raises(ExceptionGroup) as caught:
            await orch.stop()
        errors = ["late journal failure"]
        if failure == "append_and_seal":
            errors.append("interrupted seal failed")
        assert [str(error) for error in caught.value.exceptions] == errors

    asyncio.run(run())
    assert orch.sender.send.await_count == int(accepted) and orch.progress.step == 1 + int(accepted)
    assert canonical.read_bytes() == b"previously selected shipment\n"
    disposition = {"append": "interrupted", "append_and_seal": "open", "link": "shipped"}[failure]
    (owned,) = step.glob(f"train_rollouts.{window.id}.*.jsonl")
    assert owned.name.endswith(f".{disposition}.jsonl")
    assert json.loads(owned.read_bytes())["id"] == ("batch" if accepted else "prior")
    (tail,) = tmp_path.rglob("*.tail.jsonl")
    assert json.loads(tail.read_bytes())["id"] == "pending"


def test_audit_drop_failure_preserves_independent_tail_observations(tmp_path, monkeypatch):
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.orchestrator import orchestrator as runtime
    from prime_rl.rollout_audit.journal import read_journal

    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    for name in ("setup_logger", "intercept_vf_logging", "prepare_rollout_file_limit"):
        monkeypatch.setattr(runtime, name, Mock())
    orch = runtime.Orchestrator(OrchestratorConfig(output_dir=tmp_path))
    audit = DuelCreditAudit(tmp_path / "audit", seq_len=32)
    orch.credit_audit = audit
    monkeypatch.setattr(audit, "drop", Mock(side_effect=OSError("audit volume full")))

    async def run():
        queue = asyncio.Queue()
        queue.put_nowait(SimpleNamespace(kind="eval"))
        queue.put_nowait(SimpleNamespace(kind="train", to_record=lambda: {"id": "queued"}))
        pending = SimpleNamespace(kind="train", to_record=lambda: {"id": "pending"})
        orch.dispatcher = SimpleNamespace(stop=AsyncMock(), out_q=queue, finish_audit_deliveries=lambda: None)
        orch.train_sink = SimpleNamespace(
            pending_rollouts=[pending], pending_groups={}, pending_batch=[pending], scoring_tasks={}, stop=AsyncMock()
        )
        with pytest.raises(ExceptionGroup) as caught:
            await orch.stop(orderly=True)
        assert caught.group_contains(OSError, match="audit volume full")
        assert queue.empty()

    asyncio.run(run())
    (tail,) = tmp_path.rglob("*.tail.jsonl")
    assert [json.loads(line)["id"] for line in tail.read_bytes().splitlines()] == ["pending", "queued"]
    assert [row["kind"] for row in read_journal(audit.journal.path)] == ["start"]
