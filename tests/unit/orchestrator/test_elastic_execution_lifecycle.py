"""Enabled lifecycle boundaries; ordinary-source tests cover the disabled path."""

import asyncio
import time
import uuid
from types import SimpleNamespace

import pytest
import torch

from prime_rl.configs.orchestrator import CheckpointConfig
from prime_rl.orchestrator.ckpt import CheckpointManager
from prime_rl.orchestrator.dispatcher import RolloutDispatcher
from prime_rl.orchestrator.observations import ObservationWindow
from prime_rl.orchestrator.orchestrator import Orchestrator
from prime_rl.orchestrator.types import GroupState, InflightRollout, Progress
from prime_rl.orchestrator.watcher import WeightWatcher
from prime_rl.utils.elastic_execution.storage import (
    artifact_manifest,
    atomic_json,
    read_json,
    sha256_file,
    verify_artifact_manifest,
)


@pytest.mark.parametrize("wandb_enabled", [False, True])
def test_periodic_pipeline_metrics_use_the_sink_even_without_a_provider(monkeypatch, wandb_enabled):
    from prime_rl.orchestrator import periodic_logger

    def unavailable(*args, **kwargs):
        raise RuntimeError("W&B initialization failed")

    monkeypatch.setattr(periodic_logger.wandb, "define_metric", unavailable)
    monkeypatch.setattr(periodic_logger.wandb, "log", unavailable)
    rows = []
    payload = {"algorithm/env/reward": 0.5, "value/updates": 3}
    logger = periodic_logger.PeriodicLogger(
        name="pipeline",
        collect=lambda: ("pipeline", payload),
        metric_keys=list(payload),
        interval=1,
        wandb_enabled=wandb_enabled,
        sink=lambda metrics, at: rows.append((metrics, at)),
    )
    logger.emit()
    assert len(rows) == 1 and rows[0][0] == payload and rows[0][1] > 0
    assert "_timestamp" not in payload


def test_periodic_shutdown_flushes_the_first_short_interval():
    from prime_rl.orchestrator.periodic_logger import PeriodicLogger

    async def check():
        rows = []
        logger = PeriodicLogger(
            name="pipeline",
            collect=lambda: ("pipeline", {"completed": 3}),
            metric_keys=[],
            interval=3600,
            wandb_enabled=False,
            sink=lambda metrics, at: rows.append(metrics),
        )
        await logger.start()
        await asyncio.sleep(0)
        await logger.stop()
        assert rows == [{"completed": 3}]

    asyncio.run(check())


def test_canonical_inference_write_failure_survives_shutdown():
    from prime_rl.orchestrator.inference_metrics import InferenceMetricsCollector

    async def check():
        failed = asyncio.Event()
        writes = 0

        def write(metrics, at):
            nonlocal writes
            writes += 1
            failed.set()
            raise OSError("Canonical inference storage failed")

        collector = InferenceMetricsCollector([], membership=SimpleNamespace(members={}, revision=0), sink=write)
        await collector.start()
        await asyncio.wait_for(failed.wait(), timeout=2)
        with pytest.raises(OSError, match="Canonical inference storage failed"):
            collector.raise_if_failed()
        with pytest.raises(OSError, match="Canonical inference storage failed"):
            await collector.stop()
        assert writes == 1
        assert collector.task is None

    asyncio.run(check())


def test_canonical_periodic_write_failure_is_visible_to_the_pipeline():
    from prime_rl.orchestrator.periodic_logger import PeriodicLogger

    async def check():
        failed = asyncio.Event()
        writes = 0

        def write(metrics, at):
            nonlocal writes
            writes += 1
            failed.set()
            if writes == 1:
                raise OSError("Canonical storage failed")

        logger = PeriodicLogger(
            name="pipeline",
            collect=lambda: ("pipeline", {"completed": 3}),
            metric_keys=[],
            interval=0.001,
            wandb_enabled=False,
            sink=write,
        )
        await logger.start()
        await asyncio.wait_for(failed.wait(), timeout=2)
        with pytest.raises(OSError, match="Canonical storage failed"):
            logger.raise_if_failed()
        with pytest.raises(OSError, match="Canonical storage failed"):
            await logger.stop()
        assert writes == 1  # A later successful flush cannot hide the lost interval.
        assert logger.task is None

    asyncio.run(check())


def test_missing_next_publication_does_not_own_the_watcher_lock(tmp_path):
    async def check():
        pool = SimpleNamespace(
            allocation_owned=True,
            publication_lock=asyncio.Lock(),
            publication_hold=False,
            publication=lambda step: None,
            latest_publication=lambda after_step: None,
            permits_publication=lambda step: not pool.publication_hold,
        )
        watcher = WeightWatcher(
            SimpleNamespace(output_dir=tmp_path),
            policy=SimpleNamespace(version=4),
            inference=pool,
            observers=[],
            lora_name=None,
            ckpt_step=4,
        )
        await asyncio.wait_for(watcher.apply_policy_update(5), timeout=0.1)
        # STOP(4) and membership reconciliation must remain able to acquire this
        # exact lock even though step5 will never be published by the old writer.
        await asyncio.wait_for(pool.publication_lock.acquire(), timeout=0.1)
        pool.publication_hold = True
        pool.publication_lock.release()
        assert watcher.compute_next_ckpt_step() == 4

    asyncio.run(check())


def test_superseded_publication_leaves_watcher_cut_and_observers_unsettled(tmp_path):
    async def check():
        notices = []

        async def pending(step):
            notices.append(("pending", step))

        async def committed(step):
            notices.append(("committed", step))

        async def update(*args, **kwargs):
            return False

        pool = SimpleNamespace(
            allocation_owned=True,
            publication_lock=asyncio.Lock(),
            permits_publication=lambda step: True,
            publication=lambda step: {"path": str(tmp_path)},
            update_weights=update,
            publication_settled=lambda step: notices.append(("settled", step)),
        )
        watcher = WeightWatcher(
            SimpleNamespace(output_dir=tmp_path),
            policy=SimpleNamespace(version=4),
            inference=pool,
            observers=[SimpleNamespace(on_version_pending=pending, on_new_version=committed)],
            lora_name=None,
            ckpt_step=4,
        )
        await watcher.apply_policy_update(5)
        assert (watcher.ckpt_step, watcher.policy.version, watcher.update_count) == (4, 4, 0)
        assert notices == [("pending", 5)]

    asyncio.run(check())


def test_superseded_publication_retry_ages_real_dispatcher_once_per_new_version(tmp_path):
    async def check():
        group_id = uuid.uuid4()
        task = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        dispatcher = RolloutDispatcher.__new__(RolloutDispatcher)
        dispatcher.policy_pool = SimpleNamespace(allocation_owned=False)
        dispatcher.max_off_policy_steps = 1
        dispatcher.train_envs = {"env": SimpleNamespace(sampler=SimpleNamespace(samples_from_live_policy=True))}
        dispatcher.inflight = {
            task: InflightRollout(kind="train", env_name="env", group_id=group_id, policy_version=4, rollout_count=1)
        }
        meta = dispatcher.inflight[task]
        dispatcher.groups = {
            group_id: GroupState(kind="train", env_name="env", task_idx=0, rollouts_to_schedule=0, target_rollouts=1)
        }
        dispatcher.inflight_permits = 1
        dispatcher.out_q = asyncio.Queue()
        dispatcher.metrics = SimpleNamespace(record_cancellation=lambda **kwargs: None)
        results, settled = iter([False, True, True]), []

        async def update(*args, **kwargs):
            return next(results)

        pool = SimpleNamespace(
            allocation_owned=True,
            publication_lock=asyncio.Lock(),
            permits_publication=lambda step: True,
            publication=lambda step: {"path": str(tmp_path)},
            update_weights=update,
            publication_settled=settled.append,
        )
        watcher = WeightWatcher(
            SimpleNamespace(output_dir=tmp_path),
            policy=SimpleNamespace(version=4),
            inference=pool,
            observers=[dispatcher],
            lora_name=None,
            ckpt_step=4,
        )
        try:
            await watcher.apply_policy_update(5)
            await watcher.apply_policy_update(5)
            assert meta.off_policy_steps == 1 and group_id in dispatcher.groups
            assert not task.done() and settled == [5]
            await watcher.apply_policy_update(6)
            assert meta.off_policy_steps == 2 and group_id not in dispatcher.groups
            assert task.cancelled() and dispatcher.inflight_permits == 0
            assert dispatcher.out_q.qsize() == 1 and settled == [5, 6]
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_retiring_endpoint_close_cannot_expose_partial_membership_to_canonical_metrics(tmp_path):
    from prime_rl.orchestrator.inference_metrics import InferenceMetricsCollector
    from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool

    async def check():
        context = dict(
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            control_dir=str(tmp_path),
            canonical_dir=str(tmp_path / "canonical"),
            scratch_dir=str(tmp_path / "scratch"),
            deadline=time.time() + 60,
        )
        atomic_json(tmp_path / "authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1))
        artifact = {"kind": "base", "base_model": "model", "sha256": "already-adopted"}

        def member(uid, state):
            return dict(
                unit_uid=uid,
                pod_uid=f"pod-{uid}",
                incarnation=f"process-{uid}",
                base_url=f"http://{uid}/v1",
                admin_url=f"http://{uid}",
                base_model="model",
                tokenizer="tokenizer",
                dtype="bfloat16",
                runtime="runtime",
                state=state,
                artifact=artifact,
            )

        closing, finish = asyncio.Event(), asyncio.Event()

        async def close_retired():
            closing.set()
            await finish.wait()

        class Admin:
            base_url = "http://b"

            async def get(self, path, **kwargs):
                assert path == "/metrics"
                return SimpleNamespace(raise_for_status=lambda: None, text="")

        pool = PolicyMembershipPool(context, "model", lambda record: pytest.fail("No new serving unit"))
        pool.members = {"a": member("a", "retiring"), "b": member("b", "routable")}
        pool.endpoints = {
            "a": SimpleNamespace(stop=close_retired, admin_clients=[]),
            "b": SimpleNamespace(admin_clients=[Admin()]),
        }
        pool.adopted = {"a": artifact, "b": artifact}
        pool.revision = 0
        atomic_json(
            pool.membership_path,
            dict(
                schema_version=1,
                run_uid="run",
                attempt_uid="attempt",
                term=1,
                generation=0,
                revision=1,
                operation_id="remove-retired",
                members=[member("b", "routable")],
            ),
        )
        rows = []
        collector = InferenceMetricsCollector([], membership=pool, sink=lambda metrics, at: rows.append(metrics))
        reconciling = asyncio.create_task(pool.reconcile())
        try:
            await asyncio.wait_for(closing.wait(), timeout=5)
            await collector.collect_and_log()
            assert collector.membership_revision == 1
            assert rows[0]["inference/agg/endpoints_expected"] == 1
            assert set(pool.members) == set(pool.endpoints) == {"b"}
        finally:
            finish.set()
            await asyncio.wait_for(reconciling, timeout=5)

    asyncio.run(check())


_PROCESS_ONLY = "# TYPE process_cpu_seconds_total counter\nprocess_cpu_seconds_total 12.5\n"


def _vllm_scrape(running, prompt, generation):
    return (
        "# TYPE vllm:num_requests_running gauge\n"
        f'vllm:num_requests_running{{engine="0"}} {running}\n'
        "# TYPE vllm:num_requests_waiting gauge\n"
        'vllm:num_requests_waiting{engine="0"} 0\n'
        "# TYPE vllm:kv_cache_usage_perc gauge\n"
        'vllm:kv_cache_usage_perc{engine="0"} 0.5\n'
        "# TYPE vllm:prompt_tokens counter\n"
        f'vllm:prompt_tokens_total{{engine="0"}} {prompt}\n'
        "# TYPE vllm:generation_tokens counter\n"
        f'vllm:generation_tokens_total{{engine="0"}} {generation}\n'
    ) + _PROCESS_ONLY


def test_membership_metrics_distinguish_missing_instrumentation_from_measured_idle(monkeypatch):
    """Elastic coverage: an HTTP 200 without vLLM measurements (empty or process-only) is a
    gap; a first measured scrape is unknown rate; then measured rates; then measured zero."""
    from prime_rl.orchestrator import inference_metrics
    from prime_rl.orchestrator.inference_metrics import InferenceMetricsCollector, parse_prometheus_text

    texts = {}

    class Admin:
        def __init__(self, name):
            self.base_url = f"http://{name}"
            self.name = name

        async def get(self, path, **kwargs):
            return SimpleNamespace(raise_for_status=lambda: None, text=texts[self.name])

    def member(uid):
        return dict(state="routable", pod_uid=f"pod-{uid}", incarnation=f"process-{uid}")

    pool = SimpleNamespace(
        members={"a": member("a"), "b": member("b")},
        endpoints={uid: SimpleNamespace(admin_clients=[Admin(uid)]) for uid in "ab"},
        revision=1,
    )
    rows = []
    clock = iter(float(t) for t in range(0, 200, 10))
    monkeypatch.setattr(inference_metrics, "time", SimpleNamespace(monotonic=lambda: next(clock), time=time.time))
    collector = InferenceMetricsCollector([], membership=pool, sink=lambda metrics, at: rows.append(metrics))

    def poll(a, b):
        texts.update(a=a, b=b)
        asyncio.run(collector.collect_and_log())
        return rows[-1]

    # Ordinary parsing is unchanged; only the membership path filters to vLLM measurements.
    assert parse_prometheus_text(_PROCESS_ONLY).engine_count == 1
    assert parse_prometheus_text(_PROCESS_ONLY, measured_only=True).engine_count == 0
    assert parse_prometheus_text("", measured_only=True).engine_count == 0

    # Both scrapes succeed over HTTP but carry no vLLM measurement: a full gap, not zeros.
    row = poll("", _PROCESS_ONLY)
    assert row["inference/agg/endpoints_responding"] == 0
    assert row["inference/agg/interval_coverage"] == 0
    assert "inference/agg/running_requests" not in row and "inference/agg/throughput" not in row
    assert collector.previous == {}  # no rate baseline from an unmeasured scrape

    # Mixed: one measured, one still unmeasured. Gauges come from the measured one only,
    # and the empty endpoint never becomes rate-covered on the following poll.
    row = poll(_vllm_scrape(3, 100, 50), "")
    assert row["inference/agg/endpoints_responding"] == 1
    assert row["inference/agg/running_requests"] == 3
    assert row["inference/agg/endpoints_rate_covered"] == 0
    assert "inference/agg/throughput" not in row  # unknown: no baseline yet
    row = poll(_vllm_scrape(3, 200, 150), _PROCESS_ONLY)
    assert row["inference/agg/endpoints_responding"] == 1
    assert row["inference/agg/endpoints_rate_covered"] == 1
    assert row["inference/agg/interval_coverage"] == 0.5
    assert row["inference/agg/throughput"] == pytest.approx(20.0)  # (100 + 100) tokens / 10 s

    # Second endpoint starts measuring: its first sample is unknown rate, not zero.
    row = poll(_vllm_scrape(2, 300, 250), _vllm_scrape(1, 10, 10))
    assert row["inference/agg/endpoints_responding"] == 2
    assert row["inference/agg/endpoints_rate_covered"] == 1
    assert row["inference/agg/throughput"] == pytest.approx(20.0)

    # Fully measured and covered; then a measured idle interval reads as a real zero.
    row = poll(_vllm_scrape(2, 400, 350), _vllm_scrape(1, 60, 60))
    assert row["inference/agg/interval_coverage"] == 1
    assert row["inference/agg/throughput"] == pytest.approx(30.0)
    row = poll(_vllm_scrape(0, 400, 350), _vllm_scrape(0, 60, 60))
    assert row["inference/agg/interval_coverage"] == 1
    # A measured zero enters the smoothing window as a value: (3 + 0) / 2 and (30 + 0) / 2.
    assert row["inference/agg/running_requests"] == pytest.approx(1.5)
    assert row["inference/agg/throughput"] == pytest.approx(15.0)

    # Losing instrumentation again is a gap for that endpoint, never measured idle.
    row = poll(_vllm_scrape(0, 400, 350), "")
    assert row["inference/agg/endpoints_responding"] == 1
    assert row["inference/agg/interval_coverage"] == 0.5

    # A scrape with gauges but no token counters leaves that endpoint's rate unknown, and the
    # counters' return is not a burst of their whole cumulative total over one interval.
    gauges_only = _vllm_scrape(0, 400, 350).split("# TYPE vllm:prompt_tokens")[0]
    row = poll(gauges_only, _vllm_scrape(0, 160, 160))
    assert row["inference/agg/endpoints_responding"] == 2
    assert row["inference/agg/endpoints_rate_covered"] == 1  # a has a baseline but no counters
    assert row["inference/agg/interval_coverage"] == 0.5
    assert row["inference/agg/throughput"] == pytest.approx(10.0)  # endpoint b only: 200 tokens / 20 s
    row = poll(_vllm_scrape(0, 500, 450), _vllm_scrape(0, 210, 210))
    assert row["inference/agg/throughput"] == pytest.approx(10.0)

    # An engine that reports a counter but no gauges: an aggregate it would join with a default
    # zero is omitted, never published as complete. Its endpoint's rates restart (new engine set).
    row = poll(_vllm_scrape(3, 600, 550) + 'vllm:generation_tokens_total{engine="1"} 5\n', _vllm_scrape(1, 260, 260))
    assert row["inference/agg/endpoints_responding"] == 2
    assert not {"running_requests", "waiting_requests", "kv_cache_usage_mean"} & {k.split("/")[-1] for k in row}
    assert "inference/agg/nixl_failed_transfers_total" not in row  # never measured, so never a zero total
    assert row["inference/agg/throughput"] == pytest.approx(10.0)  # endpoint b only

    def two_engines(prompt0, prompt1):
        engine1 = "".join(
            f'{name}{{engine="1"}} {value}\n'
            for name, value in (
                ("vllm:num_requests_running", 0),
                ("vllm:num_requests_waiting", 0),
                ("vllm:kv_cache_usage_perc", 0.5),
                ("vllm:prompt_tokens_total", prompt1),
                ("vllm:generation_tokens_total", prompt1),
            )
        )
        return _vllm_scrape(0, prompt0, prompt0) + engine1

    # A reset on one engine is not masked by another engine's larger gain: the endpoint's summed
    # delta is +420, but it leaves the rate-covered population and the aggregate throughput.
    poll(two_engines(100, 100), _vllm_scrape(0, 300, 300))
    row = poll(two_engines(10, 300), _vllm_scrape(0, 400, 400))
    assert row["inference/agg/endpoints_responding"] == 2
    assert row["inference/agg/endpoints_rate_covered"] == 1
    assert row["inference/agg/interval_coverage"] == 0.5
    assert row["inference/agg/throughput"] == pytest.approx(20.0)  # endpoint b only, unsmoothed
    # The next fully covered interval starts a fresh window: not averaged with the partial 20.
    row = poll(two_engines(20, 400), _vllm_scrape(0, 500, 500))
    assert row["inference/agg/interval_coverage"] == 1
    assert row["inference/agg/throughput"] == pytest.approx(42.0)  # (20 + 200) / 10 + 200 / 10

    # Two gauges-only endpoints in consecutive polls respond with gauges but no measured
    # throughput, so neither is rate-covered.
    gauges_only_b = _vllm_scrape(1, 0, 0).split("# TYPE vllm:prompt_tokens")[0]
    poll(gauges_only, gauges_only_b)
    row = poll(gauges_only, gauges_only_b)
    assert row["inference/agg/endpoints_responding"] == 2
    assert row["inference/agg/endpoints_rate_covered"] == 0
    assert row["inference/agg/interval_coverage"] == 0
    assert "inference/agg/throughput" not in row
    assert "inference/agg/running_requests" in row


@pytest.mark.parametrize("action", ["stop", "finalize"])
def test_orchestrator_waits_without_ack_for_old_owner_command_and_rejects_future_grant(tmp_path, action):
    async def check():
        orchestrator = Orchestrator.__new__(Orchestrator)
        context = dict(
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            control_dir=str(tmp_path),
            deadline=time.time() + 60,
        )
        orchestrator.execution_context = context
        orchestrator.execution_next_control_poll = 0
        orchestrator.execution_last_command = None
        orchestrator.execution_last_action = None
        orchestrator.execution_finalize_requested = False
        orchestrator.execution_stop_requested = False
        orchestrator.draining = True
        stopped, acknowledgements = [], []
        orchestrator.dispatcher = SimpleNamespace(disable_train_scheduling=lambda: stopped.append(True))
        orchestrator._write_execution_ack = acknowledgements.append
        atomic_json(tmp_path / "authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=2))
        command = dict(
            schema_version=1,
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            operation_id="old-owner",
            action=action,
        )
        atomic_json(tmp_path / "orchestrator-command.json", command)
        await orchestrator._poll_execution_control()
        assert acknowledgements == [] and stopped == []
        assert not orchestrator.execution_finalize_requested and not orchestrator.execution_stop_requested
        command.update(term=3, operation_id="not-yet-granted")
        atomic_json(tmp_path / "orchestrator-command.json", command)
        orchestrator.execution_next_control_poll = 0
        with pytest.raises(ValueError, match="lifecycle command"):
            await orchestrator._poll_execution_control()
        command.update(term=2, operation_id="current-owner")
        atomic_json(tmp_path / "orchestrator-command.json", command)
        orchestrator.execution_next_control_poll = 0
        await orchestrator._poll_execution_control()
        assert orchestrator.execution_last_command == "current-owner"
        assert acknowledgements == ["STOP_REQUESTED" if action == "stop" else "ORCHESTRATOR_DRAINED"]
        assert orchestrator.execution_stop_requested is (action == "stop")
        assert orchestrator.execution_finalize_requested is (action == "finalize")

    asyncio.run(check())


def test_one_step_final_shipment_keeps_watcher_until_adoption_and_owner_finalize():
    async def check():
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.execution_context = {"enabled": True}
        orchestrator.execution_finalize_requested = False
        orchestrator.execution_stop_requested = False
        orchestrator.config = SimpleNamespace(max_steps=1)
        orchestrator.policy = SimpleNamespace(version=0)
        orchestrator.stopped = asyncio.Event()
        orchestrator.draining = True
        orchestrator.dispatcher = SimpleNamespace(is_idle=True, out_q=asyncio.Queue())
        polled = asyncio.Event()

        async def poll():
            polled.set()

        orchestrator._poll_execution_control = poll
        task = asyncio.create_task(orchestrator.main_loop())
        try:
            await asyncio.wait_for(polled.wait(), timeout=1)
            assert not task.done()
            orchestrator.policy.version = 1
            await asyncio.sleep(0)
            assert not task.done()  # Final adoption alone is not owner finalization.
            orchestrator.execution_finalize_requested = True
            await asyncio.wait_for(task, timeout=2)
            assert orchestrator.stopped.is_set()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_shipped_cut_uses_ordinary_encoding_with_checkpointing_disabled(tmp_path):
    async def check():
        orchestrator = Orchestrator.__new__(Orchestrator)
        context = dict(
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            slot_uid="cpu",
            pod_uid="orch-pod",
            incarnation="orch-process",
            control_dir=str(tmp_path / "control"),
            canonical_dir=str(tmp_path / "canonical"),
        )
        atomic_json(
            tmp_path / "control/authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1)
        )
        orchestrator.execution_context = context
        orchestrator.execution_last_ack = None
        orchestrator.execution_last_ack_at = 0
        orchestrator.execution_last_command = None
        orchestrator.execution_shipped_step = 4
        orchestrator.execution_last_cut = None
        orchestrator.config = SimpleNamespace(ckpt=None)
        orchestrator.policy = SimpleNamespace(version=3)
        orchestrator.progress = Progress(step=5, total_tokens=120, total_samples=24, total_problems=3)
        state = {"env": {"controller": 0.75, "window": [0.25, 1.0]}}
        orchestrator._algorithm_states = lambda: state
        await orchestrator._save_execution_cut(4)
        state["env"]["window"].clear()
        cut = orchestrator.execution_last_cut
        manifest = read_json(cut["manifest_path"])
        verify_artifact_manifest(cut["path"], manifest)
        saved = torch.load(tmp_path / "canonical/orchestrator-cuts/step_4/progress.pt", weights_only=False)
        assert saved["progress"] == orchestrator.progress
        assert orchestrator.progress == Progress(step=5, total_tokens=120, total_samples=24, total_problems=3)
        assert saved["algorithm_states"] == {"env": {"controller": 0.75, "window": [0.25, 1.0]}}
        assert read_json(tmp_path / "control/orchestrator-ack.json")["shipped_step"] == 4

    asyncio.run(check())


class _ArrivalWindow(list):
    @property
    def effective(self):
        return self

    @property
    def rollouts(self):
        return self

    @property
    def metrics(self):
        return SimpleNamespace(to_wandb=lambda **kwargs: {})

    def by_env(self):
        return {}


def test_shipped_cut_counts_its_shipment_and_cold_resume_restores_it(tmp_path):
    """Drive real shipments: the elastic cut for step s carries s's tokens, rollouts and
    tasks, the ordinary interval checkpoint records the same totals, and a cold
    resume from the cut continues at s + 1 with totals equal to an uninterrupted run."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from prime_rl.orchestrator.ckpt import load_progress
    from prime_rl.orchestrator.types import TrainBatch

    def rollout(group, tokens):
        return SimpleNamespace(
            is_trainable=True,
            num_total_tokens=tokens,
            num_input_tokens=tokens - 1,
            num_output_tokens=1,
            group_id=group,
            value_version=None,
            reward=1.0,
            scalar_advantage=lambda: 1.0,
        )

    batches = [
        [rollout("a", 7), rollout("a", 5), rollout("b", 3)],  # step 1: 15 tokens, 3 rollouts, 2 tasks
        [rollout("c", 11), rollout("d", 2)],  # step 2: 13 tokens, 2 rollouts, 2 tasks
    ]

    async def check():
        context = dict(
            run_uid="run",
            attempt_uid="attempt",
            term=1,
            generation=0,
            slot_uid="cpu",
            pod_uid="orch-pod",
            incarnation="orch-process",
            control_dir=str(tmp_path / "control"),
            canonical_dir=str(tmp_path / "canonical"),
        )
        atomic_json(
            tmp_path / "control/authority.json", dict(schema_version=1, run_uid="run", attempt_uid="attempt", term=1)
        )
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.execution_context = context
        orchestrator.execution_last_ack = None
        orchestrator.execution_last_ack_at = 0
        orchestrator.execution_last_command = None
        orchestrator.execution_shipped_step = None
        orchestrator.execution_last_cut = None
        ckpt_config = CheckpointConfig(interval=1)
        orchestrator.config = SimpleNamespace(max_steps=None, output_dir=tmp_path / "out", ckpt=ckpt_config)
        orchestrator.ckpt_manager = CheckpointManager(tmp_path / "ordinary", ckpt_config)
        orchestrator.observation_window = ObservationWindow()
        orchestrator.progress = Progress(step=1)
        orchestrator.policy = SimpleNamespace(version=0)
        orchestrator.last_batch_at = None
        orchestrator.consecutive_empty_batches = 0
        orchestrator.wait_for_policy_time = 0.0
        orchestrator.sender = SimpleNamespace(send=AsyncMock())
        orchestrator.update_dispatch_gate = MagicMock()
        orchestrator.monitor = MagicMock()
        orchestrator.value_evaluator = orchestrator.value_publisher = None
        orchestrator.heart = None
        orchestrator.log_train_batch = MagicMock()
        orchestrator.maybe_trigger_eval = MagicMock()
        orchestrator.train_sink = SimpleNamespace(
            scoring_tasks={}, pre_filter_seen=0, reset_pre_filter_stats=MagicMock()
        )
        orchestrator._algorithm_states = lambda: {}
        with (
            patch("prime_rl.orchestrator.observations.public_rollout_record", return_value={"id": "fixture"}),
            patch("prime_rl.orchestrator.observations.TrainRollouts", _ArrivalWindow),
            patch("prime_rl.orchestrator.orchestrator.trim_process_memory"),
        ):
            # A diagnostic drain is part of the first shipment's observation window.
            orchestrator.observation_window.dropped.append(rollout("filtered", 4))
            for rollouts in batches:
                await orchestrator.finalize_train_batch(
                    TrainBatch(samples=[object()], rollouts=_ArrivalWindow(rollouts), shipped_value_version_min=None)
                )
        uninterrupted = Progress(step=3, total_tokens=32, total_samples=6, total_problems=5)
        assert orchestrator.progress == uninterrupted
        logged = [call.args[0] for call in orchestrator.monitor.log.call_args_list]
        assert [row["progress/total_tokens"] for row in logged] == [19, 32]

        # The ordinary interval checkpoint, elastic cut and metrics use the same progress.
        ordinary = Progress()
        load_progress(orchestrator.ckpt_manager.get_ckpt_path(2), ordinary, skip_progress=False)
        assert ordinary == uninterrupted

        cut = orchestrator.execution_last_cut
        assert cut["step"] == 2
        resumed = Orchestrator.__new__(Orchestrator)
        resumed.config = SimpleNamespace(ckpt=None)
        resumed.progress = Progress()
        resumed.execution_context = {
            "run_uid": "run",
            "restored_step": 2,
            "resume_orchestrator_checkpoint": cut["path"],
            "resume_orchestrator_manifest_sha256": cut["sha256"],
        }
        resumed._load_execution_resume()
        assert resumed.progress == uninterrupted

        first = Progress()
        load_progress(tmp_path / "canonical/orchestrator-cuts/step_1", first, skip_progress=False)
        assert first == Progress(step=2, total_tokens=19, total_samples=4, total_problems=3)

        # A file publication failure after send cannot undo delivery or let teardown
        # relabel the shipped window. Resume may use the last complete paired cut.
        window = orchestrator.observation_window
        with (
            patch.object(window, "finish", side_effect=OSError("observation write failed")),
            patch("prime_rl.orchestrator.observations.public_rollout_record", return_value={"id": "fixture"}),
            patch("prime_rl.orchestrator.observations.TrainRollouts", _ArrivalWindow),
            pytest.raises(OSError, match="observation write failed"),
        ):
            await orchestrator.finalize_train_batch(
                TrainBatch(
                    samples=[object()], rollouts=_ArrivalWindow([rollout("e", 2)]), shipped_value_version_min=None
                )
            )
        assert orchestrator.execution_shipped_step == 3
        assert orchestrator.progress == Progress(step=4, total_tokens=34, total_samples=7, total_problems=6)
        assert orchestrator.execution_last_cut == cut
        assert orchestrator.monitor.log.call_count == len(logged)
        assert orchestrator.observation_window is not window

    asyncio.run(check())


def test_retiring_group_pin_survives_until_cancelled_request_cleanup_settles():
    async def check():
        started, cancellation_started, release_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def request():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancellation_started.set()
                await release_cleanup.wait()

        task = asyncio.create_task(request())
        await started.wait()
        released = []
        pool = SimpleNamespace(allocation_owned=True, release_group=released.append)
        dispatcher = RolloutDispatcher.__new__(RolloutDispatcher)
        dispatcher.policy_pool = pool
        dispatcher._train_pool_for = lambda env: (pool, "model", True)
        dispatcher.groups = {
            "group": GroupState(
                kind="train",
                env_name="env",
                task_idx=0,
                rollouts_to_schedule=0,
                target_rollouts=1,
                policy_version_at_start=0,
            )
        }
        dispatcher.inflight = {
            task: InflightRollout(kind="train", env_name="env", group_id="group", policy_version=0, rollout_count=1)
        }
        dispatcher.inflight_permits = 1
        dispatcher.out_q = asyncio.Queue()
        dispatcher.metrics = SimpleNamespace(record_cancellation=lambda **kwargs: None)
        dropping = asyncio.create_task(dispatcher.drop_group("group"))
        await cancellation_started.wait()
        assert released == []
        release_cleanup.set()
        assert await dropping == 1
        assert released == ["group"]
        assert dispatcher.inflight_permits == 0

    asyncio.run(check())


@pytest.mark.parametrize("group_scoring", [False, True])
def test_final_train_drain_fences_limiter_wait_before_inflight_registration(group_scoring):
    async def check():
        waiting, finish = asyncio.Event(), asyncio.Event()
        pins, calls = {}, []

        async def select(load):
            return SimpleNamespace(base_url="http://owned-unit")

        async def rollout(**kwargs):
            calls.append("dispatch")

        class Limiter:
            acquired = 0

            async def acquire(self):
                self.acquired += 1
                if self.acquired == (2 if group_scoring else 1):
                    waiting.set()
                    await finish.wait()

        pool = SimpleNamespace(
            allocation_owned=True,
            select_train_client=select,
            pin_group=lambda gid, client: pins.__setitem__(gid, client),
            release_group=lambda gid: pins.pop(gid),
        )
        env = SimpleNamespace(
            config=SimpleNamespace(use_train_client=False),
            requires_group_scoring=group_scoring,
            run_group=rollout,
            run_rollout=rollout,
        )
        dispatcher = RolloutDispatcher.__new__(RolloutDispatcher)
        dispatcher.policy_pool = pool
        dispatcher.policy = SimpleNamespace(model_name="model")
        dispatcher.train_envs = SimpleNamespace(get=lambda name: env)
        dispatcher._train_pool_for = lambda name: (pool, "model", True)
        group = GroupState(
            kind="train",
            env_name="env",
            task_idx=0,
            rollouts_to_schedule=2,
            target_rollouts=2,
            policy_version_at_start=0,
        )
        dispatcher.groups, dispatcher.inflight = {"group": group}, {}
        dispatcher.inflight_permits, dispatcher.max_inflight = 0, 2
        dispatcher.rate_limiter = Limiter()
        dispatcher.metrics = SimpleNamespace(record_cancellation=lambda **kwargs: None)
        scheduling = asyncio.create_task(dispatcher.schedule_group_rollout("group", group))
        await asyncio.wait_for(waiting.wait(), timeout=3)
        assert set(pins) == {"group"} and dispatcher.inflight == {}
        assert await dispatcher.cancel_inflight_train_rollouts() == 0
        assert pins == {} and dispatcher.groups == {}
        finish.set()
        assert await asyncio.wait_for(scheduling, timeout=3) is False
        await asyncio.sleep(0)
        assert calls == [] and dispatcher.inflight == {}
        assert dispatcher.inflight_permits == 0

    asyncio.run(check())


def test_final_train_drain_releases_unscheduled_pins_after_live_cleanup_but_keeps_eval():
    async def check():
        entered, cancelling, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def request():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelling.set()
                await finish.wait()

        task = asyncio.create_task(request())
        await entered.wait()
        released = []
        pool = SimpleNamespace(allocation_owned=True, release_group=released.append)
        dispatcher = RolloutDispatcher.__new__(RolloutDispatcher)
        dispatcher.policy_pool = pool
        dispatcher._train_pool_for = lambda env: (pool, "model", True)
        dispatcher.groups = {
            name: GroupState(kind=kind, env_name="env", task_idx=0, rollouts_to_schedule=remaining, target_rollouts=2)
            for name, kind, remaining in [("live", "train", 1), ("unscheduled", "train", 2), ("eval", "eval", 1)]
        }
        dispatcher.inflight = {
            task: InflightRollout(kind="train", env_name="env", group_id="live", policy_version=0, rollout_count=1)
        }
        dispatcher.inflight_permits = 1
        dispatcher.metrics = SimpleNamespace(record_cancellation=lambda **kwargs: None)
        draining = asyncio.create_task(dispatcher.cancel_inflight_train_rollouts())
        await cancelling.wait()
        assert released == []
        finish.set()
        assert await draining == 1  # Unscheduled work never consumed an inflight permit.
        assert set(released) == {"live", "unscheduled"}
        assert set(dispatcher.groups) == {"eval"}
        assert dispatcher.inflight_permits == 0 and dispatcher.inflight == {}

    asyncio.run(check())


@pytest.mark.parametrize("checkpoint_mode", ["disabled", "ordinary", "skip_progress"])
def test_cold_resume_reads_exact_shipped_cut_without_enabling_ordinary_checkpointing(tmp_path, checkpoint_mode):
    producer = CheckpointManager(tmp_path / "source", CheckpointConfig())
    saved = Progress(step=41, total_tokens=120, total_samples=24, total_problems=3)
    states = {"environment": {"moving_average": 0.75, "window": [0.25, 1.0]}}
    producer.save(saved, 40, algorithm_states=states)
    root = producer.get_ckpt_path(40)
    manifest = artifact_manifest(
        root,
        ["progress.pt"],
        identity={
            "run_uid": "run",
            "attempt_uid": "old-attempt",
            "term": 1,
            "generation": 0,
            "step": 40,
            "shipped_step": 40,
            "next_step": 41,
        },
    )
    atomic_json(root / "manifest.json", manifest, immutable=True)
    config = (
        None if checkpoint_mode == "disabled" else CheckpointConfig(skip_progress=checkpoint_mode == "skip_progress")
    )
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.config = SimpleNamespace(output_dir=tmp_path / "new/orchestrator", ckpt=config)
    orchestrator.ckpt_manager = None
    orchestrator.execution_context = {
        "run_uid": "run",
        "attempt_uid": "new-attempt",
        "restored_step": 40,
        "resume_orchestrator_checkpoint": str(root),
        "resume_orchestrator_manifest_sha256": sha256_file(root / "manifest.json"),
    }
    orchestrator.progress = Progress()
    restored = orchestrator._load_execution_resume()
    assert restored == states
    assert orchestrator.progress == (Progress() if checkpoint_mode == "skip_progress" else saved)
    assert orchestrator.ckpt_manager is None
    assert orchestrator.config.ckpt is config
    orchestrator.execution_context["resume_orchestrator_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manifest changed"):
        orchestrator._load_execution_resume()
