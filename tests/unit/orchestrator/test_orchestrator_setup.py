import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from renderers import DefaultRenderer, Qwen3VLRendererConfig

from prime_rl.orchestrator.orchestrator import Orchestrator
from prime_rl.orchestrator.utils import setup_policy_inference_pool


def test_setup_policy_inference_pool_uses_renderer_when_enabled():
    async def run() -> None:
        tokenizer = object()
        renderer_settings = Qwen3VLRendererConfig()
        config = SimpleNamespace(
            learner_tokenizer_name=None,
            model=SimpleNamespace(
                client=SimpleNamespace(base_url=["http://localhost:8000/v1"]),
                name="policy-model",
                lora=None,
            ),
            renderer=renderer_settings,
            tokenizer=SimpleNamespace(name="policy-tokenizer"),
            pool_size=None,
            any_policy_sourced=True,
        )
        renderer = object()
        inference_pool = object()

        with (
            patch("renderers.base.create_renderer", return_value=renderer) as create_renderer_mock,
            patch(
                "prime_rl.orchestrator.utils.setup_inference_pool",
                new=AsyncMock(return_value=inference_pool),
            ) as setup_pool_mock,
        ):
            returned_renderer, returned_pool = await setup_policy_inference_pool(
                config=config,
                tokenizer=tokenizer,
            )

        assert returned_renderer is renderer
        assert returned_pool is inference_pool
        create_renderer_mock.assert_called_once_with(tokenizer, renderer_settings)
        setup_pool_mock.assert_awaited_once_with(
            config.model.client,
            model_name="policy-model",
            train_client_type="renderer",
            eval_client_type="openai_chat_completions",
            renderer_config=renderer_settings,
            tokenizer_name="policy-tokenizer",
            pool_size=None,
        )

    asyncio.run(run())


def test_setup_policy_inference_pool_keeps_renderer_without_policy_sampling():
    """Frozen-sourced runs (e.g. sft) have no train env sampling from the live
    policy, but training is renderer-only: the renderer is still built and the
    pool is wired with the renderer train client. ``any_policy_sourced`` only
    flips the log line, not the pool setup."""

    async def run() -> None:
        tokenizer = object()
        renderer_settings = Qwen3VLRendererConfig()
        config = SimpleNamespace(
            learner_tokenizer_name=None,
            model=SimpleNamespace(
                client=SimpleNamespace(base_url=["http://localhost:8000/v1"]),
                name="policy-model",
                lora=None,
            ),
            renderer=renderer_settings,
            tokenizer=SimpleNamespace(name="policy-tokenizer"),
            pool_size=None,
            any_policy_sourced=False,
        )
        renderer = object()
        inference_pool = object()

        with (
            patch("renderers.base.create_renderer", return_value=renderer) as create_renderer_mock,
            patch(
                "prime_rl.orchestrator.utils.setup_inference_pool",
                new=AsyncMock(return_value=inference_pool),
            ) as setup_pool_mock,
        ):
            returned_renderer, returned_pool = await setup_policy_inference_pool(
                config=config,
                tokenizer=tokenizer,
            )

        assert returned_renderer is renderer
        assert returned_pool is inference_pool
        create_renderer_mock.assert_called_once_with(tokenizer, renderer_settings)
        setup_pool_mock.assert_awaited_once_with(
            config.model.client,
            model_name="policy-model",
            train_client_type="renderer",
            eval_client_type="openai_chat_completions",
            renderer_config=renderer_settings,
            tokenizer_name="policy-tokenizer",
            pool_size=None,
        )

    asyncio.run(run())


def test_group_value_context_rejects_opaque_renderer_before_pool_startup():
    async def run() -> None:
        config = SimpleNamespace(
            learner_tokenizer_name=None,
            model=SimpleNamespace(client=SimpleNamespace(), name="policy-model"),
            renderer=SimpleNamespace(),
            pool_size=None,
            any_policy_sourced=True,
            value_function=SimpleNamespace(privileged_context="group_leave_one_out"),
        )
        renderer = object.__new__(DefaultRenderer)

        with (
            patch("renderers.base.create_renderer", return_value=renderer),
            patch("prime_rl.orchestrator.utils.setup_inference_pool", new=AsyncMock()) as setup_pool_mock,
            pytest.raises(ValueError, match="requires a typed renderer"),
        ):
            await setup_policy_inference_pool(config=config, tokenizer=object())

        setup_pool_mock.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("shipped_version", "live_version", "warmup_updates", "expected", "queries_live_version"),
    [
        pytest.param(0, 1, 1, False, False, id="stale-shipped-version-wins"),
        pytest.param(1, 0, 1, True, False, id="fresh-shipped-version-wins"),
        pytest.param(0, 1, 0, True, False, id="explicit-zero-disables-warmup"),
        pytest.param(None, 1, 1, True, True, id="unscored-batch-uses-live-version"),
        pytest.param(None, 0, 1, False, True, id="unscored-stale-live-version-blocks"),
    ],
)
def test_value_warmup_uses_shipped_provenance(
    shipped_version: int | None,
    live_version: int,
    warmup_updates: int,
    expected: bool,
    queries_live_version: bool,
):
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(
            value_function=SimpleNamespace(warmup_updates=warmup_updates),
        )
        orchestrator.value_evaluator = SimpleNamespace(
            version=AsyncMock(return_value=live_version),
        )
        orchestrator.last_warmup_value_version = None
        batch = SimpleNamespace(shipped_value_version_min=shipped_version)

        assert await orchestrator._passes_value_warmup(batch) is expected
        if queries_live_version:
            orchestrator.value_evaluator.version.assert_awaited_once_with()
        else:
            orchestrator.value_evaluator.version.assert_not_awaited()

    asyncio.run(run())


def test_start_cleans_up_when_setup_fails():
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(max_steps=None)
        orchestrator.progress = SimpleNamespace(step=1)
        orchestrator.ckpt_manager = None
        orchestrator.monitor = None
        orchestrator.component_tasks = []
        orchestrator.setup = AsyncMock(side_effect=RuntimeError("setup failed"))
        orchestrator.stop = AsyncMock(side_effect=RuntimeError("cleanup failed"))

        with pytest.raises(RuntimeError, match="setup failed") as raised:
            await orchestrator.start()

        orchestrator.stop.assert_awaited_once_with(orderly=False, primary_error=raised.value)

    asyncio.run(run())


def test_start_preserves_main_loop_error_when_final_summary_fails():
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(max_steps=None)
        orchestrator.progress = SimpleNamespace(step=1)
        orchestrator.ckpt_manager = None
        orchestrator.setup = AsyncMock()
        orchestrator.lag_monitor = SimpleNamespace(run=AsyncMock())
        orchestrator.periodic_logger = SimpleNamespace(start=AsyncMock())
        orchestrator.dispatcher = SimpleNamespace(start=AsyncMock())
        orchestrator.watcher = SimpleNamespace(start=AsyncMock())
        orchestrator.maybe_trigger_eval = MagicMock()
        orchestrator.main_loop = AsyncMock(side_effect=RuntimeError("main loop failed"))
        orchestrator.monitor = SimpleNamespace(save_final_summary=MagicMock(side_effect=RuntimeError("summary failed")))
        orchestrator.stop = AsyncMock()

        with pytest.raises(RuntimeError, match="main loop failed") as raised:
            await orchestrator.start()

        orchestrator.stop.assert_awaited_once_with(orderly=False, primary_error=raised.value)

    asyncio.run(run())


def test_empty_accounting_flush_with_batch_progress_does_not_count_as_stalled():
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(max_steps=None)
        orchestrator.progress = SimpleNamespace(step=1)
        orchestrator.record_observations = AsyncMock()
        orchestrator.last_batch_at = None
        orchestrator.consecutive_empty_batches = 4
        orchestrator.train_sink = SimpleNamespace(
            batch_progress=lambda: (3, 8, "rollouts"),
            reset_pre_filter_stats=MagicMock(),
        )
        batch = SimpleNamespace(
            samples=[],
            rollouts=[object()],
            empty_batch_made_progress=True,
        )

        await orchestrator.finalize_train_batch(batch)

        orchestrator.record_observations.assert_awaited_once_with(batch.rollouts, reason="discarded", accumulate=True)
        assert orchestrator.consecutive_empty_batches == 0
        # Keep these arrivals in the reporting window until a batch actually ships.
        orchestrator.train_sink.reset_pre_filter_stats.assert_not_called()

    asyncio.run(run())


def test_stop_continues_after_a_cleanup_failure():
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        sender = SimpleNamespace(close=MagicMock(side_effect=RuntimeError("sender failed")))
        monitor = SimpleNamespace(close=MagicMock())
        orchestrator.sender = sender
        orchestrator.dispatcher = None
        orchestrator.train_sink = None
        orchestrator.value_publisher = None
        orchestrator.watcher = None
        orchestrator.periodic_logger = None
        orchestrator.lag_task = None
        orchestrator.component_tasks = []
        orchestrator.inference_metrics = None
        orchestrator.policy_inference = None
        orchestrator.value_evaluator = None
        orchestrator.train_envs = None
        orchestrator.eval_envs = None
        orchestrator.monitor = monitor

        with pytest.raises(ExceptionGroup, match="orchestrator cleanup failed"):
            await orchestrator.stop()

        sender.close.assert_called_once_with()
        monitor.close.assert_called_once_with()

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure_source", ["dispatcher", "watcher", "orderly", "sync_error", "shutdown_disk", "cancel_final_sync", None]
)
def test_component_failure_interrupts_blocked_main_loop_and_preserves_cleanup(failure_source, tmp_path):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal
    from prime_rl.utils.async_utils import safe_cancel

    async def run():
        entered = asyncio.Event()
        sender_closing = asyncio.Event()
        sync_entered, sync_release = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()
        cleanup = []
        error = RuntimeError(f"{failure_source} failed")

        async def component(name):
            await entered.wait()
            if name == failure_source:
                raise error
            if name == "dispatcher" and failure_source == "shutdown_disk":
                await sender_closing.wait()
                raise OSError("audit volume full during sender close")
            await asyncio.Event().wait()

        async def setup():
            pass

        async def main_loop():
            entered.set()
            if failure_source not in {"orderly", "sync_error", "shutdown_disk", "cancel_final_sync"}:
                await asyncio.Event().wait()

        async def close_sender():
            sender_closing.set()
            await asyncio.gather(orchestrator.component_tasks[0], return_exceptions=True)

        async def stop_dispatcher():
            await safe_cancel(orchestrator.component_tasks[0])
            orchestrator.credit_audit.cancel_slots("g", 0, 1, "tail_partial_batch")
            cleanup.append("dispatcher stopped")

        sync_succeeded = False
        real_sync = None

        def sync():
            nonlocal sync_succeeded
            if failure_source == "sync_error":
                raise OSError("audit fsync failed")
            if failure_source == "cancel_final_sync":
                loop.call_soon_threadsafe(sync_entered.set)
                assert sync_release.wait(2)
            real_sync()
            sync_succeeded = True

        def acknowledge(status):
            cleanup.append((status, sync_succeeded, orchestrator.credit_audit.journal._file.closed))

        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(max_steps=2)
        orchestrator.credit_audit = DuelCreditAudit(tmp_path, seq_len=32)
        real_sync = orchestrator.credit_audit.journal.sync
        orchestrator.credit_audit.journal.sync = sync
        orchestrator.credit_audit.issue(
            "g", SimpleNamespace(target_rollouts=1, env_name="duel", task_idx=2, policy_version_at_start=0)
        )
        orchestrator.setup = setup
        orchestrator.dispatcher = SimpleNamespace(
            start=lambda: component("dispatcher"), stop=stop_dispatcher, finish_audit_deliveries=lambda: None
        )
        orchestrator.watcher = SimpleNamespace(start=lambda: component("watcher"), stop=setup)
        orchestrator.lag_monitor = SimpleNamespace(run=lambda: asyncio.Event().wait())
        orchestrator.periodic_logger = SimpleNamespace(start=setup, stop=setup)
        orchestrator.component_tasks = []
        orchestrator.progress = SimpleNamespace(step=0)
        orchestrator.monitor = None
        orchestrator.ckpt_manager = None
        orchestrator.maybe_trigger_eval = lambda step: None
        orchestrator.main_loop = main_loop
        orchestrator.sender = SimpleNamespace(close=close_sender) if failure_source == "shutdown_disk" else None
        orchestrator.train_sink = None
        orchestrator.value_publisher = None
        orchestrator.value_evaluator = None
        orchestrator.train_envs = None
        orchestrator.eval_envs = None
        orchestrator.execution_context = {}
        orchestrator.execution_stop_requested = False
        orchestrator._write_execution_ack = acknowledge
        if failure_source == "orderly":
            await orchestrator.start()
        elif failure_source == "sync_error":
            with pytest.raises(ExceptionGroup, match="orchestrator finalization failed") as raised:
                await orchestrator.start()
            assert raised.group_contains(OSError, match="audit fsync failed")
        elif failure_source == "shutdown_disk":
            with pytest.raises(ExceptionGroup, match="orchestrator finalization failed") as raised:
                await orchestrator.start()
            assert raised.group_contains(OSError, match="audit volume full during sender close")
        elif failure_source == "cancel_final_sync":
            task = asyncio.create_task(orchestrator.start())
            try:
                await asyncio.wait_for(sync_entered.wait(), timeout=2)
                assert [row["kind"] for row in read_journal(orchestrator.credit_audit.journal.path)][-1] == "end"
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                assert cleanup == ["dispatcher stopped"]
                assert not orchestrator.credit_audit.journal._file.closed
            finally:
                sync_release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
        elif failure_source is None:
            task = asyncio.create_task(orchestrator.start())
            await asyncio.wait_for(entered.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(RuntimeError) as raised:
                await asyncio.wait_for(orchestrator.start(), timeout=2)
            assert raised.value is error
        kinds = [e["kind"] for e in read_journal(orchestrator.credit_audit.journal.path)]
        assert kinds == (
            ["start", "issue", "drop", "end"]
            if failure_source in {"orderly", "sync_error", "cancel_final_sync"}
            else ["start", "issue", "drop"]
        )
        assert cleanup == [
            "dispatcher stopped",
            (
                "FINALIZED" if failure_source == "orderly" else "FAILED",
                failure_source in {"orderly", "cancel_final_sync"},
                True,
            ),
        ]
        assert all(task.done() for task in orchestrator.component_tasks)

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_shipment", [False, True])
async def test_shipment_durability_leaves_the_loop_responsive_and_is_joined_before_close(
    tmp_path, monkeypatch, cancel_shipment
):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    audit = DuelCreditAudit(tmp_path, seq_len=32)
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    real_sync = audit.journal._sync_descriptor

    def delayed_sync(descriptor):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(timeout=2):
            raise TimeoutError("audit sync blocked the event loop")
        real_sync(descriptor)

    monkeypatch.setattr(audit.journal, "_sync_descriptor", delayed_sync)
    shipment_task = asyncio.create_task(audit.shipment_async(5, []))
    close_task = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        audit.issue("later", SimpleNamespace(target_rollouts=1, env_name="duel", task_idx=2, policy_version_at_start=0))
        assert not shipment_task.done()
        assert [row["kind"] for row in read_journal(audit.journal.path)] == ["start", "shipment", "issue"]
        if cancel_shipment:
            shipment_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await shipment_task
            close_task = asyncio.create_task(audit.close_async(orderly=False))
            await asyncio.sleep(0)
            assert not close_task.done()
            assert not audit.journal._file.closed
        release.set()
        if cancel_shipment:
            await close_task
        else:
            shipment_id = await shipment_task
            assert [row["shipment"] for row in read_journal(audit.journal.path) if row["kind"] == "shipment"] == [
                shipment_id
            ]
            await audit.close_async(orderly=False)
        assert audit.journal._file.closed
    finally:
        release.set()
        await asyncio.gather(shipment_task, *([close_task] if close_task is not None else []), return_exceptions=True)
        if not audit.journal._file.closed:
            await audit.close_async(orderly=False)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(("selector", "target", "rejected"), [(-1, 4, True), (4, 3, True), (-1, 5, False)])
def test_standalone_resume_uses_its_own_target_before_publishing(tmp_path, shared, selector, target, rejected):
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.orchestrator.ckpt import CheckpointManager, save_progress
    from prime_rl.orchestrator.types import Progress

    root = tmp_path / "checkpoints/step_4"
    save_progress(root / "orchestrator", Progress(step=4))
    if shared:
        (root / "STABLE").touch()
        (root / "trainer").mkdir()
        (root / "trainer/rank_0.pt").touch()
    config = OrchestratorConfig(
        output_dir=tmp_path,
        max_steps=target,
        ckpt={"resume_step": selector, "shared_adapter": shared},
        weight_broadcast={"type": "nccl"},
    )
    runtime = Orchestrator.__new__(Orchestrator)
    runtime.config, runtime.execution_context = config, None
    runtime.ckpt_manager = CheckpointManager(tmp_path, config.ckpt)
    discovery = tmp_path / "control/orch.toml"
    discovery.parent.mkdir()
    discovery.write_text("previous")
    try:
        if rejected:
            with pytest.raises(ValueError, match=f"Checkpoint step 4 already reaches max_steps={target}"):
                runtime.publish_discovery()
            assert discovery.read_text() == "previous"
            assert not runtime.ckpt_manager.registered_attempt
        else:
            runtime.publish_discovery()
            assert runtime.resume_step == 4 and discovery.read_text() != "previous"
    finally:
        runtime.ckpt_manager.close()


@pytest.mark.parametrize("target", [0, -1])
def test_standalone_orchestrator_requires_positive_finite_target(target):
    from prime_rl.configs.orchestrator import OrchestratorConfig

    with pytest.raises(ValueError, match="max_steps"):
        OrchestratorConfig(max_steps=target)


@pytest.mark.parametrize("partial", ["missing-progress", "wrong-cursor", "missing-weights"])
def test_nonshared_orchestrator_rejects_unverified_terminal_cut_before_discovery(tmp_path, partial):
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.orchestrator.ckpt import CheckpointManager, save_progress
    from prime_rl.orchestrator.types import Progress

    config = OrchestratorConfig(
        output_dir=tmp_path,
        max_steps=4,
        ckpt={"resume_step": -1, "shared_adapter": False},
        weight_broadcast={"type": "filesystem" if partial == "missing-weights" else "nccl"},
    )
    root = tmp_path / "checkpoints/step_4"
    root.mkdir(parents=True)
    if partial != "missing-progress":
        save_progress(root / "orchestrator", Progress(step=9 if partial == "wrong-cursor" else 5))
    runtime = Orchestrator.__new__(Orchestrator)
    runtime.config, runtime.execution_context = config, None
    runtime.ckpt_manager = CheckpointManager(tmp_path, config.ckpt)
    with pytest.raises(ValueError, match="Cannot verify terminal checkpoint step 4"):
        runtime.publish_discovery()
    assert root.is_dir()
    assert not (tmp_path / "control/orch.toml").exists()
