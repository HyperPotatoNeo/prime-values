"""Final shipment closes scheduling, but never tears down a required receiver."""

import asyncio
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prime_rl.orchestrator.dispatcher import RolloutDispatcher
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.observations import ObservationWindow
from prime_rl.orchestrator.orchestrator import Orchestrator
from prime_rl.orchestrator.types import TrainBatch


class ArrivalWindow(list):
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


def test_final_shipment_drains_eval_and_waits_for_required_nccl_adoption(tmp_path):
    async def run():
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(
            max_steps=3, output_dir=tmp_path, weight_broadcast=SimpleNamespace(type="nccl")
        )
        orchestrator.progress = SimpleNamespace(step=3, total_tokens=0, total_samples=0, total_problems=0)
        orchestrator.policy = SimpleNamespace(version=0)
        orchestrator.draining = False
        orchestrator.stopped = asyncio.Event()
        orchestrator.last_batch_at = None
        orchestrator.observation_window = ObservationWindow()
        # This test isolates shutdown; metric aggregation has separate coverage.
        orchestrator.observation_window.all = lambda rollouts: rollouts
        orchestrator.gate_closed_at = None
        orchestrator.wait_for_policy_time = 0.0
        orchestrator.sender = SimpleNamespace(send=AsyncMock())
        orchestrator.maybe_save_ckpt = AsyncMock(return_value=0.0)
        orchestrator.monitor = MagicMock()
        orchestrator.value_evaluator = None
        orchestrator.value_publisher = None
        orchestrator.heart = None
        orchestrator.log_train_batch = MagicMock()
        orchestrator.train_sink = SimpleNamespace(
            scoring_tasks={}, pre_filter_seen=0, reset_pre_filter_stats=MagicMock(), add=AsyncMock()
        )
        dispatcher = RolloutDispatcher.__new__(RolloutDispatcher)
        dispatcher.out_q = asyncio.Queue()
        dispatcher.dispatch_allowed = asyncio.Event()
        dispatcher.dispatch_allowed.set()
        dispatcher.train_scheduling_disabled = False
        dispatcher.eval_source = None
        dispatcher.metrics = MagicMock()
        blocker = asyncio.Event()
        training = asyncio.create_task(blocker.wait())
        evaluation = asyncio.create_task(blocker.wait())
        await asyncio.sleep(0)
        dispatcher.inflight = {
            training: SimpleNamespace(kind="train", rollout_count=2, env_name="train", group_id="train"),
            evaluation: SimpleNamespace(kind="eval", rollout_count=1, env_name="eval", group_id="eval"),
        }
        dispatcher.groups = {
            "train": SimpleNamespace(kind="train", rollouts_to_schedule=1),
            "eval": SimpleNamespace(kind="eval", rollouts_to_schedule=1),
        }
        dispatcher.inflight_permits = 3
        orchestrator.dispatcher = dispatcher
        orchestrator.maybe_trigger_eval = MagicMock()
        rollout = SimpleNamespace(
            is_trainable=True,
            num_total_tokens=7,
            num_input_tokens=5,
            num_output_tokens=2,
            group_id="completed",
            value_version=None,
            reward=1.0,
            scalar_advantage=lambda: 1.0,
        )
        batch = TrainBatch(samples=[object()], rollouts=ArrivalWindow([rollout]), shipped_value_version_min=None)
        with (
            patch("prime_rl.orchestrator.observations.public_rollout_record", return_value={"id": "fixture"}),
            patch("prime_rl.orchestrator.orchestrator.save_rollouts"),
            patch("prime_rl.orchestrator.orchestrator.trim_process_memory"),
        ):
            await orchestrator.finalize_train_batch(batch)
        assert orchestrator.progress.step == 4
        assert orchestrator.progress.total_tokens == 7
        assert orchestrator.draining and dispatcher.train_scheduling_disabled
        assert not dispatcher.dispatch_allowed.is_set()
        assert training.cancelled() and not evaluation.done()
        assert dispatcher.inflight_permits == 1
        assert set(dispatcher.groups) == {"eval"}
        orchestrator.sender.send.assert_awaited_once()
        assert orchestrator.sender.send.await_args.args[0].step == 3
        orchestrator.maybe_trigger_eval.assert_called_once_with(4)

        # The remaining eval is independent of the closed train gate. Its final
        # result must be consumed, then an idle queue must still keep NCCL alive.
        evaluation.cancel()
        await asyncio.gather(evaluation, return_exceptions=True)
        dispatcher.inflight.pop(evaluation)
        dispatcher.release(1)
        dispatcher.groups.clear()
        eval_rollout = SimpleNamespace(kind="eval")
        dispatcher.out_q.put_nowait(eval_rollout)
        eval_batch = object()
        orchestrator.eval_sink = SimpleNamespace(add=MagicMock(return_value=eval_batch))
        eval_done = asyncio.Event()

        async def finish_eval(received):
            assert received is eval_batch
            eval_done.set()

        orchestrator.finalize_eval_batch = finish_eval
        loop = asyncio.create_task(orchestrator.main_loop())
        try:
            await asyncio.wait_for(eval_done.wait(), timeout=2)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(loop), timeout=0.6)
            assert dispatcher.is_idle and not orchestrator.stopped.is_set()
            assert dispatcher.inflight_permits == 0
            orchestrator.policy.version = 1  # watcher publishes only after receive succeeds
            await asyncio.wait_for(loop, timeout=2)
            assert orchestrator.stopped.is_set()
            orchestrator.train_sink.add.assert_not_awaited()
            orchestrator.sender.send.assert_awaited_once()
        finally:
            if not loop.done():
                loop.cancel()
                await asyncio.gather(loop, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("transport", "max_steps", "version", "ready"),
    [
        ("nccl", 1, 0, True),
        ("nccl", 2, 0, True),
        ("nccl", 3, 0, False),
        ("nccl", 3, 1, True),
        ("nccl", 4, 3, True),
        ("filesystem", 3, 0, True),
    ],
)
def test_completion_requires_only_broadcasts_the_trainer_actually_sends(transport, max_steps, version, ready):
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.config = SimpleNamespace(max_steps=max_steps, weight_broadcast=SimpleNamespace(type=transport))
    orchestrator.policy = SimpleNamespace(version=version)
    assert orchestrator._required_broadcasts_adopted() is ready


@pytest.mark.parametrize("monitor_failure", [False, True])
def test_diagnostic_windows_count_once_and_leave_shipment_unchanged(tmp_path, monitor_failure):
    async def run():
        orch = Orchestrator.__new__(Orchestrator)
        orch.config = SimpleNamespace(max_steps=None, output_dir=tmp_path)
        orch.progress = SimpleNamespace(step=7, total_tokens=0, total_samples=0, total_problems=0)
        orch.observation_window = ObservationWindow()
        orch.last_batch_at, orch.wait_for_policy_time, orch.consecutive_empty_batches = 100.0, 0.0, 0
        orch.sender = SimpleNamespace(send=AsyncMock())
        orch.maybe_save_ckpt = AsyncMock(return_value=0)
        orch.update_dispatch_gate = MagicMock()
        orch.monitor = MagicMock()
        if monitor_failure:
            orch.monitor.log.side_effect = RuntimeError("monitor unavailable")
        orch.value_evaluator = orch.value_publisher = orch.heart = None
        orch.log_train_batch = orch.maybe_trigger_eval = MagicMock()
        orch.train_sink = SimpleNamespace(
            scoring_tasks={},
            pre_filter_seen=4,
            pre_filter_dropped=3,
            pre_filter_dropped_by_name={"uniform": 3},
            reset_pre_filter_stats=MagicMock(),
            batch_progress=lambda: (1, 2, "rollouts"),
        )

        def row(identity, reward, *, unresolved=False):
            return SimpleNamespace(
                id=identity,
                group_id=identity,
                env_name="proof",
                reward=reward,
                rewards={},
                metrics={"proof_group_size": 1, "proof_qwen_score": None if unresolved else reward},
                info={"sol_batch": {"root": str(tmp_path / "judge"), "key": identity, "request_sha256": identity}},
                num_total_tokens=7,
                num_input_tokens=5,
                num_output_tokens=2,
                num_turns=1,
                num_branches=1,
                timing=SimpleNamespace(
                    **{k: SimpleNamespace(duration=0) for k in ("setup", "agent", "finalize", "scoring")}
                ),
                is_truncated=False,
                is_completed=True,
                has_error=False,
                error=None,
                stop_condition=None,
                is_trainable=bool(reward),
                is_filtered=False,
                filter_results={},
                off_policy_steps=0,
                value_version=None,
                scalar_advantage=lambda: reward,
            )

        rows = [row("a", 0), row("b", 0), row("c", 0, unresolved=True), row("d", 1)]
        payload = [object()]
        cohort = MagicMock()
        window_id = orch.observation_window.id
        clock = [110.0]

        def record(r):
            return dict(id=r.id, metrics=r.metrics, info={**r.info, "prime_rl_group_id": r.group_id})

        with (
            patch.dict(sys.modules, {"nemotron_rl.sol_batch": SimpleNamespace(save_cohort=cohort)}),
            patch("prime_rl.orchestrator.observations.public_rollout_record", side_effect=record),
            patch("prime_rl.orchestrator.orchestrator.trim_process_memory"),
            patch("prime_rl.orchestrator.orchestrator.time", SimpleNamespace(perf_counter=lambda: clock[0])),
        ):
            for chunk in (rows[:2], rows[2:3]):
                await orch.finalize_train_batch(
                    TrainBatch(
                        rollouts=TrainRollouts(chunk),
                        samples=[],
                        shipped_value_version_min=None,
                        empty_batch_made_progress=True,
                    )
                )
                assert orch.last_batch_at == 100.0
                orch.train_sink.reset_pre_filter_stats.assert_not_called()
                orch.sender.send.assert_not_awaited()
            clock[0] = 150.0
            expectation = pytest.raises(RuntimeError, match="monitor unavailable") if monitor_failure else nullcontext()
            with expectation:
                await orch.finalize_train_batch(
                    TrainBatch(rollouts=TrainRollouts(rows[3:]), samples=payload, shipped_value_version_min=None)
                )
            assert orch.observation_window.id != window_id
            assert orch.observation_window.path is None
            if monitor_failure:
                await orch.record_observations([row("tail", 0)], reason="tail", accumulate=False)
                tail = list((tmp_path / "rollouts/step_8").glob("train_rollouts.*.tail.jsonl"))
                assert len(tail) == 1
                assert json.loads(tail[0].read_text())["id"] == "tail"
        metrics = orch.monitor.log.call_args.args[0]
        assert {
            key: metrics[key]
            for key in (
                "progress/rollouts",
                "progress/tokens",
                "time/step",
                "pre_filters/all/dropped_rate",
                "train/agg/all/reward/mean",
                "train/agg/all/proof/qwen/reward_resolved",
            )
        } == {
            "progress/rollouts": 4,
            "progress/tokens": 28,
            "time/step": 50.0,
            "pre_filters/all/dropped_rate": 0.75,
            "train/agg/all/reward/mean": 0.25,
            "train/agg/all/proof/qwen/reward_resolved": 1 / 3,
        }
        assert orch.sender.send.await_args.args[0].examples == payload
        assert orch.progress.total_samples == 4
        assert orch.progress.step == 8
        if monitor_failure:
            orch.train_sink.reset_pre_filter_stats.assert_not_called()
        else:
            orch.train_sink.reset_pre_filter_stats.assert_called_once()
        assert cohort.call_args.kwargs["window_id"] == window_id
        assert [r["id"] for r in cohort.call_args.args[0]] == ["a", "b", "c", "d"]
        saved = [
            json.loads(line) for line in (tmp_path / "rollouts/step_7/train_rollouts.jsonl").read_text().splitlines()
        ]
        assert [r["id"] for r in saved] == ["a", "b", "c", "d"]
        assert {r["info"]["prime_rl_observation"]["step"] for r in saved} == {7}

    asyncio.run(run())


def test_resumed_step_preserves_prior_observation_attempt(tmp_path):
    first, second = ObservationWindow(), ObservationWindow()
    first.record([{"id": "old"}], tmp_path, step=8, reason="shipment")
    first.finish(disposition="shipped")
    old = tmp_path / f"train_rollouts.{first.id}.shipped.jsonl"
    second.record([{"id": "dropped"}], tmp_path, step=8, reason="discarded")
    second.record([{"id": "new"}], tmp_path, step=8, reason="shipment")
    second.finish(disposition="shipped")
    assert [json.loads(line)["id"] for line in old.read_text().splitlines()] == ["old"]
    assert [json.loads(line)["id"] for line in (tmp_path / "train_rollouts.jsonl").read_text().splitlines()] == [
        "dropped",
        "new",
    ]
