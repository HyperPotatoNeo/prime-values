import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import verifiers.v1 as vf

from prime_rl.orchestrator.orchestrator import Orchestrator
from prime_rl.orchestrator.sampler_evidence import TRACE_EVIDENCE
from prime_rl.orchestrator.train_sink import PendingReplay
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.utils.replay_files import discard_if_settled, record_path, replay_key
from tests.unit.orchestrator.test_episode_sink import _arrival, _sink
from tests.unit.orchestrator.test_task_ownership import _dispatcher, _envs, _task


def capture(root, group):
    key = replay_key(group, uuid4())
    path = record_path(root, key)
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"activations")
    return key, path


@pytest.mark.parametrize(
    "outcome", ["value_warmup", "drain", "past_max_steps", "pre_send_failure", "send_failure", "post_send_failure"]
)
def test_replay_disposition_uses_the_actual_payload_and_preserves_ambiguous_sends(tmp_path, outcome):
    async def run():
        sink, *_ = _sink(group_size=3)
        sink.replay = PendingReplay(tmp_path)
        sink.batch_size = 2  # A single settled group spans the shipped batch and shutdown overflow.
        sink.train_envs.get("sink").sampling_args["extra_body"] = {"extra_args": {"sampler_replay": True}}

        orch = Orchestrator.__new__(Orchestrator)
        orch.replay, orch.train_sink = sink.replay, sink
        orch.stopped = asyncio.Event()
        orch.draining = outcome == "drain"
        orch.dispatcher = SimpleNamespace(out_q=asyncio.Queue(), is_idle=False)
        orch.config = SimpleNamespace(
            max_steps=0 if outcome == "past_max_steps" else None,
            value_function=SimpleNamespace(warmup_updates=8),
            output_dir=tmp_path,
        )
        orch.progress = SimpleNamespace(step=1, total_tokens=0, total_samples=0, total_problems=0)
        orch.value_evaluator = object() if outcome == "value_warmup" else None
        orch.last_warmup_value_version = orch.last_batch_at = None
        orch.record_observations = AsyncMock(side_effect=lambda *args, **kwargs: orch.stopped.set())
        orch._drain_training = AsyncMock()
        orch.observation_window = SimpleNamespace(
            all=list,
            record_rollouts=AsyncMock(
                side_effect=RuntimeError("before send") if outcome == "pre_send_failure" else None
            ),
            finish_async=AsyncMock(side_effect=RuntimeError("after send")),
            io_task=None,
        )
        orch.sender = SimpleNamespace(
            send=AsyncMock(side_effect=RuntimeError("during send") if outcome == "send_failure" else None)
        )

        group = uuid4()
        captures = [capture(tmp_path, group) for _ in range(3)]
        _, retry = capture(tmp_path, group)
        for member, (key, _) in enumerate(captures):
            r = _arrival(member)
            r.group_id = group
            r.info[TRACE_EVIDENCE] = {"1": {"replay_key": key}}
            orch.dispatcher.out_q.put_nowait(r)

        sending = outcome in ("send_failure", "post_send_failure")
        if sending:
            with pytest.raises(RuntimeError, match="during send|after send"):
                await orch.main_loop()
            orch.sender.send.assert_awaited_once()
            assert [s.replay_key for s in orch.sender.send.await_args.args[0].examples] == [k for k, _ in captures[:2]]
        elif outcome == "pre_send_failure":
            with pytest.raises(RuntimeError, match="before send"):
                await orch.main_loop()
            orch.sender.send.assert_not_awaited()
        else:
            await orch.main_loop()
            orch.sender.send.assert_not_awaited()
            assert orch.record_observations.await_args.kwargs["reason"] == (
                "value_warmup" if outcome == "value_warmup" else "drain"
            )
        assert [path.exists() for _, path in captures] == [sending or outcome == "pre_send_failure"] * 2 + [True]
        assert not retry.exists()
        await sink.stop()
        assert [path.exists() for _, path in captures] == [sending, sending, False]

    asyncio.run(run())


@pytest.mark.parametrize("completed", [1, 3])
def test_shutdown_settles_partial_and_fully_queued_dispatcher_groups(tmp_path, completed):
    async def run():
        sink, *_ = _sink()
        sink.replay = PendingReplay(tmp_path)
        envs = _envs()
        native = envs.get("native")
        native.tasks, native.num_tasks = iter([_task(0)]), 1
        native.sampler.pool = SimpleNamespace(select_train_client=AsyncMock(return_value=vf.TrainClientConfig()))
        native.run_rollout = AsyncMock(side_effect=lambda **kwargs: _arrival(0))
        dispatcher = _dispatcher(envs, TrainSource(envs, seed=1))
        dispatcher.replay_groups = sink.replay.groups

        for _ in range(completed):
            assert await dispatcher.try_schedule("train")
            (request,) = dispatcher.inflight
            await request
            await dispatcher.handle_completed_rollout(request)
        assert bool(dispatcher.groups) == (completed < 3)
        assert dispatcher.out_q.qsize() == completed
        group = dispatcher.out_q.get_nowait().group_id
        assert native.run_rollout.await_args.kwargs["sampler_replay_group"] == group.hex
        _, queued = capture(tmp_path, group)
        _, other_owner = capture(tmp_path, uuid4())
        await dispatcher.stop()
        await sink.stop()
        assert not queued.exists()
        queued.write_bytes(b"late worker")
        discard_if_settled(queued)
        assert not queued.exists() and other_owner.exists()

    asyncio.run(run())
