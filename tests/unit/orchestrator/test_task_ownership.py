"""Selection and ownership contracts; server execution is covered by producer smoke."""

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import verifiers.v1 as vf
from pydantic import BaseModel, Field
from verifiers.v1.configs.agent import WireAgentConfig

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.configs.orchestrator import TrainEnvConfig
from prime_rl.orchestrator.dispatcher import RolloutDispatcher
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import Policy


class FixtureData(vf.TaskData):
    value_function_prompt: str = "private solution"
    metadata: dict = Field(default_factory=dict)


class FixtureTask(vf.Task[FixtureData]):
    pass


class ExcludedData(vf.TaskData):
    answer: str = Field("secret", exclude=True)


class ExcludedTask(vf.Task[ExcludedData]):
    pass


class NestedSecret(BaseModel):
    answer: str = Field("default", exclude=True)


class NestedData(vf.TaskData):
    secret: NestedSecret = Field(default_factory=NestedSecret)


class NestedTask(vf.Task[NestedData]):
    pass


def _envs(*, indexed=False):
    # Use a real native config and replace only its loaded dataset boundary.
    # Neither the dataset nor its execution runtime is needed for selection.
    configs = [
        TrainEnvConfig(
            name="native",
            env={"taskset": {"id": "reverse-text"}},
            group_size=3,
            ratio=1.0,
            algo=GRPOAlgoConfig(),
        )
    ]
    if indexed:
        configs.append(
            TrainEnvConfig(
                name="indexed", env={"taskset": {"id": "reverse-text"}}, group_size=2, ratio=2.0, algo=GRPOAlgoConfig()
            )
        )
    envs = TrainEnvs(configs, policy_pool=None)
    envs.get("native")._task_class = FixtureTask
    if indexed:
        # Exercise the index-only sampler seam, not a removed legacy runtime.
        envs.get("indexed").num_tasks = 3
        envs.get("indexed").requires_group_scoring = True
    return envs


def _task(index, position=0):
    return FixtureTask(
        FixtureData(
            idx=index,
            prompt=[vf.UserMessage(content=f"question-{position}")],
            metadata={"position": position, "nested": ["original"]},
        ),
        vf.TaskConfig(),
    )


def _dispatcher(envs, source):
    return RolloutDispatcher(
        train_envs=envs,
        eval_envs=None,
        train_source=source,
        eval_source=None,
        policy_pool=None,
        policy=Policy(version=8, model_name="fixture"),
        max_inflight_rollouts=2,
        tasks_per_minute=None,
        max_off_policy_steps=1,
    )


def test_finite_native_selection_preserves_frozen_seeded_position_sequence():
    envs = _envs(indexed=True)
    native = envs.get("native")
    semantic_ids = [31, 7, 88, 2, 19]
    tasks = [_task(index, position) for position, index in enumerate(semantic_ids)]
    native.tasks = iter(tasks)
    native.num_tasks = len(tasks)
    source = TrainSource(envs, seed=19)
    # Recorded from the index-based TrainSource at 4b8ca528. Native
    # numbers are dataset positions, deliberately distinct from semantic idx.
    expected = [
        None,
        ("native", 1),
        ("native", 3),
        ("native", 2),
        ("native", 4),
        ("native", 0),
        ("native", 4),
        None,
        ("native", 0),
        ("native", 3),
        ("native", 2),
        ("indexed", 0),
        None,
        None,
        ("indexed", 2),
        ("indexed", 1),
        ("native", 1),
        ("indexed", 0),
        ("indexed", 1),
        None,
        ("indexed", 2),
        None,
        ("indexed", 2),
        ("indexed", 0),
        None,
        ("native", 1),
        ("native", 3),
        ("indexed", 1),
        None,
        ("indexed", 2),
        ("indexed", 1),
        None,
        ("indexed", 0),
        None,
        ("indexed", 1),
        ("indexed", 2),
    ]
    actual = []
    for permits in [0, 1, 2, 4, 1, 4, 2, 0, 4, 1, 2, 4] * 3:
        example = source.next_example(permits)
        if example is None:
            actual.append(None)
        elif example["env_name"] == "native":
            task = example["task"]
            position = task.data.metadata["position"]
            assert example["task_idx"] == semantic_ids[position]
            assert task is tasks[position]
            actual.append(("native", position))
        else:
            assert "task" not in example
            actual.append(("indexed", example["task_idx"]))
    assert actual == expected


@pytest.mark.parametrize("audited", [False, True])
def test_group_owns_one_complete_payload_before_source_nested_data_changes(tmp_path, audited):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    async def run():
        second_started = asyncio.Event()
        hold_second = asyncio.Event()
        requests = []

        class ClientPool:
            async def select_train_client(self, load):
                return vf.EvalClientConfig()

        class EpisodeClient:
            async def run(self, *, task_data, client, model, sampling):
                requests.append(json.loads(json.dumps(task_data)))
                if len(requests) == 2:
                    second_started.set()
                    await hold_second.wait()
                return vf.WireEpisode(
                    task=vf.TraceTask(type="fixture", data=vf.WireTaskData.model_validate(task_data)),
                    ok=True,
                    traces=[
                        vf.WireTrace(
                            agent=vf.AgentInfo(config=WireAgentConfig(model=model, client=client, sampling=sampling)),
                            ok=True,
                            task=vf.TraceTask(type="fixture", data=vf.WireTaskData.model_validate(task_data)),
                            nodes=[
                                vf.MessageNode(
                                    sampled=True,
                                    message=vf.AssistantMessage(content="answer"),
                                    token_ids=[1, 2],
                                    mask=[False, True],
                                    logprobs=[-0.5],
                                )
                            ],
                            calls=[vf.ModelCall(node=0, model=model, sampling=sampling, finish_reason="stop")],
                        )
                    ],
                )

        envs = _envs()
        task = _task(31)
        native = envs.get("native")
        native.tasks, native.num_tasks = iter([task]), 1
        native.sampler.pool = ClientPool()
        native._env_client = EpisodeClient()
        dispatcher = _dispatcher(envs, TrainSource(envs, seed=1))
        if audited:
            dispatcher.credit_audit = DuelCreditAudit(tmp_path, seq_len=196608)
        expected = task.data.model_dump(mode="json")
        assert await dispatcher.try_schedule("train")
        ((group_id, group),) = dispatcher.groups.items()
        assert group.task_idx == 31 and group.target_rollouts == 3
        (first,) = dispatcher.inflight
        await first
        await dispatcher.handle_completed_rollout(first)

        task.data.prompt[0].content = "changed after first sibling"
        task.data.metadata["nested"].append("changed")
        assert await dispatcher.schedule_group_rollout(group_id, group)
        await asyncio.wait_for(second_started.wait(), timeout=2)
        assert requests == [expected, expected]
        assert group.task_data["value_function_prompt"] == "private solution"
        assert group.task_data["metadata"]["nested"] == ["original"]
        assert group.policy_version_at_start == 8

        # One completed, one in flight, one never scheduled. Cancellation must
        # settle the same group without pulling a replacement task or double emit.
        assert await dispatcher.drop_group(group_id) == 2
        arrivals = [dispatcher.out_q.get_nowait() for _ in range(3)]
        assert dispatcher.out_q.empty() and not dispatcher.groups and not dispatcher.inflight
        assert dispatcher.available_permits == dispatcher.max_inflight
        assert [rollout.has_error for rollout in arrivals] == [False, True, True]
        assert [r.credit_audit_slot for r in arrivals] == ([2, 1, 0] if audited else [None, None, None])
        if audited:
            journal = list(read_journal(dispatcher.credit_audit.journal.path))
            assert [(r["slots"], r["group"]) for r in journal if r["kind"] == "issue"] == [(3, str(group_id))]
            assert [r["trace"] for r in journal if r["kind"] == "arrival"] == [str(arrivals[0].id), None, None]
            assert [(r["slot"], r["dispatched"], r["error"]) for r in journal if r["kind"] == "arrival"] == [
                (2, True, None),
                (1, True, "Cancelled"),
                (0, False, "Cancelled"),
            ]
        assert [rollout.error.type for rollout in arrivals[1:]] == ["Cancelled", "Cancelled"]
        assert all(rollout.group_id == group_id and rollout.task.data.idx == 31 for rollout in arrivals)
        assert all(rollout.policy_version == 8 for rollout in arrivals)
        assert len(requests) == 2 and dispatcher.train_source.cursors["native"] == 1

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["drain", "stop"])
@pytest.mark.parametrize("group_scoring", [False, True])
async def test_rate_limited_dispatch_keeps_all_slots_owned_until_registration(tmp_path, shutdown, group_scoring):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    envs = _envs()
    native = envs.get("native")
    native.tasks, native.num_tasks = iter([_task(31)]), 1
    native.requires_group_scoring = group_scoring
    native.sampler.pool = SimpleNamespace(select_train_client=AsyncMock(return_value=vf.EvalClientConfig()))
    native.run_rollout = AsyncMock()
    native.run_group = AsyncMock()
    dispatcher = _dispatcher(envs, TrainSource(envs, seed=1))
    dispatcher.max_inflight = 3
    dispatcher.credit_audit = DuelCreditAudit(tmp_path, seq_len=196608)
    waiting, resume = asyncio.Event(), asyncio.Event()
    acquisitions = 0

    async def throttle():
        nonlocal acquisitions
        acquisitions += 1
        if acquisitions == (2 if group_scoring else 1):
            waiting.set()
            await resume.wait()

    dispatcher.rate_limiter = SimpleNamespace(acquire=throttle)
    task = asyncio.create_task(dispatcher.try_schedule("train"))
    await asyncio.wait_for(waiting.wait(), timeout=2)
    assert not dispatcher.inflight
    if shutdown == "drain":
        dispatcher.disable_train_scheduling()
        await dispatcher.cancel_inflight_train_rollouts()
        resume.set()
        assert not await task
    else:
        dispatcher.task = task
        await dispatcher.stop()
        assert task.cancelled()
    assert dispatcher.available_permits == dispatcher.max_inflight
    assert not dispatcher.groups and not dispatcher.inflight
    native.run_rollout.assert_not_called()
    native.run_group.assert_not_called()
    records = list(read_journal(dispatcher.credit_audit.journal.path))
    assert [r["slots"] for r in records if r["kind"] == "issue"] == [3]
    reason = "drain_unscheduled" if shutdown == "drain" else "cancelled_unscheduled"
    assert [(r["slot"], r["reason"]) for r in records if r["kind"] == "drop"] == [(i, reason) for i in range(3)]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["drop", "drain", "stop"])
@pytest.mark.parametrize("failure", ["none", "disk_full", "cancel"])
async def test_dispatch_cleanup_keeps_requests_and_pins_owned(tmp_path, monkeypatch, action, failure):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.rollout_audit.journal import read_journal

    envs = _envs()
    env = envs.get("native")
    env.tasks, env.num_tasks = iter([_task(31)]), 1
    pins = {}
    pool = SimpleNamespace(
        allocation_owned=True,
        select_train_client=AsyncMock(return_value=vf.EvalClientConfig()),
        pin_group=pins.__setitem__,
        release_group=pins.pop,
    )
    env.sampler.pool = pool
    request_started = asyncio.Event()
    abort_started = asyncio.Event()
    finish_abort = asyncio.Event()
    aborts = []

    async def run_rollout(**_):
        request_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            aborts.append(tuple(pins))
            abort_started.set()
            if failure == "cancel":
                await finish_abort.wait()

    env.run_rollout = run_rollout
    dispatcher = _dispatcher(envs, TrainSource(envs, seed=1))
    dispatcher.policy_pool = pool
    dispatcher.credit_audit = DuelCreditAudit(tmp_path, seq_len=196608)
    audit = dispatcher.credit_audit
    assert await dispatcher.try_schedule("train")
    (group_id,) = dispatcher.groups
    (request,) = dispatcher.inflight
    await asyncio.wait_for(request_started.wait(), timeout=2)
    if action == "stop":
        dispatcher.task = asyncio.create_task(asyncio.Event().wait())
    dispatch_loop = dispatcher.task

    def no_space(_):
        raise OSError("audit volume full")

    if failure == "disk_full":
        monkeypatch.setattr(audit.journal, "write", no_space)
    cancel_task = None
    try:
        if action == "drop":
            operation = dispatcher.drop_group(group_id)
        elif action == "drain":
            dispatcher.disable_train_scheduling()
            operation = dispatcher.cancel_inflight_train_rollouts()
        else:
            operation = dispatcher.stop()
        if failure == "disk_full":
            with pytest.raises(OSError, match="audit volume full"):
                await operation
        elif failure == "cancel":
            cancel_task = asyncio.create_task(operation)
            asyncio.get_running_loop().call_soon(cancel_task.cancel)
            await asyncio.wait_for(abort_started.wait(), timeout=2)
            assert set(pins) == {group_id} and not cancel_task.done()
            finish_abort.set()
            with pytest.raises(asyncio.CancelledError):
                await cancel_task
        else:
            await operation
        assert request.cancelled()
        assert aborts == [(group_id,)]
        assert pins == {}
        if action == "drop":
            assert dispatcher.metrics.cancelled_by_kind_env == {("train", "native"): 3}
        assert dispatcher.inflight == {}
        assert dispatcher.groups == {}
        assert dispatcher.available_permits == dispatcher.max_inflight
        if dispatch_loop is not None:
            assert dispatch_loop.cancelled()
            assert dispatcher.task is None
    finally:
        finish_abort.set()
        if cancel_task is not None:
            await asyncio.gather(cancel_task, return_exceptions=True)
        if dispatch_loop is not None and not dispatch_loop.done():
            dispatch_loop.cancel()
            await asyncio.gather(dispatch_loop, return_exceptions=True)
        if not request.done():
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        audit.close(orderly=False)

    rows = list(read_journal(audit.journal.path))
    if failure == "disk_full":
        assert rows[0]["kind"] == "start" and rows[1]["kind"] == "issue"
    elif action == "drop":
        assert [(row["slot"], row["dispatched"]) for row in rows if row["kind"] == "arrival"] == [
            (2, True),
            (0, False),
            (1, False),
        ]
    else:
        assert [(row["slot"], row["reason"]) for row in rows if row["kind"] == "drop"] == [
            (2, "drain_inflight" if action == "drain" else "cancelled_inflight"),
            (0, "drain_unscheduled" if action == "drain" else "cancelled_unscheduled"),
            (1, "drain_unscheduled" if action == "drain" else "cancelled_unscheduled"),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_group", [False, True])
async def test_stopping_a_full_output_queue_settles_undelivered_audit_slots(tmp_path, stale_group):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.orchestrator.dispatcher import _failure_rollout
    from prime_rl.orchestrator.types import GroupState, InflightRollout
    from prime_rl.rollout_audit.journal import read_journal

    audit = DuelCreditAudit(tmp_path, seq_len=32)
    dispatcher = _dispatcher(None, None)
    dispatcher.credit_audit = audit
    dispatcher.out_q = asyncio.Queue(maxsize=1)
    dispatcher.out_q.put_nowait(object())
    group_id = uuid.UUID(int=1)
    group = GroupState(kind="train", env_name="duel", task_idx=0, rollouts_to_schedule=2, target_rollouts=3)
    audit.issue(group_id, group)
    dispatcher.groups[group_id] = group

    async def rollout():
        if stale_group:
            await asyncio.Event().wait()
        return _failure_rollout(group, group.task_idx, cancelled=True)

    request = asyncio.create_task(rollout())
    dispatcher.inflight[request] = InflightRollout(
        kind="train", env_name="duel", group_id=group_id, policy_version=0, rollout_count=1, first_slot=2
    )
    dispatcher.inflight_permits = 1
    if not stale_group:
        await request
    operation = dispatcher.drop_group(group_id) if stale_group else dispatcher.handle_completed_rollout(request)
    producing = asyncio.create_task(operation)
    try:
        await asyncio.sleep(0)
        assert [row["slot"] for row in read_journal(audit.journal.path) if row["kind"] == "arrival"] == [2]
        assert not producing.done()
        if stale_group:
            producing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await producing
        else:
            dispatcher.task = producing
            await dispatcher.stop()
        dispatcher.finish_audit_deliveries()
    finally:
        if not producing.done():
            producing.cancel()
            await asyncio.gather(producing, return_exceptions=True)
        audit.close(orderly=False)

    rows = list(read_journal(audit.journal.path))
    dropped = {row["slot"]: row["reason"] for row in rows if row["kind"] == "drop"}
    other_reason = "cancelled_delivery" if stale_group else "cancelled_unscheduled"
    assert dropped == {0: other_reason, 1: other_reason, 2: "cancelled_delivery"}
    assert len([row for row in rows if row["kind"] == "drop"]) == 3


def test_native_task_validation_rejects_unreconstructable_behavior_and_data():
    env = _envs().get("native")
    task = _task(4)
    assert env.validate_task(task) is task

    class SpecializedTask(FixtureTask):
        pass

    with pytest.raises(ValueError, match="worker reconstructs"):
        env.validate_task(SpecializedTask(task.data, task.config))
    different_config = vf.TaskConfig(judges=[vf.ReferenceJudgeConfig(name="changed-score")])
    with pytest.raises(ValueError, match="per-row task config"):
        env.validate_task(FixtureTask(task.data, different_config))
    with pytest.raises(ValueError, match="integer task.data.idx"):
        env.validate_task(_task(None))
    env._task_class = ExcludedTask
    with pytest.raises(ValueError, match="excluded fields"):
        env.validate_task(ExcludedTask(ExcludedData(idx=4), vf.TaskConfig()))
    env._task_class = NestedTask
    with pytest.raises(ValueError, match="changes when reconstructed"):
        env.validate_task(NestedTask(NestedData(idx=4, secret=NestedSecret(answer="actual answer")), vf.TaskConfig()))


def test_infinite_source_is_lazy_and_dispatch_gates_do_not_consume_tasks():
    async def run():
        envs = _envs()
        env = envs.get("native")
        pulled = []

        def generate():
            position = 0
            while True:
                pulled.append(position)
                yield env.validate_task(_task(100 + position, position))
                position += 1

        env.tasks, env.num_tasks = generate(), None
        source = TrainSource(envs, seed=19)
        dispatcher = _dispatcher(envs, source)
        assert pulled == []
        for _ in range(20):
            assert source.next_example(available_permits=0) is None
        dispatcher.dispatch_allowed.clear()
        await dispatcher.fill_inflight()
        dispatcher.dispatch_allowed.set()
        dispatcher.inflight_permits = dispatcher.max_inflight
        await dispatcher.fill_inflight()
        assert pulled == []
        dispatcher.inflight_permits = 0
        first = dispatcher.next_fresh_group("train", envs)
        second = dispatcher.next_fresh_group("train", envs)
        assert pulled == [0, 1]  # One pull for each three-sibling group.
        assert first.target_rollouts == second.target_rollouts == 3
        assert first.task_idx == 100 and second.task_idx == 101
        assert source.examples["native"] is None
        assert len(source.iters) == 1

    asyncio.run(run())


@pytest.mark.parametrize("token_eval", [False, True])
@pytest.mark.parametrize("attempt_key", [None, "dual_rl_attempt_id", "duel_rl_attempt_id", "proof_attempt_id"])
def test_eval_selects_explicit_token_client_without_becoming_train(token_eval, attempt_key):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from prime_rl.orchestrator.types import GroupState

    async def run():
        envs = _envs()
        envs.get("native").tasks = iter([_task(0)])
        envs.get("native").num_tasks = 1
        dispatcher = _dispatcher(envs, TrainSource(envs, seed=1))
        env = SimpleNamespace(
            config=SimpleNamespace(use_train_client=token_eval), requires_group_scoring=False, run_rollout=AsyncMock()
        )
        dispatcher.eval_envs = SimpleNamespace(get=lambda name: env)
        pool = SimpleNamespace(
            get_eval_client=AsyncMock(return_value=vf.EvalClientConfig()),
            select_train_client=AsyncMock(return_value=vf.TrainClientConfig()),
        )
        dispatcher.policy_pool = pool
        group = GroupState(kind="eval", env_name="native", task_idx=0, rollouts_to_schedule=1, target_rollouts=1)
        if attempt_key:
            group.task_data = {"idx": 0, attempt_key: None}
        group_id = uuid.UUID(int=2)
        dispatcher.groups[group_id] = group
        assert await dispatcher.schedule_group_rollout(group_id, group)
        await asyncio.gather(*dispatcher.inflight)
        assert pool.select_train_client.await_count == int(token_eval)
        assert pool.get_eval_client.await_count == int(not token_eval)
        assert all(meta.kind == "eval" for meta in dispatcher.inflight.values())
        assert env.run_rollout.call_args.kwargs["client"].type == ("train" if token_eval else "eval")
        if attempt_key:
            serialized_key = "duel_rl_attempt_id" if attempt_key == "dual_rl_attempt_id" else attempt_key
            assert env.run_rollout.call_args.kwargs["task_data"][serialized_key] == f"{group_id}:0"
            assert group.task_data[attempt_key] is None  # sibling payload stays owned/unmodified

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [0, 1])
async def test_cancelled_shared_judge_slots_keep_the_group_binding(completed):
    from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask, DuelRLTaskConfig

    from prime_rl.orchestrator.proof_metrics import proof_metrics, stamp_completed_proof_group
    from prime_rl.orchestrator.types import InflightRollout, Rollout

    cfg = DuelRLTaskConfig(
        group_size=3,
        shared_policy_judge=True,
        judge_profile="proof_review",
        sol_mode="off",
        sol_reward_probability=0.0,
        qwen_verdict_followup=False,
    )
    task = DuelRLTask(DuelRLData(idx=0, prompt="p", problem="p", problem_uuid="p"), cfg)
    envs = _envs()
    env = envs.get("native")
    env.tasks, env.num_tasks = iter([task]), 1
    dispatcher = _dispatcher(envs, TrainSource(envs, seed=3))
    group = dispatcher.next_fresh_group("train", envs)
    gid = uuid.uuid4()
    dispatcher.groups[gid] = group
    if completed:
        row = Rollout(
            task=vf.TraceTask(type="DuelRLTask", data=vf.WireTaskData(idx=0)),
            agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
        )
        task._mark_reward_source(row, f"{gid}:2")
        row.metrics["proof_shared_score"] = 1
        group.rollouts_to_schedule -= 1
        await dispatcher.emit_rollout(InflightRollout("train", "native", gid, 0, 1), group, row, slot=2)
    assert await dispatcher.drop_group(gid) == 3 - completed
    rows = [dispatcher.out_q.get_nowait() for _ in range(3)]
    stamp_completed_proof_group(rows)
    metrics = proof_metrics(rows)
    assert metrics["shared/coverage"] == completed / 3
    assert metrics["shared/pass@3_lower"] == completed
    assert metrics["shared/pass@3_upper"] == 1
    assert "qwen/coverage" not in metrics


@pytest.mark.parametrize("index_only", [False, True])
def test_cancelled_proof_slots_retain_group_size_without_any_worker_metric(index_only):
    from nemotron_rl.taskset import ProofConfig, ProofData, ProofTask

    from prime_rl.orchestrator.proof_metrics import proof_metrics, stamp_completed_proof_group

    async def run():
        config = TrainEnvConfig(
            name="native",
            group_size=3,
            algo=GRPOAlgoConfig(),
            env={"taskset": {"id": "nemotron_rl", "dataset_path": "/unused", "task": {"group_size": 3}}},
        )
        envs = TrainEnvs([config], policy_pool=None)
        proof = ProofTask(ProofData(idx=0, prompt="p", problem="p", problem_uuid="p"), ProofConfig(group_size=3))
        env = envs.get("native")
        env.tasks, env.num_tasks = (None if index_only else iter([proof])), 1
        dispatcher = _dispatcher(envs, TrainSource(envs, seed=3))
        group = dispatcher.next_fresh_group("train", envs)
        gid = uuid.uuid4()
        dispatcher.groups[gid] = group
        assert await dispatcher.drop_group(gid) == 3
        rows = [await dispatcher.out_q.get() for _ in range(3)]
        assert all(row.has_error and row.metrics == {"proof_group_size": 3} for row in rows)
        assert proof_metrics(rows[:1])["samples"] == 1
        stamp_completed_proof_group(rows)
        all_rows = proof_metrics(rows)
        assert (all_rows["samples"], all_rows["qwen/coverage"], all_rows["qwen/pass@3_upper"]) == (3, 0, 1)
        assert all_rows["qwen/pass@3_lower"] == 0
        assert proof_metrics(rows[-1:])["qwen/complete_groups@3"] == 1

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["producer_cancelled", "short_group", "oversized_group"])
async def test_failed_producer_result_settles_every_dispatched_slot(tmp_path, failure):
    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.orchestrator.dispatcher import _failure_rollout
    from prime_rl.rollout_audit.journal import read_journal

    envs = _envs()
    env = envs.get("native")
    env.tasks, env.num_tasks = iter([_task(31)]), 1
    env.config.group_size = 2
    env.requires_group_scoring = True
    pins = {}
    pool = SimpleNamespace(
        allocation_owned=True,
        select_train_client=AsyncMock(return_value=vf.EvalClientConfig()),
        pin_group=pins.__setitem__,
        release_group=pins.pop,
    )
    env.sampler.pool = pool

    async def failed_group(**kwargs):
        if failure == "producer_cancelled":
            raise asyncio.CancelledError
        return [_failure_rollout(None, 31, cancelled=True) for _ in range(1 if failure == "short_group" else 3)]

    env.run_group = failed_group
    dispatcher = _dispatcher(envs, TrainSource(envs, seed=1))
    dispatcher.policy_pool = pool
    audit = dispatcher.credit_audit = DuelCreditAudit(tmp_path, seq_len=64)
    try:
        assert await dispatcher.try_schedule("train")
        (request,) = dispatcher.inflight
        await asyncio.gather(request, return_exceptions=True)
        await dispatcher.handle_completed_rollout(request)
        assert not dispatcher.groups and not dispatcher.inflight and not pins
        assert dispatcher.available_permits == dispatcher.max_inflight
        arrivals = [dispatcher.out_q.get_nowait() for _ in range(2)]
        assert dispatcher.out_q.empty()
        assert [r.credit_audit_slot for r in arrivals] == [0, 1]
        assert all(r.has_error and not r.trainable and r.task.data.idx == 31 for r in arrivals)
        error = "cancelled" if failure == "producer_cancelled" else "results for 2 slots"
        assert all(error in r.error.message for r in arrivals)
        assert [r["slot"] for r in read_journal(audit.journal.path) if r["kind"] == "arrival"] == [0, 1]
    finally:
        audit.close(orderly=False)
