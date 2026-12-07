"""Small metric snapshots for arrival windows spanning diagnostic batch drains.

Only observations live here: no training samples, traces, or policy decisions.
Full records are persisted by the orchestrator before their traces are released.
"""

from __future__ import annotations

import asyncio
import errno
import os
import shutil
import time
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import SpooledTemporaryFile
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import orjson

from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.records import public_rollout_record

_SPOOL_MEMORY_LIMIT = 1 << 20
_OBSERVATION_KEY = "prime_rl_observation"


def _split_field(mapping, field):
    """Split an object at a known field, keeping property order on both sides."""
    before, after = {}, {}
    current = before
    for key, value in mapping.items():
        if key == field:
            current = after
        else:
            current[key] = value
    return before, after


def _stage_record(spool, record):
    # Insert the annotation at its original position (or append it if absent).
    # Split on dictionary keys so arbitrary text in the payload cannot match that position.
    before, after = _split_field(record, "info")
    info_before, info_after = _split_field(record.get("info", {}), _OBSERVATION_KEY)
    before["info"] = info_before
    start = spool.tell()
    prefix = orjson.dumps(before, default=str, option=orjson.OPT_SERIALIZE_NUMPY)
    spool.write(memoryview(prefix)[:-2])  # leave both the outer object and its final "info" object open
    del prefix
    if info_before:
        spool.write(b",")
    spool.write(b'"prime_rl_observation":')
    middle = spool.tell()
    if info_after:
        spool.write(b",")
    suffix = orjson.dumps({"info": info_after, **after}, default=str, option=orjson.OPT_SERIALIZE_NUMPY)
    spool.write(memoryview(suffix)[len(b'{"info":{') :])  # includes both closing braces
    spool.write(b"\n")
    return middle - start, spool.tell() - middle


def _copy_fragment(source, target, size):
    data = source.read(size)
    if len(data) != size:
        raise OSError("Truncated rollout staging file")
    target.write(data)


@dataclass(frozen=True, slots=True)
class RolloutSummary:
    id: str
    group_id: Any
    env_name: str
    reward: float
    rewards: dict
    metrics: dict
    info: dict
    num_total_tokens: int
    num_input_tokens: int
    num_output_tokens: int
    num_turns: int
    num_branches: int
    timing: Any
    is_truncated: bool
    is_completed: bool
    has_error: bool
    error: Any
    stop_condition: str | None
    is_trainable: bool
    is_filtered: bool
    filter_results: dict
    off_policy_steps: int

    @classmethod
    def from_rollout(cls, rollout):
        # Copy only scalar metric inputs, not arbitrary info (which may contain
        # entire debate transcripts), training tensors, or task/private context.
        return cls(
            id=str(rollout.id),
            group_id=rollout.group_id,
            env_name=rollout.env_name,
            reward=float(rollout.reward),
            rewards={k: SimpleNamespace(value=v.value) for k, v in rollout.rewards.items() if v is not None},
            metrics=deepcopy(rollout.metrics),
            info=deepcopy({k: v for k, v in rollout.info.items() if k in ("proof_completed_group", "sol_batch")}),
            num_total_tokens=rollout.num_total_tokens,
            num_input_tokens=rollout.num_input_tokens,
            num_output_tokens=rollout.num_output_tokens,
            num_turns=rollout.num_turns,
            num_branches=rollout.num_branches,
            timing=SimpleNamespace(
                **{
                    phase: SimpleNamespace(duration=getattr(rollout.timing, phase).duration)
                    for phase in ("setup", "agent", "finalize", "scoring")
                }
            ),
            is_truncated=rollout.is_truncated,
            is_completed=rollout.is_completed,
            has_error=rollout.has_error,
            error=SimpleNamespace(type=rollout.error.type) if rollout.has_error else None,
            stop_condition=rollout.stop_condition,
            is_trainable=rollout.is_trainable,
            is_filtered=rollout.is_filtered,
            filter_results=dict(rollout.filter_results),
            off_policy_steps=rollout.off_policy_steps,
        )


class ObservationWindow:
    """One upcoming policy shipment; dropped rows retain exact scalar weights.

    This does not average chunk means: metrics run over each observation once,
    preserving heterogeneous metric denominators, quantiles and group markers.
    """

    def __init__(self):
        self.id = uuid4().hex
        self.parts = 0
        self.path: Path | None = None
        self.rows = 0
        self.dropped: list[RolloutSummary] = []
        self.observer_rows: list[dict] = []
        self.io_task: asyncio.Task | None = None
        self.shipment_accepted = False

    async def wait_for_io(self):
        """Join a worker left by a cancelled caller before touching this window again."""
        while self.io_task is not None:
            worker = self.io_task
            # Cancellation releases the caller without cancelling a running disk operation.
            # The window keeps the handle, so bounded shutdown can still join it.
            await asyncio.wait((worker,))
            if self.io_task is worker:
                self.io_task = None
            worker.result()

    async def _run_io(self, operation, *args, **kwargs):
        await self.wait_for_io()
        self.io_task = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
        await self.wait_for_io()

    @staticmethod
    def _cohort_row(record):
        info = record.get("info", {})
        return dict(
            id=record["id"],
            metrics=record.get("metrics", {}),
            info={
                k: v
                for k, v in info.items()
                if k in ("sol_batch", "proof_secondary_judge", "prime_rl_env_name", "prime_rl_group_id")
            },
        )

    def add(self, rollouts, records=None):
        self.dropped.extend(RolloutSummary.from_rollout(r) for r in rollouts)
        if records is not None:
            self.observer_rows.extend(self._cohort_row(record) for record in records)

    def all(self, rollouts):
        return TrainRollouts([*self.dropped, *rollouts])

    async def record_rollouts(
        self, rollouts, directory: Path, *, step: int, reason: str, keep_for_cohort: bool, scoring_tasks=None
    ):
        """Scoring hooks must join work that mutates their rollout before their registered task finishes."""
        rows = list(rollouts)
        frozen = {}
        last_unfrozen = None
        for index, row in enumerate(rows):
            task = scoring_tasks.get(id(row)) if scoring_tasks else None
            if task is not None and not task.done():
                # Freeze active public fields before their scoring hooks can run again.
                frozen[index] = public_rollout_record(row)
            else:
                last_unfrozen = index
        await self._run_io(
            self._record_projected, rows, frozen, last_unfrozen, directory, step, reason, keep_for_cohort
        )

    def _record_projected(self, rows, frozen, last, directory, step, reason, keep_for_cohort):
        # Every row after the final deferred projection is already frozen.
        suffix = (frozen.pop(i) for i in range(0 if last is None else last + 1, len(rows)))
        if last is None or last == 0:
            records = suffix if last is None else chain((public_rollout_record(rows[last]),), suffix)
            self.record(records, directory, step=step, reason=reason, keep_for_cohort=keep_for_cohort)
            return

        with SpooledTemporaryFile(max_size=_SPOOL_MEMORY_LIMIT) as spool:
            spans, observer_rows = [], []
            stage_error = None
            for index in range(last):
                record = frozen.pop(index) if index in frozen else public_rollout_record(rows[index])
                if stage_error is None:
                    try:
                        spans.append(_stage_record(spool, record))
                        if keep_for_cohort:
                            observer_rows.append(self._cohort_row(record))
                    except Exception as error:
                        # The original writer projects all rows before surfacing a row's encoding error.
                        stage_error = error
                del record

            def write_prefix(handle, observation):
                stamp = orjson.dumps(observation, default=str, option=orjson.OPT_SERIALIZE_NUMPY)
                for prefix_size, suffix_size in spans:
                    _copy_fragment(spool, handle, prefix_size)
                    handle.write(stamp)
                    _copy_fragment(spool, handle, suffix_size)
                if stage_error is not None:
                    raise stage_error
                spool.close()
                return len(spans)

            # Keep one projection unencoded. No staging work intervenes between this final
            # projection and the original mkdir / path check / clock / open sequence.
            try:
                spool.seek(0)
            except OSError as error:
                # A buffered spill can fail to flush on rewind. Still finish projection first.
                spans.clear()
                stage_error = error
            final = public_rollout_record(rows[last])
            self._write_part(
                chain((final,), suffix), directory, step, reason, keep_for_cohort, observer_rows, write_prefix
            )

    async def finish_async(self, *, disposition: str):
        await self._run_io(self.finish, disposition=disposition)

    def record(self, records, directory: Path, *, step: int, reason: str, keep_for_cohort: bool = False):
        """Stream complete public records; one attempt never appends to another."""
        self._write_part(records, directory, step, reason, keep_for_cohort, [])

    def _write_part(self, records, directory, step, reason, keep_for_cohort, observer_rows, write_prefix=None):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"train_rollouts.{self.id}.open.jsonl"
        if self.path is not None and self.path != path:
            raise ValueError("Observation window cannot span training steps")
        observation = dict(step=step, window_id=self.id, part=self.parts, reason=reason, observed_at=time.time())
        opened = path.open("xb" if self.path is None else "ab")
        offset = None
        try:
            with opened as handle:
                if self.path is not None:
                    offset = handle.tell()
                row_count = write_prefix(handle, observation) if write_prefix else 0
                for record in records:
                    record.setdefault("info", {})[_OBSERVATION_KEY] = observation.copy()
                    handle.write(
                        orjson.dumps(record, default=str, option=orjson.OPT_APPEND_NEWLINE | orjson.OPT_SERIALIZE_NUMPY)
                    )
                    if keep_for_cohort:
                        observer_rows.append(self._cohort_row(record))
                    row_count += 1
        except BaseException:
            # This part never committed. Delayed filesystem failures can surface on close.
            if self.path is None:
                path.unlink()
            elif offset is not None:
                os.truncate(path, offset)
            raise
        self.observer_rows.extend(observer_rows)
        self.path = path
        self.parts += 1
        self.rows += row_count

    def finish(self, *, disposition: str):
        """Keep the attempt file; publish the conventional path only for a shipment.

        A fresh attempt can supersede the conventional hard link without erasing
        earlier evidence. Open files after a crash are never resumed implicitly.
        """
        if self.path is None:
            return
        final = self.path.with_name(f"train_rollouts.{self.id}.{disposition}.jsonl")
        os.replace(self.path, final)
        if disposition == "shipped":
            link = final.with_name(f".{self.id}.link")
            try:
                os.link(final, link)
            except OSError as error:
                if error.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
                    raise
                shutil.copyfile(final, link)
            os.replace(link, final.with_name("train_rollouts.jsonl"))
        self.path = None
