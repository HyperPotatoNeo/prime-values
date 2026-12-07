from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import wandb
import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws
from transformers.tokenization_utils import PreTrainedTokenizer
from wandb.errors import CommError
from wandb.sdk.mailbox.mailbox_handle import ServerResponseError
from wandb_workspaces._graphql import execute_graphql

from prime_rl.configs.shared import WandbConfig, WandbWithExtrasConfig
from prime_rl.orchestrator.records import public_task_record
from prime_rl.utils.config import BaseConfig
from prime_rl.utils.logger import get_logger
from prime_rl.utils.monitor.base import Monitor, sample_items_for_logging

if TYPE_CHECKING:
    from prime_rl.orchestrator.types import Rollout


def _loggable_task(task) -> str:
    """A Table-safe JSON string of the task for sample logging. Image content parts are elided to
    a short placeholder — their base64 data bloats the table and breaks wandb Table's nested-type
    inference on the variable-length content list (a plain dict would otherwise crash on it)."""

    def elide(obj):
        if isinstance(obj, dict):
            if obj.get("type") == "image_url":
                return {"type": "image_url", "image_url": "<image>"}
            return {k: elide(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [elide(v) for v in obj]
        return obj

    return json.dumps(elide(public_task_record(task)))


def _run_target(run):
    return {"entity": run.entity, "project": run.project, "run_id": run.id, "base_url": run.settings.base_url}


def _validate_target(target, *, run_id, project, entity, mode):
    if (
        not isinstance(target, dict)
        or set(target) != {"entity", "project", "run_id", "base_url"}
        or any(not isinstance(target.get(key), str) or not target[key] for key in ("project", "run_id", "base_url"))
        or not isinstance(target.get("entity"), str)
        or (mode in ("online", "shared") and not target["entity"])
        or target["run_id"] != run_id
        or target["project"] != project
        or (entity is not None and target["entity"] != entity)
    ):
        raise ValueError("W&B confirmed target does not match the role stream")
    return target


class WandbMonitor(Monitor):
    """Logs to Weights and Biases."""

    def __init__(
        self,
        config: WandbConfig | WandbWithExtrasConfig | None,
        output_dir: Path | None = None,
        tokenizer: PreTrainedTokenizer | None = None,
        run_config: BaseConfig | None = None,
        keep_full_history: bool = True,
        train_env_names: list[str] = [],
        eval_env_names: list[str] = [],
        elastic: dict | None = None,
        resumed: bool = False,
    ):
        self.config = config
        # Allocation-owned execution only: the role's context and its persisted key→axis bindings.
        self._elastic = elastic
        self._bindings = None
        self._stream_state_path = None
        self._stream_state = None
        self.logger = get_logger()
        self.history: list[dict[str, Any]] = []
        self._keep_full_history = keep_full_history
        self.output_dir = output_dir

        rank = int(os.environ.get("RANK", os.environ.get("DP_RANK", "0")))
        self.enabled = self.config is not None
        self.is_master = rank == 0

        if not self.enabled or not self.is_master:
            if not self.is_master:
                self.logger.warning(f"Skipping {self.__class__.__name__} initialization from non-master rank ({rank})")
            return

        assert config is not None
        self._maybe_overwrite_wandb_command()

        # WANDB_MODE=disabled/offline takes precedence over shared mode — shared mode
        # requires a server connection and can't work offline.
        _wandb_mode = os.environ.get("WANDB_MODE")
        shared_mode = (
            elastic is None
            and os.environ.get("WANDB_SHARED_MODE") == "1"
            and _wandb_mode not in ("disabled", "offline")
        )
        if shared_mode:
            run_id = os.environ.get("WANDB_SHARED_RUN_ID")
            label = os.environ.get("WANDB_SHARED_LABEL")
            primary = label == "orchestrator"
            settings = wandb.Settings(
                mode="shared",
                x_label=label,
                x_primary=primary,
                x_update_finish_state=primary,
            )
            self.logger.info(f"Using shared W&B mode ({label=}, {primary=})")
            is_online = True
        else:
            run_id = None
            primary = False
            mode = os.environ.get("WANDB_MODE", "offline" if config.offline else "online")
            settings = wandb.Settings(mode=mode)
            is_online = mode == "online"
        group = config.group
        wandb_directory = output_dir
        upload_config = bool(run_config)
        upload_payload = None
        confirmed_target = None
        if elastic is not None:
            mode = {"dryrun": "offline", "run": "online"}.get(mode, mode)
            is_online = mode == "online"
            # One stable stream per role of the attempt: every generation reattaches to the
            # same ID. Stopping or parking this process must not publish a final run state, and a
            # reattachment must not overwrite the frozen requested config.
            if not isinstance(elastic.get("wandb_run_id"), str) or not elastic["wandb_run_id"]:
                raise ValueError("Elastic context lacks the role's wandb_run_id")
            run_id = elastic["wandb_run_id"]
            group = config.group or elastic["run_uid"]
            from prime_rl.utils.elastic_execution.metrics import _save_json

            state_dir = elastic.get("metric_state_dir")
            if state_dir is None:
                self.logger.warning("Elastic metric_state_dir is absent; provider continuity is attempt-local")
                state_dir = str(Path(elastic["canonical_dir"]) / "metrics" / elastic["role"])
            if not isinstance(state_dir, str) or not Path(state_dir).is_absolute():
                raise ValueError("Elastic metric_state_dir must be absolute")
            self._state_dir = Path(state_dir)
            self._state_dir.mkdir(parents=True, exist_ok=True)
            incarnation = elastic.get("incarnation")
            if not isinstance(incarnation, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", incarnation):
                raise ValueError("Elastic W&B requires a safe process incarnation")
            # The SDK creates debug-log links even with symlink=False. Keep its
            # mutable session tree outside scientific generation scratch.
            self._provider_dir = self._state_dir / "provider" / incarnation
            self._provider_dir.mkdir(parents=True, exist_ok=True)
            wandb_directory = self._provider_dir
            self._stream_state_path = self._state_dir / "wandb-stream.json"
            state_identity = {
                "schema_version": 1,
                "run_uid": elastic["run_uid"],
                "attempt_uid": elastic["attempt_uid"],
                "role": elastic["role"],
                "wandb_run_id": run_id,
                "project": config.project,
                "entity": config.entity,
                "mode": mode,
            }
            if self._stream_state_path.exists():
                self._stream_state = json.loads(self._stream_state_path.read_text())
                if any(self._stream_state.get(key) != value for key, value in state_identity.items()):
                    raise ValueError("W&B stream identity cannot change within an attempt state directory")
                if (
                    type(self._stream_state.get("config_uploaded")) is not bool
                    or self._stream_state.get("config_upload_state") not in ("NOT_REQUESTED", "ISSUED", "UPLOADED")
                    or self._stream_state["config_uploaded"]
                    != (self._stream_state["config_upload_state"] == "UPLOADED")
                ):
                    raise ValueError("Logical role W&B config-upload marker is invalid")
                if "confirmed_target" in self._stream_state:
                    confirmed_target = _validate_target(
                        self._stream_state["confirmed_target"],
                        run_id=run_id,
                        project=config.project,
                        entity=config.entity,
                        mode=mode,
                    )
                resumed = True
            else:
                self._stream_state = {
                    **state_identity,
                    "config_uploaded": False,
                    "config_upload_state": "NOT_REQUESTED",
                }
                _save_json(self._stream_state_path, self._stream_state)
            upload_config = (
                upload_config
                and not self._stream_state["config_uploaded"]
                and self._stream_state.get("config_upload_state") != "ISSUED"
            )
            requested = elastic.get("requested_run_config")
            if upload_config and (requested is not None or elastic["role"] == "trainer"):
                # The emitted trainer config carries its rung and selected mesh; upload this role's
                # section of the attempt's launch-time request instead, read only for this one-time
                # upload. Actual geometry is reported by the canonical metric scope.
                from prime_rl.utils.elastic_execution.storage import read_json

                try:
                    upload_payload = read_json(requested, max_bytes=4 << 20)[elastic["role"]]
                except (OSError, TypeError, ValueError, KeyError):
                    upload_payload = None
                if not isinstance(upload_payload, dict):
                    upload_config, upload_payload = False, None
                    self.logger.warning("Elastic role has no readable launch-time request; not uploading a config")
            if upload_config:
                # Reserve before SDK/network work. A lost init reply never permits
                # a later attempt to overwrite an uncertain first config upload.
                self._stream_state["config_upload_state"] = "ISSUED"
                _save_json(self._stream_state_path, self._stream_state)
            elif self._stream_state.get("config_upload_state") == "ISSUED":
                self.logger.warning("W&B initial config upload is uncertain; preserving the canonical requested config")
            self._mode = mode
            settings = wandb.Settings(
                mode=mode,
                x_update_finish_state=False,
                symlink=False,
                init_timeout=90,
                x_service_wait=30,
                finish_timeout=30,
                finish_timeout_raises=True,
                **({"base_url": confirmed_target["base_url"]} if confirmed_target else {}),
            )

        if upload_config and upload_payload is None:
            upload_payload = run_config.model_dump()
        retryable_errors = (CommError, ServerResponseError) if shared_mode else (CommError,)

        def init_wandb(max_retries: int):
            for attempt in range(max_retries):
                try:
                    return wandb.init(
                        id=run_id,
                        resume="must"
                        if confirmed_target and mode in ("online", "shared")
                        else "allow"
                        if run_id
                        else None,
                        project=confirmed_target["project"] if confirmed_target else config.project,
                        entity=confirmed_target["entity"] if confirmed_target else config.entity,
                        name=config.name,
                        group=group,
                        tags=config.tags,
                        dir=wandb_directory,
                        config=upload_payload if upload_config else None,
                        settings=settings,
                    )
                except retryable_errors as e:
                    if attempt + 1 == max_retries:
                        raise
                    if shared_mode and not primary:
                        msg = (
                            f"Shared W&B run not yet created by primary - retrying in 10s ({attempt + 1}/{max_retries})"
                        )
                    else:
                        msg = f"Transient W&B init error ({e}) - retrying in 10s ({attempt + 1}/{max_retries})"
                    self.logger.info(msg)
                    # A failed wandb.init leaves the run_id registered in the local
                    # wandb-core StreamMux, causing the next attempt to fail with
                    # "run ID ... is in use". Tear down the service so the retry
                    # starts from a clean state.
                    wandb.teardown()
                    time.sleep(10)

        # Non-primary processes in shared mode wait for the primary to create the run.
        # Everyone else still retries to absorb transient W&B server errors (e.g. 404 on upsertBucket).
        max_retries = 1 if elastic is not None else 30 if shared_mode and not primary else 5
        self.wandb = init_wandb(max_retries)
        if elastic is not None:
            actual_target = _validate_target(
                _run_target(self.wandb),
                run_id=run_id,
                project=config.project,
                entity=config.entity,
                mode=mode,
            )
            if confirmed_target is not None and actual_target != confirmed_target:
                raise ValueError("W&B SDK reattached to a different confirmed target")
            self._stream_state["confirmed_target"] = actual_target
            if upload_config:
                self._stream_state.update(config_uploaded=True, config_upload_state="UPLOADED")
            _save_json(self._stream_state_path, self._stream_state)

        if elastic is None:
            wandb.define_metric("*", step_metric="step")
        else:
            # Each key is bound to its own event axis at first emission (see log_event); the
            # legacy wildcard would claim every axis for "step".
            from prime_rl.utils.elastic_execution.metrics import AxisBindings

            self._bindings = AxisBindings(self._state_dir / "provider-axes.json")
            self._defined: set[str] = set()
            # A failed candidate generation may already have published rows here. The canonical
            # reader's commit filter decides what counts; this stream only mirrors it.
            self.wandb.summary["elastic_provider_rows"] = "uncertain; canonical reader is authoritative"

        # Provision the curated "overview" saved view once per project (the run's primary process
        # in shared mode, else the single master). Best-effort: a workspaces/API failure must never
        # take down training.
        provision = elastic is None or (elastic["role"] == "orchestrator" and not resumed)
        if is_online and provision and (primary if shared_mode else True):
            try:
                url = ensure_overview_view(
                    self.wandb.entity,
                    self.wandb.project,
                    train_envs=train_env_names,
                    eval_envs=eval_env_names,
                )
                if url:
                    self.logger.info(f"Created W&B overview view - {url}")
            except Exception as e:
                self.logger.warning(f"Failed to create W&B overview view - {e}")

        # Optionally, initialize sample logging attributes
        if config is not None and isinstance(config, WandbWithExtrasConfig) and config.log_extras:
            if config.log_extras.samples:
                self.last_log_samples_step = -1
                self.samples_cols = ["step", "env_name", "task", "task_idx", "messages", "input_ids", "reward"]
                self.samples_table = wandb.Table(
                    columns=self.samples_cols,
                    log_mode="INCREMENTAL",
                )
                self.tokenizer = tokenizer
                self.eval_samples_cols = ["step", "env", "task", "task_idx", "completion", "reward"]
                self.eval_samples_table = wandb.Table(
                    columns=self.eval_samples_cols,
                    log_mode="INCREMENTAL",
                )

    def _maybe_overwrite_wandb_command(self) -> None:
        """Overwrites sys.argv with the start command if it is set in the environment variables."""
        wandb_args = os.environ.get("WANDB_ARGS", None)
        if wandb_args:
            self.logger.debug(f"Found WANDB_ARGS in environment variables {wandb_args}")
            sys.argv = json.loads(wandb_args)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if self._keep_full_history:
            self.history.append(metrics)
        else:
            self.history = [metrics]
        if not self.is_master:
            return
        if not self.enabled:
            return
        if self._elastic is not None:
            self._publish(metrics, axis=self._elastic["metric_axis"], step=step)
            return
        wandb.log({**metrics, "step": step})

    def log_event(self, metrics: dict[str, Any], *, axis: str, step: int | float) -> None:
        """Allocation-owned execution only: publish metrics against an explicit event axis."""
        if self._elastic is None or not self.is_master or not self.enabled:
            return
        self._publish(metrics, axis=axis, step=step)

    def bind_metrics(self, keys, *, axis: str) -> None:
        """Reserve declared producer keys before any competing axis can emit."""
        if self._elastic is None or not self.is_master or not self.enabled:
            return
        for key in keys:
            self._bindings.bind(key, axis)
        self._bindings.save()

    def _publish(self, metrics: dict[str, Any], *, axis: str, step: int | float) -> None:
        # The role's primary axis keeps the "step" alias used by the overview panels; periodic
        # wall-clock samples keep W&B's "_timestamp"; any other axis is logged under its own name,
        # reserved among the metric names so a metric of that name is renamed, never overwritten.
        custom = axis not in (self._elastic["metric_axis"], "wall_time")
        step_key = (
            "step" if axis == self._elastic["metric_axis"] else self._bindings.field(axis) if custom else "_timestamp"
        )
        payload = {}
        for key, value in metrics.items():
            if key == step_key and not custom:
                continue
            if key == "step":  # the overview alias travels with rows of other axes; it is never rebound
                payload[key] = value
                continue
            name = self._bindings.bind(key, axis)
            if name not in self._defined:
                if name != key:
                    self.logger.warning(f"W&B metric {key!r} on axis {axis!r} is published as {name!r}")
                # step_sync=False: the axis value is always logged explicitly with the metric.
                wandb.define_metric(name, step_metric=step_key, step_sync=False)
                self._defined.add(name)
            payload[name] = value
        self._bindings.save()
        wandb.log({**payload, step_key: step})

    supports_terminal_close = True

    def close(self, terminal: bool = False, outcome: str | None = None) -> None:
        """Allocation-owned execution only; otherwise the run finishes at process exit as before.

        A stop or park uploads this session without publishing a final state. Only the stable
        owner's terminal close publishes the role stream's truthful outcome.
        """
        if self._elastic is None or not self.is_master or not self.enabled:
            return
        self.wandb.finish()
        if terminal:
            from prime_rl.utils.elastic_execution.metrics import provider_call_expired, provider_timeout_path

            if provider_call_expired() or any(
                provider_timeout_path(self._elastic, type(self).__name__, phase).exists() for phase in ("init", "close")
            ):
                return  # A late daemon completion cannot publish a successful terminal state.
            target = self._stream_state["confirmed_target"]
            finalize_stream(
                target["run_id"],
                project=target["project"],
                entity=target["entity"],
                base_url=target["base_url"],
                outcome=outcome,
                mode=self._mode,
                directory=self._state_dir / "finalization",
            )

    def log_samples(self, rollouts: list[Rollout], step: int) -> None:
        """Logs rollouts to W&B table."""
        if not self.is_master:
            return
        if (
            not self.config
            or not isinstance(self.config, WandbWithExtrasConfig)
            or not self.config.log_extras
            or not self.config.log_extras.samples
            or step % self.config.log_extras.interval != 0
        ):
            # Do not log samples if not enabled or not log interval step
            return

        rollouts = sample_items_for_logging(
            rollouts,
            self.config.log_extras.sample_ratio,
        )
        if not rollouts:
            return

        assert self.tokenizer is not None, "Tokenizer is required for sample logging"
        assert self.last_log_samples_step <= step, "Step must be greater than last logged step"
        assert self.logger is not None, "Logger is required for sample logging"

        self.logger.info(f"Logging {len(rollouts)} samples to W&B table at step {step}")
        start_time = time.perf_counter()

        for rollout in rollouts:
            trace = rollout
            for branch in trace.branches:
                token_ids = branch.token_ids
                if not token_ids:
                    continue
                sample = {
                    "step": step,
                    "env_name": rollout.env_name,
                    "task": _loggable_task(trace.task),
                    "task_idx": trace.task.data.idx,
                    "messages": self.tokenizer.decode(token_ids),
                    "input_ids": str(token_ids),
                    "reward": trace.reward,
                }
                assert list(sample.keys()) == self.samples_cols, (
                    "Order of columns in the table must be the same as order of the keys here"
                )
                self.samples_table.add_data(*sample.values())

        wandb.log({"samples": self.samples_table, "step": step})
        self.last_log_samples_step = step
        self.logger.debug(f"Logged samples at step {step} to W&B table in {time.perf_counter() - start_time:.2f}s")

    def log_eval_samples(self, rollouts: list[Rollout], env_name: str, step: int) -> None:
        """Logs eval rollouts to a separate W&B table."""
        if not self.is_master:
            return
        if (
            not self.config
            or not isinstance(self.config, WandbWithExtrasConfig)
            or not self.config.log_extras
            or not self.config.log_extras.samples
        ):
            return

        for rollout in rollouts:
            trace = rollout
            for branch in trace.branches:
                # Eval runs the openai client (no token ids), so show the assistant message
                # content rather than decoded tokens.
                completion = "".join(m.content or "" for m in branch.messages if m.role == "assistant")
                if not completion:
                    continue
                sample = {
                    "step": step,
                    "env": env_name,
                    "task": _loggable_task(trace.task),
                    "task_idx": trace.task.data.idx,
                    "completion": completion,
                    "reward": trace.reward,
                }
                self.eval_samples_table.add_data(*sample.values())

        wandb.log({"eval/samples": self.eval_samples_table, "step": step})

    def log_distributions(self, distributions: dict[str, list[float]], step: int) -> None:
        """Log distributions (no-op for W&B)."""
        pass

    def save_final_summary(self, filename: str = "final_summary.json") -> None:
        """Save final summary to W&B table."""
        if not self.is_master or not self.enabled:
            return

        self.logger.info("Saving final summary to file")
        assert self.output_dir is not None, "Output directory is required for saving final summary"
        dir_path = self.output_dir / f"run-{self.wandb.id}"
        dir_path.mkdir(parents=True, exist_ok=True)
        with open(dir_path / filename, "w") as f:
            json.dump(wandb.summary._as_dict(), f)


def finalize_stream(
    run_id: str,
    *,
    project,
    entity,
    outcome: str,
    mode: str = "online",
    directory=None,
    init_timeout: float = 60,
    base_url: str | None = None,
) -> bool:
    """Publish one role stream's final state after every writer of it is gone (stable owner only).

    Best effort: bounds its own startup wait and returns False instead of raising, so it cannot
    hold cleanup. W&B has no cancelled state; the truthful outcome is also written to the summary,
    and only "finished" exits successfully.
    """
    if outcome not in ("finished", "failed", "cancelled"):
        raise ValueError(f"Unknown terminal outcome: {outcome!r}")
    if type(init_timeout) not in (int, float) or not math.isfinite(init_timeout) or init_timeout <= 0:
        raise ValueError("Provider init timeout must be finite and positive")
    from prime_rl.utils.elastic_execution.metrics import provider_call_expired

    try:
        if provider_call_expired():
            return False
        if mode in ("online", "shared"):
            target = _validate_target(
                {"run_id": run_id, "project": project, "entity": entity, "base_url": base_url},
                run_id=run_id,
                project=project,
                entity=entity,
                mode=mode,
            )
        if directory is not None:
            Path(directory).mkdir(parents=True, exist_ok=True)
        settings = wandb.Settings(
            mode=mode,
            x_update_finish_state=True,
            init_timeout=init_timeout,
            finish_timeout=init_timeout,
            finish_timeout_raises=True,
            symlink=False,
            **({"base_url": base_url} if base_url is not None else {}),
        )
        run = wandb.init(
            id=run_id,
            resume="must" if mode in ("online", "shared") else "allow",
            project=project,
            entity=entity,
            dir=directory,
            settings=settings,
        )
        if mode in ("online", "shared") and _run_target(run) != target:
            raise ValueError("W&B finalizer did not attach to the confirmed target")
        if provider_call_expired():
            return False
        run.summary["elastic_outcome"] = outcome
        run.finish(exit_code=0 if outcome == "finished" else 1)
        return not provider_call_expired()
    except Exception as error:
        get_logger().warning(f"Could not publish the final state of W&B stream {run_id}: {error!r}")
        return False


# --- curated "overview" saved view -------------------------------------------------------------
# prime-rl logs many metrics; the default workspace auto-generates a panel per key, which buries the
# few that matter. These build a named saved view grouping the important metrics into sections, so a
# new project gets a usable overview without hand-picking panels. Panels are untitled — each shows
# its raw metric name.

OVERVIEW_NAME = "overview"

# Per-rollout metrics (under "<scope>/all/") shown for BOTH train and eval. Only the reward metric
# differs — train uses "reward/mean", eval uses "avg@k" — and each section builder prepends its own.
COMMON_METRICS = [
    "has_error/mean",
    "is_truncated/mean",
    "num_total_tokens/mean",
    "num_turns/mean",
    "num_branches/mean",
]

STABILITY_METRICS = ["optim/grad_norm", "entropy/all/mean", "mismatch_kl/all/mean", "kl_ent_ratio/mean"]

PERFORMANCE_METRICS = [
    "perf/mfu",
    "time/step",
    "time/wait_for_batch",
    "time/wait_for_policy",
    "inference/agg/throughput",
    "inference/agg/running_requests",
    "inference/agg/waiting_requests",
    "inference/agg/kv_cache_usage_mean",
    "inference/agg/prefix_cache_hit_rate",
]

# Dense grid: more, smaller panels per row and enough rows that sections don't paginate.
COLUMNS = 4
ROWS = 6


def line_panels(metrics: Sequence[str], regexes: Sequence[str]) -> list[wr.LinePlot]:
    # inference/* is logged against wall time (step_metric="_timestamp") → "WallTime" (== W&B's
    # "_timestamp"); everything else on "step" (prime-rl's logged training step, not internal "Step").
    # x is set per-panel because LinePlot defaults it to "Step", which overrides the workspace x_axis.
    return [wr.LinePlot(x="WallTime" if m.startswith("inference/") else "step", y=[m]) for m in metrics] + [
        wr.LinePlot(x="step", metric_regex=r) for r in regexes
    ]


def section(name: str, metrics: Sequence[str] = (), regexes: Sequence[str] = ()) -> ws.Section:
    return ws.Section(
        name=name,
        is_open=True,
        panels=line_panels(metrics, regexes),
        layout_settings=ws.SectionLayoutSettings(columns=COLUMNS, rows=ROWS),
    )


def train_section(name: str, scope: str) -> ws.Section:
    return section(name, metrics=[f"{scope}/all/reward/mean"] + [f"{scope}/all/{m}" for m in COMMON_METRICS])


def eval_section(name: str, env_pattern: str) -> ws.Section:
    # Same metrics as train, but eval's reward is "avg@k" (dynamic k → regex). Everything is a regex so
    # one section can also serve any env (env_pattern=".*"). Only the "all" subset, like train.
    return section(
        name,
        regexes=[f"eval/{env_pattern}/all/avg@.*"] + [f"eval/{env_pattern}/all/{m}" for m in COMMON_METRICS],
    )


def build_sections(train_envs: Sequence[str] = (), eval_envs: Sequence[str] = ()) -> list[ws.Section]:
    # With one env the aggregate == that env, so show only its section. With several, put the
    # cross-env aggregate on top followed by a section per env.
    if len(train_envs) == 1:
        sections = [train_section(f"train/{train_envs[0]}", f"train/{train_envs[0]}")]
    elif len(train_envs) > 1:
        sections = [train_section("train/agg", "train/agg")]
        sections += [train_section(f"train/{env}", f"train/{env}") for env in train_envs]
    else:
        # Env names unknown (e.g. SFT): fall back to the aggregate.
        sections = [train_section("train", "train/agg")]
    if eval_envs:
        sections += [eval_section(f"eval/{env}", re.escape(env)) for env in eval_envs]
    else:
        # Env names unknown (e.g. SFT): one regex section matching any eval env.
        sections.append(eval_section("eval", ".*"))
    sections.append(section("stability", metrics=STABILITY_METRICS))
    sections.append(section("performance", metrics=PERFORMANCE_METRICS))
    return sections


def list_views(entity: str, project: str) -> list[tuple[str, str]]:
    """``(display_name, internal_name)`` for every saved view in the project."""
    # Use the same transport adapter as Workspace.from_url/save: W&B 0.28 removed
    # wandb_gql and Api.client in favor of the SDK service transport.
    query = """
        query Views($entity: String!, $project: String!) {
          project(name: $project, entityName: $entity) {
            allViews(viewType: "project-view") { edges { node { name displayName } } }
          }
        }
        """
    res = execute_graphql(wandb.Api(), query, {"entity": entity, "project": project})
    edges = ((res.get("project") or {}).get("allViews") or {}).get("edges") or []
    return [(e["node"]["displayName"], e["node"]["name"]) for e in edges if e.get("node")]


def env_signature(train_envs: Sequence[str], eval_envs: Sequence[str]) -> tuple:
    return (tuple(sorted(train_envs)), tuple(sorted(eval_envs)))


def view_env_signature(sections: Sequence[ws.Section]) -> tuple:
    """Reconstruct the ``(train, eval)`` env set a view was built for from its section names."""
    train = sorted(s.name[len("train/") :] for s in sections if s.name.startswith("train/") and s.name != "train/agg")
    evals = sorted(s.name[len("eval/") :] for s in sections if s.name.startswith("eval/"))
    return (tuple(train), tuple(evals))


def next_overview_name(base: str, existing: Sequence[str]) -> str:
    if base not in existing:
        return base
    prefix = f"{base}-v"
    versions = [1] + [int(n[len(prefix) :]) for n in existing if n.startswith(prefix) and n[len(prefix) :].isdigit()]
    return f"{base}-v{max(versions) + 1}"


def ensure_overview_view(
    entity: str,
    project: str,
    name: str = OVERVIEW_NAME,
    train_envs: Sequence[str] = (),
    eval_envs: Sequence[str] = (),
) -> str | None:
    """Ensure an overview saved view exists for this run's env set. Reuses an existing overview built
    for the same envs; when the env set is new, creates a fresh versioned view (``overview`` →
    ``overview-v2`` → …). Returns the URL of a newly created view, else None."""
    target = env_signature(train_envs, eval_envs)
    overviews = [(dn, iname) for dn, iname in list_views(entity, project) if dn == name or dn.startswith(f"{name}-v")]
    for _, internal_name in overviews:
        slug = internal_name.removeprefix("nw-").removesuffix("-v")
        try:
            existing = ws.Workspace.from_url(f"https://wandb.ai/{entity}/{project}?nw={slug}")
            matches = view_env_signature(existing.sections) == target
        except Exception as e:
            # A single unreadable view must not abort reuse detection / versioning for the rest.
            get_logger().warning(f"Could not inspect overview view {internal_name} - {e}")
            continue
        if matches:
            return None
    workspace = ws.Workspace(
        entity=entity,
        project=project,
        name=next_overview_name(name, [dn for dn, _ in overviews]),
        sections=build_sections(train_envs, eval_envs),
        auto_generate_panels=False,
        settings=ws.WorkspaceSettings(x_axis="step"),
    )
    workspace.save()
    return workspace.url
