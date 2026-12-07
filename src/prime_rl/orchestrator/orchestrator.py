"""Async-pipelined RL orchestrator.

``Orchestrator`` owns the shared state (policy, progress, ckpt, monitor)
and drives the pipeline. Components are single-purpose:

- ``RolloutDispatcher`` schedules rollouts; emits ``Rollout`` (train/eval
  discriminated by ``kind``) on its queue.
- ``TrainSink`` ingests train rollouts (tokenize → advantages → filters)
  and returns a ``TrainBatch`` when the threshold is met.
- ``EvalSink`` ingests eval rollouts and returns an ``EvalBatch`` (the full
  returned cohort) on epoch completion.
- ``TrainRollouts`` / ``EvalRollouts`` carry the rollouts and build the per-step W&B metrics
  (``batch.rollouts.metrics`` / ``.effective.metrics``).
- ``WeightWatcher`` advances ``Policy`` and notifies observers.
- ``PeriodicLogger`` polls the components on a shared interval for the
  ``_timestamp``-axis pipeline log.

Components don't reference the orchestrator. The orchestrator wires them
in ``setup()`` and drives them from ``main_loop()``.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tomli_w

if TYPE_CHECKING:
    from renderers.base import Renderer
    from transformers.tokenization_utils import PreTrainedTokenizer

    from prime_rl.duel.credit_audit import DuelCreditAudit
    from prime_rl.orchestrator.ckpt import CheckpointManager
    from prime_rl.transport.base import TrainingBatchSender
    from prime_rl.utils.client import InferencePool
    from prime_rl.utils.monitor.base import Monitor
import prime_rl._compat  # noqa: F401 — patch ring_flash_attn compat before transitive imports
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.ckpt import setup_ckpt_manager
from prime_rl.orchestrator.dispatcher import DispatcherMetrics, DispatcherMode, RolloutDispatcher
from prime_rl.orchestrator.envs import EvalEnvs, TrainEnvs
from prime_rl.orchestrator.eval_sink import EvalSink
from prime_rl.orchestrator.eval_source import EvalSource
from prime_rl.orchestrator.filters import setup_filters
from prime_rl.orchestrator.inference_metrics import InferenceMetricsCollector
from prime_rl.orchestrator.observations import ObservationWindow
from prime_rl.orchestrator.patches import (
    monkey_patch_chat_completion_logprobs,
    monkey_patch_oai_iterable_types,
)
from prime_rl.orchestrator.periodic_logger import PeriodicLogger
from prime_rl.orchestrator.records import public_rollout_record
from prime_rl.orchestrator.train_sink import PendingReplay, TrainSink, replay_keys
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import (
    EvalBatch,
    Policy,
    Progress,
    Rollout,
    TrainBatch,
)
from prime_rl.orchestrator.utils import (
    get_weight_dir,
    intercept_vf_logging,
    save_rollouts,
    set_default_executor,
    setup_policy_inference_pool,
    trim_process_memory,
)
from prime_rl.orchestrator.watcher import WeightWatcher
from prime_rl.trainer.model import setup_tokenizer
from prime_rl.transport import TrainingBatch, setup_training_batch_sender
from prime_rl.utils.async_utils import EventLoopLagMonitor, EventLoopLagStats, safe_cancel
from prime_rl.utils.client import init_nccl_broadcast
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl.utils.logger import format_time, get_logger, setup_logger
from prime_rl.utils.monitor import setup_monitor
from prime_rl.utils.pathing import (
    get_log_dir,
    get_rollout_dir,
    get_step_path,
    resolve_orchestrator_latest,
)
from prime_rl.utils.process import prepare_rollout_file_limit
from prime_rl.utils.utils import clean_exit
from prime_rl.value.client import ValueEvaluatorClient
from prime_rl.value.transport import ValueRolloutPublisher

monkey_patch_oai_iterable_types()
monkey_patch_chat_completion_logprobs()


# Wall-clock budget for post-training cleanup; force-exit nonzero if graceful
# shutdown wedges (env-server ZMQ recv, vLLM admin aclose, etc).
SHUTDOWN_TIMEOUT_S = 300

# Abort after this many consecutive train batches drop all rollouts to
# post-batch filters — usually a misconfigured filter or homogeneous-reward
# dataset; fail loudly instead of spinning
MAX_CONSECUTIVE_EMPTY_BATCHES = 10

# Maximum batches the orchestrator may run ahead of the trainer. The
# dispatcher is paused via ``update_dispatch_gate`` once this is exceeded;
# resumed when the watcher advances ``policy.version``.
TARGET_LAG = 1


def _scalar_summary(prefix: str, values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": variance**0.5,
        f"{prefix}_min": min(values),
        f"{prefix}_max": max(values),
    }


class Orchestrator:
    replay: PendingReplay | None = None
    execution_context: dict | None = None
    execution_next_control_poll: float = 0.0

    # Set in ``__init__``
    config: OrchestratorConfig
    progress: Progress
    policy: Policy
    stopped: asyncio.Event
    draining: bool
    last_batch_at: float | None
    consecutive_empty_batches: int
    eval_triggered_at: dict[tuple[str, int], float]
    ckpt_manager: CheckpointManager | None = None
    component_tasks: list[asyncio.Task]

    # Always set by ``setup()``
    tokenizer: PreTrainedTokenizer
    policy_inference: InferencePool
    monitor: Monitor
    sender: TrainingBatchSender
    credit_audit: DuelCreditAudit | None = None
    train_envs: TrainEnvs
    train_source: TrainSource
    train_sink: TrainSink
    dispatcher: RolloutDispatcher
    watcher: WeightWatcher
    lag_monitor: EventLoopLagMonitor
    periodic_logger: PeriodicLogger | None = None

    # Set by ``setup()`` only when relevant config is present
    renderer: Renderer | None
    mm_token_type_ids_mapping: dict[int, int] | None
    heart: Heartbeat | None
    inference_metrics: InferenceMetricsCollector | None = None
    eval_envs: EvalEnvs | None
    eval_sink: EvalSink | None
    eval_source: EvalSource | None
    lora_name: str | None
    resume_step: int | None
    lag_task: asyncio.Task | None
    value_evaluator: ValueEvaluatorClient | None
    value_publisher: ValueRolloutPublisher | None

    def __init__(self, config: OrchestratorConfig) -> None:
        self.config = config
        self.execution_context = None
        if "PRIME_ELASTIC_CONTEXT" in os.environ:
            from prime_rl.utils.elastic_execution.context import load_context

            self.execution_context = load_context(expected_role="orchestrator")
        self.execution_last_ack = None
        self.execution_last_ack_at = 0.0
        self.execution_last_command = None
        self.execution_last_action = None
        self.execution_last_cut = None
        self.execution_finalize_requested = False
        self.execution_stop_requested = False
        self.execution_shipped_step = self.execution_context["restored_step"] if self.execution_context else 0
        setup_logger(config.log.level, json_logging=config.log.json_logging)
        # Route the in-process v1 library logging through our handler. The
        # env server runs in a child process, so its logging is separate.
        intercept_vf_logging(logger="verifiers.v1", level="WARN")
        algorithms = sorted({env.algo.type for env in config.train.env if env.algo is not None})
        get_logger().info(f"Rollout process open-file soft limit is {prepare_rollout_file_limit()}")
        get_logger().info(f"Starting orchestrator (algorithm: {', '.join(algorithms)})")

        if config.bench:
            get_logger().warning(f"Running in benchmark mode (max_steps={config.max_steps})")

        self.progress = Progress()
        self.ckpt_manager = setup_ckpt_manager(config.output_dir, config.ckpt)
        self.policy = Policy(version=0, model_name="")
        self.stopped = asyncio.Event()
        # True after the final train step ships — pipeline winds down without
        # scheduling new train rollouts
        self.draining = False
        # Previous ``TrainBatch`` arrival timestamp; reset every ship so
        # ``step_time`` in the success log is real sink-to-sink cycle time
        self.last_batch_at = None
        self.observation_window = ObservationWindow()
        # Trigger timestamps so eval success logs can report epoch duration
        self.eval_triggered_at = {}
        self.consecutive_empty_batches = 0
        self.gate_closed_at = None
        self.wait_for_policy_time = 0.0
        self.component_tasks = []

        # Runtime resources are initialized eagerly so partial setup can use
        # the same teardown path as a running orchestrator.
        self.policy_inference = None
        self.monitor = None
        self.sender = None
        self.train_envs = None
        self.train_source = None
        self.train_sink = None
        self.dispatcher = None
        self.watcher = None
        self.lag_monitor = None
        self.periodic_logger = None
        self.renderer = None
        self.mm_token_type_ids_mapping = None
        self.heart = None
        self.inference_metrics = None
        self.eval_envs = None
        self.eval_sink = None
        self.eval_source = None
        self.lora_name = None
        self.resume_step = None
        self.lag_task = None
        self.value_evaluator = None
        self.value_publisher = None
        self.last_warmup_value_version: int | None = None

    # ── lifecycle ──────────────────────────────────────────────────────────

    def publish_discovery(self) -> None:
        config = self.config
        # Publish the complete discovery handoff in one rename. A shared trainer
        # must bind the same checkpoint attempt as the orchestrator whose batches it consumes.
        config_dir = config.output_dir / "control"
        from prime_rl.utils.pathing import (
            get_ckpt_dir,
            has_adapter_checkpoint_layout,
            write_shared_checkpoint_file,
        )

        shared_history = self.execution_context is None and has_adapter_checkpoint_layout(
            get_ckpt_dir(config.output_dir)
        )
        shared = config.ckpt is not None and (
            config.ckpt.shared_adapter if config.ckpt.shared_adapter is not None else shared_history
        )

        def discovery(step):
            from prime_rl.orchestrator.grading import bind_fixed_grading

            bind_fixed_grading(config, step)
            record = config.model_dump(exclude_none=True, mode="json")
            if record.get("ckpt") is not None:
                record["ckpt"].pop("shared_adapter", None)
                if shared and self.ckpt_manager is not None and self.execution_context is None:
                    record["ckpt"]["attempt_id"] = self.ckpt_manager.attempt_id
            return tomli_w.dumps(record).encode()

        if shared_history and not shared:
            raise ValueError(
                "This directory belongs to a shared adapter. Use its checkpoint protocol or a fresh run directory."
            )
        if self.ckpt_manager is not None and self.execution_context is None and shared:
            self.resume_step = self.ckpt_manager.register_attempt(discovery, max_steps=config.max_steps)
        else:
            if self.execution_context is None and self.ckpt_manager is not None:
                from prime_rl.trainer.rl.fixed_checkpoint import validate_standalone_resume_target

                selector = config.ckpt.resume_step
                self.resume_step = (
                    resolve_orchestrator_latest(self.ckpt_manager.ckpt_dir) if selector == -1 else selector
                )
                validate_standalone_resume_target(config, self.resume_step)
            contents = discovery(self.resume_step if self.execution_context is None and self.ckpt_manager else None)
            config_dir.mkdir(parents=True, exist_ok=True)
            if self.execution_context is None:
                (config_dir / "config_validation_error.txt").unlink(missing_ok=True)
                if self.ckpt_manager is not None:
                    # Scope validation errors to this producer even when its settings are unchanged.
                    contents = f"# Orchestrator attempt {self.ckpt_manager.attempt_id}\n".encode() + contents
            write_shared_checkpoint_file(config_dir / "orch.toml", contents)

    async def setup(self) -> None:
        """Install envs, load models/pools, resume from checkpoint, and
        construct the pipeline components."""
        config = self.config
        set_default_executor()

        self.publish_discovery()

        get_logger().info(f"Initializing tokenizer ({config.tokenizer})")
        self.tokenizer = setup_tokenizer(config.tokenizer)

        # The one model prime-rl hosts: the live policy. Frozen model
        # references are external endpoints — each env's Algorithm builds its
        # own pools in ``setup()`` below.
        get_logger().info(
            f"Initializing policy inference pool (base_url={', '.join(config.model.client.base_url)}, "
            f"model={config.model.name})"
        )
        self.renderer, self.policy_inference = await setup_policy_inference_pool(
            config=config, tokenizer=self.tokenizer
        )
        self.mm_token_type_ids_mapping = (
            getattr(self.renderer, "mm_token_type_id_map", None) if self.renderer is not None else None
        )
        if self.mm_token_type_ids_mapping == {}:
            self.mm_token_type_ids_mapping = None

        get_logger().info(f"Initializing monitor (wandb={config.wandb}, prime_monitor={config.prime_monitor})")
        self.monitor = setup_monitor(
            wandb_config=config.wandb,
            prime_config=config.prime_monitor,
            output_dir=config.output_dir,
            tokenizer=self.tokenizer,
            run_config=config,
            keep_full_history=config.bench,
            train_env_names=[env.resolved_name for env in config.train.env],
            eval_env_names=[env.resolved_name for env in config.eval.env] if config.eval is not None else [],
        )

        if config.heartbeat is not None:
            self.heart = Heartbeat(config.heartbeat.url)

        # Filters apply to train rollouts only
        pre_filters = setup_filters(config.pre_batch_filters, vocab_size=self.tokenizer.vocab_size, kind="pre-batch")
        post_filters = setup_filters(config.post_batch_filters, vocab_size=self.tokenizer.vocab_size, kind="post-batch")

        if config.value_function is not None:
            self.value_evaluator = ValueEvaluatorClient(config.value_function.evaluator)
            self.value_publisher = ValueRolloutPublisher(config.value_function.transport)

        get_logger().info("Loading training environments")
        self.train_envs = TrainEnvs(
            config.train.env,
            policy_pool=self.policy_inference,
            renderer_config=config.renderer,
            value_evaluator=self.value_evaluator,
            value_config=config.value_function,
            policy_seq_len=config.seq_len,
        )
        get_logger().debug(
            f"Loaded {len(self.train_envs)} training environment(s) ({', '.join(self.train_envs.names)})"
        )
        await self.train_envs.start(
            log_dir=get_log_dir(config.output_dir.parent) / "envs" / "train",
            log_level=config.log.vf_level,
            json_logging=config.log.json_logging,
        )
        self.train_envs.validate_group_value_context(config.value_function)
        get_logger().success("Train environment(s) ready")

        if self.value_evaluator is not None and self.value_publisher is not None:
            get_logger().info("Connecting to value evaluator")
            await self.value_evaluator.wait_for_ready()
            await self.value_publisher.start()
            get_logger().success("Value evaluator ready")

        if config.eval is not None:
            get_logger().info("Loading eval environment(s)")
            self.eval_envs = EvalEnvs(config.eval.env)
            get_logger().debug(f"Loaded {len(self.eval_envs)} eval environment(s) ({', '.join(self.eval_envs.names)})")
            await self.eval_envs.start(
                log_dir=get_log_dir(config.output_dir.parent) / "envs" / "eval",
                log_level=config.log.vf_level,
                json_logging=config.log.json_logging,
            )
            get_logger().success("Eval environment(s) ready")

        execution_resume = (
            self.execution_context is not None
            and self.execution_context.get("resume_orchestrator_checkpoint") is not None
        )
        if execution_resume:
            self.resume_step = self.execution_context["restored_step"]
        elif self.execution_context is not None and config.ckpt is not None and self.ckpt_manager is not None:
            if config.ckpt.resume_step == -1:
                self.resume_step = resolve_orchestrator_latest(self.ckpt_manager.ckpt_dir)
            else:
                self.resume_step = config.ckpt.resume_step

        # Resume below may bump ``policy.version`` and the LoRA model name
        self.policy.model_name = self.policy_inference.model_name

        get_logger().info("Waiting for policy inference pool to be ready")
        await self.policy_inference.wait_for_ready(config.model.name)
        get_logger().success("Policy inference pool ready")
        # Build + ready pools for each env's frozen sampling source and the
        # algorithm's frozen reference model
        await asyncio.gather(
            *(env.sampler.setup() for env in self.train_envs),
            *(env.algorithm.setup() for env in self.train_envs),
        )

        if self.execution_context is not None and config.collect_inference_metrics:
            # Allocation-owned execution: poll the committed serving membership at every sample and
            # record through the monitor's canonical sink, with or without a W&B provider.
            self.inference_metrics = InferenceMetricsCollector(
                self.policy_inference.admin_clients,
                membership=self.policy_inference,
                sink=lambda metrics, observed_at: self.monitor.log_event(metrics, axis="wall_time", step=observed_at),
            )
            await self.inference_metrics.start()
        elif config.wandb is not None and config.collect_inference_metrics:
            self.inference_metrics = InferenceMetricsCollector(
                self.policy_inference.admin_clients,
                roles=config.inference_metrics_roles,
            )
            await self.inference_metrics.start()

        get_logger().info(f"Initializing weight broadcast ({config.weight_broadcast})")
        if config.weight_broadcast.type == "nccl":
            await init_nccl_broadcast(
                self.policy_inference.admin_clients,
                config.weight_broadcast.host,
                config.weight_broadcast.port,
                config.weight_broadcast.timeout,
                inference_world_size=config.weight_broadcast.inference_world_size,
                quantize_in_weight_transfer=config.weight_broadcast.quantize_in_weight_transfer,
                endpoint_tp=config.weight_broadcast.endpoint_tp,
            )

        get_logger().info(f"Initializing training batch sender ({config.rollout_transport})")
        self.sender = setup_training_batch_sender(config.output_dir, config.rollout_transport)

        self.lora_name = config.model.lora.name if config.model.lora else None
        if self.execution_context is not None:
            self.policy_inference.lora_name = self.lora_name

        if self.resume_step is not None and (self.ckpt_manager is not None or execution_resume):
            algorithm_states = (
                self._load_execution_resume()
                if execution_resume
                else self.ckpt_manager.load(self.progress, step=self.resume_step)
            )
            self._restore_algorithm_states(algorithm_states)
            # The checkpoint finished step ``resume_step``; resume at the next step. Derive the step
            # from ``resume_step`` (not the loaded progress.step) so it stays coordinated with the
            # trainer even when ``ckpt.skip_progress`` left the counter unrestored.
            self.progress.step = self.resume_step + 1
            get_logger().info(f"Resuming orchestrator from checkpoint step {self.resume_step}")
            if self.execution_context is not None:
                if not self.policy_inference.adopted or any(
                    artifact["step"] != self.resume_step for artifact in self.policy_inference.adopted.values()
                ):
                    raise ValueError("Elastic resume serving identity does not match the selected policy checkpoint")
            elif config.weight_broadcast.type == "nccl":
                # The restored trainer is the live sender; no filesystem weights
                # or previous run's readiness markers identify this transfer.
                weights_path = None
            else:
                wait_timeout = config.ckpt.wait_for_weights_timeout if config.ckpt else None
                weights_path = get_weight_dir(
                    config.output_dir, self.resume_step, wait_timeout=wait_timeout, adapter=self.lora_name is not None
                )
            if self.execution_context is None:
                await self.policy_inference.update_weights(
                    weights_path, lora_name=self.lora_name, step=self.resume_step
                )
            if self.lora_name is not None:
                self.policy_inference.update_model_name(self.lora_name)
                self.policy.model_name = self.lora_name
            self.policy.version = self.resume_step
        else:
            get_logger().info("Training from scratch")

        if config.rollout_credit_audit:
            if any(env.algorithm.config.type != "duel_rl" for env in self.train_envs):
                raise ValueError("rollout_credit_audit requires Duel RL training environments")
            from prime_rl.duel.credit_audit import DuelCreditAudit

            self.credit_audit = DuelCreditAudit(
                config.output_dir / "rollout_credit_audit",
                seq_len=config.rollout_credit_audit_seq_len or config.seq_len,
                execution_context=self.execution_context,
            )
        self.train_source = TrainSource(self.train_envs, seed=42)
        self.eval_source: EvalSource | None = (
            EvalSource(
                self.eval_envs,
                config.eval,
                is_resumed=self.resume_step is not None,
            )
            if config.eval is not None and self.eval_envs is not None
            else None
        )

        assert config.max_inflight_rollouts is not None, "max_inflight_rollouts must be resolved before dispatcher init"
        log_interval = config.log.interval
        wandb_enabled = config.wandb is not None
        assert self.renderer is not None
        self.train_sink = TrainSink(
            config,
            tokenizer=self.tokenizer,
            renderer=self.renderer,
            train_envs=self.train_envs,
            mm_token_type_ids_mapping=self.mm_token_type_ids_mapping,
            batch_size=config.batch_size,
            token_batch_size=config.token_batch_size,
            pre_filters=pre_filters,
            post_filters=post_filters,
            value_publisher=self.value_publisher,
            credit_audit=self.credit_audit,
        )
        self.replay = self.train_sink.replay
        self.dispatcher = RolloutDispatcher(
            train_envs=self.train_envs,
            eval_envs=self.eval_envs,
            train_source=self.train_source,
            eval_source=self.eval_source,
            policy_pool=self.policy_inference,
            policy=self.policy,
            max_inflight_rollouts=config.max_inflight_rollouts,
            tasks_per_minute=config.tasks_per_minute,
            max_off_policy_steps=config.max_off_policy_steps,
            credit_audit=self.credit_audit,
            replay_groups=self.replay.groups if self.replay is not None else None,
        )
        self.eval_sink = EvalSink(eval_envs=self.eval_envs) if self.eval_envs is not None else None
        self.watcher = WeightWatcher(
            config,
            policy=self.policy,
            inference=self.policy_inference,
            observers=[self.dispatcher, self],
            lora_name=self.lora_name,
            ckpt_step=self.policy.version,
        )
        # Single periodic logger for the whole pipeline. It's the only
        # consumer of ``dispatcher.metrics.drained()`` (which clears on read)
        self.lag_monitor = EventLoopLagMonitor()
        pipeline_metric_keys = [
            *list(self.dispatcher.gauges().keys()),
            *DispatcherMetrics.drain_keys(
                train_envs={e.name for e in self.train_envs},
                eval_envs={e.name for e in self.eval_envs} if self.eval_envs is not None else set(),
            ),
            *list(self.watcher.gauges().keys()),
            "event_loop_lag/min",
            "event_loop_lag/mean",
            "event_loop_lag/median",
            "event_loop_lag/p90",
            "event_loop_lag/p99",
            "event_loop_lag/max",
            "event_loop_lag/n",
            *(self.value_publisher.metrics() if self.value_publisher is not None else []),
            *(self.value_evaluator.metrics() if self.value_evaluator is not None else []),
            *[f"algorithm/{env.name}/{key}" for env in self.train_envs for key in env.algorithm.metric_keys()],
        ]
        if self.execution_context is not None:
            self.monitor.bind_metrics(pipeline_metric_keys, axis="wall_time")
        self.periodic_logger = PeriodicLogger(
            name="Pipeline",
            collect=self.collect_pipeline_view,
            metric_keys=pipeline_metric_keys,
            interval=log_interval,
            wandb_enabled=wandb_enabled,
            sink=(lambda payload, observed_at: self.monitor.log_event(payload, axis="wall_time", step=observed_at))
            if self.execution_context is not None
            else None,
        )

    async def start(self) -> None:
        """Run the orchestrator until shutdown. Drives setup, spawns the
        background tasks, runs the main loop in this task, then cleans up."""
        config = self.config
        start_time = time.perf_counter()
        clean_exit = False
        loop_started = False
        main_task = asyncio.current_task()
        supervising = True

        def on_component_done(task: asyncio.Task) -> None:
            if not supervising or task.cancelled() or task.exception() is None or main_task.done():
                return
            get_logger().opt(exception=task.exception()).error(f"Orchestrator component {task.get_name()} failed")
            main_task.cancel()

        try:
            await self.setup()
            get_logger().info(f"Starting orchestrator loop (max_steps={config.max_steps or 'infinite'})")

            # Spawn background loops (dispatcher schedules, watcher polls). The
            # pipeline ``main_loop`` runs inline in this task; the single
            # ``PeriodicLogger`` polls dispatcher / watcher / sinks / lag
            # monitor each ``log.interval`` seconds for the pipeline-view log
            self.lag_task = asyncio.create_task(self.lag_monitor.run(), name="event_loop_lag")
            await self.periodic_logger.start()
            self.component_tasks = [
                asyncio.create_task(self.dispatcher.start(), name="dispatcher"),
                asyncio.create_task(self.watcher.start(), name="watcher"),
            ]

            for task in self.component_tasks:
                task.add_done_callback(on_component_done)

            # Base-model eval (policy v0) — fires before any train rollouts, logged at the first
            # step, unless ``eval.skip_first_step=True`` (or this is a resume)
            self.maybe_trigger_eval(self.progress.step)

            # Anchor step-time clock so the first step measures startup → first batch
            self.last_batch_at = time.perf_counter()
            loop_started = True
            await self.main_loop()
            self._raise_if_component_failed()
            clean_exit = True
        except asyncio.CancelledError:
            self._raise_if_component_failed()
            raise
        finally:
            supervising = False
            for task in self.component_tasks:
                task.remove_done_callback(on_component_done)
            cleanup_errors: list[Exception] = []
            elapsed = format_time(time.perf_counter() - start_time)
            if clean_exit:
                get_logger().success(f"Orchestrator step loop done in {elapsed}")
            else:
                get_logger().warning(f"Orchestrator interrupted after {elapsed} — forcing cleanup (not a clean exit)")
            if loop_started and self.monitor is not None:
                try:
                    self.monitor.save_final_summary()
                except Exception as error:
                    cleanup_errors.append(error)
            # ``progress.step`` points at the next (unshipped) step; the last finished step is
            # ``progress.step - 1``. Checkpoint it as ``step_{progress.step - 1}`` (no-op before the
            # first ship).
            if loop_started and self.ckpt_manager is not None and self.progress.step > 1:
                checkpoint_progress = replace(self.progress, step=self.progress.step - 1)
                get_logger().info("Writing final checkpoint")
                try:
                    self.ckpt_manager.save(
                        checkpoint_progress,
                        step=checkpoint_progress.step,
                        algorithm_states=self._algorithm_states(),
                    )
                except Exception as error:
                    cleanup_errors.append(error)
            primary_error = sys.exception() if not clean_exit else None
            stop_cancelled = None
            try:
                await self.stop(orderly=clean_exit and not cleanup_errors, primary_error=primary_error)
            except asyncio.CancelledError as error:
                clean_exit = False
                stop_cancelled = error
            except Exception as error:
                cleanup_errors.append(error)
            if self.execution_context is not None:
                try:
                    self._write_execution_ack(
                        "FAILED"
                        if cleanup_errors or not clean_exit
                        else "STOPPED"
                        if self.execution_stop_requested
                        else "FINALIZED"
                    )
                except Exception as error:
                    cleanup_errors.append(error)
            if cleanup_errors:
                if clean_exit:
                    raise ExceptionGroup("orchestrator finalization failed", cleanup_errors)
                for error in cleanup_errors:
                    get_logger().error(f"Orchestrator cleanup also failed: {error!r}")
            if clean_exit:
                get_logger().success("Orchestrator finished.")
            else:
                get_logger().warning("Orchestrator cleanup complete (forced).")
            trim_process_memory()
            if stop_cancelled is not None and primary_error is None:
                raise stop_cancelled

    def _raise_if_component_failed(self) -> None:
        for task in self.component_tasks:
            if task.done() and not task.cancelled() and task.exception() is not None:
                raise task.exception()

    async def main_loop(self) -> None:
        """Consume ``Rollout``\\ s from the dispatcher and route them
        to the train / eval sink. Both sinks return a finalized batch (or
        ``None``) from ``add()``; we just dispatch on the result."""
        while not self.stopped.is_set():
            if self.ckpt_manager is not None and self.execution_context is None:
                self.ckpt_manager.check_admission()
            if self.execution_context is not None:
                if self.periodic_logger is not None:
                    self.periodic_logger.raise_if_failed()
                if self.inference_metrics is not None:
                    self.inference_metrics.raise_if_failed()
                await self._poll_execution_control()
                if self.execution_stop_requested:
                    break
            if (
                self.draining
                and self.dispatcher.is_idle
                and self._required_broadcasts_adopted()
                and (self.ckpt_manager is None or self.ckpt_manager.trainer_admitted())
                and (self.execution_context is None or self.execution_finalize_requested)
            ):
                get_logger().info("Pipeline drained, exiting main loop")
                self.stopped.set()
                break

            try:
                rollout: Rollout = await asyncio.wait_for(self.dispatcher.out_q.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            if rollout.kind == "eval":
                assert self.eval_sink is not None  # eval rollouts only emitted when eval is configured
                eval_batch = self.eval_sink.add(rollout)
                if eval_batch is not None:
                    await self.finalize_eval_batch(eval_batch)
                continue

            train_batch = await self.train_sink.add(rollout)
            # In drain mode any late-arriving train batch is dropped — we
            # don't want to ship past ``max_steps``
            if train_batch is not None and not self.draining and not self.stopped.is_set():
                if (
                    train_batch.samples
                    and self.value_evaluator is not None
                    and self.config.value_function is not None
                    and not await self._passes_value_warmup(train_batch)
                ):
                    await self.discard_train_batch(train_batch, reason="value_warmup")
                    self.train_sink.reset_pre_filter_stats()
                    continue
                await self.finalize_train_batch(train_batch)
            elif train_batch is not None:
                await self.discard_train_batch(train_batch, reason="drain")

    async def discard_train_batch(self, batch: TrainBatch, *, reason: str) -> None:
        if self.replay is not None:
            await self.replay.retire(replay_keys(batch.samples))
        if self.credit_audit is not None:
            self.credit_audit.finish_unshipped(batch.credit_episodes or [], reason)
        await self.record_observations(batch.rollouts, reason=reason, accumulate=False)

    async def _passes_value_warmup(self, batch: TrainBatch) -> bool:
        """Gate on the value version that scored this batch, with a live fallback."""
        assert self.value_evaluator is not None and self.config.value_function is not None
        gate_version = batch.shipped_value_version_min
        if gate_version is None:
            gate_version = await self.value_evaluator.version()
        warmup_updates = self.config.value_function.warmup_updates
        if gate_version < warmup_updates:
            if gate_version != self.last_warmup_value_version:
                get_logger().info(
                    f"Value warmup: gate version {gate_version}/{warmup_updates}; "
                    "discarding policy batches while rollout generation continues"
                )
                self.last_warmup_value_version = gate_version
            return False
        self.last_warmup_value_version = None
        return True

    async def record_observations(self, rollouts, *, reason: str, accumulate: bool) -> None:
        """Persist a disjoint returned window before releasing its large traces.

        The unique window/part identity prevents collisions across restarts. An
        unshipped window remains an explicit observation artifact, not a policy
        update. Warmup/drain are separate from the policy-step denominator.
        """
        window = self.observation_window
        step = self.progress.step
        path = get_step_path(get_rollout_dir(self.config.output_dir), step)
        await window.record_rollouts(
            rollouts,
            path,
            step=step,
            reason=reason,
            keep_for_cohort=accumulate,
            scoring_tasks=self.train_sink.scoring_tasks,
        )
        if accumulate:
            window.add(rollouts)
        else:
            # Warmup and post-training observations are not policy updates.
            await window.finish_async(disposition=reason)
            self.observation_window = ObservationWindow()

    async def finalize_train_batch(self, batch: TrainBatch) -> None:
        """Ship one ``TrainBatch`` out to the trainer and handle the I/O
        side-effects (ckpt, save_rollouts, reference scoring, sender.send,
        metrics, heartbeat, progress, eval trigger). The sink has already
        done all data-transformation work."""
        config = self.config
        step = self.progress.step

        # Sink-to-sink cycle time — the actual time between batches, not
        # including the orchestrator's ship I/O (overlapped with the
        # dispatcher producing the next batch)
        now = time.perf_counter()
        step_time = (now - self.last_batch_at) if self.last_batch_at is not None else 0.0

        if config.max_steps is not None and step > config.max_steps:
            await self.discard_train_batch(batch, reason="drain")
            await self._drain_training()
            return

        if not batch.samples:
            if self.credit_audit is not None:
                self.credit_audit.finish_unshipped(batch.credit_episodes or [], "empty_batch")
            await self.record_observations(batch.rollouts, reason="discarded", accumulate=True)
            if batch.empty_batch_made_progress:
                self.consecutive_empty_batches = 0
                current, target, unit = self.train_sink.batch_progress()
                get_logger().warning(
                    f"Step {step}: discarded {len(batch.rollouts)} untrainable rollout(s) while "
                    f"the train batch advanced to {current}/{target} {unit}"
                )
                return
            self.consecutive_empty_batches += 1
            get_logger().warning(
                f"Step {step}: empty train batch (0 of {len(batch.rollouts)} generated rollouts shipped — "
                f"all errored or filtered out) "
                f"(consecutive empty batches: {self.consecutive_empty_batches}/{MAX_CONSECUTIVE_EMPTY_BATCHES})"
            )
            if self.consecutive_empty_batches >= MAX_CONSECUTIVE_EMPTY_BATCHES:
                raise RuntimeError(
                    f"{self.consecutive_empty_batches} consecutive empty train batches — "
                    "check filter config (pre_batch_filters / post_batch_filters) or task difficulty."
                )
            return
        self.last_batch_at = now
        self.consecutive_empty_batches = 0
        n_trainable = sum(1 for r in batch.rollouts if r.is_trainable)
        if n_trainable / len(batch.rollouts) <= 0.1:
            get_logger().warning(
                f"Only {n_trainable}/{len(batch.rollouts)} generated rollouts are trainable "
                f"({n_trainable / len(batch.rollouts):.1%}) — consider reviewing task difficulty / filter config"
            )

        # Serialize the typed Trace at the I/O boundary (disk + wandb sample tables); to_record
        # drops the per-node training tensors — they're for training, not the rollout record, and
        # can't round-trip json (raw numpy bytes).
        window = self.observation_window
        all_rollouts = window.all(batch.rollouts)
        step_path = get_step_path(get_rollout_dir(config.output_dir), step)
        await window.record_rollouts(
            batch.rollouts,
            step_path,
            step=step,
            reason="shipment",
            keep_for_cohort=True,
            scoring_tasks=self.train_sink.scoring_tasks,
        )

        num_tokens = sum(r.num_total_tokens for r in all_rollouts)
        num_rollouts = len(all_rollouts)
        num_unique_examples = len({r.group_id for r in all_rollouts})

        payload = TrainingBatch(examples=batch.samples, step=step)
        if self.credit_audit is not None:
            if not batch.credit_episodes:
                raise ValueError("audited shipment requires source expectations")
            payload.audit_source = self.credit_audit.session
            payload.audit_shipment = await self.credit_audit.shipment_async(step, batch.credit_episodes)
        if self.replay is not None:
            # A failed or cancelled send may already have published the batch.
            self.replay.unshipped.difference_update(replay_keys(batch.samples))
        await self.sender.send(payload)
        window.shipment_accepted = True
        # The sender accepted this shipment. Advance its cursor before the next await
        # and give the shipped observation file a single owner, including on cancellation.
        self.progress.step += 1
        self.progress.total_tokens += num_tokens
        self.progress.total_samples += num_rollouts
        self.progress.total_problems += num_unique_examples
        if self.execution_context is not None:
            self.execution_shipped_step = step
        try:
            await window.finish_async(disposition="shipped")
        finally:
            # A cancelled caller leaves its writer with the window for bounded shutdown.
            # A completed or failed publication has already consumed this shipment.
            if window.io_task is None:
                self.observation_window = ObservationWindow()

        self.update_dispatch_gate()
        if any(r["info"].get("sol_batch") for r in window.observer_rows):
            from nemotron_rl.sol_batch import save_cohort

            await asyncio.to_thread(
                save_cohort,
                window.observer_rows,
                step,
                window_id=window.id,
                training_reward_sources=batch.training_reward_sources,
            )
        if self.execution_context is not None:
            await self._save_execution_cut(step)
        # Checkpoint the step we just shipped (resume point: continue at step + 1).
        save_ckpt_time = await self.maybe_save_ckpt(step)
        trim_process_memory()

        # Rollout metrics over the {agg,<env>} × {all,effective} matrix. ``batch.rollouts`` is the
        # remaining arrival window; all_rollouts also includes earlier diagnostic drains.
        # "effective" retains its historical clean-arrival predicate; it is
        # not the shipped cohort (which may include overflow from earlier arrivals).
        effective = all_rollouts.effective
        metrics: dict[str, float] = {}
        for subset, pool in (("all", all_rollouts), ("effective", effective)):
            metrics |= pool.metrics.to_wandb(prefix="train/agg", subset=subset)
            for env_name, env_pool in pool.by_env().items():
                metrics |= env_pool.metrics.to_wandb(prefix=f"train/{env_name}", subset=subset)
        for source, counts in (batch.training_reward_sources or {}).items():
            metrics.update({f"train/reward_sources/{source}/{name}": count for name, count in counts.items()})

        # Progress / timing / env-share / pre-filter accounting (assembled here, not in the metrics
        # objects). ``num_tokens`` is over the full arrival window; the input/output breakdown is over
        # the effective (clean-arrival) subset, summing the same ``vf.Trace`` token properties the metric
        # matrix reports.
        num_input = sum(r.num_input_tokens for r in effective)
        num_output = sum(r.num_output_tokens for r in effective)
        metrics |= {
            "progress/tokens": num_tokens,
            "progress/input_tokens": num_input,
            "progress/output_tokens": num_output,
            "progress/rollouts": num_rollouts,
            "progress/tasks": num_unique_examples,
            "progress/total_tokens": self.progress.total_tokens,
            "progress/total_rollouts": self.progress.total_samples,
            "progress/total_tasks": self.progress.total_problems,
            "time/step": step_time,
            "time/save_ckpt": save_ckpt_time,
            "time/wait_for_policy": self.wait_for_policy_time,
            "step": step,
        }
        current_effective = batch.rollouts.effective
        value_versions = [r.value_version for r in current_effective if r.value_version is not None]
        if value_versions:
            metrics["value/evaluator_version"] = float(max(value_versions))
            metrics["value/evaluator_version_min"] = float(min(value_versions))
            metrics["value/evaluator_version_spread"] = float(max(value_versions) - min(value_versions))
            value_rollouts = [rollout for rollout in current_effective if rollout.value_version is not None]
            conditioned = [rollout for rollout in value_rollouts if rollout.value_prefix is not None]
            prefix_lengths = [
                len(rollout.value_prefix.token_ids) for rollout in conditioned if rollout.value_prefix is not None
            ]
            metrics["value/privileged_conditioned_fraction"] = len(conditioned) / len(value_rollouts)
            metrics["value/privileged_prefix_tokens_mean"] = (
                math.fsum(prefix_lengths) / len(prefix_lengths) if prefix_lengths else 0.0
            )
            metrics["value/privileged_prefix_tokens_max"] = float(max(prefix_lengths, default=0))
            value_streams: dict[str, list[float]] = {
                "value/rollout_prediction": [],
                "value/rollout_advantage": [],
                "value/rollout_target": [],
            }
            for rollout in current_effective:
                masks = (
                    rollout.value_trajectory.credit_masks()
                    if rollout.value_trajectory is not None
                    else [sample.mask for sample in rollout.samples]
                )
                for prefix, branches in (
                    ("value/rollout_prediction", rollout.value_predictions),
                    ("value/rollout_advantage", rollout.value_advantages),
                    ("value/rollout_target", rollout.value_returns),
                ):
                    if branches is None:
                        continue
                    for mask, values in zip(masks, branches, strict=True):
                        value_streams[prefix].extend(
                            value for value, trainable in zip(values, mask, strict=True) if trainable
                        )
            for prefix, values in value_streams.items():
                metrics |= _scalar_summary(prefix, values)
        if self.value_evaluator is not None:
            metrics |= self.value_evaluator.metrics()
        if self.value_publisher is not None:
            metrics |= self.value_publisher.metrics()
        for env_name, env_pool in all_rollouts.by_env().items():
            metrics[f"batch/{env_name}"] = len(env_pool) / len(all_rollouts)
        if self.train_sink.pre_filter_seen > 0:
            metrics["pre_filters/all/dropped_rate"] = (
                self.train_sink.pre_filter_dropped / self.train_sink.pre_filter_seen
            )
            for name, count in self.train_sink.pre_filter_dropped_by_name.items():
                metrics[f"pre_filters/all/{name}/rate"] = count / self.train_sink.pre_filter_seen
        self.monitor.log(metrics, step=step)
        self.wait_for_policy_time = 0.0
        self.monitor.log_samples(current_effective.rollouts, step=step)
        self.monitor.log_distributions(
            distributions={
                "rewards": [r.reward for r in current_effective],
                "advantages": [a for r in current_effective if (a := r.scalar_advantage()) is not None],
            },
            step=step,
        )

        if self.heart is not None:
            self.heart.beat()

        self.log_train_batch(batch, step=step, step_time=step_time, rollouts=all_rollouts)
        self.train_sink.reset_pre_filter_stats()
        self.maybe_trigger_eval(self.progress.step)
        trim_process_memory()
        if config.max_steps is not None and step >= config.max_steps:
            # The final shipment can close the policy-lag gate permanently;
            # shutdown must not depend on collecting one more train batch.
            await self._drain_training()

    def _required_broadcasts_adopted(self) -> bool:
        if self.execution_context is not None:
            return self.config.max_steps is not None and self.policy.version >= self.config.max_steps
        if self.config.weight_broadcast.type != "nccl" or self.config.max_steps is None:
            return True
        # The trainer omits NCCL broadcasts at steps >= max_steps - 1.
        # Keep its receivers alive until every earlier broadcast has completed.
        return self.policy.version >= max(0, self.config.max_steps - 2)

    async def _drain_training(self) -> None:
        self.draining = True
        self.dispatcher.disable_train_scheduling()
        n_cancelled = await self.dispatcher.cancel_inflight_train_rollouts()
        get_logger().info(
            f"Draining pipeline (cancelled {n_cancelled} in-flight train rollout(s); any in-flight evals will complete)"
        )
        if self.execution_context is not None:
            self._write_execution_ack("ORCHESTRATOR_DRAINED")

    def _execution_authority(self):
        from prime_rl.utils.elastic_execution.storage import read_json

        context = self.execution_context
        authority = read_json(Path(context.get("authority_path", Path(context["control_dir"]) / "authority.json")))
        if (
            authority.get("schema_version") != 1
            or any(authority.get(key) != context[key] for key in ("run_uid", "attempt_uid"))
            or type(authority.get("term")) is not int
            or authority["term"] < context["term"]
        ):
            raise ValueError("Invalid current orchestrator owner grant")
        return authority

    def _write_execution_ack(self, status):
        from prime_rl.utils.elastic_execution.storage import atomic_json

        context = self.execution_context
        record = {
            "schema_version": 1,
            **{
                key: context[key]
                for key in ("run_uid", "attempt_uid", "generation", "slot_uid", "pod_uid", "incarnation")
            },
            "term": self._execution_authority()["term"],
            "status": status,
            "operation_id": self.execution_last_command,
            "shipped_step": self.execution_shipped_step,
            "adopted_step": self.policy.version,
            "cut": self.execution_last_cut,
        }
        now = time.monotonic()
        if record != self.execution_last_ack or now - self.execution_last_ack_at >= 5.0:
            atomic_json(Path(context["control_dir"]) / "orchestrator-ack.json", {**record, "observed_at": time.time()})
            self.execution_last_ack = record
            self.execution_last_ack_at = now

    async def _poll_execution_control(self):
        from prime_rl.utils.elastic_execution.storage import read_json, validate_record

        context = self.execution_context
        if time.time() >= context["deadline"]:
            raise TimeoutError("Elastic orchestrator reached its absolute attempt deadline")
        now = time.monotonic()
        if now < self.execution_next_control_poll:
            return
        self.execution_next_control_poll = now + 0.5
        path = Path(context["control_dir"]) / "orchestrator-command.json"
        if path.exists():
            command = read_json(path)
            validate_record(command, required=("run_uid", "attempt_uid", "term", "generation", "operation_id"))
            if command.get("schema_version") != 1 or any(
                command.get(key) != context[key] for key in ("run_uid", "attempt_uid", "generation")
            ):
                raise ValueError("Stale/incompatible orchestrator lifecycle command")
            authority_term = self._execution_authority()["term"]
            if command["term"] < authority_term:
                return  # Old owner file remains until its successor republishes; no ACK.
            if command["term"] > authority_term:
                raise ValueError("Stale/incompatible orchestrator lifecycle command")
            operation = command.get("operation_id")
            if not isinstance(operation, str) or not operation:
                raise ValueError("Orchestrator lifecycle command lacks an operation ID")
            if operation == self.execution_last_command and command.get("action") != self.execution_last_action:
                raise ValueError("Conflicting orchestrator lifecycle operation")
            if command.get("action") == "finalize":
                if not self.draining or self.execution_stop_requested:
                    raise ValueError("Cannot finalize before the configured final shipment")
                self.execution_finalize_requested = True
            elif command.get("action") == "stop":
                self.execution_stop_requested = True
                self.dispatcher.disable_train_scheduling()
            else:
                raise ValueError("Unknown orchestrator lifecycle action")
            self.execution_last_command = operation
            self.execution_last_action = command["action"]
        self._write_execution_ack(
            "STOP_REQUESTED"
            if self.execution_stop_requested
            else "ORCHESTRATOR_DRAINED"
            if self.draining
            else "RUNNING"
        )

    def _load_execution_resume(self):
        """Read the exact selected shipped cut through ordinary checkpoint encoding."""
        from prime_rl.orchestrator.ckpt import load_progress
        from prime_rl.utils.elastic_execution.storage import read_json, sha256_file, verify_artifact_manifest

        context = self.execution_context
        root = Path(context["resume_orchestrator_checkpoint"])
        if not root.is_absolute() or root.is_symlink():
            raise ValueError("Selected orchestrator cut must be an absolute regular owned directory")
        manifest_path = root / "manifest.json"
        if sha256_file(manifest_path) != context.get("resume_orchestrator_manifest_sha256"):
            raise ValueError("Selected orchestrator cut manifest changed")
        manifest = read_json(manifest_path)
        source = manifest.get("identity", {})
        step = context["restored_step"]
        if (
            source.get("run_uid") != context["run_uid"]
            or source.get("step") != step
            or source.get("shipped_step") != step
            or source.get("next_step") != step + 1
            or {entry["path"] for entry in manifest["files"]} != {"progress.pt"}
        ):
            raise ValueError("Selected orchestrator cut is not the matching shipped cursor")
        verify_artifact_manifest(root, manifest)

        skip_progress = self.config.ckpt is not None and self.config.ckpt.skip_progress
        return load_progress(root, self.progress, skip_progress=skip_progress)

    async def _save_execution_cut(self, step):
        """Snapshot the same post-shipment progress used by the ordinary checkpoint."""
        import copy

        from prime_rl.orchestrator.ckpt import save_progress
        from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, sha256_file

        context = self.execution_context
        root = Path(context["canonical_dir"]) / "orchestrator-cuts" / f"step_{step}"
        progress = copy.deepcopy(self.progress)
        states = copy.deepcopy(self._algorithm_states())

        def write_cut():
            # Cut-local files only; the shared ack stays on the event loop, after this cut.
            save_progress(root, progress, algorithm_states=states)
            manifest = artifact_manifest(
                root,
                ["progress.pt"],
                identity={
                    **{
                        key: context[key]
                        for key in ("run_uid", "attempt_uid", "term", "generation", "pod_uid", "incarnation")
                    },
                    "step": step,
                    "shipped_step": step,
                    "next_step": progress.step,
                },
            )
            manifest_path = root / "manifest.json"
            atomic_json(manifest_path, manifest, immutable=True)
            return manifest_path, sha256_file(manifest_path)

        manifest_path, digest = await asyncio.to_thread(write_cut)
        self.execution_last_cut = {
            "step": step,
            "path": str(root),
            "manifest_path": str(manifest_path),
            "sha256": digest,
        }
        self._write_execution_ack("RUNNING")

    def maybe_trigger_eval(self, step: int) -> None:
        """Fire eligible eval epochs and flip to ``PREFER_EVAL`` if anything
        fires. No-op when eval is not configured."""
        if self.eval_source is None:
            return
        fired = self.eval_source.trigger(step)
        if not fired:
            return
        reason = f"eval was triggered at step {step}"
        self.dispatcher.switch_mode(DispatcherMode.PREFER_EVAL, reason=reason)
        now = time.perf_counter()
        for env_name in fired:
            self.eval_triggered_at[(env_name, step)] = now
        assert self.eval_envs is not None
        total_rollouts = sum(
            self.eval_envs.get(env_name).config.group_size * len(self.eval_envs.get(env_name).examples)
            for env_name in fired
        )
        get_logger().info(f"Starting evals in {', '.join(fired)} ({total_rollouts} total rollouts)")

    def collect_pipeline_view(self) -> tuple[str, dict[str, float]]:
        """Pipeline view for the orchestrator's ``PeriodicLogger``. Returns
        ``(console_body, wandb_payload)``. Per-env ``(env=N, …)``
        breakdowns inline only when there's more than one train / eval env;
        the eval halves drop entirely when nothing is accumulating."""
        disp_gauges = self.dispatcher.gauges()
        disp_drain = self.dispatcher.metrics.drained(
            train_envs={e.name for e in self.train_envs},
            eval_envs={e.name for e in self.eval_envs} if self.eval_envs is not None else set(),
        )
        watcher_gauges = self.watcher.gauges()
        lag_stats = EventLoopLagStats.from_monitor(self.lag_monitor)

        inflight_by_env = self.dispatcher.inflight_by_env
        inflight_train = self.dispatcher.inflight_train_count
        inflight_eval = self.dispatcher.inflight_eval_count
        train_batch, train_target, _train_unit = self.train_sink.batch_progress()
        train_buffered = self.train_sink.buffered_count()
        train_batch_by_env = self.train_sink.pending_batch_by_env()
        eval_batches = self.eval_sink.batch_progress() if self.eval_sink is not None else []
        multi_train = len(self.train_envs) > 1
        multi_eval = self.eval_envs is not None and len(self.eval_envs) > 1

        # Train batch: finalized-group survivors only (0→target). Partial-group
        # arrivals are surfaced as a separate ``(+N buffered)`` addendum
        train_pct = train_batch / train_target if train_target else 0.0
        train_batch_part = f"Train batch {train_batch}/{train_target} ({train_pct:.1%})"
        if multi_train:
            pairs = [(e.name, train_batch_by_env.get(e.name, 0)) for e in self.train_envs]
            train_batch_part += " (" + ", ".join(f"{n}={v}" for n, v in pairs) + ")"
        if train_buffered:
            train_batch_part += f" (+{train_buffered} buffered)"

        eval_batch_part = ""
        for env, _step, eb, exp, _ebuf in eval_batches:
            eval_pct = eb / exp if exp else 0.0
            eval_batch_part += f" | {env} {eb}/{exp} ({eval_pct:.1%})"

        # Unified inflight tail: total, then train/eval split, then per-env
        # (only when more than one env of a kind makes the split ambiguous)
        inflight_part = (
            f"{inflight_train + inflight_eval} inflight rollouts (train={inflight_train}, eval={inflight_eval}"
        )
        if multi_train or multi_eval:
            env_pairs = [(e.name, inflight_by_env.get(("train", e.name), 0)) for e in self.train_envs]
            if self.eval_envs is not None:
                env_pairs += [(e.name, inflight_by_env.get(("eval", e.name), 0)) for e in self.eval_envs]
            inflight_part += " | " + ", ".join(f"{n}={v}" for n, v in env_pairs)
        inflight_part += ")"

        body = train_batch_part + eval_batch_part + "; " + inflight_part

        payload: dict[str, float] = {**disp_gauges, **disp_drain, **watcher_gauges}
        if self.value_publisher is not None:
            body += (
                f"; value queue {self.value_publisher.pending_rollouts}/{self.value_publisher.capacity}, "
                f"sent={self.value_publisher.sent}, dropped-oldest={self.value_publisher.dropped_oldest}"
            )
            payload |= self.value_publisher.metrics()
        if self.value_evaluator is not None:
            payload |= self.value_evaluator.metrics()
        for env in self.train_envs:
            payload |= {f"algorithm/{env.name}/{key}": value for key, value in env.algorithm.metrics().items()}
        if lag_stats.n > 0:
            payload["event_loop_lag/min"] = lag_stats.min
            payload["event_loop_lag/mean"] = lag_stats.mean
            payload["event_loop_lag/median"] = lag_stats.median
            payload["event_loop_lag/p90"] = lag_stats.p90
            payload["event_loop_lag/p99"] = lag_stats.p99
            payload["event_loop_lag/max"] = lag_stats.max
            payload["event_loop_lag/n"] = float(lag_stats.n)
        return body, payload

    def log_train_batch(self, batch: TrainBatch, *, step: int, step_time: float, rollouts=None) -> None:
        """Per-step ``Step …`` success line. Multi-env runs append an indented ``╰─`` line per env.
        ``Error`` is the sink-level rate (errored arrivals / total arrivals, over the full window);
        the quality metrics are over the effective (clean-arrival) subset; ``Trainable`` is
        relative to all generated rollouts."""
        rollouts = batch.rollouts if rollouts is None else rollouts
        effective = rollouts.effective
        eff = effective.metrics
        n_generated = len(rollouts)
        n_trainable = sum(1 for r in rollouts if r.is_trainable)
        trainable_rate = (n_trainable / n_generated) if n_generated else 0.0
        max_off_policy = max((r.off_policy_steps for r in effective), default=0)

        head = (
            f"Step {step} | {format_time(step_time):>7} | Reward {eff.reward.mean():.4f} | "
            f"Trainable {n_trainable}/{n_generated} ({trainable_rate:.1%}) | "
            f"Turns {eff.num_turns.mean():.1f} | Branches {eff.num_branches.mean():.1f} | "
            f"Max Off-Policy {max_off_policy} | "
            f"Error {rollouts.metrics.has_error.mean():.1%} | Truncation {eff.is_truncated.mean():.1%}"
        )
        if len(self.train_envs) <= 1:
            get_logger().success(head)
            return

        by_env = rollouts.by_env()
        name_width = max((len(n) for n in by_env), default=0)
        lines = [head]
        for env_name in sorted(by_env):
            pool = by_env[env_name]
            env_eff_pool = pool.effective
            env_eff = env_eff_pool.metrics
            ratio = (len(pool) / n_generated) if n_generated else 0.0
            lines.append(
                f"╰─ {env_name:<{name_width}} | Ratio {ratio:.1%} | Reward {env_eff.reward.mean():.4f} | "
                f"Turns {env_eff.num_turns.mean():.1f} | Branches {env_eff.num_branches.mean():.1f} | "
                f"Max Off-Policy {max((r.off_policy_steps for r in env_eff_pool), default=0)} | "
                f"Error {pool.metrics.has_error.mean():.1%} | Truncation {env_eff.is_truncated.mean():.1%}"
            )
        get_logger().success("\n\t\t ".join(lines))

    def evaluation_cohort(self, env_name: str, trigger_step: int, **observed) -> dict:
        """Immutable identity of one evaluation cohort in allocation-owned metric records."""
        context = self.execution_context
        assert context is not None
        return {
            "cohort_id": f"{context['attempt_uid']}/{context['branch_id']}/{env_name}/{trigger_step}",
            "attempt_uid": context["attempt_uid"],
            "branch_id": context["branch_id"],
            "env": env_name,
            "trigger_step": trigger_step,
            **observed,
        }

    def report_interrupted_evaluations(self) -> None:
        """Record every evaluation cohort still pending at shutdown as discarded.

        An ordinary restart keeps no journal of live cohorts and starts evaluation afresh, so
        these are interrupted evidence: never zero, never complete."""
        for env_name, trigger_step in sorted(self.eval_triggered_at):
            cohort = self.evaluation_cohort(
                env_name,
                trigger_step,
                reason="evaluation_interrupted",
                state="discarded",
                resume="ordinary restart keeps no evaluation journal",
            )
            self.monitor.log_event({}, axis="evaluation_cohort", step=trigger_step, kind="diagnostic", detail=cohort)

    async def finalize_eval_batch(self, batch: EvalBatch) -> None:
        """Persist + log one completed eval epoch (save_rollouts,
        monitor.log_eval_samples, monitor.log)."""
        if not batch.rollouts:
            get_logger().warning(f"Eval @ step={batch.step} env={batch.env_name}: no rollouts returned, skipping log")
            self.eval_triggered_at.pop((batch.env_name, batch.step), None)
            if self.execution_context is not None:
                self.monitor.log_event(
                    {},
                    axis="evaluation_cohort",
                    step=batch.step,
                    kind="diagnostic",
                    detail=self.evaluation_cohort(batch.env_name, batch.step, state="empty", returned_rollouts=0),
                )
            return

        rollout_dicts = [public_rollout_record(r) for r in batch.rollouts]
        step_path = get_step_path(get_rollout_dir(self.config.output_dir), batch.step)
        await asyncio.to_thread(
            save_rollouts,
            rollout_dicts,
            step_path / f"eval_rollouts_{batch.env_name}.jsonl",
        )
        self.monitor.log_eval_samples(batch.rollouts, env_name=batch.env_name, step=batch.step)
        policy_versions = {r.policy_version for r in batch.rollouts}
        policy_version = min(policy_versions)
        if len(policy_versions) > 1:
            get_logger().warning(
                f"Eval {batch.env_name} step {batch.step} had mixed policy versions: {sorted(policy_versions)}"
            )
        # Rollout metrics over {all,effective} (eval batches are per-env, so no `agg` axis).
        # ``effective`` = non-errored; pass@k / pass^k only over the effective set.
        rollouts = batch.rollouts
        effective = rollouts.effective
        metrics: dict[str, float] = {}
        for subset, pool in (("all", rollouts), ("effective", effective)):
            metrics |= pool.metrics.to_wandb(prefix=f"eval/{batch.env_name}", subset=subset)
        metrics[f"eval/{batch.env_name}/policy_version"] = float(policy_version)
        metrics["step"] = float(batch.step)
        if self.execution_context is None:
            self.monitor.log(metrics, step=batch.step)
        else:
            # An evaluation cohort has its own axis and identity; it is never a shipping-step row.
            # Group-start versions bound the sampled weights from below only.
            assert self.eval_envs is not None
            env = self.eval_envs.get(batch.env_name)
            expected = env.config.group_size * len(env.examples)
            returned = sum(1 for _ in rollouts)
            cohort = self.evaluation_cohort(
                batch.env_name,
                batch.step,
                state="complete" if returned == expected else "partial",
                expected_rollouts=expected,
                returned_rollouts=returned,
                effective_rollouts=sum(1 for _ in effective),
                source_policy={
                    "lower_bound": policy_version,
                    "lower_bound_basis": "group_start_version",
                    "group_start_version_max": max(policy_versions),
                    "upper_bound": None,
                    "provenance": "mixed" if len(policy_versions) > 1 else "unknown",
                },
            )
            self.monitor.log_event(metrics, axis="evaluation_cohort", step=batch.step, detail=cohort)

        # Success line — reward / turns / truncation over the effective set, error rate + branches
        # over the full returned cohort. ``Stat.mean()`` is 0.0 for an empty set.
        eff, full = effective.metrics, rollouts.metrics
        triggered_at = self.eval_triggered_at.pop((batch.env_name, batch.step), None)
        elapsed = (time.perf_counter() - triggered_at) if triggered_at is not None else 0.0
        get_logger().success(
            f"Evaluated {batch.env_name} (Step {batch.step}) | "
            f"Policy v{policy_version} | {format_time(elapsed):>7} | Reward {eff.reward.mean():.4f} | "
            f"Turns {eff.num_turns.mean():.1f} | Branches {full.num_branches.mean():.1f} | "
            f"Error {full.has_error.mean():.1%} | Truncation {eff.is_truncated.mean():.1%}"
        )

    async def maybe_save_ckpt(self, step: int) -> float:
        """Checkpoint the step just shipped if it's an interval boundary. Returns
        elapsed time (0.0 when no save happened)."""
        if self.ckpt_manager is None or self.config.ckpt is None or not self.config.ckpt.interval:
            return 0.0
        # The final step's checkpoint is written once in ``start()``'s teardown; skip it here so
        # we don't double-save. This mirrors the trainer (its is_last_step skips the in-loop save).
        if self.config.max_steps is not None and step >= self.config.max_steps:
            return 0.0
        if step % self.config.ckpt.interval != 0:
            return 0.0
        get_logger().info(f"Saving checkpoint at step {step}")
        t = time.perf_counter()
        algorithm_states = self._algorithm_states()
        await asyncio.to_thread(
            self.ckpt_manager.save,
            self.progress,
            step,
            algorithm_states=algorithm_states,
        )
        return time.perf_counter() - t

    def _algorithm_states(self) -> dict[str, dict[str, Any]]:
        """Snapshot small per-env algorithm state on the event-loop thread."""
        return {env.name: state for env in self.train_envs if (state := env.algorithm.state_dict())}

    def _restore_algorithm_states(self, states: dict[str, dict[str, Any]]) -> None:
        """Restore matching environments while tolerating legacy checkpoints."""
        current_names = set(self.train_envs.names)
        unknown = sorted(set(states) - current_names)
        if unknown:
            get_logger().warning(f"Ignoring checkpoint algorithm state for unknown envs: {', '.join(unknown)}")
        for env in self.train_envs:
            if state := states.get(env.name):
                env.algorithm.load_state_dict(state)

    def update_dispatch_gate(self) -> None:
        """Pause/resume the dispatcher based on how far the in-flight batch runs
        ahead of ``policy.version``. ``progress.step`` is always the batch being
        collected — advanced right after shipping — so both call sites (ship time
        here, policy update in ``on_new_version``) share one lead formula. Steps
        are 1-indexed while policy versions stay 0-indexed, so the shipped-batch
        count is ``progress.step - 1``."""
        lead = (self.progress.step - 1) - self.policy.version
        gate = self.dispatcher.dispatch_allowed
        was_set = gate.is_set()
        if lead > TARGET_LAG:
            if was_set:
                get_logger().info(
                    "Pausing dispatcher to prevent orchestrator from racing from trainer. Waiting for new policy..."
                )
                self.gate_closed_at = time.perf_counter()
            gate.clear()
        else:
            if not was_set:
                get_logger().info("Resuming dispatcher")
                if self.gate_closed_at is not None:
                    self.wait_for_policy_time += time.perf_counter() - self.gate_closed_at
                    self.gate_closed_at = None
            gate.set()

    async def on_version_pending(self, step: int) -> None:
        """No-op: the dispatch gate is re-evaluated in ``on_new_version`` once
        the new policy version is live."""

    async def on_new_version(self, step: int) -> None:
        """``VersionObserver`` hook: the watcher just advanced ``policy.version``;
        re-evaluate the dispatch gate (may resume if the trainer caught up)."""
        self.update_dispatch_gate()

    async def stop(self, *, orderly: bool = False, primary_error: BaseException | None = None) -> None:
        """Bounded best-effort teardown of all components. Has a global
        timeout so a wedged peer can't keep the process alive forever —
        training artifacts are already persisted before this is reached."""

        async def teardown() -> None:
            errors: list[Exception] = []

            async def attempt(label: str, cleanup) -> None:
                try:
                    result = cleanup()
                    if inspect.isawaitable(result):
                        await result
                except Exception as error:
                    if error is not primary_error and all(error is not prior for prior in errors):
                        errors.append(error)
                        get_logger().warning(f"Failed to clean up {label}: {error!r}")

            async def join_component(task: asyncio.Task) -> None:
                await safe_cancel(task)
                # Component-local stop methods may already have joined this
                # task and swallowed a failure that happened during shutdown.
                error = None if task.cancelled() else task.exception()
                if error is not None and error is not primary_error:
                    raise error

            if self.sender is not None:
                await attempt("training batch sender", self.sender.close)
            if self.dispatcher is not None:
                await attempt("dispatcher", self.dispatcher.stop)
            if self.watcher is not None:
                await attempt("weight watcher", self.watcher.stop)
            if self.dispatcher is not None and self.credit_audit is not None:
                await attempt("interrupted rollout deliveries", self.dispatcher.finish_audit_deliveries)
            if self.train_sink is not None:
                await attempt("train sink", self.train_sink.stop)

                def audit_tail(queued):
                    # The arrival window may include already settled rows.
                    for group in self.train_sink.pending_groups.values():
                        for rollout in group:
                            self.credit_audit.drop(rollout, "tail_incomplete_group")
                    for rollout in self.train_sink.pending_batch:
                        self.credit_audit.drop(rollout, "tail_partial_batch")
                    for rollout in queued:
                        self.credit_audit.drop(rollout, "tail_unprocessed_arrival")

                async def save_tail():
                    # Preserve independent tail arrivals even if a settled writer reported an error.
                    self.observation_window = ObservationWindow()
                    tail = list(self.train_sink.pending_rollouts)
                    queued_start = len(tail)
                    if self.dispatcher is not None:
                        while not self.dispatcher.out_q.empty():
                            returned = self.dispatcher.out_q.get_nowait()
                            if returned.kind == "train":
                                tail.append(returned)
                    if self.credit_audit is not None:
                        await attempt("rollout credit dispositions", lambda: audit_tail(tail[queued_start:]))
                    if tail:
                        await self.record_observations(tail, reason="tail", accumulate=False)

                window = self.observation_window
                await attempt("observation writer", window.wait_for_io)
                # A failed append can leave earlier parts intact. Only unaccepted work may be sealed as interrupted.
                if not window.shipment_accepted and window.path is not None:
                    await attempt(
                        "interrupted observation window", lambda: window.finish_async(disposition="interrupted")
                    )
                await attempt("unshipped observations", save_tail)
            if self.value_publisher is not None:
                await attempt("value rollout publisher", self.value_publisher.close)
                self.value_publisher = None
            if self.periodic_logger is not None:
                await attempt("periodic logger", self.periodic_logger.stop)
            if self.lag_task is not None:
                await attempt("event-loop lag monitor", lambda: safe_cancel(self.lag_task))
                self.lag_task = None
            for task in self.component_tasks:
                await attempt(f"component task {task.get_name()!r}", lambda task=task: join_component(task))
            self.component_tasks.clear()
            if self.inference_metrics is not None:
                await attempt("inference metrics", self.inference_metrics.stop)
            if getattr(self, "policy_inference", None) is not None:
                await attempt("policy inference pool", self.policy_inference.stop)
            if self.value_evaluator is not None:
                await attempt("value evaluator", self.value_evaluator.close)
                self.value_evaluator = None
            if self.train_envs is not None:
                for env in self.train_envs:
                    for pool in (*env.sampler.connected_pools, *env.algorithm.connected_pools):
                        await attempt(f"training environment pool {env.name!r}", pool.stop)
                await attempt("training environment servers", self.train_envs.shutdown)
            if self.eval_envs is not None:
                await attempt("evaluation environment servers", self.eval_envs.shutdown)
            if self.monitor is not None and self.execution_context is not None:
                await attempt("interrupted evaluation report", self.report_interrupted_evaluations)
            if self.monitor is not None:
                await attempt("monitor", self.monitor.close)
            if self.credit_audit is not None:
                await attempt(
                    "rollout credit audit", lambda: self.credit_audit.close_async(orderly=orderly and not errors)
                )
            if errors:
                raise ExceptionGroup("orchestrator cleanup failed", errors)

        task = asyncio.create_task(teardown())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + SHUTDOWN_TIMEOUT_S
        interrupted = None
        while not task.done():
            try:
                _, pending = await asyncio.wait({task}, timeout=max(0, deadline - loop.time()))
            except asyncio.CancelledError as error:
                interrupted = error
                # Skip the audit end if close has not started. If the end has
                # already been written, finish its sync while retaining the
                # cancelled terminal status for the orchestrator.
                orderly = False
                continue
            if pending:
                get_logger().warning(
                    f"Orchestrator shutdown did not complete within {SHUTDOWN_TIMEOUT_S}s; "
                    "forcing process exit. Training artifacts are already persisted."
                )
                os._exit(1)
        try:
            task.result()
        except Exception as error:
            if interrupted is not None:
                raise interrupted from error
            raise
        finally:
            if self.ckpt_manager is not None:
                self.ckpt_manager.close()
        if interrupted is not None:
            raise interrupted


@clean_exit
async def run_orchestrator(config: OrchestratorConfig) -> None:
    """Top-level entrypoint. Wrapped in ``@clean_exit`` so wandb is flushed
    on exit (success or crash); keeps that out of the class.
    """
    await Orchestrator(config).start()


def main() -> None:
    from prime_rl.utils.config import cli
    from prime_rl.utils.process import set_proc_title

    set_proc_title("Orchestrator")
    import uvloop

    uvloop.install()
    asyncio.run(run_orchestrator(cli(OrchestratorConfig)))


if __name__ == "__main__":
    main()
