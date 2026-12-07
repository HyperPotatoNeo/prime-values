import prime_rl._compat  # noqa: F401 — patch ring_flash_attn compat before import

from contextlib import ExitStack, nullcontext
import os
import math
import time
from datetime import timedelta

# Import environment before any other imports
# ruff: noqa: I001

from prime_rl.trainer.rl.broadcast import setup_weight_broadcast
from prime_rl.utils.act_offloading import maybe_activation_offloading
import torch
import torch.distributed as dist
from torch.profiler import profile, ProfilerActivity, record_function
from prime_rl.trainer.checkpoint_owners import setup_training_owners
from prime_rl.trainer.ckpt import setup_ckpt_managers
from prime_rl.trainer.distributed.grad_norm import clip_grad_norm_
from prime_rl.trainer.multi_ckpt import setup_multi_checkpoint_manager
from prime_rl.trainer.optim import setup_optimizer, setup_multi_optimizer
from prime_rl.trainer.scheduler import setup_scheduler, setup_multi_scheduler
from prime_rl.configs.trainer import ReinforceLossConfig, SamplerReplayLossConfig, TrainerConfig
from prime_rl.trainer.rl.data import DataLoader, FakeDataLoader
from prime_rl.utils.cp import (
    configure_context_parallel,
    prepare_packed_cp,
    gather_for_cp,
    gather_for_cp_wo_grad,
    setup_cp_params,
    shard_for_cp,
)
from prime_rl.utils.logger import format_time, setup_logger
from prime_rl.trainer.rl.loss import (
    complete_token_scores,
    compute_loss,
    setup_rl_loss_fn,
    shift_tensor_left,
    shift_tensor_right,
    split_token_stream,
)
from prime_rl.trainer.rl.metrics import (
    METRIC_SCOPE_DEFINITIONS,
    accumulate_policy_provenance,
    accumulate_token_metrics,
    compute_policy_provenance,
    compute_token_metrics,
    micro_step_message,
    policy_version_reference,
    prepare_token_env_ids,
)
from prime_rl.trainer.rl.auto_prefix import (
    AutomaticBinaryPrefix,
    auto_prefix_policy,
    auto_prefix_config,
    qualified_prefix_device,
    minimum_on_data_ranks,
)
from prime_rl.trainer.binary_batch import (
    BinaryStep,
    fuse_rank_records,
    policy_prediction_targets,
    preserve_record_shift,
    record_operands,
)
from prime_rl.trainer.packed_prefix import JudgePrefixBudget, judge_prefix_layout, policy_prefix_layout
from prime_rl.trainer.rl.normalization import (
    SPARSE_OBJECTIVE_DEFINITIONS,
    UPDATE_OBJECTIVE_DEFINITIONS,
    comparable_update,
    global_policy_stream_counts,
)
from prime_rl.trainer.rl.token_export import setup_token_exporter
from prime_rl.trainer.rl.prediction_rows import dense_prediction_reason, policy_prediction_rows
from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear, restrict_lm_head_rows
from prime_rl.trainer.model import (
    forward,
    model_supports_packed_sequence_metadata,
    policy_prefix_geometry,
    policy_binary_budget,
    setup_tokenizer,
    setup_model,
    is_tt_moe_model,
    get_load_balance_stats,
)
from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep, set_hsdp_microbatch_sync
from prime_rl.trainer.perf import get_perf_counter
from prime_rl.trainer.utils import (
    build_bin_cost,
    GarbageCollection,
    MemoryProfiler,
    TensorSummaries,
    Tensors,
    export_benchmark_json,
    filter_rl_trainer_tensor_stats_for_wandb,
    get_zero_gradient_ratio,
    get_ckpt_disk_metrics,
    setup_torch_distributed,
    print_benchmark,
)
from prime_rl.trainer.world import get_world
from prime_rl.trainer.runs import setup_multi_run_manager, Progress, get_multi_run_manager
from prime_rl.trainer.models.layers.lora import set_lora_num_tokens
from prime_rl.utils.sequence import model_supports_sequence_packing, prepare_packed_sequence_metadata
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl.utils.metrics_server import HealthServer, MetricsServer, RunStats
from prime_rl.utils.monitor import setup_monitor
from prime_rl.utils.config import cli
from prime_rl.utils.process import set_proc_title
from prime_rl.utils.utils import clean_exit, to_col_format


@clean_exit
def train(config: TrainerConfig):
    with ExitStack() as cleanup:
        return _train(config, cleanup)


def _train(config: TrainerConfig, cleanup: ExitStack):
    if config.ema_parallel is not None and not config.dedicated_ema:
        raise ValueError("trainer.ema_parallel requires a dedicated EMA worker group")
    consume_replay = False
    if isinstance(config.loss, SamplerReplayLossConfig):
        from prime_rl.utils.replay_files import FIXED_CONSUMER_ENV, require_fixed_consumer, retire_records

        consume_replay = config.loss.retention == "consumed" or (
            config.loss.retention == "auto"
            and "PRIME_ELASTIC_CONTEXT" not in os.environ
            and bool(os.environ.get(FIXED_CONSUMER_ENV))
        )
    if consume_replay:
        if config.max_concurrent_runs != 1:
            raise ValueError("Consumed sampler replay requires a single fixed run")
        require_fixed_consumer(config.loss.directory, config.output_dir)
    # Setup world and logger
    world = get_world()
    elastic = None
    if "PRIME_ELASTIC_CONTEXT" in os.environ:
        from prime_rl.configs.head_resume import omitted_on_resume
        from prime_rl.utils.elastic_execution.trainer import TrainerLifecycle

        # Managed role documents are fully resolved, even on a branch with no ordinary selector.
        omitted_on_resume(config.model)
        elastic = TrainerLifecycle.for_trainer(config, rank=world.rank, world_size=world.world_size)
    checkpoint_step = None
    if elastic is None and config.max_concurrent_runs == 1 and config.ckpt is not None:
        from prime_rl.trainer.rl.head_checkpoint import bind_fixed_head

        checkpoint_step = bind_fixed_head({"trainer": config}, config)
    logger = setup_logger(
        config.log.level,
        json_logging=config.log.json_logging,
    )
    logger.info(f"Starting RL trainer in {world} in {config.output_dir}")

    # Print warning if running in benchmark mode
    if config.bench is not None:
        logger.warning(f"Running in benchmark mode (max_steps={config.max_steps})")

    # Setup the monitor
    logger.info(f"Initializing monitor ({config.wandb})")
    monitor = setup_monitor(config.wandb, output_dir=config.output_dir, run_config=config)

    # Setup heartbeat (only on rank 0)
    heart = None
    if config.heartbeat is not None and world.is_master:
        logger.info("Initializing heartbeat")
        heart = Heartbeat(config.heartbeat.url)

    # Setup metrics server (full on master, health-only on other nodes' local rank 0)
    metrics_server = None
    health_server = None
    if config.metrics_server is not None and world.local_rank == 0:
        if world.is_master:
            logger.info(f"Initializing metrics server on port {config.metrics_server.port}")
            metrics_server = MetricsServer(config.metrics_server)
            metrics_server.start()
        else:
            logger.info(f"Initializing health server on port {config.metrics_server.port}")
            health_server = HealthServer(config.metrics_server.port, config.metrics_server.host)
            health_server.start()

    # Set precision
    setup_torch_distributed(
        timeout=timedelta(seconds=config.dist_timeout_seconds), enable_gloo=config.model.fsdp_cpu_offload
    )
    # Configurable to support ROCm/AMD GPUs where reduced precision
    # matmul corrupts softmax over large vocabularies. Override via config
    # (e.g. matmul_precision = "highest") on ROCm.
    torch.set_float32_matmul_precision(config.matmul_precision)

    # Setup multi run manager and offsets (including LoRA validation/scaling hooks if applicable)
    multi_run_manager = setup_multi_run_manager(
        config.output_dir, config.max_concurrent_runs, torch.device("cuda", world.local_rank), config.model.lora
    )

    # Resolve ep="auto" to a concrete integer before creating parallel dims
    resolve_ep(config.model)
    config.validate_ema_kl()

    # Initialize parallel dimensions
    parallel_dims = get_parallel_dims(config.model)
    if elastic is not None:
        elastic.bind_metric_scope(monitor, parallel_dims, METRIC_SCOPE_DEFINITIONS)

    if config.max_concurrent_runs == 1:
        # Set up checkpoint manager for single-run
        logger.info(f"Initializing checkpoint managers ({config.ckpt})")
        ckpt_manager, weight_ckpt_manager = setup_ckpt_managers(config.output_dir, config.ckpt, config.model.lora)
        if ckpt_manager is not None:
            ckpt_manager.gradient_clipping = (config.model.ep_comm_backend, config.optim.max_norm)
            if elastic is None:
                ckpt_manager.rl_head_backend = config.model.lm_head_stats_backend
                ckpt_manager.rl_parallel_geometry = {
                    "world_size": parallel_dims.world_size,
                    "dp_replicate": parallel_dims.dp_replicate,
                    "cp": parallel_dims.cp,
                    "ep": parallel_dims.ep,
                    "cp_style": config.model.cp_style,
                    "ep_comm_backend": config.model.ep_comm_backend,
                }
            else:
                ckpt_manager.bind_state_registry(elastic.registry)

    else:
        # Multi-run uses per-run checkpointing via MultiCheckpointManager
        ckpt_manager, weight_ckpt_manager = setup_multi_checkpoint_manager(
            config.output_dir, gradient_clipping=(config.model.ep_comm_backend, config.optim.max_norm)
        )
        logger.info("Initialized multi-run checkpoint manager with shared PyTorch vocabulary-head reductions")

    # Initialize the model and tokenizer
    logger.info(f"Initializing model ({config.model})")
    loading_from_ckpt_later = config.ckpt is not None and checkpoint_step is not None
    if elastic is not None:
        loading_from_ckpt_later = elastic.context.record.get("resume_checkpoint") is not None
    model = setup_model(config.model, parallel_dims, loading_from_ckpt_later)
    centering = config.loss.score_centering if isinstance(config.loss, ReinforceLossConfig) else None
    replay = None
    if isinstance(config.loss, SamplerReplayLossConfig):
        from prime_rl.trainer.rl.sampler_replay import SamplerReplay

        if not isinstance(model, PreTrainedModelPrimeRL) or model.config.model_type != "qwen3":
            raise ValueError("Sampler replay activation boundaries require the native dense Qwen3 decoder")
        if not isinstance(model.lm_head, FusedOutputLinear) or not model.lm_head.fp32_logits:
            raise ValueError("Sampler replay requires the chunked head with FP32 projection output")
        if config.loss.directory is None:
            raise ValueError("Sampler replay requires a shared capture directory")
        replay = SamplerReplay(model.model, config.loss.atw_threshold, config.loss.directory)
    if config.enable_router_replay and not isinstance(model, PreTrainedModelPrimeRL):
        raise ValueError("Router replay requires a model with the custom implementation")

    uses_packed_cp = configure_context_parallel(model, config.model, parallel_dims)
    reference_owners = setup_training_owners(
        config,
        model,
        lambda: setup_model(config.model, parallel_dims, loading_from_ckpt_later),
        restoring_from_checkpoint=loading_from_ckpt_later,
        cp_ranks=parallel_dims.world_mesh["cp"].mesh.tolist()
        if config.dedicated_ema and parallel_dims.cp_enabled
        else None,
    )
    ema = reference_owners.get("ema_reference")
    if ema is not None and config.dedicated_ema:
        cleanup.enter_context(ema.abort_on_training_error())
    for name, owner in reference_owners.items():
        if elastic is not None:
            elastic.registry.register(name, owner)
        elif ckpt_manager is not None:
            ckpt_manager.additional_state[name] = owner

    if ema is not None and not config.dedicated_ema and parallel_dims.cp_enabled:
        from prime_rl.trainer.rl.ema import configure_reference_scoring

        ema.score_fn = configure_reference_scoring(ema.model, config.model, parallel_dims)

    if elastic is not None:
        multi_run_manager.bind_elastic_run(elastic)

    logger.info(f"Initializing tokenizer ({config.tokenizer})")
    tokenizer = setup_tokenizer(config.tokenizer)

    # Set up the loss function for the RL loss type (ce / ref_kl are fixed)
    logger.info(f"Setting up loss function ({config.loss})")
    if elastic is None:
        portable_path = (
            ckpt_manager.get_ckpt_path(checkpoint_step)
            if ckpt_manager is not None and checkpoint_step is not None
            else None
        )
        if portable_path is not None and (portable_path / "state-owners.json").exists():
            from prime_rl.trainer.checkpoint_owners import load_checkpoint_owners

            rl_loss_fn, portable_registry = load_checkpoint_owners(
                portable_path, config.loss, ckpt_manager.additional_state
            )
            ckpt_manager.bind_state_registry(portable_registry)
            ckpt_manager.portable_registry = portable_registry
        else:
            rl_loss_fn = setup_rl_loss_fn(config.loss)
    else:
        rl_loss_fn = setup_rl_loss_fn(config.loss, state_registry=elastic.registry)
        if ckpt_manager is not None:
            ckpt_manager.elastic_lifecycle = elastic
        if weight_ckpt_manager is not None:
            weight_ckpt_manager.elastic_lifecycle = elastic
        runtime_resources = elastic.validate_resources()

    # Set up the optimizer
    logger.info(f"Initializing optimizer ({config.optim})")

    if config.max_concurrent_runs == 1:
        optimizer = setup_optimizer(
            config.optim,
            list(model.named_parameters()),
            parallel_dims,
            lora=config.model.lora is not None,
            cpu_offload=config.model.optim_cpu_offload,
        )
        scheduler = setup_scheduler(optimizer, config.scheduler, config.max_steps, config.optim.lr)
    else:
        optimizer = setup_multi_optimizer(config.optim, parallel_dims)
        scheduler = setup_multi_scheduler(optimizer, config.scheduler, config.max_steps)

        # Register checkpoint loading callback at index 1 (after scheduler creation at index 0)
        def load_run_checkpoint(_optimizer, idx: int) -> None:
            ckpt_manager.load_run(idx, optimizer, scheduler)

        optimizer.register_post_creation_callback(load_run_checkpoint, index=1)

    logger.info(f"Using `{config.scheduler.type}` scheduler ({config.scheduler})")

    # Set up weight broadcast (skip when using fake data since there's no inference server)
    if config.data.fake:
        weight_broadcast = None
        logger.info("Skipping weight broadcast setup (fake data mode)")
    else:
        logger.info(f"Initializing weight broadcast ({config.weight_broadcast})")
        weight_broadcast = setup_weight_broadcast(config.output_dir, config.weight_broadcast, config.model.lora)
        if elastic is not None and weight_broadcast is not None:
            # Elastic full-weight runs stream steady-state updates over NCCL when the supervisor binds a
            # transfer port. Checkpoint and final steps (and every transition) keep the filesystem export,
            # which stays the only recovery/certification path and the gate for unsupported setups.
            ckpt_interval = config.ckpt.interval if config.ckpt else None
            weight_broadcast = elastic.wrap_weight_broadcast(
                weight_broadcast,
                model_config=config.model,
                file_step=lambda step: bool(
                    (ckpt_interval and step % ckpt_interval == 0)
                    or (config.max_steps is not None and step >= config.max_steps - 1)
                ),
                collective_timeout=config.dist_timeout_seconds,
            )

    # Optionally, resume training from a checkpoint
    progress = Progress()
    if elastic is not None:
        activated = elastic.start(
            model,
            optimizer,
            scheduler,
            progress,
            weight_broadcast=weight_broadcast,
            multi_run_manager=multi_run_manager,
            model_config=config.model,
            resource_requirements=runtime_resources,
        )
        if not activated:
            if ema is not None:
                ema.close()
            elastic.close_released(monitor, metrics_server, health_server)
            return
    elif checkpoint_step is not None:
        ckpt_manager.load(checkpoint_step, model, [optimizer], scheduler, progress)
        if type(progress.step) is not int or progress.step != checkpoint_step:
            raise ValueError(f"Trainer progress {progress.step!r} disagrees with checkpoint step {checkpoint_step}")
        # The checkpoint finished step ``checkpoint_step``; resume training at the next step.
        progress.step += 1
        logger.info(f"Resuming training from checkpoint step {checkpoint_step}")
        if weight_broadcast is not None:
            weight_broadcast.synchronize_restored_weights(model, checkpoint_step)

    if ema is not None:
        ema.bind_checkpoint_step(progress.step - 1)

    logger.info(
        f"Starting from step {progress.step} (total_tokens={progress.total_tokens}, total_samples={progress.total_samples})"
    )

    # Set up the data loader (Optionally, use a fake data loader for debugging)
    logger.info(f"Initializing data loader ({config.data})")
    policy = config.data.binary_prefix
    automatic = None
    policy_scope = auto_prefix_policy(policy, bool(loading_from_ckpt_later), progress.binary_prefix_policy)
    # Store the requested policy, never a previous machine's headroom or allocator readings.
    progress.binary_prefix_policy = policy_scope if policy_scope and auto_prefix_config(config) else None
    # CP=EP=PP=1 puts every data shard and every HSDP replica in the same dp_cp vote.
    auto_run = (
        progress.binary_prefix_policy is not None
        and ema is None
        and replay is None
        and parallel_dims.cp == parallel_dims.ep == parallel_dims.pp == 1
    )
    prefix_geometry = policy_prefix_geometry(model, config, parallel_dims, auto_binary=auto_run)
    binary_budget = (
        policy_binary_budget(model, config, prefix_geometry, auto_binary=auto_run)
        if ema is None and replay is None
        else None
    )
    if auto_run:
        from prime_rl.utils.vlm import get_language_model

        group = parallel_dims.get_mesh("dp_cp").get_group()
        qualified = binary_budget is not None and qualified_prefix_device(
            get_language_model(model).config, model.lm_head, torch.cuda.current_device()
        )
        if minimum_on_data_ranks(int(qualified), group):
            automatic = AutomaticBinaryPrefix(binary_budget, group)
        binary_budget = None  # Calibrate this allocation using its own first ordinary update.
    if binary_budget is None and automatic is None:
        prefix_geometry = None
    if progress.binary_prefix_policy is not None or policy is not None:
        logger.info(
            f"Policy prefix packing: automatic calibration={automatic is not None}, "
            f"manual binary={binary_budget is not None}"
        )
    judge_budget = None
    if progress.resolve_judge_prefix_sharing(config.data.judge_prefix_sharing, restored=bool(loading_from_ckpt_later)):
        from prime_rl.utils.vlm import get_language_model

        # Independent of inter-record fusion: the EMA always scores the original dense record.
        geometry = policy_prefix_geometry(model, config, parallel_dims, judge=True)
        qualified = (
            geometry is not None
            and binary_budget is None
            and automatic is None
            and replay is None
            and isinstance(model.lm_head, FusedOutputLinear)
            and geometry.fits_state_slots(3)
            and qualified_prefix_device(get_language_model(model).config, model.lm_head, torch.cuda.current_device())
        )
        if parallel_dims.cp == parallel_dims.ep == parallel_dims.pp == 1:
            group = parallel_dims.get_mesh("dp_cp").get_group()
            if minimum_on_data_ranks(int(qualified), group):
                judge_budget = JudgePrefixBudget(
                    geometry,
                    model.lm_head.in_features,
                    allow_extra_row=(
                        config.model.ac is not None
                        and config.model.ac.mode == "full"
                        and config.model.ac.freq == 1
                        and config.model.ac_offloading is None
                    ),
                )
        logger.info(f"Judge prompt sharing within ordinary rows: enabled={judge_budget is not None}")
    vocab_size = getattr(model.config, "vocab_size", None) or model.config.text_config.vocab_size
    log_vocab_size = math.log(vocab_size)
    policy_needs_packing_metadata = uses_packed_cp or model_supports_packed_sequence_metadata(model)
    reference_needs_packing_metadata = ema is not None and (config.dedicated_ema or parallel_dims.cp_enabled)
    pack_sequences = model_supports_sequence_packing(model)
    if config.data.fake:
        dataloader = FakeDataLoader(
            config.data.fake,
            config.model.seq_len,
            parallel_dims.get_mesh("dp").size(),
            vocab_size=vocab_size,
            pack_sequences=pack_sequences,
            completed_steps=progress.step - 1,
        )
    else:
        dataloader = DataLoader(
            config.output_dir,
            progress.step,
            parallel_dims.get_mesh("dp").size(),
            config.model.seq_len,
            config.model.cp,
            build_bin_cost(model.config),
            config.rollout_transport,
            pack_sequences=pack_sequences,
            pack_max_tokens=config.data.pack_max_tokens,
            binary_budget=binary_budget,
            judge_budget=judge_budget,
        )

    credit_journal = None
    if config.rollout_credit_audit:
        from prime_rl.trainer.rl.credit_receipt import PolicyCreditReceipt, trainer_audit_journal

        if config.data.fake or config.max_concurrent_runs != 1:
            raise ValueError("Rollout credit auditing requires a single policy run with real rollout transport")
        credit_journal = trainer_audit_journal(config.output_dir, dataloader, world, elastic)

    token_exporter = setup_token_exporter(config, parallel_dims, world, logger)

    # Project only the hidden rows whose predictions a loss or metric reads (see prediction_rows.py).
    dense_predictions = dense_prediction_reason(
        lm_head=getattr(model, "lm_head", None),
        loss_config=config.loss,
        token_export=config.enable_token_export,
        stable_packing=config.model.qwen3_5_stable_packing,
    )
    if dense_predictions is None:
        logger.info("LM head computes only the predictions consumed by losses and metrics")
    else:
        logger.info(f"LM head computes every prediction: {dense_predictions}")

    gc_handler = GarbageCollection(config.gc.interval) if config.gc else None

    # Deferred shards must accumulate in FP32 and every trainable FSDP group must
    # participate in the final backward. Keep conditional and offloaded paths eager.
    can_defer_replica_all_reduce = (
        parallel_dims.dp_replicate_enabled
        and config.model.reduce_dtype == "float32"
        and not config.model.fsdp_cpu_offload
        and config.model.vlm is None
        and config.model.lora is None
        and not config.model.fp8
        and not parallel_dims.ep_enabled
        and getattr(model.config, "model_type", None) in {"llama", "qwen3", "qwen3_5", "qwen3_5_text"}
        and config.max_concurrent_runs == 1
    )

    logger.info(f"Starting training loop (max_steps={config.max_steps or 'infinite'})")
    maybe_record_function = nullcontext
    if config.trace_path:
        logger.info(f"Tracing to {config.trace_path}")
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True).__enter__()
        maybe_record_function = record_function
    released = False
    while True:
        if elastic is not None and elastic.target_reached(config.max_steps, progress):
            break
        if automatic is not None:
            binary_budget = automatic.next_budget()
            if world.is_master:
                dataloader.packer.binary_budget = binary_budget
        # Reset peak memory stats
        torch.cuda.reset_peak_memory_stats()
        if gc_handler is not None:
            gc_handler.run(progress.step)
        is_last_step = config.max_steps is not None and progress.step == config.max_steps

        logger.debug(f"Starting training step {progress.step}")
        step_start_time = time.perf_counter()

        # Wait for the batch to be available
        logger.debug("Waiting for training batch to arrive")
        wait_for_batch_start_time = time.perf_counter()
        if elastic is None:
            dataloader.wait_for_batch()
        elif dataloader.wait_for_batch() is False:
            if elastic.park(model, optimizer, scheduler, progress):
                continue
            released = True
            break
        wait_for_batch_time = time.perf_counter() - wait_for_batch_start_time
        logger.debug(f"Waited for batch to arrive for {wait_for_batch_time:.2f} seconds")

        # Load the training batch
        logger.debug("Loading batch")
        load_data_start_time = time.perf_counter()
        micro_batches = (
            dataloader.get_batch(audit_step=progress.step) if config.rollout_credit_audit else dataloader.get_batch()
        )
        micro_steps = micro_batches
        if replay is not None and any(
            batch[key] is not None and batch[key].count_nonzero().item()
            for batch in micro_batches
            for key in ("ce_weights", "ref_kl_weights")
        ):
            raise ValueError("Sampler replay changes the forward states and requires RL-only batches")
        if binary_budget is not None:
            micro_steps = fuse_rank_records(
                micro_batches,
                binary_budget,
                device="cuda",
                group=parallel_dims.get_mesh("dp_cp").get_group(),
                local_fusion_allowed=automatic is None
                or len(micro_batches) < 2
                or automatic.available_cap() >= binary_budget.physical,
            )
        if elastic is not None:
            elastic.current_batch = dataloader.prepared_identity
        load_data_time = time.perf_counter() - load_data_start_time
        logger.debug(f"Loaded batch in {load_data_time:.2f} seconds")

        batch_size = len(micro_steps)
        # The packer distributes the same number of multimodal microbatches to every rank.
        defer_replica_all_reduce = can_defer_replica_all_reduce and all(
            b.get("mm_kwargs") is None for b in micro_batches
        )
        memory_profiler = None
        if config.memory_profiler_path is not None:
            memory_profiler = MemoryProfiler(progress.step, config.memory_profiler_path)

        forward_backward_start_time = time.perf_counter()

        # Normalize each loss component by its own global (dp_cp) token count, so every rank
        # divides by the same denominator. With a per-rank denominator, ranks with fewer loss
        # tokens implicitly upweight their per-token gradient contribution after FSDP averaging.
        # FSDP's per-rank divide is undone after the microbatch loop via
        # fsdp_gradient_divide_factor. One batched collective keeps every rank issuing the same
        # op regardless of which components its samples carry.
        policy_group = parallel_dims.get_mesh("dp_cp").get_group()
        (actor_count, judge_count, ce_count, ref_count), num_tokens, token_pairs = global_policy_stream_counts(
            micro_batches, device="cuda", group=policy_group, cp_size=parallel_dims.cp
        )
        rl_scale, ce_scale, ref_kl_scale = max(actor_count, 1), max(ce_count, 1), max(ref_count, 1)
        stream_sums = torch.zeros(3, device="cuda", dtype=torch.float64) if judge_count else None

        logger.debug(f"Starting forward and backward pass ({batch_size=})")
        tensors = Tensors()  # Used to accumulate tensor statistics across micro-batches and ranks for logging
        update_objective = 0.0 if elastic is not None else None  # this rank's float64 partial
        diagnostic_summaries = TensorSummaries()
        token_summaries = TensorSummaries(include_std=True)
        provenance_summaries = TensorSummaries()
        reference_version = policy_version_reference(
            step=progress.step, max_concurrent_runs=config.max_concurrent_runs, has_lora=config.model.lora is not None
        )
        cp_enabled = parallel_dims.cp_enabled
        cp_rank = parallel_dims.world_mesh["cp"].get_local_rank() if cp_enabled else 0
        cp_group = parallel_dims.world_mesh["cp"].get_group() if cp_enabled else None
        cp_size = parallel_dims.cp

        credit_receipt = PolicyCreditReceipt() if credit_journal is not None else None
        shared_rows = reused_positions = 0
        records = replay.batches(micro_steps, device="cuda") if replay is not None else micro_steps
        for micro_step, record in enumerate(records):
            micro_batch = record.materialize() if isinstance(record, BinaryStep) else record
            if credit_receipt is not None:
                credit_receipt.observe(micro_batch)
            input_ids = micro_batch["input_ids"].to("cuda")
            metric_env_names, metric_env_ids = prepare_token_env_ids(micro_batch["env_names"], input_ids.device)
            position_ids = micro_batch["position_ids"].to("cuda")
            packing_metadata = (
                prepare_packed_sequence_metadata(
                    micro_batch["sequence_lengths"], total_tokens=input_ids.shape[1], device=input_ids.device
                )
                if policy_needs_packing_metadata or reference_needs_packing_metadata
                else None
            )
            advantages = micro_batch["advantages"].to("cuda")
            loss_mask = micro_batch["loss_mask"].to("cuda")
            inference_logprobs = micro_batch["inference_logprobs"].to("cuda")
            ref_logprobs = micro_batch["ref_logprobs"].to("cuda") if micro_batch["ref_logprobs"] is not None else None
            rl_weights = micro_batch["rl_weights"].to("cuda") if micro_batch["rl_weights"] is not None else None
            ce_weights = micro_batch["ce_weights"].to("cuda") if micro_batch["ce_weights"] is not None else None
            ref_kl_weights = (
                micro_batch["ref_kl_weights"].to("cuda") if micro_batch["ref_kl_weights"] is not None else None
            )
            routed_experts = (
                micro_batch["routed_experts"].to("cuda") if micro_batch["routed_experts"] is not None else None
            )

            if routed_experts is None and config.enable_router_replay:
                raise ValueError(
                    "You must set `enable_return_routed_experts=True` in the inference config or pass `--enable-return-routed-experts` to vLLM server to use router replay."
                )

            if routed_experts is not None and not config.enable_router_replay:
                # we could've gotten routed experts from the inference server, but we didn't enable router replay
                routed_experts = None

            # Multimodal kwargs are an opaque per-model dict (e.g.
            # {"pixel_values": ..., "image_grid_thw": ...} for Qwen3-VL,
            # just {"pixel_values": ...} for Gemma3-VL) — we move every
            # tensor to CUDA and let the model's forward sort them.
            mm_kwargs_raw = micro_batch.get("mm_kwargs")
            mm_kwargs = {k: v.to("cuda") for k, v in mm_kwargs_raw.items()} if mm_kwargs_raw else None
            mm_token_type_ids = (
                micro_batch["mm_token_type_ids"].to("cuda")
                if micro_batch.get("mm_token_type_ids") is not None
                else None
            )

            binary = micro_batch.get("binary_prefix")
            labels, temperatures = policy_prediction_targets(input_ids, micro_batch["temperatures"].to("cuda"), binary)
            candidate_ids = sampler_head = None
            if centering is not None:
                ids = micro_batch.get("sampler_topk_ids")
                sampler_head = micro_batch.get("sampler_topk_logprobs")
                if (ids is None) != (sampler_head is None):
                    raise ValueError("Score centering requires paired sampler candidate IDs and log probabilities")
                if ids is not None:
                    if ids.shape != (*labels.shape, centering.top_k) or sampler_head.shape != ids.shape:
                        raise ValueError("Sampler top-k shape does not match the packed tokens and configured top_k")
                    if (ids < 0).any() or (ids >= vocab_size).any():
                        raise ValueError("Sampler candidate ID is outside the learner vocabulary")
                    candidate_ids = preserve_record_shift(shift_tensor_left, ids.to("cuda", dtype=torch.long), binary)
                    sampler_head = sampler_head.to("cuda")

            # VLM + CP is not supported: MRoPE requires global positions but CP shards the sequence
            if cp_enabled and mm_kwargs is not None:
                raise NotImplementedError("Context parallelism is not supported with VLM/multimodal training")

            # The reference receives the complete record before either model splits its token axis.
            select_rows = dense_predictions is None and mm_kwargs is None
            masks = (micro_batch["loss_mask"], micro_batch["ce_weights"], micro_batch["ref_kl_weights"])
            prediction_rows = (
                policy_prediction_rows(*masks, cp_rank=cp_rank, cp_size=cp_size, device=input_ids.device)
                if select_rows
                else None
            )
            if ema is not None:
                if mm_kwargs is not None or routed_experts is not None:
                    raise ValueError("EMA KL supports text-only inputs without router replay")
                finish_ema_score = ema.begin_score(
                    input_ids,
                    position_ids,
                    labels=labels,
                    temperature=temperatures,
                    packing_metadata=packing_metadata,
                    prediction_rows=(
                        policy_prediction_rows(*masks, device=input_ids.device)
                        if select_rows and cp_enabled
                        else prediction_rows
                    ),
                    expected_version=progress.step - 1,
                )
                if not policy_needs_packing_metadata:
                    packing_metadata = None

            packed_cp = None
            if cp_enabled:
                if uses_packed_cp:
                    packed_cp = prepare_packed_cp(model, packing_metadata, cp_group)
                input_ids, forward_position_ids = setup_cp_params(
                    input_ids,
                    position_ids,
                    cp_rank,
                    cp_size,
                    cp_group,
                    cp_style=config.model.cp_style,
                    packing_metadata=packed_cp or packing_metadata,
                )
                packing_metadata = (
                    packing_metadata.for_cp(cp_rank, cp_size)
                    if packing_metadata is not None and packed_cp is None
                    else None
                )
                labels = shard_for_cp(labels, cp_rank=cp_rank, cp_world_size=cp_size)
                temperatures = shard_for_cp(temperatures, cp_rank=cp_rank, cp_world_size=cp_size)
                if candidate_ids is not None:
                    candidate_ids = shard_for_cp(candidate_ids, cp_rank=cp_rank, cp_world_size=cp_size)
                if routed_experts is not None:
                    routed_experts = shard_for_cp(routed_experts, cp_rank=cp_rank, cp_world_size=cp_size)
            else:
                forward_position_ids = position_ids

            if config.model.lora:
                lora_num_tokens = micro_batch["lora_num_tokens"].to("cuda")
                if cp_enabled:
                    chunk_size = input_ids.shape[1]
                    # Convert to cumsum, adjust for CP chunk, convert back to num_tokens
                    cu_offsets = lora_num_tokens.cumsum(dim=0, dtype=torch.int32)
                    adjusted_cu = torch.clip(cu_offsets - chunk_size * cp_rank, min=0, max=chunk_size)
                    lora_num_tokens = torch.diff(
                        adjusted_cu, prepend=torch.tensor([0], device=adjusted_cu.device, dtype=adjusted_cu.dtype)
                    )
                set_lora_num_tokens(lora_num_tokens)

            prefix_layout = (
                policy_prefix_layout(micro_batch, model_geometry=prefix_geometry, device=input_ids.device)
                if binary is not None
                else None
            )
            if binary is None and judge_budget is not None:
                prefix_layout = judge_prefix_layout(micro_batch, judge_budget, input_ids.device)
            if prefix_layout is not None:
                shared_rows += 1
                reused_positions += prefix_layout.occurrences.numel() - prefix_layout.representatives.numel()
            # Forward pass with per-token temperatures
            with (
                maybe_record_function("forward"),
                maybe_activation_offloading(config.model.ac_offloading, model),
                restrict_lm_head_rows(model, prediction_rows),
            ):
                out = forward(
                    model,
                    input_ids,
                    forward_position_ids,
                    labels=labels,
                    temperature=temperatures,
                    mm_kwargs=mm_kwargs,
                    mm_token_type_ids=mm_token_type_ids,
                    routed_experts=routed_experts,
                    packing_metadata=packing_metadata,
                    packed_cp=packed_cp,
                    prefix_layout=prefix_layout,
                    candidate_ids=candidate_ids,
                )

            complete_token_scores(out, labels, temperatures, with_entropy=True, candidate_ids=candidate_ids)

            if cp_enabled:
                out["logprobs"] = gather_for_cp(out["logprobs"], cp_group)
                out["entropy"] = gather_for_cp_wo_grad(out["entropy"], cp_size, cp_group)
                if candidate_ids is not None:
                    out["topk_logprobs"] = gather_for_cp(out["topk_logprobs"], cp_group)

            # This is not really necessary as the first token should be masked out, but we do it anyway to be sure
            out["logprobs"] = preserve_record_shift(
                shift_tensor_right, out["logprobs"], binary, pad_value=-log_vocab_size
            )
            out["entropy"] = preserve_record_shift(shift_tensor_right, out["entropy"], binary, pad_value=log_vocab_size)

            # Compute loss
            sequence_lengths = micro_batch["sequence_lengths"]
            operands = dict(
                trainer_logprobs=split_token_stream(out["logprobs"], sequence_lengths),
                inference_logprobs=split_token_stream(inference_logprobs, sequence_lengths),
                ref_logprobs=split_token_stream(ref_logprobs, sequence_lengths),
                advantages=split_token_stream(advantages, sequence_lengths),
                loss_mask=split_token_stream(loss_mask, sequence_lengths),
                rl_weights=split_token_stream(rl_weights, sequence_lengths),
                ce_weights=split_token_stream(ce_weights, sequence_lengths),
                ref_kl_weights=split_token_stream(ref_kl_weights, sequence_lengths),
            )
            if micro_batch.get("judge_loss_weights") is not None:
                operands["judge_loss_weights"] = micro_batch["judge_loss_weights"]
            if ema is not None:
                reference_scores = finish_ema_score()
                if reference_scores.shape != out["logprobs"].shape:
                    raise ValueError("EMA scores and gathered policy log probabilities must cover the same token rows")
                operands["ema_ref_logprobs"] = split_token_stream(reference_scores, sequence_lengths)
            if candidate_ids is not None:
                policy_head = preserve_record_shift(shift_tensor_right, out["topk_logprobs"], binary)
                operands["trainer_topk_logprobs"] = split_token_stream(policy_head, sequence_lengths)
                operands["sampler_topk_logprobs"] = split_token_stream(sampler_head, sequence_lengths)
            if replay is not None:
                members = loss_mask if rl_weights is None else loss_mask & (rl_weights != 0)
                trust = replay.weights(members)
                # ATW scales the numerator only. Zero-trust members remain in global rl_scale.
                operands["replay_weights"] = split_token_stream(trust, sequence_lengths)
                tensors["replay/distance"].append(replay.distance[members].detach().cpu())
            # Legacy telemetry reports one loss per physical record. Keep the two original
            # numerators distinct until the single shared backward.
            results = [
                compute_loss(
                    **fields,
                    rl_loss_fn=rl_loss_fn,
                    rl_scale=rl_scale,
                    ce_scale=ce_scale,
                    ref_kl_scale=ref_kl_scale,
                    judge_scale=judge_count,
                )
                for fields in record_operands(operands, binary)
            ]
            loss = results[0][0] if binary is None else results[0][0] + results[1][0]

            if defer_replica_all_reduce:
                set_hsdp_microbatch_sync(model, micro_step, batch_size)
            with maybe_record_function("backward"):
                loss.backward()
            if replay is not None:
                replay.release()

            loss_cpu = (
                loss.detach().reshape(1) if binary is None else torch.stack([value.detach() for value, _ in results])
            ).to("cpu")
            tensors["loss"].append(loss_cpu)
            if update_objective is not None:
                for value in loss_cpu.tolist():
                    update_objective += value
            mismatch_kl, mismatch_mask = accumulate_token_metrics(
                token_summaries,
                diagnostic_summaries,
                entropy=out["entropy"],
                trainer_logprobs=out["logprobs"],
                inference_logprobs=inference_logprobs,
                loss_mask=loss_mask,
                rl_weights=rl_weights,
                ref_kl_weights=ref_kl_weights,
                env_names=metric_env_names,
                env_ids=metric_env_ids,
            )
            accumulate_policy_provenance(
                provenance_summaries,
                token_policy_versions=micro_batch.get("token_policy_versions"),
                eligible_mask=mismatch_mask,
                reference_version=reference_version,
                observe=cp_rank == 0,
                mismatch_kl=mismatch_kl,
            )

            token_exporter.export(
                progress.step,
                micro_step,
                micro_batch,
                out,
                sequence_lengths,
                config.loss,
            )

            load_balance_stats = {}
            if is_tt_moe_model(model):
                load_balance_stats = get_load_balance_stats(model)
                for k, v in load_balance_stats.items():
                    if v is not None:
                        tensors[k].append(v)

            # Add loss tensors to tensor dict for logging purposes
            for _, loss_tensors in results:
                if stream_sums is not None:
                    stream_sums += torch.stack(
                        [loss_tensors.pop(key) for key in ("actor_loss_raw", "judge_loss_raw", "judge_loss_weighted")]
                    )
                for key, loss_tensor in loss_tensors.items():
                    if key.startswith(
                        (
                            "importance_ratio/",
                            "log_importance_ratio/",
                            "loss_mismatch_kl/",
                            "ref_kl/importance_ratio/",
                            "ref_kl/log_importance_ratio/",
                            "ref_kl/loss_mismatch_kl/",
                        )
                    ):
                        diagnostic_summaries.add(key, loss_tensor)
                    else:
                        tensors[key].append(loss_tensor.detach().to("cpu"))

            logger.opt(lazy=True).debug(
                "{}",
                lambda: micro_step_message(
                    micro_step,
                    batch_size,
                    loss,
                    out["entropy"],
                    loss_mask,
                    mismatch_kl,
                    mismatch_mask,
                    load_balance_stats,
                ),
            )

        if prefix_geometry is not None or judge_budget is not None:
            logger.info(
                f"Policy step {progress.step}, rank {world.rank}: shared prefixes on {shared_rows}/{batch_size} "
                f"microbatches, reusing {reused_positions} backbone token positions"
            )
        if config.enable_token_export:
            dist.barrier()
            ready_run_ids = {
                multi_run_manager.idx_2_id[idx]
                for idx in multi_run_manager.ready_to_update_idxs
                if idx in multi_run_manager.idx_2_id
            }
            token_exporter.mark_stable(ready_run_ids)

        # compute_loss already divided by the global token count. Undo FSDP's per-rank averaging
        # across dp_cp so the final gradient is the true per-token mean over the global batch.
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(parallel_dims.fsdp_gradient_divide_factor)

        # Optionally, clip the gradients
        grad_norm: torch.Tensor | None = None
        if config.optim.max_norm is not None:
            grad_norm = clip_grad_norm_(
                model.parameters(),
                max_norm=config.optim.max_norm,
                parallel_dims=parallel_dims,
                ep_comm_backend=config.model.ep_comm_backend,
            )
            if grad_norm.device.type == "cpu":
                grad_norm = grad_norm.to(torch.device("cuda"))

        zero_grad_ratio = get_zero_gradient_ratio(model.parameters(), parallel_dims.dp_replicate)

        # Update the model parameters
        optimizer.step()
        credit_optimizer_returned_ns = time.time_ns() if credit_receipt is not None else None
        optimizer.zero_grad()

        # Update learning rate scheduler
        scheduler.step()
        if automatic is not None and not shared_rows:
            automatic.observe_ordinary(
                torch.cuda.max_memory_allocated(), max(b["input_ids"].numel() for b in micro_batches)
            )

        if config.max_concurrent_runs == 1:
            current_lr = optimizer.param_groups[0]["lr"]
        else:
            current_lr = optimizer.get_current_lr()
        forward_backward_time = time.perf_counter() - forward_backward_start_time

        # Broadcast the model just produced (policy v{progress.step}) so the orchestrator can
        # sample its next step from it. Skip the final NCCL broadcasts: with a 1-step async barrier
        # the orchestrator's last step uses the trainer's penultimate ckpt, so they have no receiver
        # (the inference NCCL group is torn down). Filesystem broadcast still writes them so we can
        # resume from the broadcast directory.
        if weight_broadcast is None:
            broadcast_weights_time = 0
        else:
            nccl_broadcast_unused = (
                config.weight_broadcast.type == "nccl"
                and config.max_steps is not None
                and progress.step >= config.max_steps - 1
            )
            if not nccl_broadcast_unused:
                broadcast_weights_start_time = time.perf_counter()
                weight_broadcast.broadcast_weights(model, step=progress.step)
                broadcast_weights_time = time.perf_counter() - broadcast_weights_start_time
                # Clean up old broadcast directories (unless at ckpt interval if using filesystem weight broadcast)
                if config.weight_broadcast.type == "filesystem":
                    interval_to_keep = config.ckpt and config.ckpt.interval
                    weight_broadcast.maybe_clean(interval_to_keep)
            else:
                broadcast_weights_time = 0
                logger.info(f"Not publishing policy v{progress.step} over NCCL: no rollout step remains to sample it")
                # Usually the broadcast will set this. If broadcast is skipped, we need to reset this here.
                for idx in multi_run_manager.used_idxs:
                    multi_run_manager.ready_to_update[idx] = False

        # The EMA follows every optimizer step, published or not, and still runs after the publication.
        if ema is not None:
            ema.update(model, progress.step)

        # Include this completed step in the counters saved with its checkpoint.
        progress.total_tokens += num_tokens
        # Checkpoint progress historically counts consumed physical records.
        progress.total_samples += len(micro_batches)

        if credit_receipt is not None:
            credit_fields = dict(
                optimizer_step=progress.step,
                optimizer_returned_ns=credit_optimizer_returned_ns,
                rank=dataloader.dp_rank,
                world_size=parallel_dims.get_mesh("dp").size(),
                cp_size=cp_size,
                # Preserve the three-component coverage checksum for historical readers.
                denominators=(max(1, actor_count + judge_count), ce_scale, ref_kl_scale),
                rl_stream_counts={"actor": actor_count, "judge": judge_count} if judge_count else None,
            )
        tensor_stats = None
        if config.rollout_credit_audit and elastic is not None:
            # Move the existing post-optimizer world rendezvous BEFORE a periodic save.
            # _state_cut then fsyncs each observed DP shard before certifying the checkpoint.
            tensor_stats = tensors.compute_stats(update_objective=update_objective)
            if credit_receipt is not None:
                credit_receipt.commit(
                    credit_journal,
                    **credit_fields,
                    elastic_batch=dataloader.prepared_identity,
                    branch_id=elastic.context.record.get("branch_id"),
                )

        # Checkpoint the step we just finished (model = policy v{progress.step}).
        if config.max_concurrent_runs > 1:
            # Multi-run: save per-run checkpoints every step (interval-gated inside
            # MultiCheckpointManager); there is no after-loop final save for multi-run.
            save_ckpt_start_time = time.perf_counter()
            ckpt_manager.save(optimizer, scheduler)
            save_ckpt_time = time.perf_counter() - save_ckpt_start_time
        elif (
            ckpt_manager is not None
            and (config.ckpt and config.ckpt.interval)
            # the last step is written once after the loop (final ckpt), so skip it here
            and not is_last_step
            and progress.step % config.ckpt.interval == 0
        ):
            save_ckpt_time = 0
            # The optional paired write touches a different directory. Both proofs
            # finish before this update's canonical progress row can be committed.
            portable_weights = (
                (weight_ckpt_manager, tokenizer)
                if elastic is not None and weight_ckpt_manager is not None and not config.ckpt.weights_only
                else None
            )

            if not config.ckpt.weights_only:
                # Single-run: Save full checkpoint
                logger.info(f"Saving checkpoint at step {progress.step}")
                save_ckpt_start_time = time.perf_counter()
                ckpt_manager.save(
                    progress.step, model, [optimizer], scheduler, progress, portable_weights=portable_weights
                )
                save_ckpt_time += time.perf_counter() - save_ckpt_start_time

            ckpt_manager.maybe_clean()

            # Save weight checkpoint
            if weight_ckpt_manager is not None and portable_weights is None:
                logger.info(f"Saving weight checkpoint at step {progress.step}")
                save_ckpt_start_time = time.perf_counter()
                weight_ckpt_manager.save(progress.step, model, tokenizer)
                save_ckpt_time += time.perf_counter() - save_ckpt_start_time
            if weight_ckpt_manager is not None:
                weight_ckpt_manager.maybe_clean()
        else:
            save_ckpt_time = 0

        # Optionally, dump memory snapshot
        if memory_profiler is not None:
            memory_profiler.step()

        # Synchronize the tensor metrics across all steps and ranks. Elastic mark_completed relies
        # on this world-group gather being after optimizer.step on every rank (keep this order).
        if tensor_stats is None:
            tensor_stats = tensors.compute_stats(update_objective=update_objective)
        if consume_replay:
            # All ranks have now finished backward and the optimizer step. Fixed
            # restarts discard inputs after the restored cursor and sample afresh.
            require_fixed_consumer(config.loss.directory, config.output_dir)
            consumed_keys = {
                key for batch in micro_batches for key in (batch.get("replay_keys") or ()) if key is not None
            }
            retire_records(config.loss.directory, consumed_keys)
        stream_metrics = {}
        if stream_sums is not None:
            dist.all_reduce(stream_sums, group=policy_group)
            actor_sum, judge_sum, weighted_judge_sum = stream_sums.tolist()
            stream_metrics = {
                "loss/actor_rl_tokens": actor_count,
                "loss/judge_rl_tokens": judge_count,
                "loss/actor_rl_numerator": actor_sum,
                "loss/judge_rl_numerator": judge_sum,
                "loss/weighted_judge_rl_numerator": weighted_judge_sum,
            }
            tensor_stats.update(stream_metrics)
        if update_objective is not None:
            # The same numbers, under the same names, reach the tensor stats and the update envelope.
            comparable = comparable_update(tensor_stats["loss/update_objective"], rl_scale, ce_scale, ref_kl_scale)
            comparable.update(stream_metrics)
            tensor_stats.update(comparable)
            tensor_stats["loss/legacy_microbatch_population"] = len(micro_batches) * world.world_size
        tensor_stats.update(compute_token_metrics(token_summaries, diagnostic_summaries))
        tensor_stats.update(compute_policy_provenance(provenance_summaries))
        if ema is not None:
            tensor_stats["ema/updates"] = ema.updates
            tensor_stats["ema/last_publication"] = ema.last_publication

        # Compute step metrics
        perf_counter = get_perf_counter(model, config.model.seq_len)
        throughput = perf_counter.get_step_tokens_per_second(num_tokens, forward_backward_time)
        mfu = perf_counter.get_step_mfu(num_tokens, forward_backward_time, attention_token_pairs=token_pairs)
        peak_memory = torch.cuda.max_memory_reserved() / 1024**3  # GiB

        # Log step metrics
        step_time = time.perf_counter() - step_start_time
        step_message = f"Step {progress.step} | {format_time(step_time):>7} | Loss {tensor_stats['loss/mean']:.4f} | Entropy {tensor_stats['entropy/all/mean']:.4f}"
        if "mismatch_kl/all/mean" in tensor_stats:
            step_message += f" | Mismatch KL {tensor_stats['mismatch_kl/all/mean']:.4f}"
        if grad_norm is not None:
            step_message += f" | Grad. Norm {grad_norm:.4f}"
        step_message += f" | LR {current_lr:.2e} | Throughput {throughput:.0f} tokens/s | MFU {mfu:.1f}% | Peak Mem. {peak_memory:.1f} GiB"
        if "max_vio/mean" in tensor_stats:
            step_message += f" | Max Vio {tensor_stats['max_vio/mean']:.4f}"
        if "routing_confidence/mean" in tensor_stats:
            step_message += f" | Routing Conf. {tensor_stats['routing_confidence/mean']:.4f}"
        logger.success(step_message)

        # Log performance metrics
        perf_metrics = {
            "perf/throughput": throughput,
            "perf/throughput_per_gpu": throughput / world.world_size,
            "perf/mfu": mfu,
            "perf/peak_memory": peak_memory,
            "step": progress.step,
        }
        monitor.log(perf_metrics, step=progress.step)

        # Log optimizer metrics
        optim_metrics = {
            "optim/lr": current_lr,
            "optim/zero_grad_ratio": zero_grad_ratio,
            "step": progress.step,
        }
        if grad_norm is not None:
            optim_metrics["optim/grad_norm"] = grad_norm.item()
        monitor.log(optim_metrics, step=progress.step)

        # Compute derived metrics
        entropy_mean = tensor_stats.get("entropy/all/mean", 0.0)
        mismatch_kl_mean = tensor_stats.get("mismatch_kl/all/mean")
        if mismatch_kl_mean is not None and entropy_mean > 0:
            tensor_stats["kl_ent_ratio/mean"] = mismatch_kl_mean / entropy_mean

        tensor_stats["step"] = progress.step
        monitor.log_filtered(tensor_stats, step=progress.step, provider_filter=filter_rl_trainer_tensor_stats_for_wandb)

        # Log time metrics
        time_metrics = {
            "time/step": step_time,
            "time/wait_for_batch": wait_for_batch_time,
            "time/load_data": load_data_time,
            "time/broadcast_weights": broadcast_weights_time,
            "time/save_ckpt": save_ckpt_time,
            "time/forward_backward": forward_backward_time,
            "step": progress.step,
        }
        monitor.log(time_metrics, step=progress.step)

        # Log disk metrics
        disk_metrics = get_ckpt_disk_metrics(config.output_dir)
        disk_metrics["step"] = progress.step
        monitor.log(disk_metrics, step=progress.step)

        # Update Prometheus metrics if configured
        if metrics_server is not None:
            metrics_server.update(
                step=progress.step,
                loss=tensor_stats["loss/mean"],
                throughput=throughput,
                grad_norm=grad_norm.item() if grad_norm is not None else None,
                peak_memory_gib=peak_memory,
                learning_rate=current_lr,
                mfu=mfu,
                entropy=tensor_stats.get("entropy/all/mean", 0.0),
                mismatch_kl=tensor_stats.get("mismatch_kl/all/mean", 0.0),
                zero_grad_ratio=zero_grad_ratio,
            )
            # Update run/LoRA metrics
            multi_run_manager = get_multi_run_manager()
            runs_discovered = len(list(config.output_dir.glob("run_*")))
            run_stats = []
            for idx in multi_run_manager.used_idxs:
                run_id = multi_run_manager.idx_2_id[idx]
                run_progress = multi_run_manager.progress[idx]
                if config.max_concurrent_runs == 1:
                    lr = optimizer.param_groups[0]["lr"]
                else:
                    lr = optimizer.get_current_lr(idx) if optimizer.optimizers[idx] else 0.0
                run_stats.append(
                    RunStats(
                        run_id=run_id,
                        step=run_progress.step,
                        total_tokens=run_progress.total_tokens,
                        learning_rate=lr,
                        ready=multi_run_manager.ready_to_update[idx],
                    )
                )
            metrics_server.update_runs(
                runs_discovered=runs_discovered,
                runs_max=multi_run_manager.max_runs,
                run_stats=run_stats,
            )

        # Send heartbeat if configured
        if heart is not None:
            heart.beat()

        if elastic is not None:
            elastic.complete_update(
                monitor,
                progress.step,
                dataloader.prepared_identity,
                {
                    **comparable,
                    **(SPARSE_OBJECTIVE_DEFINITIONS if judge_count else UPDATE_OBJECTIVE_DEFINITIONS),
                    "loss/logical_judge_rl_tokens": judge_count // cp_size,
                },
            )
        elif credit_receipt is not None:
            credit_receipt.commit(credit_journal, **credit_fields)
        if is_last_step:
            break
        progress.step += 1

    if config.trace_path:
        prof.__exit__(None, None, None)
        config.trace_path.mkdir(parents=True, exist_ok=True)
        trace_file = str(config.trace_path / f"trace_{dist.get_rank()}.json.gz")
        logger.info(f"Saving trace to {trace_file}")
        prof.export_chrome_trace(trace_file)
        logger.info(f"Saved trace to {trace_file}")

    token_exporter.close()

    if released:
        if credit_journal is not None:
            credit_journal.sync()
            credit_journal.close()
        if ema is not None:
            ema.close()
        elastic.close_released(monitor, metrics_server, health_server)
        logger.info("Elastic trainer released at a completed-update boundary")
        return

    # Write final checkpoint (only for single-run mode; multi-run checkpoints are managed by MultiCheckpointManager)
    if config.max_concurrent_runs == 1 and ckpt_manager is not None:
        if not (config.ckpt and config.ckpt.weights_only):
            logger.info("Writing final checkpoint")
            ckpt_manager.save(progress.step, model, [optimizer], scheduler, progress)
        ckpt_manager.maybe_clean()

    if config.max_concurrent_runs == 1 and weight_ckpt_manager is not None:
        logger.info("Writing final weight checkpoint")
        weight_ckpt_manager.save(progress.step, model, tokenizer)
        weight_ckpt_manager.maybe_clean()

    if elastic is None:
        logger.info(f"Peak memory: {max(to_col_format(monitor.history)['perf/peak_memory']):.1f} GiB")
    else:
        peak_memory = to_col_format(monitor.history).get("perf/peak_memory", [])
        if peak_memory:
            logger.info(f"Peak memory: {max(peak_memory):.1f} GiB")
    logger.success("RL trainer finished!")

    # Stop metrics/health server if configured
    if metrics_server is not None:
        metrics_server.stop()
    if health_server is not None:
        health_server.stop()

    # Optionally, print benchmark table and export JSON
    if config.bench is not None and world.is_master:
        history = to_col_format(monitor.history)
        print_benchmark(history)
        if config.bench.output_json:
            export_benchmark_json(history, config.bench.output_json)
            logger.info(f"Benchmark results written to {config.bench.output_json}")

    if credit_journal is not None:
        credit_journal.sync()
        credit_journal.close()
    if ema is not None:
        ema.close()
    if elastic is not None:
        elastic.finalize(monitor, next_step=progress.step + 1)


def main():
    """Main entry-point for RL trainer. Run using `uv run trainer`"""
    set_proc_title("Trainer")
    train(cli(TrainerConfig))


if __name__ == "__main__":
    main()
