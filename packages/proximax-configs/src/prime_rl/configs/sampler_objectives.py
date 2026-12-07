"""Resolve opt-in learner evidence against the same policy workers and native sampling configs used by launch."""

import math
from typing import TYPE_CHECKING, Any

from verifiers.v1 import SamplingConfig
from verifiers.v1.configs.agent import agent_config_fields, resolve_agent

if TYPE_CHECKING:
    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import TrainEnvConfig
    from prime_rl.configs.rl import RLConfig
    from prime_rl.configs.trainer import SamplerReplayLossConfig


def validate_sampling_parameters(params: dict) -> None:
    temperature = params.get("temperature", 1.0)
    if temperature is None or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Sampler evidence requires a positive sampling temperature")
    neutral = {
        "top_p": 1,
        "min_p": 0,
        "min_tokens": 0,
        "repetition_penalty": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
        "n": 1,
    }
    for key, default in neutral.items():
        if params.get(key, default) != default:
            raise ValueError(f"Sampler evidence requires {key}={default} to score the generation distribution")
    if params.get("top_k", -1) not in (-1, 0):
        raise ValueError("Sampler evidence requires unfiltered generation top_k")
    for key in (
        "allowed_token_ids",
        "bad_words",
        "logit_bias",
        "structured_outputs",
        "watermarking",
        "trace_decode_token_ids",
        "logprob_token_ids",
        "response_format",
        "grammar",
        "regex",
        "json_schema",
    ):
        if params.get(key):
            raise ValueError(f"Sampler evidence requires an unrestricted distribution; remove {key}")
    if params.get("thinking_token_budget") is not None:
        raise ValueError("Sampler evidence requires an unrestricted thinking token budget")


def configure_requests(envs: list["TrainEnvConfig"], required: dict[str, Any]) -> None:
    for env in envs:
        if env.algo.action_loss_type != "rl":
            if "sampler_replay" in required:
                raise ValueError("Sampler Replay requires an RL-only training objective")
            continue
        if env.algo.type == "echo" and "sampler_replay" in required:
            raise ValueError("Sampler Replay requires an RL-only training objective")
        if env.address:
            raise ValueError("Sampler objectives need Proximax-managed environment workers to bind evidence to turns")
        body = env.sampling.extra_body
        extra = dict(body.get("extra_args") or {})
        if any(name in extra and extra[name] != value for name, value in required.items()):
            raise ValueError(f"{env.resolved_name}: sampling options conflict with the learner objective")
        env.sampling.extra_body = {**body, "extra_args": extra | required}
        sampling = SamplingConfig(**env.sampling.to_sampling_args())
        validate_sampling_parameters(sampling.model_dump(exclude_none=True))
        for seat in agent_config_fields(env.env).values():
            if seat.client is not None and seat.client.type != "train":
                continue
            effective = resolve_agent(seat, sampling=sampling).sampling.model_dump(exclude_none=True)
            validate_sampling_parameters(effective)
            if any(effective.get("extra_args", {}).get(name) != value for name, value in required.items()):
                raise ValueError(f"{env.resolved_name}: agent sampling settings override required sampler evidence")


def configure_centering(inference: "InferenceConfig | None", width: int) -> None:
    if inference is None:
        return  # Independently managed inference enforces the same contract on its first request.
    if inference.backend == "sglang":
        if width > 128:
            raise ValueError("SGLang score centering supports up to 128 candidates")
        return
    options = inference.vllm_extra
    maximum = options.get("max_logprobs", width)
    if maximum != -1 and maximum < width:
        raise ValueError("vLLM max_logprobs must cover the score_centering.top_k candidates")
    if options.get("logprobs_mode", "processed_logprobs") != "processed_logprobs":
        raise ValueError("Score centering needs the processed distribution that actually sampled the token")
    inference.score_centering_top_k = width


def configure_replay(config: "RLConfig", loss: "SamplerReplayLossConfig") -> None:
    if config.elastic_execution and (loss.directory is None or not loss.directory.is_absolute()):
        raise ValueError(
            "Elastic Sampler Replay requires an explicit shared absolute loss.directory for recoverable batches"
        )
    if loss.retention == "consumed" and (
        config.elastic_execution
        or config.trainer.max_concurrent_runs != 1
        or (config.slurm is not None and not config._uses_builtin_slurm_template())
    ):
        raise ValueError("Consumed replay retention requires the built-in fixed, single-run launcher")
    directory = (loss.directory or config.output_dir / "sampler-replay").absolute()
    loss.directory = directory
    config.orchestrator.sampler_replay_directory = directory
    inference = config.inference
    if inference is None:
        return
    if inference.backend != "vllm" or inference.deployment.type == "disaggregated":
        raise ValueError("Sampler Replay requires a native vLLM worker that runs both prefill and decode")
    if inference.enable_prefix_caching or inference.kv_cache_offload is not None:
        raise ValueError("Sampler Replay requires recomputing every predictor without prefix caching")
    inference.enable_prefix_caching = False
    inference.sampler_replay_directory = directory
    args = inference.to_vllm(inference.vllm_extra)
    if (
        args.tensor_parallel_size != 1
        or getattr(args, "pipeline_parallel_size", 1) != 1
        or getattr(args, "prefill_context_parallel_size", 1) != 1
        or getattr(args, "decode_context_parallel_size", 1) != 1
        or getattr(args, "enable_dbo", False)
        or getattr(args, "ubatch_size", 1) != 1
        or getattr(args, "speculative_config", None)
        or getattr(args, "quantization", None)
        or getattr(args, "enable_lora", False)
        or args.dtype not in ("auto", "bfloat16")
        or args.enable_prefix_caching
        or not args.additional_config.get("fp32_lm_head")
        or args.additional_config.get("sampler_replay_dir") != str(directory)
        or not config.trainer.model.lm_head_fp32_logits
    ):
        raise ValueError(
            "Sampler Replay requires dense BF16 inference, matched FP32 heads and a shared capture directory. "
            "It supports one complete decoder per worker, with prefix reuse and speculation disabled."
        )
