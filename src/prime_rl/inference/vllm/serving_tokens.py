"""Native vLLM token serving with the pinned renderer's response representation.

Upstream owns request handling, DP routing, generation limits and streaming.
Only final token responses are adapted: literal token labels without changing
logprob numbers, compact routed-expert bytes, and cached-prefix usage details.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator, AsyncIterable
from copy import copy
from http import HTTPStatus
from typing import Any
from uuid import uuid4

from pydantic import Field
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionLogProb,
    ChatCompletionLogProbs,
    ChatCompletionLogProbsContent,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateRequest,
    GenerateResponse,
    GenerateTokensChoice,
    GenerateTokensResponse,
)
from vllm.entrypoints.scale_out.token_in_token_out.serving import ServingTokens
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, PromptTokenUsageInfo, UsageInfo
from vllm.outputs import RequestOutput

from prime_rl.inference.sampler_head import validate_full_support, vllm_sampler_head
from prime_rl.inference.vllm.routed_experts import RoutedExpertsCapture


class PrimeRlGenerateResponseChoice(GenerateTokensChoice):
    routed_experts: dict[str, Any] | None = None  # type: ignore[assignment]
    logprobs: ChatCompletionLogProbs | None = None  # type: ignore[assignment]
    sampler_head: dict | None = Field(default=None, exclude_if=lambda v: v is None)
    replay_key: str | None = Field(default=None, exclude_if=lambda v: v is None)


class PrimeRlGenerateResponse(GenerateTokensResponse):
    choices: list[PrimeRlGenerateResponseChoice]


def _renderer_logprobs(choice: GenerateTokensChoice) -> ChatCompletionLogProbs | None:
    if choice.logprobs is None:
        return None
    rows = choice.logprobs.content
    if rows is None:
        return ChatCompletionLogProbs(content=None)
    token_ids = choice.token_ids or []
    if len(rows) != len(token_ids):
        raise ValueError("Sampled token logprobs must align with response token_ids")
    content = []
    for token_id, row in zip(token_ids, rows, strict=True):
        if row.token_id != token_id:
            raise ValueError("Sampled logprob token identity does not match response token_ids")
        content.append(
            ChatCompletionLogProbsContent(
                token=f"token_id:{token_id}",
                logprob=row.logprob,
                bytes=None,
                top_logprobs=[
                    ChatCompletionLogProb(token=f"token_id:{entry.token_id}", logprob=entry.logprob, bytes=None)
                    for entry in row.top_logprobs
                ],
            )
        )
    return ChatCompletionLogProbs(content=content)


class _GenerateRoutedExpertsCapture(RoutedExpertsCapture):
    def post_process(self, response: GenerateTokensResponse) -> PrimeRlGenerateResponse:
        choices = [
            PrimeRlGenerateResponseChoice(
                **choice.model_dump(exclude={"routed_experts", "logprobs"}),
                routed_experts=self.routed_experts.get(choice.index),
                logprobs=_renderer_logprobs(choice),
            )
            for choice in response.choices
        ]
        return PrimeRlGenerateResponse(**{**response.model_dump(exclude={"choices"}), "choices": choices})


class _FinalOutputCapture:
    """Wraps a ``RequestOutput`` async generator to record the last yielded item.

    Needed so the response builder can construct a ``usage`` block from
    ``final_res.prompt_token_ids`` / ``output.token_ids`` / ``num_cached_tokens``
    after delegating iteration to upstream.
    """

    def __init__(self, source: AsyncIterable[RequestOutput]) -> None:
        # ``source`` may be any async-iterable — including
        # ``_GenerateRoutedExpertsCapture``, which exposes the protocol via
        # ``async def __aiter__`` (an async generator function) and has no
        # ``__anext__`` method. Drive it through ``async for`` rather than
        # poking ``__anext__`` directly so both shapes work.
        self._source = source
        self.final_res: RequestOutput | None = None

    async def __aiter__(self) -> AsyncGenerator[RequestOutput, None]:
        async for item in self._source:
            self.final_res = item
            yield item


def _build_usage(final_res: RequestOutput) -> UsageInfo:
    assert final_res.prompt_token_ids is not None
    num_prompt_tokens = len(final_res.prompt_token_ids)
    if final_res.encoder_prompt_token_ids is not None:
        num_prompt_tokens += len(final_res.encoder_prompt_token_ids)
    num_generated_tokens = sum(len(output.token_ids) for output in final_res.outputs)
    usage = UsageInfo(
        prompt_tokens=num_prompt_tokens,
        completion_tokens=num_generated_tokens,
        total_tokens=num_prompt_tokens + num_generated_tokens,
    )
    # Always emit cached tokens when vLLM reports any. Upstream gates this on
    # ``enable_prompt_tokens_details`` (default False) for OpenAI-API compat,
    # but ``/inference/v1/generate`` is prime-rl internal — the cache-discount
    # billing pipeline always wants the cached subset surfaced.
    if final_res.num_cached_tokens:
        usage.prompt_tokens_details = PromptTokenUsageInfo(cached_tokens=final_res.num_cached_tokens)
    return usage


class PrimeRlServingTokens(ServingTokens):
    """Preserve the renderer wire contract while upstream handles generation."""

    async def serve_tokens(self, request: GenerateRequest, raw_request=None):
        extra = request.sampling_params.extra_args or {}
        if "replay_key" in extra:
            return self.create_error_response("replay_key is assigned by the inference server")
        if "score_centering_top_k" in extra or "sampler_replay" in extra:
            try:
                request = self._prepare_sampler_evidence(request, extra)
            except ValueError as exc:
                return self.create_error_response(str(exc))
        if getattr(self, "salt_cache_by_weight_version", False):
            # A group can survive a weight update. Its caller-provided salt
            # alone would then permit a NEW turn to reuse old-weight prefixes.
            # Snapshot the version before forwarding, without clearing KV from
            # in-flight requests. Requests overlapping adoption are still
            # asynchronous; this is not an atomic engine-admission transaction.
            version = await self.engine_client.get_weight_version()
            salt = hashlib.sha256(
                json.dumps(["prime-rl-base-version-v1", version, request.cache_salt]).encode()
            ).hexdigest()
            request = request.model_copy(update={"cache_salt": salt})
        return await super().serve_tokens(request, raw_request)

    def _prepare_sampler_evidence(self, request: GenerateRequest, extra: dict) -> GenerateRequest:
        params = copy(request.sampling_params)
        if (
            request.stream
            or params.n != 1
            or request.output_mode != "tokens"
            or request.content_parts
            or request.features
        ):
            raise ValueError("Sampler evidence requires one nonstreaming text token completion")
        validate_full_support(params)
        if any(
            (
                params.allowed_token_ids,
                params.bad_words,
                params.logit_bias,
                params.structured_outputs,
                params.watermarking,
                params.trace_decode_token_ids,
                params.logprob_token_ids,
                params.thinking_token_budget is not None,
            )
        ):
            raise ValueError("Sampler evidence requires an unrestricted token distribution")
        engine_config = self.engine_client.vllm_config
        if (
            engine_config.model_config.logits_processors
            or engine_config.watermark_config is not None
            or engine_config.speculative_config is not None
        ):
            raise ValueError(
                "Sampler evidence requires ordinary decoding without custom logit processors or watermarking"
            )
        if engine_config.model_config.logprobs_mode != "processed_logprobs":
            raise ValueError("Sampler evidence requires vLLM processed_logprobs")
        if "score_centering_top_k" in extra:
            k = extra["score_centering_top_k"]
            limit = engine_config.model_config.max_logprobs
            if (
                type(k) is not int
                or k <= 0
                or (limit != -1 and k > limit)
                or k > engine_config.model_config.get_vocab_size()
            ):
                raise ValueError("score_centering_top_k must fit the vocabulary and the server's max_logprobs")
            # The pinned renderer always sends logprobs=1. Widen only the observation.
            params.logprobs = k
        if "sampler_replay" in extra:
            from prime_rl.utils.replay_files import replay_key

            if extra["sampler_replay"] is not True or not engine_config.additional_config.get("sampler_replay_dir"):
                raise ValueError("Sampler replay requires a recording inference server")
            params.extra_args = {**extra, "replay_key": replay_key(extra.get("sampler_replay_group"), uuid4())}
        return request.model_copy(update={"sampling_params": params, "return_token_ids": True})

    async def serve_tokens_full_generator(
        self,
        request: GenerateRequest,
        result_generator: AsyncGenerator[RequestOutput, None],
        request_id: str,
        model_name: str,
        request_metadata: RequestResponseMetadata,
    ) -> ErrorResponse | GenerateResponse:
        capture = _GenerateRoutedExpertsCapture(
            result_generator, start=request.sampling_params.routed_experts_prompt_start
        )
        final_capture = _FinalOutputCapture(capture)
        extra = request.sampling_params.extra_args or {}
        k = extra.get("score_centering_top_k")
        response_request = request
        if k:
            # The engine already has the K-wide request. Keep the renderer JSON small.
            response_params = copy(request.sampling_params)
            response_params.logprobs = 0
            response_request = request.model_copy(update={"sampling_params": response_params})
        response = await super().serve_tokens_full_generator(
            response_request, final_capture, request_id, model_name, request_metadata
        )
        if not isinstance(response, GenerateTokensResponse):
            return response
        response = capture.post_process(response)
        # Engine-global labels describe full base-model reloads. Adapter weights
        # have a separate lifecycle and no validated version protocol here.
        # An allocation-owned engine also advances the label at each adapter
        # adoption (/elastic_control), so once it holds an adapter the label on
        # a base-alias request names an adapter step that did not sample it.
        if (
            request.model in self.models.lora_requests
            or model_name in self.models.lora_requests
            or (getattr(self, "allocation_owned", False) and self.models.lora_requests)
        ):
            for choice in response.choices:
                choice.weight_versions = None
        if final_capture.final_res is not None:
            response.usage = _build_usage(final_capture.final_res)
        if k or "replay_key" in extra:
            final = final_capture.final_res
            if final is None or final.prompt_token_ids != request.token_ids or len(final.outputs) != 1:
                raise ValueError("Sampler evidence did not match the physical token request")
            (output,) = final.outputs
            (choice,) = response.choices
            if choice.index != output.index or list(output.token_ids) != choice.token_ids:
                raise ValueError("Sampler evidence did not match the physical completion")
            if k:
                choice.sampler_head = await asyncio.to_thread(vllm_sampler_head, output, k)
            if key := extra.get("replay_key"):
                from prime_rl.utils.replay_files import replay_capture_valid, write_metadata

                root = self.engine_client.vllm_config.additional_config["sampler_replay_dir"]
                try:
                    valid = await asyncio.to_thread(replay_capture_valid, root, key)
                except TimeoutError as exc:
                    return self.create_error_response(
                        str(exc), "SamplerReplayUnavailable", HTTPStatus.SERVICE_UNAVAILABLE
                    )
                if not valid:
                    return self.create_error_response(
                        "Sampler replay could not certify identical predictor states for this token request",
                        "SamplerReplayInvalid",
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                    )
                await asyncio.to_thread(
                    write_metadata, root, key, len(request.token_ids), [*request.token_ids, *output.token_ids]
                )
                choice.replay_key = key
        return response
