"""Wire contract for the Proximax SGLang RL front-end.

Pure validation and translation between the Proximax token-in/token-out contract and
the native SGLang engine arguments and results. No I/O and no SGLang imports live here.
"""

import hashlib
import ipaddress
import json
import math
import re
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from prime_rl.configs.inference_backend import NATIVE_MIN_POSITIVE_TEMPERATURE, SGLANG_MAX_INFERENCE_RANKS

INITIAL_WEIGHT_VERSION = "default"
INITIALIZE_LOADER = "prime_rl.inference.sglang.receiver.initialize"
APPLY_LOADER = "prime_rl.inference.sglang.receiver.apply"

STOCHASTIC_TOP_ONE = "prime_rl_stochastic_top_one"

MAX_PROMPT_TOKENS = 2_000_000
MAX_TOKEN_ID = 2**31 - 1
MAX_NEW_TOKENS = 1_000_000
MAX_TOP_LOGPROBS = 20
MAX_STOP_COUNT = 32
MAX_STOP_LEN = 256
MAX_STOP_TOKEN_IDS = 256
MAX_WORLD_SIZE = SGLANG_MAX_INFERENCE_RANKS
MAX_WEIGHT_VERSION = 2**63 - 1
LOGPROB_TOLERANCE = 1e-3

_REQUEST_ID_RE = re.compile("^[A-Za-z0-9._:-]{1,128}$")
_HOSTNAME_RE = re.compile("^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")

# Sampling fields that only change detokenized text or streaming, never tokens.
_TEXT_ONLY_FIELDS = frozenset({"detokenize", "include_stop_str_in_output", "output_kind", "skip_clone"})
# Sampling fields tolerated only at the value that disables them.
_DISABLED_VALUES = {
    "bad_words": ([],),
    "logit_bias": ({},),
    "allowed_token_ids": ([],),
    "logits_processors": ([],),
}


class ProtocolError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def invalid(message: str) -> ProtocolError:
    return ProtocolError(400, "invalid_request", message)


def unsupported(message: str) -> ProtocolError:
    return ProtocolError(400, "unsupported_feature", message)


def conflict(message: str) -> ProtocolError:
    return ProtocolError(409, "conflict", message)


def native_contract(message: str) -> ProtocolError:
    return ProtocolError(502, "native_contract_violation", message)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a JSON number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("must be finite")
    return value


Number = Annotated[float, BeforeValidator(_number)]


def _drop_nulls(data: Any) -> Any:
    if isinstance(data, dict):
        return {key: value for key, value in data.items() if value is not None}
    return data


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _clip(value: Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


# ----------------------------------------------------------------------
# Admin requests
# ----------------------------------------------------------------------
class InitBroadcasterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: StrictStr
    port: StrictInt = Field(ge=1, le=65535)
    rank_offset: StrictInt = Field(ge=0, le=MAX_WORLD_SIZE)
    inference_world_size: StrictInt = Field(ge=1, le=MAX_WORLD_SIZE)
    timeout: StrictInt = Field(ge=1, le=86400)
    quantize_in_weight_transfer: StrictBool = False

    @field_validator("host")
    @classmethod
    def _host(cls, value: str) -> str:
        try:
            ipaddress.ip_address(value)
            return value
        except ValueError:
            pass
        if not _HOSTNAME_RE.match(value):
            raise ValueError("host must be an IP literal or a DNS hostname")
        return value


class UpdateWeightsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weight_dir: StrictStr | None = Field(default=None, max_length=4096)
    weight_version: StrictInt = Field(ge=0, le=MAX_WEIGHT_VERSION)


def build_group_config(request: InitBroadcasterRequest, *, tp_size: int) -> dict:
    """Validated, fixed-shape content of the per-replica group file."""
    if request.quantize_in_weight_transfer:
        raise unsupported("quantize_in_weight_transfer is not supported by the SGLang receiver front-end")
    if request.rank_offset % tp_size != 0:
        raise invalid("rank_offset %d is not aligned to this replica TP size %d" % (request.rank_offset, tp_size))
    if request.rank_offset + tp_size > request.inference_world_size:
        raise invalid(
            "rank_offset %d + TP %d exceeds inference_world_size %d"
            % (request.rank_offset, tp_size, request.inference_world_size)
        )
    return {
        "host": request.host,
        "port": request.port,
        "rank_offset": request.rank_offset,
        "inference_world_size": request.inference_world_size,
        "timeout": request.timeout,
        "tp": tp_size,
    }


# ----------------------------------------------------------------------
# Generation request
# ----------------------------------------------------------------------
class SamplingParams(BaseModel):
    model_config = ConfigDict(extra="allow")

    n: StrictInt = 1
    max_tokens: StrictInt | None = Field(default=None, ge=1, le=MAX_NEW_TOKENS)
    min_tokens: StrictInt = Field(default=0, ge=0, le=MAX_NEW_TOKENS)
    temperature: Number = Field(default=1.0, ge=0.0)
    top_p: Number = Field(default=1.0, gt=0.0, le=1.0)
    top_k: StrictInt = Field(default=0, ge=-1)
    min_p: Number = Field(default=0.0, ge=0.0, le=1.0)
    presence_penalty: Number = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: Number = Field(default=0.0, ge=-2.0, le=2.0)
    repetition_penalty: Number = Field(default=1.0, gt=0.0, le=2.0)
    seed: StrictInt | None = Field(default=None, ge=-(2**63), le=2**64 - 1)
    stop: StrictStr | list[StrictStr] | None = None
    stop_token_ids: list[StrictInt] | None = Field(default=None, max_length=MAX_STOP_TOKEN_IDS)
    ignore_eos: StrictBool = False
    skip_special_tokens: StrictBool = True
    spaces_between_special_tokens: StrictBool = True
    # Proximax sets this on policy rollouts. This endpoint always emits sampled token IDs.
    return_token_ids: StrictBool = True
    # The renderer sends this offset on bridged turns even when expert routing is disabled.
    routed_experts_prompt_start: StrictInt = Field(default=0, ge=0)
    logprobs: StrictInt | None = Field(default=None, ge=0, le=MAX_TOP_LOGPROBS)

    prompt_logprobs: StrictInt | None = Field(default=None, ge=0, le=MAX_TOP_LOGPROBS)
    extra_args: dict[str, Any] | None = None

    @property
    def sampler_head_width(self) -> int:
        return self.extra_args.get("score_centering_top_k", 0) if self.extra_args else 0

    @model_validator(mode="before")
    @classmethod
    def _nulls_mean_default(cls, data: Any) -> Any:
        return _drop_nulls(data)


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    request_id: StrictStr | None = None
    token_ids: list[StrictInt] = Field(min_length=1, max_length=MAX_PROMPT_TOKENS)
    sampling_params: SamplingParams
    model: StrictStr | None = None
    return_token_ids: StrictBool = False
    stream: StrictBool = False
    cache_salt: StrictStr | None = Field(default=None, max_length=512)
    priority: StrictInt = 0

    @model_validator(mode="before")
    @classmethod
    def _nulls_mean_default(cls, data: Any) -> Any:
        return _drop_nulls(data)

    @field_validator("token_ids")
    @classmethod
    def _token_range(cls, value: list[int]) -> list[int]:
        if min(value) < 0 or max(value) > MAX_TOKEN_ID:
            raise ValueError("token ids are out of range")
        return value


def derive_cache_salt(weight_version: str, cache_salt: str | None) -> str:
    """Fixed-charset salt: caller text never reaches the native server verbatim."""
    material = json.dumps(["prime-rl-sglang-salt-v1", weight_version, cache_salt]).encode()
    return hashlib.sha256(material).hexdigest()


def _check_sampling_extras(extras: dict) -> None:
    for name in sorted(extras):
        value = extras[name]
        if name in _TEXT_ONLY_FIELDS:
            continue
        if name in _DISABLED_VALUES and value in _DISABLED_VALUES[name]:
            continue
        raise unsupported("sampling_params.%s is not supported by the SGLang front-end" % _clip(name, 64))


def build_native_generate(request: GenerateRequest, *, served_model: str, rid: str, weight_version: str) -> dict:
    """Translate a validated Proximax request into native Engine.async_generate arguments."""
    extras = request.model_extra or {}
    if extras:
        names = ", ".join(_clip(name, 64) for name in sorted(extras))
        raise unsupported("unsupported request field(s): %s" % names)
    if request.stream:
        raise unsupported("streaming is not supported; send stream=false")
    if request.model is not None and request.model != served_model:
        raise ProtocolError(
            404, "model_not_found", "only the base model is served; LoRA adapters and aliases are not supported"
        )
    if request.priority != 0:
        raise unsupported("request priority is not supported")
    if request.request_id is not None and not _REQUEST_ID_RE.match(request.request_id):
        raise invalid("request_id must match [A-Za-z0-9._:-]{1,128}")

    params = request.sampling_params
    if params.routed_experts_prompt_start > len(request.token_ids):
        raise invalid("routed_experts_prompt_start exceeds the prompt length")
    _check_sampling_extras(params.model_extra or {})
    if params.extra_args:
        if set(params.extra_args) != {"score_centering_top_k"}:
            raise unsupported("unsupported sampling_params.extra_args on the SGLang front-end")
        if not _is_int(params.sampler_head_width) or not 1 <= params.sampler_head_width <= 128:
            raise invalid("score_centering_top_k must be between 1 and 128")
        from prime_rl.inference.sampler_head import validate_full_support

        try:
            validate_full_support(params)
        except ValueError as exc:
            raise invalid(str(exc)) from exc
    if params.n != 1:
        raise unsupported("sampling_params.n must be 1")
    if params.max_tokens is not None and params.min_tokens > params.max_tokens:
        raise invalid("sampling_params.min_tokens exceeds max_tokens")

    stops = [params.stop] if isinstance(params.stop, str) else list(params.stop or [])
    if len(stops) > MAX_STOP_COUNT or any(not 0 < len(item) <= MAX_STOP_LEN for item in stops):
        raise invalid(
            "stop accepts at most %d non-empty strings of at most %d characters" % (MAX_STOP_COUNT, MAX_STOP_LEN)
        )
    stop_token_ids = sorted(set(params.stop_token_ids or []))
    if any(token < 0 or token > MAX_TOKEN_ID for token in stop_token_ids):
        raise invalid("stop_token_ids are out of range")

    native = {
        "max_new_tokens": params.max_tokens,
        "min_new_tokens": params.min_tokens,
        # Match vLLM 0.32's positive-temperature floor; zero remains true greedy.
        "temperature": max(params.temperature, NATIVE_MIN_POSITIVE_TEMPERATURE) if params.temperature else 0.0,
        "top_p": params.top_p if params.temperature else 1.0,
        "min_p": params.min_p if params.temperature else 0.0,
        "frequency_penalty": params.frequency_penalty,
        "presence_penalty": params.presence_penalty,
        "repetition_penalty": params.repetition_penalty,
        "ignore_eos": params.ignore_eos,
        "skip_special_tokens": params.skip_special_tokens,
        "spaces_between_special_tokens": params.spaces_between_special_tokens,
    }
    if params.top_k > 0:
        native["top_k"] = min(params.top_k, 1 << 30)  # pinned SGLang TOP_K_ALL, an int32 field
    if params.top_k == 1 and params.temperature > 0:
        native["custom_params"] = {STOCHASTIC_TOP_ONE: True}
    if stops:
        native["stop"] = stops
    if stop_token_ids:
        native["stop_token_ids"] = stop_token_ids
    seed = params.seed
    if seed is not None and seed != -1:
        # The pinned sampler builds an int64 tensor, then hashes the uint64 bit pattern.
        native["sampling_seed"] = seed if seed < 2**63 else seed - 2**64

    body = {
        "input_ids": list(request.token_ids),
        "sampling_params": native,
        "return_logprob": params.logprobs is not None
        or params.prompt_logprobs is not None
        or bool(params.sampler_head_width),
        "stream": False,
        "rid": rid,
        "cache_salt": derive_cache_salt(weight_version, request.cache_salt),
    }
    if params.prompt_logprobs is not None:
        body["logprob_start_len"] = 0
    top_k = max(params.logprobs or 0, params.prompt_logprobs or 0, params.sampler_head_width)
    if top_k:
        body["top_logprobs_num"] = top_k
    return body


# ----------------------------------------------------------------------
# Generation response
# ----------------------------------------------------------------------
def validate_weight_spans(
    raw: Any, *, num_tokens: int, known_versions: tuple, admitted_index: int, final_version: Any
) -> list:
    """Check native per-token weight spans; never repair or invent a label.

    known_versions is the ordered list of labels this replica has committed.
    Spans must tile [0, num_tokens) exactly, use only committed labels in commit
    order, and never predate the label that was live when the request arrived.
    """
    if not isinstance(raw, list) or not raw:
        raise native_contract("native response carries no weight_versions spans; refusing to synthesize labels")
    spans = []
    cursor = 0
    last_index = admitted_index - 1
    for item in raw:
        if isinstance(item, dict) and set(item) == {"version", "start", "end"}:
            version, start, end = item["version"], item["start"], item["end"]
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            version, start, end = item
        else:
            raise native_contract("malformed weight version span")
        if not isinstance(version, str) or not _is_int(start) or not _is_int(end):
            raise native_contract("malformed weight version span")
        if version not in known_versions:
            raise native_contract("span names weight version %s that this replica never committed" % _clip(version, 64))
        index = known_versions.index(version)
        if index <= last_index:
            raise native_contract("span weight version %s is stale, repeated or out of order" % _clip(version, 64))
        if start != cursor or end <= start:
            raise native_contract("weight version spans do not tile the sampled tokens")
        spans.append({"version": version, "start": start, "end": end})
        cursor = end
        last_index = index
    if cursor != num_tokens:
        raise native_contract("weight version spans cover %d tokens but %d were sampled" % (cursor, num_tokens))
    if final_version != spans[-1]["version"]:
        raise native_contract("weight_version disagrees with the final weight span")
    return spans


def _logprob_entry(entry: Any) -> tuple:
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        raise native_contract("malformed logprob entry")
    value, token_id = entry[0], entry[1]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise native_contract("non-finite logprob in native response")
    if value > LOGPROB_TOLERANCE:
        raise native_contract("positive logprob in native response")
    if not _is_int(token_id) or token_id < 0:
        raise native_contract("malformed logprob token id")
    return float(value), token_id


def _sampler_head(rows, count: int, k: int, vocab_size: int) -> dict:
    import numpy as np

    from prime_rl.inference.sampler_head import pack_sampler_head

    if not isinstance(rows, list) or len(rows) != count:
        raise native_contract("sampler head does not match the number of generated tokens")
    ids = np.empty((count, k), dtype="<i4")
    logprobs = np.empty_like(ids, dtype="<f4")
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) < k:
            raise native_contract("native sampler head is incomplete")
        values = [_logprob_entry(entry) for entry in row[:k]]
        scores, tokens = zip(*values, strict=True)
        if max(tokens) >= vocab_size or len(set(tokens)) != k:
            raise native_contract("native sampler head has invalid or repeated token IDs")
        ids[i], logprobs[i] = tokens, scores
    try:
        return pack_sampler_head(ids, logprobs)
    except ValueError as exc:
        raise native_contract(str(exc)) from exc


def _prompt_rows(meta: dict, ids: list[int], k: int, vocab_size: int) -> list:
    actual = meta.get("input_token_logprobs")
    if not isinstance(actual, list) or len(actual) != len(ids):
        raise native_contract("input logprobs do not align with the submitted prompt")
    tops = meta.get("input_top_logprobs") if k else None
    if k and (not isinstance(tops, list) or len(tops) != len(ids) or tops[0] is not None):
        raise native_contract("input top logprobs do not align with the submitted prompt")
    result = []
    for i, (entry, token_id) in enumerate(zip(actual, ids, strict=True)):
        if not isinstance(entry, (list, tuple)) or len(entry) < 2 or not _is_int(entry[1]):
            raise native_contract("malformed input logprob entry")
        # 0.5.23 gathers the correct score, but maps the last vocabulary ID to 0
        # when constructing display IDs in SchedulerLogprobResultProcessor.
        expected_id = 0 if token_id == vocab_size - 1 else token_id
        if entry[1] != expected_id:
            raise native_contract("input logprob token identity does not match the submitted prompt")
        if i == 0:
            if entry[0] is not None:
                raise native_contract("leading prompt token has no preceding context")
            result.append(None)
            continue
        value, _ = _logprob_entry(entry)
        row = {str(token_id): {"logprob": value, "rank": None}}
        if k:
            entries = tops[i]
            if not isinstance(entries, list) or len(entries) < min(k, vocab_size):
                raise native_contract("input top logprobs row has an unexpected size")
            for rank, alternative in enumerate(entries[:k], start=1):
                alt_value, alt_id = _logprob_entry(alternative)
                if alt_id == token_id:
                    # Keep the measured target value, regardless of how top-k was computed.
                    row[str(token_id)]["rank"] = rank
                else:
                    row[str(alt_id)] = {"logprob": alt_value, "rank": rank}
        result.append(row)
    return result


def build_generate_response(
    native: Any,
    *,
    request_id: str,
    model: str,
    created: int,
    rid: str,
    token_ids: list[int],
    params: SamplingParams,
    return_token_ids: bool,
    vocab_size: int | None,
    known_versions: tuple,
    admitted_index: int,
) -> dict:
    """Validate a native generation result and render the Proximax response."""
    prompt_tokens = len(token_ids)
    k = params.sampler_head_width
    logprobs = (params.logprobs or 0) if k else params.logprobs
    if not isinstance(native, dict):
        raise native_contract("native generate response is not a single JSON object")
    meta = native.get("meta_info")
    output_ids = native.get("output_ids")
    if not isinstance(meta, dict):
        raise native_contract("native generate response has no meta_info")
    if not isinstance(output_ids, list) or not output_ids:
        raise native_contract("native generate response has no output_ids")
    if not all(_is_int(token) and 0 <= token <= MAX_TOKEN_ID for token in output_ids):
        raise native_contract("native output_ids are not token ids")
    if meta.get("id") != rid:
        raise native_contract("native response id does not match the request")

    finish = meta.get("finish_reason")
    if not isinstance(finish, dict) or not isinstance(finish.get("type"), str):
        raise native_contract("native response has no finish_reason")
    kind = finish["type"]
    if kind == "abort":
        raise ProtocolError(502, "native_abort", "native engine aborted the request: %s" % _clip(finish.get("message")))
    if kind not in ("stop", "length"):
        raise native_contract("unknown native finish_reason %s" % _clip(kind, 64))
    matched = finish.get("matched")
    stop_reason = matched if _is_int(matched) or isinstance(matched, str) else None

    count = len(output_ids)
    if not _is_int(meta.get("completion_tokens")) or meta["completion_tokens"] != count:
        raise native_contract("completion_tokens does not match output_ids")
    if not _is_int(meta.get("prompt_tokens")) or meta["prompt_tokens"] != prompt_tokens:
        raise native_contract("prompt_tokens does not match the submitted prompt")
    cached = meta.get("cached_tokens")
    if cached is None:
        cached = 0
    if not _is_int(cached) or not 0 <= cached <= prompt_tokens:
        raise native_contract("cached_tokens is out of range")

    spans = validate_weight_spans(
        meta.get("weight_versions"),
        num_tokens=count,
        known_versions=known_versions,
        admitted_index=admitted_index,
        final_version=meta.get("weight_version"),
    )

    rendered = None
    if logprobs is not None:
        rows = meta.get("output_token_logprobs")
        if not isinstance(rows, list) or len(rows) != count:
            raise native_contract("sampled-token logprobs do not align with output_ids")
        tops = None
        if logprobs > 0:
            tops = meta.get("output_top_logprobs")
            if not isinstance(tops, list) or len(tops) != count:
                raise native_contract("top logprobs do not align with output_ids")
        content = []
        for position, token_id in enumerate(output_ids):
            value, row_token = _logprob_entry(rows[position])
            value = max(value, -9999.0)  # vLLM token wire floor, after native ranking
            if row_token != token_id:
                raise native_contract("sampled logprob token identity does not match output_ids")
            alternatives = []
            if tops is not None:
                entries = tops[position]
                if not isinstance(entries, list) or not 1 <= len(entries) <= max(
                    k, logprobs, params.prompt_logprobs or 0
                ):
                    raise native_contract("top logprobs row has an unexpected size")
                for entry in entries[:logprobs]:
                    alt_value, alt_token = _logprob_entry(entry)
                    alt_value = max(alt_value, -9999.0)
                    alternatives.append({"token": "token_id:%d" % alt_token, "logprob": alt_value, "bytes": None})
            content.append(
                {"token": "token_id:%d" % token_id, "logprob": value, "bytes": None, "top_logprobs": alternatives}
            )
        rendered = {"content": content}

    prompt_rows = None
    if params.prompt_logprobs is not None:
        assert vocab_size is not None
        prompt_rows = _prompt_rows(meta, token_ids, params.prompt_logprobs, vocab_size)
    return {
        "request_id": request_id,
        "model": model,
        "created": created,
        "choices": [
            {
                "index": 0,
                "token_ids": output_ids,
                "finish_reason": kind,
                "stop_reason": stop_reason,
                "logprobs": rendered,
                "weight_versions": spans,
                "routed_experts": None,
                **({"sampler_head": _sampler_head(meta.get("output_top_logprobs"), count, k, vocab_size)} if k else {}),
            }
        ],
        "prompt_logprobs": prompt_rows,
        "prompt_token_ids": token_ids if return_token_ids or k else None,
        "kv_transfer_params": None,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": count,
            "total_tokens": prompt_tokens + count,
            "prompt_tokens_details": {"cached_tokens": cached} if cached else None,
            "completion_tokens_details": None,
        },
    }
