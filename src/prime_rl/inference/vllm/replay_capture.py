"""Capture the actual Qwen3 residual boundaries and normalized sampler state in vLLM V1."""

import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch

from prime_rl.utils.replay_files import FORMAT, ID_HEADER, discard_if_settled, record_path, validate_key


@dataclass
class _CopySlot:
    states: torch.Tensor
    host_states: torch.Tensor
    ids: torch.Tensor
    host_ids: torch.Tensor
    written: Future | None = None


class _RecordWriter:
    """Only the ordered CPU writer touches file handles. The data rename publishes both streams."""

    def __init__(self, root: Path, boundaries: int, width: int):
        self.root = root
        self.boundaries = boundaries
        self.width = width
        self.files: dict[str, tuple[BinaryIO, BinaryIO]] = {}
        self.invalid: set[str] = set()

    def _matches(self, stream: BinaryIO, offset: int, expected: np.ndarray) -> bool:
        stream.flush()
        previous = os.pread(stream.fileno(), expected.nbytes, offset)
        return np.array_equal(np.frombuffer(previous, dtype=expected.dtype), expected.reshape(-1))

    def _invalidate(self, key: str) -> None:
        streams = self.files.pop(key, None)
        if streams is not None:
            data, ids = streams
            try:
                data.close()
            finally:
                ids.close()
        self.invalid.add(key)
        path = record_path(self.root, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".invalid").touch()
        if streams is not None:
            path.with_suffix(".pending").unlink(missing_ok=True)
            path.with_suffix(".ids").unlink(missing_ok=True)

    def write(self, key: str, position: int, states: torch.Tensor, token_ids: torch.Tensor) -> None:
        if key in self.invalid:
            return
        if key not in self.files:
            path = record_path(self.root, key)
            if path.exists():
                raise ValueError("Sampler replay key already finalized")
            if position != 0:
                self._invalidate(key)
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            data = path.with_suffix(".pending").open("x+b", buffering=4 << 20)
            try:
                ids = path.with_suffix(".ids").open("x+b")
            except BaseException:
                data.close()
                raise
            ids.write(ID_HEADER.pack(FORMAT, self.boundaries, self.width))
            self.files[key] = data, ids

        data, ids = self.files[key]
        stride = self.boundaries * self.width * 2
        written = data.tell() // stride
        if position > written:
            self._invalidate(key)
            return
        raw_ids = token_ids.numpy()
        raw_states = states.view(torch.uint16).numpy()
        overlap = min(written - position, len(states))
        if overlap:
            # Recomputed prefixes must still describe the original sampled path.
            # Check the physical predictor IDs and every BF16 boundary, even when
            # policy versions are equal (kernel/batch changes can also differ).
            if not self._matches(ids, ID_HEADER.size + position * 4, raw_ids[:overlap]) or not self._matches(
                data, position * stride, raw_states[:overlap]
            ):
                self._invalidate(key)
                return
        if overlap < len(states):
            ids.write(memoryview(raw_ids[overlap:]).cast("B"))
            data.write(memoryview(raw_states[overlap:]).cast("B"))

    def finish(self, keys: list[str]) -> None:
        for key in keys:
            if key in self.invalid:
                self.invalid.remove(key)
                continue
            data, ids = self.files.pop(key)
            try:
                data.close()
            finally:
                ids.close()
            path = record_path(self.root, key)
            path.with_suffix(".pending").rename(path)
            discard_if_settled(path)


class Recorder:
    def __init__(self, runner, root: Path):
        self.requests: dict[str, str] = {}
        self.active_keys: set[str] = set()
        model_config = runner.model_config
        self.boundaries = model_config.hf_config.num_hidden_layers + 2
        self.width = model_config.get_hidden_size()
        self.writer = _RecordWriter(root, self.boundaries, self.width)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sampler-replay")
        self.last_write = None
        self.stream = torch.cuda.Stream(device=runner.device)
        self.slots = []
        self.next_slot = 0
        rows = min(256, runner.scheduler_config.max_num_batched_tokens)
        for _ in range(2):
            states = torch.empty((rows, self.boundaries, self.width), dtype=torch.bfloat16, device=runner.device)
            ids = torch.empty(rows, dtype=torch.int32, device=runner.device)
            self.slots.append(
                _CopySlot(
                    states,
                    torch.empty_like(states, device="cpu", pin_memory=True),
                    ids,
                    torch.empty_like(ids, device="cpu", pin_memory=True),
                )
            )

    def _submit(self, op, *args) -> Future:
        # Propagate any earlier write error before publishing a completion marker.
        previous = self.last_write

        def run():
            if previous is not None:
                previous.result()
            op(*args)

        self.last_write = self.executor.submit(run)
        return self.last_write

    def _spans(self, runner, bounds):
        spans = []
        for i, req in enumerate(runner.input_batch.req_ids):
            key = (runner.requests[req].sampling_params.extra_args or {}).get("replay_key")
            if key is None:
                continue
            if req not in self.requests:
                validate_key(key)
                if key in self.active_keys:
                    raise ValueError("Multiple requests share a sampler replay key")
                self.requests[req] = key
                self.active_keys.add(key)
            if self.requests[req] != key:
                raise ValueError("Sampler replay key changed during a request")
            start = int(runner.input_batch.num_computed_tokens_cpu[i])
            # Send overlap as well as new rows: the ordered writer certifies
            # recomputation against the immutable original before appending.
            lo, hi = int(bounds[i]), int(bounds[i + 1])
            if lo < hi:
                spans.append((key, start, lo, hi))
        return spans

    def _write_slot(self, slot: _CopySlot, event: torch.cuda.Event, parts) -> None:
        event.synchronize()
        for key, position, lo, hi in parts:
            self.writer.write(key, position, slot.host_states[lo:hi], slot.host_ids[lo:hi])

    def capture(self, runner, finished) -> None:
        if self.last_write is not None and self.last_write.done():
            self.last_write.result()
        completed = []
        for req in finished:
            key = self.requests.pop(req, None)
            if key is not None:
                self.active_keys.remove(key)
                completed.append(key)
        if completed:
            self._submit(self.writer.finish, completed)

        state = runner.execute_model_state
        if state is None:
            return
        bounds = runner.query_start_loc.np[: runner.input_batch.num_reqs + 1]
        spans = self._spans(runner, bounds)
        if not spans:
            return
        count = int(bounds[-1])
        states = [*(state.aux_hidden_states or ()), state.hidden_states]
        if len(states) != self.boundaries or any(
            x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != self.width or x.shape[0] < count for x in states
        ):
            raise ValueError("Sampler replay requires every BF16 residual boundary and normalized final state")

        capacity = self.slots[0].states.shape[0]
        for base in range(0, count, capacity):
            end = min(base + capacity, count)
            parts = [
                (key, pos + max(base - lo, 0), max(lo, base) - base, min(hi, end) - base)
                for key, pos, lo, hi in spans
                if lo < end and hi > base
            ]
            if not parts:
                continue
            slot = self.slots[self.next_slot]
            if slot.written is not None:
                slot.written.result()
            size = end - base
            torch.stack([x[base:end] for x in states], dim=1, out=slot.states[:size])
            slot.ids[:size].copy_(runner.input_ids.gpu[base:end])
            self.stream.wait_stream(torch.cuda.current_stream(slot.states.device))
            with torch.cuda.stream(self.stream):
                slot.host_states[:size].copy_(slot.states[:size], non_blocking=True)
                slot.host_ids[:size].copy_(slot.ids[:size], non_blocking=True)
                event = self.stream.record_event()
            slot.written = self._submit(self._write_slot, slot, event, parts)
            self.next_slot = (self.next_slot + 1) % len(self.slots)


def _enable(runner, root: Path):
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    model = runner.get_model()
    if (
        not isinstance(model, Qwen3ForCausalLM)
        or runner.model_config.dtype != torch.bfloat16
        or runner.parallel_config.tensor_parallel_size != 1
        or runner.parallel_config.pipeline_parallel_size != 1
        or runner.speculative_config is not None
        or runner.cache_config.enable_prefix_caching
    ):
        raise ValueError("Sampler replay requires dense BF16 Qwen3, TP=PP=1, no prefix cache or speculative decoding")
    if (
        runner.parallel_config.use_ubatching
        or runner.parallel_config.prefill_context_parallel_size != 1
        or runner.parallel_config.decode_context_parallel_size != 1
    ):
        raise ValueError("Sampler replay requires complete predictor rows without vLLM ubatching or context sharding")
    if runner.vllm_config.quant_config is not None or not getattr(
        model.logits_processor, "_fp32_lm_head_enabled", False
    ):
        raise ValueError("Sampler replay requires the BF16 sampler with FP32 output projection")
    decoder = model.model
    add_boundary = decoder._maybe_add_hidden_state

    def capture_boundary(states, index, hidden, residual):
        # The first fused residual add mutates the original embedding storage.
        # Snapshot it before the sampler consumes it. Subsequent boundary sums
        # are new tensors produced by vLLM's native auxiliary-state interface.
        if index == 0 and residual is None:
            states.append(hidden.clone())
            return states
        return add_boundary(states, index, hidden, residual)

    decoder._maybe_add_hidden_state = capture_boundary
    model.set_aux_hidden_state_layers(tuple(range(runner.model_config.hf_config.num_hidden_layers + 1)))
    runner.use_aux_hidden_state_outputs = True
    runner._prime_sampler_recorder = Recorder(runner, root)


def install() -> None:
    from vllm.v1.worker.gpu_worker import Worker

    if getattr(Worker, "_prime_sampler_replay", False):
        return
    make_runner = Worker._make_model_runner

    def make_model_runner(self):
        root = (self.vllm_config.additional_config or {}).get("sampler_replay_dir")
        if root is None:
            return make_runner(self)
        if self.use_v2_model_runner:
            raise ValueError("Sampler replay requires the vLLM V1 GPU model runner")
        runner = make_runner(self)
        # Install on this recording worker before model loading and graph capture.
        runner._setup_eagle3_aux_hidden_state_outputs = partial(_enable, runner, Path(root))
        execute = runner.execute_model

        def execute_model(scheduler_output, *args, **kwargs):
            result = execute(scheduler_output, *args, **kwargs)
            runner._prime_sampler_recorder.capture(runner, scheduler_output.finished_req_ids)
            return result

        runner.execute_model = execute_model
        return runner

    Worker._make_model_runner = make_model_runner
    Worker._prime_sampler_replay = True
