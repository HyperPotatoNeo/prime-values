"""Layers-plus-final Sampler Replay with detached activation trust weights."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from prime_rl.utils.pathing import path_exists_fresh
from prime_rl.utils.replay_files import FORMAT, ID_HEADER, record_path, replay_capture_valid


def straight_through(hidden: torch.Tensor, rows: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Use the recorded forward values with the identity Jacobian of the live residual."""
    result = hidden.clone()
    with torch.no_grad():
        result[0, rows] = values.to(dtype=result.dtype)
    return result


@dataclass
class _PackedRecord:
    start: int
    prompt: int
    states: torch.Tensor


class SamplerReplay:
    def __init__(self, decoder, tau: float, root: Path | str):
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("ATW threshold must be positive and finite")
        self.tau = tau
        self.root = Path(root)
        self.n_layers = len(decoder.layers)
        self.width = decoder.config.hidden_size
        self.records = None
        self.measuring = False
        for index, layer in enumerate(decoder.layers):
            # Hook inside a full activation-checkpoint wrapper. Recompute then
            # sees the same substitution as the forward that supplied the loss.
            block = getattr(layer, "_checkpoint_wrapped_module", layer)
            block.register_forward_pre_hook(partial(self._input, index))
        decoder.norm.register_forward_pre_hook(partial(self._input, self.n_layers))
        decoder.norm.register_forward_hook(self._final)

    def _read_states(self, path: Path, tokens: list[int], total_tokens: int) -> torch.Tensor:
        boundaries = self.n_layers + 2
        stride = boundaries * self.width
        count, remainder = divmod(path.stat().st_size, 2 * stride)
        # Async scheduling may run the terminal token once before processing EOS.
        if remainder or count not in (total_tokens - 1, total_tokens):
            raise ValueError("Sampler replay row count differs from the sampled token history")
        id_path = path.with_suffix(".ids")
        with id_path.open("rb") as ids:
            if ids.read(ID_HEADER.size) != ID_HEADER.pack(FORMAT, boundaries, self.width):
                raise ValueError("Sampler replay capture geometry differs from the learner's layers or hidden size")
        if id_path.stat().st_size != ID_HEADER.size + 4 * count:
            raise ValueError("Sampler replay predictor ID and activation counts differ")
        header_words = ID_HEADER.size // 4
        captured = torch.from_file(str(id_path), size=header_words + len(tokens) - 1, dtype=torch.int32)[header_words:]
        if captured.tolist() != tokens[:-1]:
            raise ValueError("Worker predictor token IDs differ from the packed sample")
        return torch.from_file(str(path), size=(len(tokens) - 1) * stride, dtype=torch.bfloat16).view(
            -1, boundaries, self.width
        )

    def _read(self, batch) -> list[_PackedRecord]:
        tokens = batch["input_ids"][0].tolist()
        members = batch["loss_mask"]
        if batch.get("rl_weights") is not None:
            members = members & (batch["rl_weights"] != 0)
        members = members[0].tolist()
        lengths = batch["sequence_lengths"]
        keys = batch.get("replay_keys")
        if keys is None:
            keys = [None] * len(lengths)
        if len(keys) != len(lengths) or sum(lengths) != len(tokens):
            raise ValueError("Sampler replay references must align with packed sequences")
        records = []
        start = 0
        for key, length in zip(keys, lengths, strict=True):
            end = start + length
            targets = members[start:end]
            if any(targets):
                if key is None:
                    raise ValueError("Trainable packed sequence lacks sampler replay")
                path = record_path(self.root, key)
                metadata_path = path.with_suffix(".json")
                if not path_exists_fresh(metadata_path):
                    raise FileNotFoundError(f"Missing sampler replay metadata for {key}")
                meta = json.loads(metadata_path.read_bytes())
                sequence = tokens[start:end]
                if sequence != meta["tokens"][:length]:
                    raise ValueError("Packed tokens differ from the recorded sampler request")
                prompt = meta["prompt"]
                if not 0 < prompt < len(meta["tokens"]) or any(targets[:prompt]):
                    raise ValueError("Sampler replay targets must belong to the recorded response")
                if not replay_capture_valid(self.root, key):
                    raise ValueError("Rejected sampler replay reached the training batch")
                states = self._read_states(path, sequence, len(meta["tokens"]))
                records.append(_PackedRecord(start, prompt, states))
            start = end
        return records

    def _prepare(self, batch, device):
        entries = self._read(batch)
        if not entries:
            return entries, None
        count = sum(len(entry.states) for entry in entries)
        host = torch.empty(
            (count, self.n_layers + 2, self.width), dtype=torch.bfloat16, pin_memory=device.type == "cuda"
        )
        torch.cat([e.states for e in entries], out=host)
        return entries, host

    def batches(self, batches, device="cuda"):
        """Prefetch one immutable record while the preceding microbatch trains."""
        device = torch.device(device)
        it = iter(batches)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sampler-replay-read") as reader:
            batch = next(it, None)
            if batch is None:
                return
            future = reader.submit(self._prepare, batch, device)
            while batch is not None:
                entries, host = future.result()
                following = next(it, None)
                if following is not None:
                    future = reader.submit(self._prepare, following, device)
                self._begin(entries, host, batch["input_ids"].numel(), device)
                try:
                    yield batch
                finally:
                    self.release()
                batch = following

    def _begin(self, entries, host, count, device):
        self.count = count
        self.visited = []
        self.final_seen = False
        self.measuring = True
        if host is None:
            return
        sizes = [len(entry.states) for entry in entries]
        self.records = host.to(device, non_blocking=True)
        self.rows = torch.cat([torch.arange(e.start, e.start + n) for e, n in zip(entries, sizes, strict=True)]).to(
            device
        )
        response = torch.cat([torch.arange(n) >= e.prompt - 1 for e, n in zip(entries, sizes, strict=True)]).to(device)
        self.response = response
        self.final_rows = self.rows[response]
        self.final_values = self.records[response, -1]
        self.lowest = torch.full((len(self.rows),), float("inf"), dtype=torch.float32, device=device)

    @torch.compiler.disable
    def _input(self, index, module, args):
        if self.records is None:
            return
        hidden = args[0]
        values = self.records[:, index]
        if self.measuring:
            self.visited.append(index)
            if index > 0:
                # Compare the live output of the preceding layer against the
                # sampler at the same residual boundary, before replacing it.
                with torch.no_grad():
                    similarity = cosine_similarity(hidden[0, self.rows].float(), values.float(), dim=-1)
                    self.lowest = torch.minimum(self.lowest, similarity)
        return (straight_through(hidden, self.rows, values), *args[1:])

    @torch.compiler.disable
    def _final(self, module, args, output):
        if self.records is not None:
            self.final_seen = True
            return straight_through(output, self.final_rows, self.final_values)

    @torch.no_grad()
    def weights(self, mask: torch.Tensor) -> torch.Tensor:
        """Return action-indexed weights, with the original RL membership denominator."""
        self.measuring = False
        distance = torch.full((self.count,), float("nan"), device=mask.device)
        if self.records is not None:
            if self.visited != list(range(self.n_layers + 1)) or not self.final_seen:
                raise RuntimeError("Incomplete sampler replay hooks on the original learner forward")
            # Input row j predicts action j+1 within its packed sequence.
            distance[self.final_rows + 1] = (1 - self.lowest[self.response]).clamp_min(0)
        distance = distance.view_as(mask)
        if not torch.isfinite(distance[mask]).all():
            raise ValueError("Missing or nonfinite sampler replay distance on a trainable action")
        self.distance = torch.where(mask, distance, 0.0)
        return (1 - self.distance / self.tau).clamp_min(0)

    def release(self):
        """Release only device state after backward; retryable packed batches retain their file references."""
        self.measuring = False
        self.records = self.final_values = self.final_rows = None
        self.rows = self.response = self.lowest = None
