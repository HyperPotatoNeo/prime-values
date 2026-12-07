import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NotRequired, TypedDict

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from prime_rl.configs.trainer import FakeDataLoaderConfig
from prime_rl.trainer.binary_batch import BinaryPrefixBudget
from prime_rl.trainer.packed_prefix import JudgePrefixBudget
from prime_rl.trainer.rl.packer import BasePacker, setup_packer
from prime_rl.trainer.runs import get_multi_run_manager
from prime_rl.trainer.world import get_world, wait_for_rank_zero_io
from prime_rl.transport import (
    MicroBatch,
    MicroBatchReceiver,
    TransportConfig,
    setup_micro_batch_receiver,
)
from prime_rl.transport.provenance import decode_policy_versions
from prime_rl.transport.types import CreditSpan, PackedAuditIdentity, SamplerHead, validate_judge_loss_weight


class TensorMicroBatch(TypedDict):
    """A micro batch of data for training."""

    # Token level
    input_ids: Int[Tensor, "batch seq"]
    position_ids: Int[Tensor, "batch seq"]
    advantages: Float[Tensor, "batch seq"]
    inference_logprobs: Float[Tensor, "batch seq"]
    ref_logprobs: Float[Tensor, "batch seq"] | None
    loss_mask: Bool[Tensor, "batch seq"]
    temperatures: Float[Tensor, "batch seq"]  # Per-token temperatures
    env_names: list[str]
    sequence_lengths: list[int]

    # Batch level
    lora_num_tokens: Int[Tensor, "n_loras"]

    # MoE router replay
    routed_experts: Int[Tensor, "batch seq layers topk"] | None

    # Generic multimodal kwargs — flat dict matching the model's forward
    # signature (e.g. ``{"pixel_values": ..., "image_grid_thw": ...}`` for
    # Qwen3-VL; ``{"pixel_values": ...}`` for Gemma3-VL). The trainer
    # ``**`` -unpacks this into the forward call, so any HF VLM whose
    # processor and forward agree on kwarg names works out of the box.
    mm_kwargs: dict[str, Tensor] | None
    # mm_token_type_ids: token type per token [batch seq], int64 (0=text, 1=image, 2=video)
    mm_token_type_ids: Int[Tensor, "batch seq"] | None

    # Per-token component weight streams. ``None`` means absent: no ce/ref_kl
    # component, rl weight 1.0 on every loss-masked token.
    rl_weights: Float[Tensor, "batch seq"] | None
    ce_weights: Float[Tensor, "batch seq"] | None
    ref_kl_weights: Float[Tensor, "batch seq"] | None

    # Packer-derived metadata used for run-local debug exports.
    run_id: str | None
    run_step: int | None
    credit_spans: NotRequired[list[CreditSpan] | None]
    credit_truncated: NotRequired[dict[str, int] | None]
    audit_identity: NotRequired[PackedAuditIdentity | None]
    sampler_topk_ids: NotRequired[Tensor]
    sampler_topk_logprobs: NotRequired[Tensor]
    judge_loss_weights: NotRequired[list[float | None]]
    judge_shared_prefix: NotRequired[int]
    replay_keys: NotRequired[list[str | None]]
    # Observation-only, full physical axis; deliberately stays on CPU.
    token_policy_versions: Int[Tensor, "batch seq"] | None


class FakeDataLoader:
    def __init__(
        self,
        config: FakeDataLoaderConfig,
        seq_len: int,
        dp_world_size: int,
        *,
        vocab_size: int,
        pack_sequences: bool,
        completed_steps: int = 0,
    ):
        self.world = get_world()
        self.dp_world_size = dp_world_size
        self.non_dp_world_size = self.world.world_size // self.dp_world_size
        self.dp_rank = self.world.rank // self.non_dp_world_size

        self.batch_size = config.batch_size if config.batch_size is not None else max(2, dp_world_size)
        if self.batch_size % dp_world_size:
            raise ValueError(
                f"Fake global batch size {self.batch_size} must be divisible by data-parallel size {dp_world_size}"
            )
        if seq_len < 2:
            raise ValueError("Synthetic RL examples need at least two tokens for a next-token target")
        self.vocab_size = vocab_size
        self.num_micro_batches = self.batch_size // self.dp_world_size
        self.seq_len = seq_len
        self.generate_samples = config.generate_samples and pack_sequences
        self.batch_counter = completed_steps
        self.multi_run_manager = get_multi_run_manager()

    def wait_for_batch(self) -> None:
        return

    def get_batch(self) -> list[TensorMicroBatch]:
        if not self.generate_samples:
            get_micro_batch_fn = self._get_micro_batch
        else:
            get_micro_batch_fn = self._get_sample_micro_batch

        # CP peers share a data rank and regenerate identical inputs after a restart.
        micro_batches = []
        for micro_batch_idx in range(self.num_micro_batches):
            seed = self.dp_rank * 1000000 + self.batch_counter * 1000 + micro_batch_idx
            generator = torch.Generator().manual_seed(seed)
            micro_batches.append(get_micro_batch_fn(generator))

        self.batch_counter += 1
        return micro_batches

    def _get_sample_micro_batch(self, generator: torch.Generator) -> TensorMicroBatch:
        total_seq_len = 0
        input_ids = []
        position_ids = []
        sequence_lengths = []

        while total_seq_len < self.seq_len:
            # Generate reasonably long documents
            seq_len_to_generate = torch.randint(2, max(3, self.seq_len // 8), (1,), generator=generator).item()
            if seq_len_to_generate + total_seq_len > self.seq_len:
                seq_len_to_generate = self.seq_len - total_seq_len
            total_seq_len += seq_len_to_generate
            sequence_lengths.append(seq_len_to_generate)
            tmp_input_ids = torch.randint(
                0, min(120000, self.vocab_size), (seq_len_to_generate,), generator=generator
            ).long()
            tmp_position_ids = torch.arange(seq_len_to_generate).long()

            input_ids.append(tmp_input_ids)
            position_ids.append(tmp_position_ids)

        input_ids = torch.cat(input_ids, dim=0)
        position_ids = torch.cat(position_ids, dim=0)
        loss_mask = position_ids != 0
        advantages = torch.randn(input_ids.shape[0], generator=generator)
        inference_logprobs = torch.full((input_ids.shape[0],), -math.log(min(120000, self.vocab_size)))
        lora_num_tokens = torch.zeros(self.multi_run_manager.max_runs, dtype=torch.int32)
        lora_num_tokens[0] = input_ids.shape[0]

        return {
            "input_ids": input_ids.unsqueeze(0),
            "position_ids": position_ids.unsqueeze(0),
            "advantages": advantages.unsqueeze(0),
            "inference_logprobs": inference_logprobs.unsqueeze(0),
            "ref_logprobs": None,
            "temperatures": torch.ones(input_ids.shape[0]).unsqueeze(0),
            "env_names": ["fake"] * input_ids.shape[0],
            "sequence_lengths": sequence_lengths,
            "loss_mask": loss_mask.unsqueeze(0),
            "lora_num_tokens": lora_num_tokens,
            "routed_experts": None,
            "mm_kwargs": None,
            "mm_token_type_ids": None,
            "rl_weights": None,
            "ce_weights": None,
            "ref_kl_weights": None,
            "run_id": None,
            "run_step": None,
            "token_policy_versions": None,
        }

    def _get_micro_batch(self, generator: torch.Generator) -> TensorMicroBatch:
        lora_num_tokens = torch.zeros(self.multi_run_manager.max_runs, dtype=torch.int32)
        lora_num_tokens[0] = self.seq_len
        return {
            "input_ids": torch.randint(
                0,
                min(100, self.vocab_size),
                (
                    1,
                    self.seq_len,
                ),
                generator=generator,
            ),
            "position_ids": torch.arange(self.seq_len).unsqueeze(0),
            "advantages": torch.randn(self.seq_len, generator=generator).unsqueeze(0),
            "inference_logprobs": torch.full((1, self.seq_len), -math.log(min(100, self.vocab_size))),
            "ref_logprobs": None,
            "temperatures": torch.ones(self.seq_len).unsqueeze(0),
            "env_names": ["fake"] * self.seq_len,
            "sequence_lengths": [self.seq_len],
            "loss_mask": (torch.arange(self.seq_len) != 0).unsqueeze(0),
            "lora_num_tokens": lora_num_tokens,
            "routed_experts": None,
            "mm_kwargs": None,
            "mm_token_type_ids": None,
            "rl_weights": None,
            "ce_weights": None,
            "ref_kl_weights": None,
            "run_id": None,
            "run_step": None,
            "token_policy_versions": None,
        }


class DataLoader:
    """Loads serialized data from a data path written by the orchestrator."""

    def __init__(
        self,
        output_dir: Path,
        start_step: int,
        dp_world_size: int,
        seq_len: int,
        pad_to_multiple_of: int,
        bin_cost: Callable[[Sequence[int]], int],
        config: TransportConfig,
        *,
        pack_sequences: bool = True,
        pack_max_tokens: int | None = None,
        binary_budget: BinaryPrefixBudget | None = None,
        judge_budget: JudgePrefixBudget | None = None,
    ):
        self.world = get_world()
        self.multi_run_manager = get_multi_run_manager()
        self.elastic_lifecycle = self.multi_run_manager.elastic_lifecycle
        self._pending_identity = None
        self.prepared_identity = None

        # The shared trainer restarts its packed-batch cursor at one. Finish
        # cleaning the previous queue before a peer can see an old rank file.
        shared_queue = config.type == "filesystem" and self.multi_run_manager.max_runs > 1 and self.world.world_size > 1
        with wait_for_rank_zero_io("shared-packer", enabled=shared_queue):
            if self.world.is_master:
                self.packer: BasePacker = setup_packer(
                    dp_world_size=dp_world_size,
                    seq_len=seq_len,
                    transport_config=config,
                    pad_to_multiple_of=pad_to_multiple_of,
                    bin_cost=bin_cost,
                    start_step=start_step,
                    pack_sequences=pack_sequences,
                    pack_max_tokens=pack_max_tokens,
                    binary_budget=binary_budget,
                    judge_budget=judge_budget,
                )
        non_dp_world_size = self.world.world_size // dp_world_size
        self.dp_rank = self.world.rank // non_dp_world_size
        self.dp_representative = self.world.rank % non_dp_world_size == 0

        self.receiver: MicroBatchReceiver = setup_micro_batch_receiver(output_dir, self.dp_rank, start_step, config)

    def wait_for_batch(self) -> None:
        if self.elastic_lifecycle is not None:
            return self._wait_elastic()
        if self.world.is_master:
            self.packer._arm_watchdog()
            try:
                self.packer.pack()
            finally:
                self.packer._disarm_watchdog()
        self.receiver.wait()
        self.multi_run_manager.synchronize_state()

    def _wait_elastic(self) -> bool:
        """Poll between short rank-wide decisions while all ranks are outside compute."""
        lifecycle = self.elastic_lifecycle

        def prepare():
            self.packer._arm_watchdog()
            try:
                if self.packer.pack(wait=False) is not True:
                    return None
                return self.packer.prepared_identity
            finally:
                self.packer._disarm_watchdog()

        while True:
            decision = None
            if self.world.is_master:
                decision, self._pending_identity = lifecycle.training_decision(prepare, self._pending_identity)
            decision = lifecycle.broadcast(decision)
            if decision["kind"] == "ERROR":
                raise ValueError(decision["error"])
            if decision["kind"] == "STOP":
                return False
            if decision["kind"] == "WAIT":
                time.sleep(0.2)
                continue
            if decision["kind"] != "TRAIN" or decision["batch"]["step"] != lifecycle.completed_step + 1:
                raise ValueError("Invalid synchronized canonical batch cursor")
            self.prepared_identity = decision["batch"]
            self.receiver.wait()
            self.multi_run_manager.synchronize_state()
            return True

    def get_batch(self, *, audit_step: int | None = None) -> list[TensorMicroBatch]:
        micro_batches = self.receiver.receive()
        if audit_step is not None and (
            not micro_batches or any(mb.run_step != audit_step or mb.audit_identity is None for mb in micro_batches)
        ):
            raise ValueError("Audited policy microbatches must identify the next optimizer step")
        if self.elastic_lifecycle is not None:
            if not micro_batches or any(mb.run_step != self.prepared_identity["step"] for mb in micro_batches):
                raise ValueError("Prepared microbatches do not match the canonical step")
            self._pending_identity = None
        return [self._micro_batch_to_tensor(mb) for mb in micro_batches]

    def _micro_batch_to_tensor(self, micro_batch: MicroBatch) -> TensorMicroBatch:
        """Convert a MicroBatch (msgspec struct with lists) to a TensorMicroBatch (dict with tensors)."""
        position_ids = torch.tensor(micro_batch.position_ids, dtype=torch.long).unsqueeze(0)
        token_count = len(micro_batch.input_ids)
        if not token_count or position_ids.numel() != token_count:
            raise ValueError("learner position IDs must cover the nonempty packed tokens")
        # Position-based attention and length-based loss splitting must agree. Count
        # resets on the CPU tensor we already ship, then check each declared start.
        if token_count - position_ids.count_nonzero().item() != len(micro_batch.sequence_lengths):
            raise ValueError("learner position resets must match packed sequence lengths")
        offset = 0
        for length in micro_batch.sequence_lengths:
            if length <= 0 or offset + length > token_count:
                raise ValueError("learner sequence lengths must describe nonempty packed sequences")
            if micro_batch.position_ids[offset] != 0:
                raise ValueError("learner position resets must match packed sequence lengths")
            if (
                micro_batch.loss_mask[offset]
                and (micro_batch.rl_weights is None or micro_batch.rl_weights[offset] != 0)
                or micro_batch.ce_weights is not None
                and micro_batch.ce_weights[offset] != 0
                or micro_batch.ref_kl_weights is not None
                and micro_batch.ref_kl_weights[offset] != 0
            ):
                raise ValueError("learner loss requires context before the first target of every packed sequence")
            offset += length
        if offset != token_count:
            raise ValueError("learner sequence lengths must cover the packed tokens")
        if micro_batch.lora_num_tokens is None:
            micro_batch.lora_num_tokens = [0] * self.multi_run_manager.max_runs
            micro_batch.lora_num_tokens[0] = len(micro_batch.input_ids)
        mm_kwargs: dict[str, Tensor] | None = None
        if micro_batch.mm_kwargs:
            # Each value is an EncodedTensor (dtype, shape, raw bytes).
            # No batch dim — the orchestrator concatenates per-image along
            # dim=0 generically, matching what each HF VLM's forward expects.
            mm_kwargs = {
                key: torch.frombuffer(bytearray(payload.data), dtype=_torch_dtype(payload.dtype)).reshape(payload.shape)
                for key, payload in micro_batch.mm_kwargs.items()
            }
        routed_experts = None
        packed_routed_experts = micro_batch.routed_experts
        if packed_routed_experts is not None:
            routed_experts = (
                torch.frombuffer(
                    packed_routed_experts.data,
                    dtype=_torch_dtype(packed_routed_experts.dtype),
                )
                .reshape(packed_routed_experts.shape)
                .to(torch.int32)
                .unsqueeze(0)
            )
        policy_versions = (
            torch.from_numpy(
                decode_policy_versions(micro_batch.token_policy_versions, len(micro_batch.input_ids)).copy()
            ).unsqueeze(0)
            if micro_batch.token_policy_versions is not None
            else None
        )
        temperatures = torch.tensor(micro_batch.temperatures, dtype=torch.float).unsqueeze(0)
        if not (torch.isfinite(temperatures) & (temperatures > 0)).all():
            raise ValueError("learner token temperatures must be finite and positive")
        result = TensorMicroBatch(
            input_ids=torch.tensor(micro_batch.input_ids, dtype=torch.long).unsqueeze(0),
            position_ids=position_ids,
            advantages=torch.tensor(micro_batch.advantages, dtype=torch.float).unsqueeze(0),
            inference_logprobs=torch.tensor(micro_batch.inference_logprobs, dtype=torch.float).unsqueeze(0),
            ref_logprobs=torch.tensor(micro_batch.ref_logprobs, dtype=torch.float).unsqueeze(0)
            if micro_batch.ref_logprobs is not None
            else None,
            loss_mask=torch.tensor(micro_batch.loss_mask, dtype=torch.bool).unsqueeze(0),
            temperatures=temperatures,
            env_names=micro_batch.env_names,
            sequence_lengths=micro_batch.sequence_lengths,
            lora_num_tokens=torch.tensor(micro_batch.lora_num_tokens, dtype=torch.int32),
            mm_kwargs=mm_kwargs,
            mm_token_type_ids=torch.tensor(micro_batch.mm_token_type_ids, dtype=torch.long).unsqueeze(0)
            if micro_batch.mm_token_type_ids is not None
            else None,
            routed_experts=routed_experts,
            rl_weights=torch.tensor(micro_batch.rl_weights, dtype=torch.float).unsqueeze(0)
            if micro_batch.rl_weights is not None
            else None,
            ce_weights=torch.tensor(micro_batch.ce_weights, dtype=torch.float).unsqueeze(0)
            if micro_batch.ce_weights is not None
            else None,
            ref_kl_weights=torch.tensor(micro_batch.ref_kl_weights, dtype=torch.float).unsqueeze(0)
            if micro_batch.ref_kl_weights is not None
            else None,
            run_id=micro_batch.run_id,
            run_step=micro_batch.run_step,
            token_policy_versions=policy_versions,
        )
        if micro_batch.audit_identity is not None:
            result["audit_identity"] = micro_batch.audit_identity
            result["credit_spans"] = micro_batch.credit_spans
            result["credit_truncated"] = micro_batch.credit_truncated
        if micro_batch.judge_loss_weights is not None:
            if len(micro_batch.judge_loss_weights) != len(micro_batch.sequence_lengths):
                raise ValueError("judge_loss_weights must align with packed sequences")
            for weight in micro_batch.judge_loss_weights:
                if weight is not None:
                    validate_judge_loss_weight(weight)
            result["judge_loss_weights"] = micro_batch.judge_loss_weights
            if micro_batch.judge_shared_prefix:
                result["judge_shared_prefix"] = micro_batch.judge_shared_prefix
        if micro_batch.replay_keys is not None:
            if len(micro_batch.replay_keys) != len(micro_batch.sequence_lengths):
                raise ValueError("Sampler Replay keys must align with packed sequences")
            result["replay_keys"] = micro_batch.replay_keys
        if micro_batch.sampler_heads:
            _unpack_sampler_heads(micro_batch.sampler_heads, result)
        return result


def _unpack_sampler_heads(heads: list[SamplerHead], batch: TensorMicroBatch) -> None:
    """Expand only on the learner. Padding, prompt and duplicate context rows cost no wire bytes."""
    mask = batch["loss_mask"][0]
    width = heads[0].width
    ids = torch.zeros((len(mask), width), dtype=torch.int32)
    logps = torch.zeros_like(ids, dtype=torch.float32)
    covered = torch.zeros_like(mask)
    previous_end = 0
    for head in heads:
        end = head.start + head.rows
        if head.width != width or not previous_end <= head.start < end <= len(mask):
            raise ValueError("Invalid sampler head width or packed target positions")
        for dest, data in ((ids, head.ids), (logps, head.logprobs)):
            dest[head.start : end] = torch.frombuffer(bytearray(data), dtype=dest.dtype).view(-1, width)
        covered[head.start : end] = True
        previous_end = end
    members = mask if batch["rl_weights"] is None else mask & (batch["rl_weights"][0] != 0)
    if (members & ~covered).any():
        raise ValueError("A learner RL target is missing its sampled behavior distribution")
    batch["sampler_topk_ids"] = ids.unsqueeze(0)
    batch["sampler_topk_logprobs"] = logps.unsqueeze(0)


def _torch_dtype(name: str) -> torch.dtype:
    """Resolve a numpy/torch dtype name (e.g. ``"float32"``) to torch.dtype."""
    # Strip the ``numpy.`` prefix some dtype reprs carry.
    name = name.replace("numpy.", "")
    if hasattr(torch, name):
        return getattr(torch, name)
    # numpy ↔ torch alias mismatches (rare but possible) — fall back via numpy.
    import numpy as np

    return torch.from_numpy(np.zeros(1, dtype=np.dtype(name))).dtype
