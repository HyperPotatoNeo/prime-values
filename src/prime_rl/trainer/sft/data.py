import json
import uuid
from collections import defaultdict, deque
from functools import partial
from itertools import chain
from typing import Literal, NotRequired, TypedDict, cast

import torch
from datasets import Dataset, interleave_datasets, load_dataset
from jaxtyping import Bool, Int
from renderers.base import Renderer, build_training_sample
from torch import Tensor
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset, get_worker_info
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.sft import DataConfig, LossMaskConfig, SFTDataConfig
from prime_rl.trainer.world import get_world
from prime_rl.utils.chat_template import (
    IncrementalTokenizationError,
    build_incremental_token_mask,
    deserialize_tool_calls,
    normalize_messages,
    strip_message_content,
)
from prime_rl.utils.logger import get_logger
from prime_rl.utils.sequence import PackedSequenceMetadata, packed_metadata_from_positions

STACKING_DATASET_BUCKET_TIMEOUT = 10


class Sample(TypedDict):
    input_ids: list[int]
    position_ids: list[int]
    loss_mask: list[bool]
    target_ids: list[int]


class Batch(TypedDict):
    input_ids: Int[Tensor, "batch seq"]
    position_ids: Int[Tensor, "batch seq"]
    target_ids: Int[Tensor, "batch seq"]
    loss_mask: Bool[Tensor, "batch seq"]
    packing_metadata: NotRequired[PackedSequenceMetadata]


class StatefulIterableDataset(Stateful, IterableDataset):
    """SFT dataset are iterable (infinite) and stateful (can be checkpointed)."""

    def __init__(self, non_dp_size: int = 1):
        self.step, self.epoch = 0, 0
        self.num_samples = defaultdict(int)
        self.num_tokens = defaultdict(int)
        self.fast_forward = False
        self._setup_world_info(non_dp_size)

    def state_dict(self) -> dict:
        return {"step": self.step, "epoch": self.epoch}

    @property
    def local_entries_read(self) -> int:
        """Raw source entries visited on this data rank, including ones skipped by processing."""
        return (self.step + self.data_world_size - 1 - self.data_rank) // self.data_world_size

    def load_state_dict(self, state_dict: dict):
        assert "step" in state_dict and "epoch" in state_dict
        self.fast_forward = True
        self.step = state_dict["step"]
        self.epoch = state_dict["epoch"]

    def _setup_world_info(self, non_dp_size: int):
        worker_info = get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id, num_workers = 0, 1
        world = get_world()
        if non_dp_size < 1 or world.world_size % non_dp_size:
            raise ValueError("world_size must be divisible by non_dp_size")
        self.data_rank = world.rank // non_dp_size * num_workers + worker_id
        self.data_world_size = world.world_size // non_dp_size * num_workers


class FakeDataset(StatefulIterableDataset):
    """A dataset of fake tokens"""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        length: Literal["fixed", "variable"] = "fixed",
        input_ids: Literal["increasing", "random"] = "random",
        non_dp_size: int = 1,
    ):
        super().__init__(non_dp_size)
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.length = length
        self.input_ids = input_ids

    def __iter__(self):
        while True:
            self.step += 1

            # Skip samples that don't belong to this data rank
            if (self.step - 1) % self.data_world_size != self.data_rank:
                continue

            # CP peers and restored iterators must see the same document at this cursor.
            generator = torch.Generator().manual_seed(self.step)
            seq_len = self.seq_len
            if self.length == "variable" and seq_len > 1:
                seq_len = torch.randint(1, seq_len, (1,), generator=generator).item()
            input_ids = (
                [(self.step - 1) % self.vocab_size] * (seq_len + 1)
                if self.input_ids == "increasing"
                else torch.randint(0, self.vocab_size, (seq_len + 1,), generator=generator).tolist()
            )
            position_ids = list(range(seq_len))
            loss_mask = [True] * seq_len
            fake_sample = {
                "input_ids": input_ids[:-1],
                "target_ids": input_ids[1:],
                "position_ids": position_ids,
                "loss_mask": loss_mask,
            }
            self.num_samples["fake"] += 1
            self.num_tokens["fake"] += seq_len
            yield fake_sample


class SFTDataset(StatefulIterableDataset):
    """A dataset wrapping a HF SFT dataset with prompt/completion or raw messages format."""

    def __init__(
        self,
        dataset: Dataset | None,
        tokenizer: PreTrainedTokenizer | None,
        shuffle: bool = True,
        seed: int = 0,
        seq_len: int = 128,
        non_dp_size: int = 1,
        loss_mask_config: LossMaskConfig = LossMaskConfig(),
        max_examples: int | None = None,
        max_epochs: int | None = None,
        renderer: Renderer | None = None,
        weighted_source: SFTDataConfig | None = None,
    ):
        super().__init__(non_dp_size)
        self.logger = get_logger()
        self._dataset = dataset
        self.weighted_source = weighted_source
        self.interleave_seed = seed
        if weighted_source is not None:
            self.interleave_seed = (
                weighted_source.interleave_seed if weighted_source.interleave_seed is not None else weighted_source.seed
            )
        self.tokenizer = tokenizer
        self.shuffle = shuffle
        self.seed = seed
        self.seq_len = seq_len
        self.loss_mask_config = loss_mask_config
        self.max_examples = max_examples
        self.max_epochs = max_epochs
        self.renderer = renderer
        self._warned_chat_template_kwargs = False

        if self.tokenizer is None:
            self.logger.warning("No tokenizer provided, will not process examples")

        if dataset is not None and max_examples is not None:
            self._dataset = dataset.take(max_examples)

    @property
    def dataset(self) -> Dataset:
        # Resolve a weighted stream after the loader has restored its cursor. Interleave only once.
        if self._dataset is None:
            assert self.weighted_source is not None
            dataset = load_sft_dataset(self.weighted_source, interleave_seed=self.interleave_seed)
            self._dataset = dataset if self.max_examples is None else dataset.take(self.max_examples)
        return self._dataset

    @property
    def num_examples(self) -> int:
        return len(self.dataset)

    def state_dict(self) -> dict:
        state = super().state_dict()
        if self.weighted_source is not None:
            state["interleave_seed"] = self.interleave_seed
        return state

    def load_state_dict(self, state_dict: dict):
        if self.weighted_source is not None:
            explicit = self.weighted_source.interleave_seed
            saved = state_dict.get("interleave_seed")
            if saved is None:
                if explicit is None and self.weighted_source.seed != 0:
                    raise ValueError(
                        "This weighted SFT cursor does not identify the interleave seed. Set data.interleave_seed "
                        "to the original mix seed (0 on historical runs, data.seed on the seeded release)."
                    )
                saved = explicit if explicit is not None else 0
            elif explicit is not None and saved != explicit:
                raise ValueError(
                    "data.interleave_seed conflicts with the saved SFT stream. Use ckpt.skip_dataloader for a new stream."
                )
            if saved != self.interleave_seed:
                self.interleave_seed = saved
                self._dataset = None
        super().load_state_dict(state_dict)

    def _process(self, example: dict) -> dict | None:
        # Skip processing if no tokenizer was provided
        if self.tokenizer is None:
            return example

        def resolve_messages(example: dict) -> list[dict]:
            # `messages` takes precedence over explicit split fields and is interpreted
            # as a whole-chat training sample with an empty prompt.
            if "messages" in example:
                messages = normalize_messages(example["messages"], default_role="assistant")
            elif "prompt" in example and "completion" in example:
                messages = normalize_messages(example["prompt"], default_role="user") + normalize_messages(
                    example["completion"], default_role="assistant"
                )
            else:
                raise ValueError(
                    "All examples in the dataset must have either a 'messages' column "
                    "or both 'prompt' and 'completion' columns for SFT"
                )

            # Deserialize tool call arguments from message list, if present - assumes OAI format
            # Reference: https://platform.openai.com/docs/guides/function-calling#handling-function-calls
            messages = deserialize_tool_calls(messages)

            # Strip content from all messages so that incremental tokenization works
            # NOTE: This has the side effect that we do never train on leading or trailing whitespace
            return strip_message_content(messages)

        messages = resolve_messages(example)

        # Parse available tools, if present - assumes OAI format
        # Reference: https://platform.openai.com/docs/guides/function-calling#function-tool-example
        # Accepts either `tools` or `tool_defs` (the verifiers rollout format),
        # as either a JSON-encoded string of a list or a list of dicts. Tools
        # arriving in the verifiers shape are converted to OAI form so any
        # downstream chat template can consume them.
        raw_tools = example.get("tools", example.get("tool_defs"))
        if not raw_tools:
            tools = []
        else:
            if isinstance(raw_tools, str):
                raw_tools = json.loads(raw_tools)
            tools = [
                t
                if isinstance(t, dict) and t.get("type") == "function" and "function" in t
                else {
                    "type": "function",
                    "function": {
                        "name": t.get("name"),
                        "description": t.get("description"),
                        "parameters": t.get("parameters"),
                        **({} if t.get("strict") is None else {"strict": t["strict"]}),
                    },
                }
                for t in raw_tools
            ]

        def should_mask(message: dict) -> bool:
            assert "role" in message, "Message must have a role"
            match message["role"]:
                case "user":
                    return True if self.loss_mask_config.user else False
                case "assistant":
                    return True if self.loss_mask_config.assistant else False
                case "system":
                    return True if self.loss_mask_config.system else False
                case "tool":
                    return True if self.loss_mask_config.tool else False
                case _:
                    raise ValueError(f"Invalid message role: {message['role']}")

        # Renderers may opt into using their own stop and per-role body masks for SFT.
        # Older renderers retain the dataset's EOS and role-mask convention.
        renderer_targets = getattr(self.renderer, "use_rendered_sft_targets", False)
        if self.renderer is not None:
            if example.get("chat_template_kwargs") and not self._warned_chat_template_kwargs:
                self.logger.warning(
                    "Example carries chat_template_kwargs but a renderer is configured; "
                    "renderers don't forward chat_template_kwargs (model-specific "
                    "renderers bake their template behavior in). These kwargs will "
                    "be ignored. Further warnings suppressed for this dataset."
                )
                self._warned_chat_template_kwargs = True

            sample = build_training_sample(
                self.renderer,
                messages,
                role_to_mask=should_mask,
                content_sft_roles=(
                    {role for role in ("system", "user", "tool") if getattr(self.loss_mask_config, role)}
                    if renderer_targets
                    else None
                ),
                tools=tools,
                ensure_final_stop=renderer_targets,
            )
            input_ids, loss_mask = sample.token_ids, sample.loss_mask
        else:
            try:
                input_ids, loss_mask = build_incremental_token_mask(
                    self.tokenizer,
                    messages,
                    role_to_mask=should_mask,
                    tools=tools,
                    chat_template_kwargs=example.get("chat_template_kwargs", {}),
                    collapse_consecutive_tool_messages=True,
                )
            except IncrementalTokenizationError as e:
                self.logger.warning(f"Skipping example {example.get('__index', '')}: {e}")
                return None

        if not renderer_targets:
            # A leading BOS can share the EOS id. Only target tokens count here.
            eos = self.tokenizer.eos_token_id
            if eos is not None and eos not in input_ids[1:] and messages:
                input_ids.append(eos)
                loss_mask.append(should_mask(messages[-1]))

        # Prepare inputs
        target_ids = input_ids.copy()[1:]
        loss_mask = loss_mask[1:]
        input_ids = input_ids[:-1]

        if sum(loss_mask[: self.seq_len]) == 0:
            self.logger.warning(
                f"Skipping example {example.get('__index', '')} because no trainable tokens were found within the context window ({self.seq_len}). This is to prevent NaN loss."
            )
            return

        assert len(input_ids) == len(loss_mask) == len(target_ids), (
            f"input_ids, loss_mask and target_ids must have the same length, but got {len(input_ids)=}, {len(loss_mask)=}, {len(target_ids)=}"
        )
        assert sum(loss_mask) > 0, "There are no tokens in this sample that contribute to the loss"

        # Create sample (with one fake target for the last token)
        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "loss_mask": loss_mask,
            "position_ids": list(range(len(input_ids))),
        }

    def __iter__(self):
        """
        Apply chat template and tokenize a single example in prompt + completion format (https://github.com/huggingface/trl/blob/de27d612b026526ba39b88eee348994d7636e033/trl/trainer/sft_trainer.py#L661)
        """
        num_examples = self.num_examples
        if not num_examples:
            if self.max_epochs is None:
                raise ValueError("Cannot train SFT on an empty dataset")
            return
        dataset = self.dataset.shuffle(seed=self.epoch + self.seed) if self.shuffle else self.dataset
        while True:
            self.step += 1

            # Determine epoch from current step
            epoch = (self.step - 1) // num_examples

            # Break if max epochs is reached
            if self.max_epochs is not None and epoch >= self.max_epochs:
                break

            # Update stored epoch if new epoch is reached, optionally shuffle
            if epoch > self.epoch:
                self.epoch = epoch
                dataset = self.dataset.shuffle(seed=self.epoch + self.seed) if self.shuffle else self.dataset

            # Skip samples that don't belong to this data rank
            if (self.step - 1) % self.data_world_size != self.data_rank:
                continue

            # Get example
            example = dataset[(self.step - 1) % num_examples]

            # Process example
            processed_example = self._process(cast(dict, example))

            # If processed example is None, skip it (e.g. if tokenized sample exceeds context window)
            if processed_example is None:
                continue

            # Yield the example
            example = cast(dict, example)
            subset_or_split = example.get("__subset") or example.get("__split")
            self.logger.debug(
                f"Yield example {example.get('__index', '')}"
                + (f" from {subset_or_split} " if subset_or_split else " ")
                + f"with {len(processed_example.get('input_ids', []))} tokens ({sum(processed_example.get('loss_mask', []))} trainable tokens)"
            )
            self.num_samples[subset_or_split] += 1
            self.num_tokens[subset_or_split] += len(processed_example.get("input_ids", []))
            yield processed_example


def pad_sample(sample: Sample, length: int, *, window: int | None = None) -> Sample:
    """Right-pad a single row. Padding continues the last position and carries no loss."""
    if len(sample["input_ids"]) == length:
        return sample
    n = min(length, len(sample["input_ids"]))
    padding = length - n
    start = sample["position_ids"][n - 1] + 1 if n else 0
    positions = range(start, start + padding)
    padded_positions = list(positions) if window is None else [pos % window for pos in positions]
    return Sample(
        input_ids=sample["input_ids"][:n] + [0] * padding,
        target_ids=sample["target_ids"][:n] + [0] * padding,
        position_ids=sample["position_ids"][:n] + padded_positions,
        loss_mask=sample["loss_mask"][:n] + [False] * padding,
    )


class CatDataset(StatefulIterableDataset):
    """Build fixed-length rows, isolating documents when the attention path requires it."""

    def __init__(
        self,
        dataset: StatefulIterableDataset,
        seq_len: int,
        *,
        pack: bool = True,
        evaluation: bool = False,
        window: int | None = None,
    ):
        self.logger = get_logger()
        self.dataset = dataset
        self.seq_len = seq_len
        self.pack = pack
        self.window = window if window is not None else seq_len
        self.evaluation = evaluation

    def state_dict(self) -> dict:
        return {"dataset": self.dataset.state_dict()}

    def load_state_dict(self, state_dict: dict):
        self.dataset.load_state_dict(state_dict["dataset"])

    def __iter__(self):
        packed_samples, seq_len = defaultdict(list), 0
        for sample in self.dataset:
            if not self.pack:
                yield pad_sample(sample, self.seq_len)
                continue
            # Evaluation counts each target within its context window, including the last row.
            length = min(len(sample["input_ids"]), self.window)
            if self.evaluation and seq_len and seq_len + length > self.seq_len:
                yield pad_sample(packed_samples, self.seq_len, window=self.window)
                packed_samples, seq_len = defaultdict(list), 0
            # Add sample to packed samples
            for key, value in sample.items():
                assert isinstance(value, list), f"Value for key {key} must be a list"
                packed_samples[key].extend(value if length == len(value) else value[:length])

            # Update sequence length
            seq_len += length

            # If batch is full, truncate and yield it
            if seq_len >= self.seq_len:
                for key, value in packed_samples.items():
                    assert isinstance(value, list), f"Value for key {key} must be a list"
                    packed_samples[key] = value[: self.seq_len]
                yield packed_samples
                packed_samples, seq_len = defaultdict(list), 0
        if seq_len:
            yield pad_sample(packed_samples, self.seq_len, window=self.window)


class StackDataset(StatefulIterableDataset):
    """A dataset that stacks samples into batch with a fixed area"""

    def __init__(self, dataset: StatefulIterableDataset, max_area: int, *, seq_len: int | None = None):
        self.logger = get_logger()
        self.dataset = dataset
        self.max_area = max_area
        self.bucket_sizes = []
        width = seq_len if seq_len is not None else max_area
        if width < 256 or width % 256 or max_area < width or max_area % width:
            raise ValueError("Stacked SFT needs a window divisible by 256 and a whole number of rows")
        while width % 256 == 0:
            self.bucket_sizes.insert(0, width)
            width //= 2
        self.logger.debug(f"Initialized {len(self.bucket_sizes)} buckets (bucket_sizes={self.bucket_sizes})")
        # Checkpoint state
        self.step = 0
        self.buckets = [[] for _ in range(len(self.bucket_sizes))]
        self.bucket_timers: list[int | None] = [None] * len(self.buckets)
        self.pending = deque()

    def state_dict(self) -> dict:
        return {
            "dataset": self.dataset.state_dict(),
            "step": self.step,
            "buckets": self.buckets,
            "bucket_timers": self.bucket_timers,
            "bucket_sizes": self.bucket_sizes,
            "max_area": self.max_area,
            "pending": list(self.pending),
        }

    def load_state_dict(self, state_dict: dict):
        cursor = state_dict["dataset"]
        if (
            isinstance(self.dataset, SFTDataset)
            and self.dataset.weighted_source is not None
            and "interleave_seed" not in cursor
        ):
            # The stack geometry fields were introduced with configurable interleaving.
            seed = self.dataset.weighted_source.seed if "bucket_sizes" in state_dict else 0
            cursor = {**cursor, "interleave_seed": seed}
        self.dataset.load_state_dict(cursor)
        self.step = state_dict["step"]
        if "bucket_sizes" in state_dict:
            if state_dict["bucket_sizes"] != self.bucket_sizes or state_dict["max_area"] != self.max_area:
                raise ValueError("SFT stack geometry changed. Use ckpt.skip_dataloader for a new stream.")
            self.buckets = state_dict["buckets"]
            self.bucket_timers = state_dict["bucket_timers"]
            self.pending = deque(state_dict["pending"])
            return
        # Older snapshots included the just-yielded full bucket. Its records are
        # already trained. Re-bucket only the records still waiting to be used.
        buckets = state_dict["buckets"]
        for index, bucket in enumerate(buckets):
            width = self.max_area // 2 ** (len(buckets) - index - 1)
            if len(bucket) * width < self.max_area:
                self.pending.extend(bucket)
            elif bucket:
                self.step += 1

    def _take_bucket(self, index: int):
        rows = [pad_sample(sample, self.bucket_sizes[index]) for sample in self.buckets[index]]
        self.buckets[index] = []
        self.bucket_timers[index] = None
        return {key: [row[key] for row in rows] for key in rows[0]}

    def __iter__(self):
        def pending_records():
            while self.pending:
                yield self.pending.popleft()

        for sample in chain(pending_records(), self.dataset):
            # Each document has the same context window as the other packing strategies.
            len_sample = len(sample["input_ids"])
            if len_sample > self.bucket_sizes[-1]:
                for key, value in sample.items():
                    assert isinstance(value, list)
                    sample[key] = sample[key][: self.bucket_sizes[-1]]
                len_sample = self.bucket_sizes[-1]

            # Add sample to bucket
            def find_bucket_idx(len_sample: int) -> int:
                bucket_idx = 0
                while bucket_idx < len(self.bucket_sizes) - 1 and len_sample > self.bucket_sizes[bucket_idx]:
                    bucket_idx += 1
                return bucket_idx

            bucket_idx = find_bucket_idx(len_sample)
            self.buckets[bucket_idx].append(sample)

            # Check if bucket has timed out
            bucket_timer = self.bucket_timers[bucket_idx]
            if bucket_timer is not None:
                hit_timeout = bucket_timer + STACKING_DATASET_BUCKET_TIMEOUT < self.step
            else:
                hit_timeout = False

            # Check if bucket is full
            is_full = self.bucket_sizes[bucket_idx] * len(self.buckets[bucket_idx]) >= self.max_area

            if is_full or hit_timeout:
                if hit_timeout:
                    while bucket_idx < len(self.buckets) - 1:
                        if (
                            self.bucket_sizes[bucket_idx + 1]
                            * (len(self.buckets[bucket_idx]) + len(self.buckets[bucket_idx + 1]))
                            < self.max_area
                        ):
                            self.buckets[bucket_idx + 1].extend(self.buckets[bucket_idx])
                            self.buckets[bucket_idx] = []
                            self.bucket_timers[bucket_idx] = None
                            bucket_idx += 1
                        else:
                            break

                    while self.bucket_sizes[bucket_idx] * len(self.buckets[bucket_idx]) < self.max_area:
                        dummy_sample = {}
                        for key, value in sample.items():
                            dummy_sample[key] = [0]
                        self.buckets[bucket_idx].append(dummy_sample)

                # Advance the checkpoint cursor before yielding this batch.
                self.step += 1
                yield self._take_bucket(bucket_idx)
            elif self.bucket_timers[bucket_idx] is None:
                self.bucket_timers[bucket_idx] = self.step

        for index, bucket in enumerate(self.buckets):
            if bucket:
                yield self._take_bucket(index)


def stack_collate(samples: list[Sample], *, device: str = "cuda") -> Batch:
    return {
        "input_ids": torch.tensor(samples[0]["input_ids"], dtype=torch.long, device=device),
        "position_ids": torch.tensor(samples[0]["position_ids"], dtype=torch.long, device=device),
        "loss_mask": torch.tensor(samples[0]["loss_mask"], dtype=torch.bool, device=device),
        "target_ids": torch.tensor(samples[0]["target_ids"], dtype=torch.long, device=device),
    }


def cat_collate(samples: list[Sample], *, with_packing_metadata: bool = False, device: str = "cuda") -> Batch:
    positions = torch.tensor([sample["position_ids"] for sample in samples], dtype=torch.long)
    batch: Batch = {
        "input_ids": torch.stack([torch.tensor(sample["input_ids"]) for sample in samples], dim=0).long().to(device),
        "position_ids": positions.to(device),
        "loss_mask": torch.stack([torch.tensor(sample["loss_mask"]) for sample in samples], dim=0).bool().to(device),
        "target_ids": torch.stack([torch.tensor(sample["target_ids"]) for sample in samples], dim=0).long().to(device),
    }
    if with_packing_metadata:
        batch["packing_metadata"] = packed_metadata_from_positions(positions, batch["position_ids"].device)
    return batch


def setup_and_interleave_datasets(
    dataset_name: str,
    subsets_and_splits: list[tuple[str | None, str]],
    probabilities: list[float] | None,
    stopping_strategy: Literal["first_exhausted", "all_exhausted"],
    seed: int = 0,
) -> Dataset:
    logger = get_logger()
    datasets = []
    if stopping_strategy == "all_exhausted" and probabilities is not None and 0.0 in probabilities:
        # A source that cannot be drawn will never exhaust in the map-style interleaver.
        subsets_and_splits = [source for source, p in zip(subsets_and_splits, probabilities, strict=True) if p > 0]
        probabilities = [p for p in probabilities if p > 0]
    for subset, split in subsets_and_splits:
        logger.debug(f"Loading dataset {dataset_name} with {subset=} and {split=}")
        dataset = cast(Dataset, load_dataset(dataset_name, subset, split=split))
        num_examples = len(dataset)
        dataset = dataset.add_column("__subset", [subset] * num_examples, new_fingerprint=str(uuid.uuid4()))
        dataset = dataset.add_column("__split", [split] * num_examples, new_fingerprint=str(uuid.uuid4()))
        dataset = dataset.add_column("__index", list(range(num_examples)), new_fingerprint=str(uuid.uuid4()))
        datasets.append(dataset)
    if len(datasets) > 1:
        logger.debug(f"Interleaving datasets with {probabilities=} and {stopping_strategy=}")
        dataset = interleave_datasets(
            datasets,
            probabilities=probabilities,
            stopping_strategy=stopping_strategy,
            seed=seed,
        )
    else:
        dataset = datasets[0]

    return dataset


def load_sft_dataset(config: SFTDataConfig, *, interleave_seed: int | None = None) -> Dataset:
    """Load and interleave the raw HF dataset. This is the expensive I/O step."""
    if config.subsets is None:
        sources = [(None, split) for split in (config.splits if config.splits is not None else ["train"])]
    elif config.splits is None:
        sources = [(subset, "train") for subset in config.subsets]
    else:
        sources = list(zip(config.subsets, config.splits, strict=True))
    if interleave_seed is None:
        interleave_seed = config.interleave_seed if config.interleave_seed is not None else config.seed
    return setup_and_interleave_datasets(
        dataset_name=config.name,
        subsets_and_splits=sources,
        probabilities=config.probabilities,
        seed=interleave_seed,
        stopping_strategy=config.stopping_strategy,
    )


def setup_dataset(
    tokenizer: PreTrainedTokenizer,
    config: DataConfig,
    non_dp_size: int = 1,
    *,
    max_epochs: int | None = None,
    raw_dataset: Dataset | None = None,
    renderer: Renderer | None = None,
) -> StatefulIterableDataset:
    if config.type == "fake":
        return FakeDataset(
            vocab_size=tokenizer.vocab_size,
            seq_len=config.seq_len,
            length=config.length,
            input_ids=config.input_ids,
            non_dp_size=non_dp_size,
        )
    elif config.type == "sft":
        if raw_dataset is None and not config.is_weighted_mix:
            raw_dataset = load_sft_dataset(config)
        return SFTDataset(
            raw_dataset,
            tokenizer,
            shuffle=config.shuffle,
            seed=config.seed,
            seq_len=config.seq_len,
            loss_mask_config=config.loss_mask,
            non_dp_size=non_dp_size,
            max_epochs=max_epochs,
            renderer=renderer,
            weighted_source=config if config.is_weighted_mix else None,
        )
    else:
        raise ValueError(f"Invalid dataset type: {config.type}")


def setup_dataloader(
    dataset: StatefulIterableDataset,
    config: DataConfig,
    *,
    with_packing_metadata: bool = False,
    pack_sequences: bool = True,
    evaluation: bool = False,
    device: str = "cuda",
) -> StatefulDataLoader:
    if config.pack_function == "stack":
        stacking_dataset = StackDataset(dataset, config.seq_len * config.micro_batch_size, seq_len=config.seq_len)
        return StatefulDataLoader(stacking_dataset, batch_size=1, collate_fn=partial(stack_collate, device=device))
    if config.pack_function == "cat":
        capacity = config.seq_len * config.micro_batch_size if pack_sequences else config.seq_len
        dataset = CatDataset(dataset, capacity, pack=pack_sequences, evaluation=evaluation, window=config.seq_len)
        collate = partial(cat_collate, with_packing_metadata=with_packing_metadata, device=device)
        return StatefulDataLoader(
            dataset, batch_size=1 if pack_sequences else config.micro_batch_size, collate_fn=collate
        )
    raise ValueError(f"Invalid pack function: {config.pack_function}")
