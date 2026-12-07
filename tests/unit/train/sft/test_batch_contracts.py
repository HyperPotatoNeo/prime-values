from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset, interleave_datasets
from transformers import LlamaConfig, LlamaForCausalLM

from prime_rl.configs.sft import SFTDataConfig
from prime_rl.trainer.sft.data import (
    Sample,
    SFTDataset,
    StackDataset,
    load_sft_dataset,
    setup_dataloader,
    setup_dataset,
)
from prime_rl.utils.sequence import model_supports_sequence_packing


def example(tokens):
    return Sample(
        input_ids=tokens, target_ids=tokens, position_ids=list(range(len(tokens))), loss_mask=[True] * len(tokens)
    )


def dataset(samples):
    return SFTDataset(Dataset.from_list(samples), tokenizer=None, shuffle=False, max_epochs=1)


@pytest.mark.parametrize(
    ("probabilities", "strategy"),
    [([0.0, 0.0, 1.0], "all_exhausted"), ([0.25, 0.0, 0.75], "all_exhausted"), ([0.25, 0.0, 0.75], "first_exhausted")],
)
def test_zero_probability_sources_in_weighted_sft(monkeypatch, probabilities, strategy):
    sources = {name: Dataset.from_dict({"id": [f"{name}0", f"{name}1"]}) for name in ["a", "b", "c"]}
    selected = [name for name, p in zip(sources, probabilities, strict=True) if p or strategy == "first_exhausted"]
    loaded = []

    def load_source(name, subset, split):
        assert subset in selected
        loaded.append(subset)
        return sources[subset]

    monkeypatch.setattr("prime_rl.trainer.sft.data.load_dataset", load_source)
    config = SFTDataConfig(subsets=list(sources), probabilities=probabilities, stopping_strategy=strategy, seed=42)
    result = load_sft_dataset(config)
    assert loaded == selected
    weights = [p for p in probabilities if p or strategy == "first_exhausted"]
    reference = interleave_datasets(
        [sources[name] for name in selected], probabilities=weights, stopping_strategy=strategy, seed=42
    )
    assert list(result["id"]) == list(reference["id"])


@pytest.mark.parametrize("probabilities", [[0.0, 0.0], [-0.1, 1.1], [float("nan"), 0.5], [float("inf"), 0.0]])
def test_invalid_sft_probabilities_fail_at_configuration(probabilities):
    with pytest.raises(ValueError, match="finite, nonnegative and sum to 1"):
        SFTDataConfig(subsets=["a", "b"], probabilities=probabilities)


def test_eager_training_isolates_documents_with_real_attention():
    torch.manual_seed(17)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_implementation="eager",
    )
    model = LlamaForCausalLM(config).eval()
    data = SFTDataConfig(seq_len=8, micro_batch_size=2, batch_size=2)
    second = example([2, 3, 4])

    def run(first):
        loader = setup_dataloader(
            dataset([example(first), second]), data, pack_sequences=model_supports_sequence_packing(model), device="cpu"
        )
        batch = next(iter(loader))
        assert batch["loss_mask"].sum(dim=1).tolist() == [len(first), 3]
        return model(batch["input_ids"], position_ids=batch["position_ids"]).logits[1, :3]

    oracle = model(torch.tensor([second["input_ids"]])).logits[0]
    torch.testing.assert_close(run([7, 8, 9]), oracle)
    torch.testing.assert_close(run([12, 11, 10]), oracle)


@pytest.mark.parametrize("packing,can_pack", [("cat", True), ("cat", False), ("stack", True)])
def test_validation_window_and_partial_rows_match_across_packers(packing, can_pack):
    data = SFTDataConfig(seq_len=256, micro_batch_size=2, batch_size=2, pack_function=packing)
    loader = setup_dataloader(
        dataset([example([1] * n) for n in (400, 253, 7)]), data, pack_sequences=can_pack, evaluation=True, device="cpu"
    )
    batches = list(loader)
    assert sum(batch["loss_mask"].sum().item() for batch in batches) == 256 + 253 + 7
    assert max(batch["position_ids"].max().item() for batch in batches) < 256


def test_weighted_stream_resume_across_seed_formats(monkeypatch):
    sources = {
        name: Dataset.from_dict({"id": [offset + i for i in range(6)]}) for name, offset in [("a", 0), ("b", 10)]
    }
    monkeypatch.setattr("prime_rl.trainer.sft.data.load_dataset", lambda name, subset, split: sources[subset])
    monkeypatch.setattr(SFTDataset, "_process", lambda self, row: example([row["id"]] * 256))

    def loader(packing, mix_seed=None):
        data = SFTDataConfig(
            name="fixture",
            subsets=["a", "b"],
            probabilities=[0.5, 0.5],
            shuffle=False,
            seed=22,
            interleave_seed=mix_seed,
            pack_function=packing,
            seq_len=256,
            micro_batch_size=1,
        )
        return setup_dataloader(setup_dataset(None, data, max_epochs=1), data, device="cpu")

    def ids(batches):
        return [int(batch["input_ids"][0, 0]) for batch in batches]

    # The saved cursor is identical for two streams with different epoch lengths.
    for mix_seed, expected in [(0, [11, 12, 13, 14, 15, 10, 11, 3, 12, 4, 13, 5]), (22, [3, 11, 12, 13, 4, 14, 15, 5])]:
        for packing in ("stack", "cat"):
            original = loader(packing, mix_seed)
            it = iter(original)
            for _ in range(4):
                next(it)
            state = original.state_dict()
            assert ids(it) == expected
            assert state["dataset_state"]["dataset"].pop("interleave_seed") == mix_seed
            if packing == "stack" and mix_seed == 0:
                for key in ("bucket_sizes", "max_area", "pending"):
                    del state["dataset_state"][key]
            restored = loader(packing)
            restored.load_state_dict(state)
            if packing == "cat":
                with pytest.raises(ValueError, match="data.interleave_seed"):
                    next(iter(restored))
                restored = loader(packing, mix_seed)
                restored.load_state_dict(state)
            restored_iter = iter(restored)
            assert ids([next(restored_iter)]) == expected[:1]
            marked = restored.state_dict()
            assert marked["dataset_state"]["dataset"]["interleave_seed"] == mix_seed
            resumed = loader(packing)
            resumed.load_state_dict(marked)
            assert ids(resumed) == expected[1:]

    assert ids(loader("cat")) == ids(loader("cat", 22))


def test_old_stack_cursor_replays_only_buffered_untrained_documents():
    data = dataset([example([4] * 300)])
    stack = StackDataset(data, max_area=512, seq_len=256)
    stack.load_state_dict(
        {
            "dataset": {"step": 0, "epoch": 0},
            "step": 2,
            "buckets": [[example([2] * 20)], [example([3] * 400)]],
            "bucket_timers": [2, None],
        }
    )
    batch = next(iter(stack))
    assert [row[0] for row in batch["input_ids"]] == [2, 4]
    assert sum(map(sum, batch["loss_mask"])) == 276
    state = stack.state_dict()
    assert all(not bucket for bucket in state["buckets"])
    resumed = StackDataset(dataset([example([4] * 300)]), max_area=512, seq_len=256)
    resumed.load_state_dict(state)
    assert list(resumed) == []


def _validate_uneven(rank, rendezvous):
    from prime_rl.trainer.sft.train import evaluate_sft

    dist.init_process_group("gloo", init_method=Path(rendezvous).as_uri(), rank=rank, world_size=2)
    try:
        model = torch.nn.Dropout(0.8).train()
        values = [3, 5] if rank == 0 else []
        batches = [{"target_ids": torch.tensor([[v]]), "loss_mask": torch.ones(1, 1, dtype=torch.bool)} for v in values]
        calls = []

        def loss(batch):
            assert not model.training
            calls.append(1)
            mask = batch["loss_mask"]
            return model(batch["target_ids"].float())[mask].sum(), mask.sum()

        result = evaluate_sft(
            model, batches, loss, seq_len=4, with_packing_metadata=False, group=dist.group.WORLD, device="cpu"
        )
        assert result == (4.0, 2, 0) and len(calls) == 2 and model.training
    finally:
        dist.destroy_process_group()


def test_empty_validation_rank_joins_forwards_without_contributing_targets(tmp_path):
    torch.multiprocessing.spawn(_validate_uneven, args=(str(tmp_path / "peers"),), nprocs=2)
