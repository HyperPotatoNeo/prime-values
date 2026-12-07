from prime_rl.trainer.sft.data import FakeDataset


def test_fake_dataset_state():
    dataset = FakeDataset(vocab_size=10000, seq_len=128)
    dataiter = iter(dataset)

    # Initial state
    assert dataset.state_dict() == {"step": 0, "epoch": 0}

    # Iterate
    next(dataiter)
    assert dataset.state_dict() == {"step": 1, "epoch": 0}
    next(dataiter)
    assert dataset.state_dict() == {"step": 2, "epoch": 0}
    next(dataiter)
    assert dataset.state_dict() == {"step": 3, "epoch": 0}
    next(dataiter)
    assert dataset.state_dict() == {"step": 4, "epoch": 0}


def test_random_fake_documents_agree_across_cp_peers_and_resume(monkeypatch):
    from types import SimpleNamespace

    from prime_rl.trainer.sft import data

    for seq_len in (1, 9):
        monkeypatch.setattr(data, "get_world", lambda: SimpleNamespace(world_size=2, rank=0))
        first = FakeDataset(5, seq_len, length="variable", non_dp_size=2)
        monkeypatch.setattr(data, "get_world", lambda: SimpleNamespace(world_size=2, rank=1))
        second = FakeDataset(5, seq_len, length="variable", non_dp_size=2)
        for _ in range(8):
            second.load_state_dict(first.state_dict())
            row = next(iter(first))
            assert next(iter(second)) == row
            assert len({len(column) for column in row.values()}) == 1 and max(row["input_ids"]) < 5
