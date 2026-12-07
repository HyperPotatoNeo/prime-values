import torch

from prime_rl.trainer.rl.normalization import UPDATE_OBJECTIVE_DEFINITIONS, comparable_update, count_loss_tokens


def test_component_counts_ignore_weight_magnitude_and_keep_observation_losses():
    batch = {
        "loss_mask": torch.tensor([True, True, False, True]),
        "rl_weights": torch.tensor([0.5, 1.25, 20.0, 0.0]),
        "ce_weights": torch.tensor([0.0, 0.5, 2.0, 0.0]),
        "ref_kl_weights": torch.tensor([0.0, 0.0, 0.25, 0.0]),
    }
    assert count_loss_tokens([batch]) == (2, 2, 1)
    partitions = [{key: value[part] for key, value in batch.items()} for part in (slice(0, 1), slice(1, 4))]
    assert count_loss_tokens(partitions) == (2, 2, 1)


def test_implicit_rl_weights_and_empty_components():
    batch = {
        "loss_mask": torch.tensor([True, False, True]),
        "rl_weights": None,
        "ce_weights": None,
        "ref_kl_weights": None,
    }
    assert count_loss_tokens([batch]) == (2, 0, 0)
    assert count_loss_tokens([]) == (0, 0, 0)


def test_comparable_update_names_the_reduced_numbers_and_every_denominator_is_defined():
    objective = 0.1 + 0.2
    comparable = comparable_update(objective, 3, 1, 2)
    assert comparable == {
        "loss/update_objective": objective,
        "loss/rl_denominator": 3,
        "loss/ce_denominator": 1,
        "loss/ref_kl_denominator": 2,
    }
    assert {"rl", "ce", "ref_kl"} <= UPDATE_OBJECTIVE_DEFINITIONS["denominator_definition"].keys()


def test_physical_work_counts_include_dummy_compute_and_count_context_shards_once(monkeypatch):
    from prime_rl.trainer.rl.normalization import global_policy_batch_counts

    batch = {
        "loss_mask": torch.tensor([False, True, False, True, False]),
        "sequence_lengths": [2, 3],
        "rl_weights": None,
        "ce_weights": None,
        "ref_kl_weights": None,
    }
    dummy = {**batch, "loss_mask": torch.zeros(1, dtype=torch.bool), "sequence_lengths": [1]}

    # Mirror full local inputs on the second CP rank, and add a DP peer with
    # four unlabelled physical tokens in one segment on each of its CP ranks.
    def reduce(counts, op, group):
        counts.mul_(2).add_(torch.tensor([0, 0, 0, 0, 8, 32]))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert global_policy_batch_counts([batch, dummy], device="cpu", group=None, cp_size=2) == ((4, 1, 1), 10, 30)


def test_empty_rl_sequences_contribute_no_trust_region_observation():
    from prime_rl.configs.trainer import DefaultLossConfig, IPOLossConfig
    from prime_rl.trainer.rl.loss import LossInputs, setup_rl_loss_fn

    policy = torch.tensor([-0.1], requires_grad=True)
    inputs = LossInputs(policy, torch.tensor([-2.0]), None, torch.ones(1), torch.tensor([True]))
    for config in (DefaultLossConfig(), IPOLossConfig()):
        inputs.loss_mask = torch.tensor([True])
        loss = setup_rl_loss_fn(config)
        assert loss(inputs).metrics["is_masked"] == 1
        inputs.loss_mask = torch.tensor([False])
        empty = loss(inputs)
        assert empty.metrics == {}
        assert torch.autograd.grad(empty.loss, policy)[0].item() == 0


def test_one_token_microbatch_reaches_policy_loss_and_backward():
    from prime_rl.configs.trainer import DefaultLossConfig
    from prime_rl.trainer.rl.loss import (
        compute_entropy,
        compute_loss,
        selective_log_softmax,
        setup_rl_loss_fn,
        shift_tensor_left,
        shift_tensor_right,
        split_token_stream,
    )

    # A length-one sequence has no preceding prediction. Its first token is
    # masked, yet this worker must participate in the distributed backward.
    logits = torch.tensor([[[2.0, -1.0]]], requires_grad=True)
    labels = shift_tensor_left(torch.tensor([[1]]))
    logprobs = shift_tensor_right(selective_log_softmax(logits, labels))
    entropy = shift_tensor_right(compute_entropy(logits))
    assert logprobs.shape == entropy.shape == (1, 1)
    lengths = [1]
    loss, _ = compute_loss(
        trainer_logprobs=split_token_stream(logprobs, lengths),
        inference_logprobs=split_token_stream(torch.tensor([[-1.0]]), lengths),
        ref_logprobs=split_token_stream(None, lengths),
        advantages=split_token_stream(torch.tensor([[1.0]]), lengths),
        loss_mask=split_token_stream(torch.tensor([[False]]), lengths),
        rl_weights=None,
        ce_weights=None,
        ref_kl_weights=None,
        rl_loss_fn=setup_rl_loss_fn(DefaultLossConfig()),
        rl_scale=1,
        ce_scale=1,
        ref_kl_scale=1,
    )
    loss.backward()
    assert loss.item() == 0.0
    assert logits.grad.tolist() == [[[0.0, 0.0]]]
