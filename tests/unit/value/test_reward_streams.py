from dataclasses import replace

import pytest

from prime_rl.configs.value import ValueFunctionConfig
from prime_rl.orchestrator.trajectories import TrainableSpan, TrainingLayout
from prime_rl.orchestrator.value_context import TokenPrefix
from prime_rl.value.credit import FLOAT32_MAX, compute_value_result, sequential_value_layout
from prime_rl.value.trajectory import RewardStream, ValueTrajectory, ValueTrajectorySample

# Generation order interleaves roles and differs from the stored branch order.
FIRST = TrainableSpan(node_index=1, sample_index=1, node_start=0, sample_start=1, length=1)
OTHER = TrainableSpan(node_index=2, sample_index=0, node_start=0, sample_start=1, length=2)
SECOND = TrainableSpan(node_index=3, sample_index=1, node_start=1, sample_start=3, length=1)
LAST = TrainableSpan(node_index=4, sample_index=0, node_start=0, sample_start=4, length=1)
SPANS = (FIRST, OTHER, SECOND, LAST)


def trajectory(reward, prefix=None):
    return ValueTrajectory(
        samples=(
            ValueTrajectorySample((0, 1, 2, 3, 4), (False, True, True, False, True), (False, True, True, True, True)),
            ValueTrajectorySample((5, 6, 7, 8), (False, True, False, True), (False, True, False, True)),
        ),
        training_layout=TrainingLayout((0, 1), ((2, 4), (1, 3)), SPANS),
        reward=reward,
        prefix=prefix,
        env_name="test",
        group_id="1",
        policy_version=2,
    )


def n_step_mixture(rewards, values, gamma, lam):
    """Explicitly weight each n-step return, including the full terminal return."""
    result = []
    for start in range(len(rewards)):
        target = 0.0
        for stop in range(start + 1, len(rewards) + 1):
            n = stop - start
            partial = sum(gamma**i * reward for i, reward in enumerate(rewards[start:stop]))
            weight = lam ** (n - 1)
            if stop < len(rewards):
                partial += gamma**n * values[stop]
                weight *= 1 - lam
            target += weight * partial
        result.append(target)
    return result


@pytest.mark.parametrize(("gamma", "policy_lambda", "target_lambda"), [(0.0, 1.0, 0.0), (0.7, 0.25, 0.8), (1, 1, 1)])
@pytest.mark.parametrize("prefix", [None, TokenPrefix((21, 22), 1)])
def test_role_stream_gae_matches_n_step_returns_across_turns(gamma, policy_lambda, target_lambda, prefix):
    # A fully supervised reward of zero and a missing label occupy disjoint
    # parts of the same physical turn. Only the former is a critic label.
    supervised_zero = replace(OTHER, node_start=1, sample_start=2, length=1)
    reward = (
        RewardStream((FIRST, SECOND, LAST), ((0, 1e16), (0, 1.2), (0, -1e16), (1, -0.4), (2, 0.6))),
        RewardStream((supervised_zero,), ()),
    )
    traj = trajectory(reward, prefix)
    cfg = ValueFunctionConfig(
        model={"seq_len": 12}, gamma=gamma, gae_lambda=policy_lambda, value_target_lambda=target_lambda
    )
    values = [[900.0, -100.0, 4.0, 900.0, 0.8], [900.0, 0.5, 900.0, -0.2]]
    inputs = [prefix.lift(row, fill=999.0) for row in values] if prefix else values
    layout = sequential_value_layout(traj, cfg, uses_policy_gae=True, branch_semantics=None)
    predictions, advantages, returns = compute_value_result(traj, inputs, cfg, layout=layout)
    assert predictions == values
    assert [list(mask) for mask in traj.credit_masks()] == [
        [False, False, True, False, True],
        [False, True, False, True],
    ]
    stream_values = [0.5, -0.2, 0.8]
    rewards = [1.2, -0.4, 0.6]
    targets = n_step_mixture(rewards, stream_values, gamma, target_lambda)
    qs = n_step_mixture(rewards, stream_values, gamma, policy_lambda)
    expected = [q - value for q, value in zip(qs, stream_values, strict=True)]
    assert advantages[0] == pytest.approx([0.0, 0.0, -4.0, 0.0, expected[2]])
    assert advantages[1] == pytest.approx([0.0, expected[0], 0.0, expected[1]])
    assert returns[0] == pytest.approx([0.0, 0.0, 0.0, 0.0, targets[2]])
    assert returns[1] == pytest.approx([0.0, targets[0], 0.0, targets[1]])


def test_terminal_stream_exactly_reproduces_scalar_sequential_credit():
    scalar = trajectory(0.71)
    explicit = trajectory((RewardStream.terminal(SPANS, 0.71),))
    cfg = ValueFunctionConfig(model={"seq_len": 12}, gamma=0.7, gae_lambda=0.3, value_target_lambda=0.85)
    values = [[8.0, 0.3, 0.6, 4.0, 0.17], [8.0, 0.67, 8.0, -0.63]]
    assert scalar.credit_masks()[0] is scalar.samples[0].mask
    assert [tuple(m) for m in scalar.credit_masks()] == [tuple(m) for m in explicit.credit_masks()]
    assert compute_value_result(scalar, values, cfg, layout=scalar.training_layout) == compute_value_result(
        explicit, values, cfg, layout=None
    )


def test_absent_streams_exclude_all_actions_and_never_fall_back_to_scalar():
    traj = trajectory(())
    cfg = ValueFunctionConfig(model={"seq_len": 12})
    values = [[5.0] * 5, [8.0] * 4]
    _, advantages, returns = compute_value_result(traj, values, cfg, layout=None)
    assert advantages == returns == [[0.0] * 5, [0.0] * 4]
    assert all(not any(mask) for mask in traj.credit_masks())


def test_truncation_cannot_move_reward_events_to_an_earlier_action():
    cfg = ValueFunctionConfig(model={"seq_len": 3})
    traj = trajectory((RewardStream.terminal((FIRST, SECOND), 1.0),))
    with pytest.raises(ValueError, match="visible"):
        sequential_value_layout(traj, cfg, uses_policy_gae=False, branch_semantics=None)
    with pytest.raises(ValueError, match="visible"):
        compute_value_result(traj, [[0.0] * 3, [0.0] * 3], cfg, layout=None)
    # Truncation of actions outside a stream cannot change its return.
    available = trajectory((RewardStream.terminal((FIRST,), 1.0),))
    assert sequential_value_layout(available, cfg, uses_policy_gae=True, branch_semantics=None) is None


@pytest.mark.parametrize(
    ("spans", "events", "error"),
    [
        ((), (), "at least one"),
        ((LAST, FIRST), (), "generation order"),
        ((FIRST,), ((-1, 1.0),), "index"),
        ((FIRST,), ((1, 1.0),), "index"),
        ((FIRST,), ((False, 1.0),), "index"),
        ((FIRST,), ((0, float("nan")),), "finite"),
        ((FIRST,), ((0, float("inf")),), "finite"),
    ],
)
def test_invalid_streams_are_rejected(spans, events, error):
    with pytest.raises(ValueError, match=error):
        RewardStream(spans, events)


def test_streams_cannot_overlap_or_address_context_tokens():
    with pytest.raises(ValueError, match="share an action"):
        trajectory((RewardStream((FIRST,), ()), RewardStream((FIRST, SECOND), ())))
    for span in (replace(OTHER, sample_start=2), replace(FIRST, sample_index=0), replace(SECOND, node_start=0)):
        with pytest.raises(ValueError, match="uniquely trainable"):
            trajectory((RewardStream((span,), ()),))
    with pytest.raises(ValueError, match="materialized"):
        replace(trajectory((RewardStream((FIRST,), ()),)), training_layout=None)


def test_stale_layout_cannot_supervise_masked_or_out_of_bounds_tokens():
    traj = trajectory((RewardStream.terminal((FIRST,), 1.0),))
    branch = traj.samples[FIRST.sample_index]
    for mask in [(False,), (False, False, False, True)]:
        with pytest.raises(ValueError, match="uniquely trainable"):
            replace(traj, samples=(traj.samples[0], replace(branch, mask=mask)))


def test_explicit_credit_must_fit_training_precision():
    with pytest.raises(ValueError, match="finite float32"):
        RewardStream((FIRST,), ((0, 1e300),))
    with pytest.raises(ValueError, match="combined"):
        RewardStream((FIRST,), ((0, FLOAT32_MAX), (0, FLOAT32_MAX)))
    stream = RewardStream((FIRST, SECOND), ((0, FLOAT32_MAX), (1, FLOAT32_MAX)))
    cfg = ValueFunctionConfig(model={"seq_len": 12})
    values = [[0.0] * 5, [0.0] * 4]
    with pytest.raises(ValueError, match="advantage or critic target"):
        compute_value_result(trajectory((stream,)), values, cfg, layout=None)
    values[1][1] = -FLOAT32_MAX
    with pytest.raises(ValueError, match="advantage or critic target"):
        compute_value_result(trajectory((RewardStream.terminal((FIRST,), FLOAT32_MAX),)), values, cfg, layout=None)
