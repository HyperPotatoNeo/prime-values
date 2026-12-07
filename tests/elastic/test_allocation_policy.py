from dataclasses import replace

import pytest

from internal.elastic_run.allocation_policy import choose_layout, observe_allocation
from prime_rl.utils.elastic_execution.metrics import CanonicalWriter


def offers(count, *trainer):
    return [
        {
            "node_count": count,
            "trainer": {"world_gpus": width, "replication": width // 8},
            "inference": {"gpus": count * 8 - width, "units": count - width // 8},
        }
        for width in trainer
    ]


def test_trusted_local_chooser_is_registered_entirely_in_owner_code(monkeypatch):
    from internal.elastic_run import allocation_policy

    def larger_trainer(observation, choices):
        return max(choice.trainer_gpus for choice in choices)

    def bind(settings, target_nodes):
        settings["schedule"].clear()  # local inputs cannot mutate the owner's admitted policy
        return larger_trainer

    monkeypatch.setitem(
        allocation_policy._INSTALLED,
        "larger_trainer",
        allocation_policy.PolicyRegistration(bind, {"schedule": {}}),
    )
    policy = allocation_policy.validate_policy({"name": "larger_trainer", "schedule": {"3": 16}})
    options = offers(3, 8, 16)
    assert choose_layout(policy, options, None, target_nodes=4) is options[1]
    assert policy["schedule"] == {"3": 16}
    with pytest.raises(ValueError, match="does not accept"):
        allocation_policy.validate_policy({**policy, "name": "bottleneck"})


def test_lookup_is_an_exact_preference_below_target():
    policy = {"name": "lookup_schedule", "schedule": {"3": 16, "4": 24, "6": 40}}
    three = offers(3, 8, 16)
    assert choose_layout(policy, three, None, target_nodes=6) is three[1]
    with pytest.raises(ValueError, match="outside the offered splits"):
        choose_layout(policy, offers(4, 16, 8), None, target_nodes=6)
    for options in (offers(5, 24, 16), offers(6, 24, 40)):
        assert choose_layout(policy, options, None, target_nodes=6) is options[0]


@pytest.mark.parametrize("duration", [10, 60])
def test_bottleneck_requires_recent_overlapping_complete_producer_evidence(tmp_path, duration):
    now = [1000.0]

    def writer(role, axis):
        context = dict(
            run_uid="run",
            attempt_uid="attempt",
            branch_id="branch",
            generation=0,
            term=1,
            role=role,
            incarnation=f"{role}-0",
            metric_stream_id=role,
            wandb_run_id=role,
            metric_axis=axis,
            canonical_dir=str(tmp_path),
            metric_state_dir=str(tmp_path / "state" / role),
        )
        return CanonicalWriter(context, clock=lambda: now[0]), context

    trainer, tc = writer("trainer", "policy_update")
    serving, sc = writer("orchestrator", "shipping_step")
    metrics = {
        "inference/agg/membership_revision": 7,
        "inference/agg/interval_coverage": 1,
        "inference/agg/endpoints_expected": 2,
        "inference/agg/waiting_requests": 3,
    }
    for tick in range(1, 2 * duration // 5 + 1):
        now[0] += 5
        serving.record(metrics, axis="wall_time", step=now[0])
        if tick % (duration // 5) == 0:
            trainer.record(
                {"time/step": duration, "time/wait_for_batch": duration * 0.6, "time/forward_backward": duration * 0.2},
                step=tick * 5 // duration,
                kind="update",
            )

    record = dict(attempt_uid="attempt", generation=0, membership_revision=7, phase_started_at=0)

    def observe():
        return observe_allocation(record, canonical=tmp_path, trainer=tc, orchestrator=sc, now=now[0])

    signal = observe()
    assert (signal.updates, signal.serving_samples, signal.wait_fraction, signal.compute_fraction) == (
        2,
        2 * duration // 5,
        0.6,
        0.2,
    )
    options = offers(8, 32, 8, 24, 40, 56)

    def chosen(signal):
        return choose_layout({"name": "bottleneck"}, options, signal, target_nodes=8)

    assert chosen(signal) is options[2]
    assert chosen(replace(signal, wait_fraction=0.05, compute_fraction=0.8, mean_waiting_per_endpoint=0)) is options[3]
    assert chosen(replace(signal, mean_waiting_per_endpoint=0)) is options[0]
    record["membership_revision"] += 1
    assert observe() is None
    record["membership_revision"] -= 1
    now[0] += 1
    serving.record({**metrics, "inference/agg/interval_coverage": 0}, axis="wall_time", step=now[0])
    assert observe() is None
    now[0] += 200
    assert observe() is None
    assert chosen(None) is options[0]
