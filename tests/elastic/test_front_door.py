"""Offline preview, explicit admission and submission receipts at the provider boundary."""

import json
from types import SimpleNamespace

import pytest

from prime_rl.entrypoints import elastic


def single_node_config(*, dry_run):
    return SimpleNamespace(
        elastic_execution=True,
        dry_run=dry_run,
        orchestrator=SimpleNamespace(train=None, eval=None),
        deployment=SimpleNamespace(
            type="single_node",
            gpus_per_node=4,
            num_train_gpus=2,
            num_infer_gpus=1,
            num_value_train_gpus=0,
            num_value_eval_gpus=0,
            num_ema_gpus=0,
        ),
        inference=SimpleNamespace(
            deployment=SimpleNamespace(type="single_node"),
            parallel=SimpleNamespace(tp=1),
            vllm_extra={},
            enable_expert_parallel=False,
        ),
        trainer=SimpleNamespace(model=SimpleNamespace(dp_replicate=1, cp=1, ep="auto")),
    )


def test_preview_does_not_load_a_provider(monkeypatch, capsys):
    monkeypatch.setenv("PRIME_RL_ELASTIC_PROVIDER", "missing")
    result = elastic.launch(single_node_config(dry_run=True))
    assert json.loads(capsys.readouterr().out) == result
    assert result["status"] == "UNVERIFIED_PREVIEW" and not result["submitted"]
    assert result["plan"]["core"]["nodes"] == [{"trainer": 2, "inference": 1}]


def test_live_request_requires_a_provider(monkeypatch):
    monkeypatch.delenv("PRIME_RL_ELASTIC_PROVIDER", raising=False)
    result = elastic.launch(single_node_config(dry_run=False))
    assert result["status"] == "PROVIDER_REQUIRED" and not result["submitted"]
    assert elastic.result_exit_code(result) != 0


@pytest.mark.parametrize(("cp", "ep"), [(3, "auto"), (4, 2), (2, 6)])
def test_preview_rejects_incompatible_trainer_geometry(cp, ep):
    config = single_node_config(dry_run=True)
    config.deployment.gpus_per_node = 16
    config.deployment.num_train_gpus = 8
    config.trainer.model.cp, config.trainer.model.ep = cp, ep
    with pytest.raises(elastic.PlanError, match="invariant trainer island"):
        elastic.preview(config)


def test_live_provider_receives_the_original_config_and_returns_a_receipt():
    config = single_node_config(dry_run=False)
    received = []

    class Provider:
        def submit(self, request):
            received.append(request)
            return "accepted-id"

    result = elastic.launch(config, provider=Provider(), operation_id="example-run")
    assert received == [elastic.ElasticRequest(config, elastic.preview(config), "example-run")]
    assert result["receipt"] == "accepted-id" and result["submitted"]
    assert elastic.result_exit_code(result) == 0


def test_live_submission_rejects_an_unbound_evaluation_grader():
    def require_grading_model():
        raise ValueError("select a grading model")

    config = single_node_config(dry_run=False)
    task = SimpleNamespace(require_grading_model=require_grading_model)
    entry = SimpleNamespace(env=SimpleNamespace(taskset=SimpleNamespace(task=task)))
    config.orchestrator.eval = SimpleNamespace(env=[entry])
    provider = SimpleNamespace(submit=lambda request: pytest.fail("provider received an unresolved request"))
    with pytest.raises(ValueError, match="select a grading model"):
        elastic.launch(config, provider=provider)
