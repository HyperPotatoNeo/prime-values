"""Exercise the installed W&B SDK/workspaces without credentials or network I/O."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import wandb
from wandb.apis.public.service_api import ServiceApi
from wandb.proto.wandb_api_pb2 import ApiResponse, GraphQLResponse
from wandb.sdk.lib.service.service_connection import WandbApiFailedError

from prime_rl.configs.shared import WandbConfig
from prime_rl.utils.monitor import wandb as monitor


def _response(data):
    return ApiResponse(graphql_response=GraphQLResponse(data_json=json.dumps(data)))


def _views(*nodes):
    return _response({"project": {"allViews": {"edges": [{"node": node} for node in nodes]}}})


@pytest.fixture
def service(monkeypatch):
    # Do not initialize Api: that would discover credentials and authenticate. Keep
    # the real SDK transport and its GraphQL/protobuf serialization, replacing only
    # the boundary that would launch wandb-core and make network requests.
    api = object.__new__(wandb.Api)
    api._service_api = ServiceApi(wandb.Settings(mode="offline"), timeout=7)
    send = Mock(side_effect=AssertionError("Unexpected W&B service request"))
    monkeypatch.setattr(api._service_api, "send_api_request", send)
    monkeypatch.setattr(
        ServiceApi, "_get_api_session", Mock(side_effect=AssertionError("Unexpected W&B service launch"))
    )
    monkeypatch.setattr(wandb, "Api", Mock(return_value=api))
    # Legacy SDK imports must not mask a regression, even in a developer's env.
    monkeypatch.setitem(sys.modules, "wandb_gql", None)
    return send


def test_monitor_import_does_not_require_legacy_graphql(service):
    namespace = runpy.run_path(monitor.__file__)
    assert callable(namespace["list_views"])
    wandb.Api.assert_not_called()
    service.assert_not_called()


def test_list_views_uses_sdk_service_query_and_bound_variables(service):
    service.side_effect = None
    service.return_value = _views(
        {"displayName": "overview", "name": "nw-first-v"},
        None,
        {"displayName": "overview-v2", "name": "nw-second-v"},
    )
    entity, project = 'team-"quoted"', 'project-"quoted"'

    assert monitor.list_views(entity, project) == [("overview", "nw-first-v"), ("overview-v2", "nw-second-v")]

    service.assert_called_once()
    request = service.call_args.args[0].graphql_request
    assert " ".join(request.query.split()) == (
        "query Views($entity: String!, $project: String!) { project(name: $project, entityName: $entity) { "
        'allViews(viewType: "project-view") { edges { node { name displayName } } } } }'
    )
    assert json.loads(request.variables_json) == {"entity": entity, "project": project}
    assert service.call_args.kwargs == {"timeout": 7}


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"project": None},
        {"project": {}},
        {"project": {"allViews": None}},
        {"project": {"allViews": {"edges": None}}},
        {"project": {"allViews": {"edges": []}}},
        {"project": {"allViews": {"edges": [{}, {"node": None}]}}},
    ],
)
def test_list_views_preserves_empty_response_handling(service, data):
    service.side_effect = None
    service.return_value = _response(data)
    assert monitor.list_views("team", "project") == []


def test_view_discovery_failure_does_not_create_duplicate_overview(service):
    failure = WandbApiFailedError("permission denied")
    service.side_effect = failure

    with pytest.raises(WandbApiFailedError) as exc:
        monitor.ensure_overview_view("team", "project")

    assert exc.value is failure
    service.assert_called_once()  # No upsert after a failed lookup.


def test_malformed_view_is_not_mistaken_for_empty_project(service):
    service.side_effect = None
    service.return_value = _views({"name": "nw-existing-v"})
    with pytest.raises(KeyError, match="displayName"):
        monitor.ensure_overview_view("team", "project")
    service.assert_called_once()


def _saved_view(train_envs, eval_envs):
    workspace = monitor.ws.Workspace(
        entity="team",
        project="project",
        name="overview",
        sections=monitor.build_sections(train_envs, eval_envs),
    )
    return {
        "id": "saved-view-id",
        "displayName": "overview",
        "spec": workspace._to_model().spec.model_dump_json(by_alias=True, exclude_none=True),
    }


def test_overview_reuses_matching_view_through_real_workspace_api(service):
    service.side_effect = [
        _views({"displayName": "overview", "name": "nw-existing-v"}),
        _views(_saved_view(["math", "code"], ["held-out"])),
    ]

    assert monitor.ensure_overview_view("team", "project", train_envs=["code", "math"], eval_envs=["held-out"]) is None

    assert service.call_count == 2  # Discovery and read, no upsert.
    request = service.call_args.args[0].graphql_request
    assert json.loads(request.variables_json)["viewName"] == "nw-existing-v"


@pytest.mark.parametrize("unreadable", [False, True])
def test_overview_versions_new_env_set_and_preserves_existing_views(service, unreadable):
    service.side_effect = [
        _views({"displayName": "overview", "name": "nw-existing-v"}),
        WandbApiFailedError("view unavailable") if unreadable else _views(_saved_view(["old"], ["held-out"])),
        _response({"upsertView": {"view": {"name": "nw-created-v", "id": "created-id"}}}),
    ]

    url = monitor.ensure_overview_view("team", "project", train_envs=["new"], eval_envs=["held-out"])

    assert url == "https://wandb.ai/team/project?nw=created"
    assert service.call_count == 3
    request = service.call_args.args[0].graphql_request
    assert "mutation UpsertView2" in request.query
    variables = json.loads(request.variables_json)
    assert variables["entityName"] == "team"
    assert variables["projectName"] == "project"
    assert variables["displayName"] == "overview-v2"
    assert variables["type"] == "project-view"
    assert "id" not in variables  # Create a new view, never overwrite the old one.
    spec = json.loads(variables["spec"])["section"]
    assert spec["settings"]["xAxis"] == "step"
    assert spec["settings"]["shouldAutoGeneratePanels"] is False
    assert [section["name"] for section in spec["panelBankConfig"]["sections"]] == [
        "train/new",
        "eval/held-out",
        "stability",
        "performance",
    ]


@pytest.mark.parametrize("during_save", [False, True])
def test_online_monitor_keeps_logging_after_overview_transport_failure(service, monkeypatch, during_save):
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("WANDB_SHARED_MODE", raising=False)
    monkeypatch.delenv("WANDB_ARGS", raising=False)
    logger = Mock()
    monkeypatch.setattr(monitor, "get_logger", lambda: logger)
    run = SimpleNamespace(entity="team", project="project")
    monkeypatch.setattr(wandb, "init", Mock(return_value=run))
    monkeypatch.setattr(wandb, "define_metric", Mock())
    log = Mock()
    monkeypatch.setattr(wandb, "log", log)
    failure = WandbApiFailedError("service unavailable")
    service.side_effect = [_views(), failure] if during_save else failure

    instance = monitor.WandbMonitor(WandbConfig(entity="team", project="project"))
    instance.log({"reward": 1.0}, step=3)

    assert instance.wandb is run
    assert service.call_count == (2 if during_save else 1)
    logger.warning.assert_called_once_with("Failed to create W&B overview view - service unavailable")
    log.assert_called_once_with({"reward": 1.0, "step": 3})


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_offline_monitor_never_queries_workspaces(service, monkeypatch, mode):
    monkeypatch.setenv("WANDB_MODE", mode)
    monkeypatch.setenv("WANDB_SHARED_MODE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("WANDB_ARGS", raising=False)
    init = Mock(return_value=SimpleNamespace(entity="team", project="project"))
    monkeypatch.setattr(wandb, "init", init)
    monkeypatch.setattr(wandb, "define_metric", Mock())

    monitor.WandbMonitor(WandbConfig(entity="team", project="project"))

    assert init.call_args.kwargs["settings"].mode == mode
    wandb.Api.assert_not_called()
    service.assert_not_called()


@pytest.mark.parametrize("timeout", [None, 2.5])
def test_terminal_stream_uses_supplied_init_budget_or_ordinary_default(service, monkeypatch, timeout):
    run = SimpleNamespace(summary={}, finish=Mock())
    init = Mock(return_value=run)
    monkeypatch.setattr(wandb, "init", init)
    kwargs = {} if timeout is None else {"init_timeout": timeout}
    assert monitor.finalize_stream(
        "run", project="project", entity="team", outcome="cancelled", mode="offline", **kwargs
    )
    assert init.call_args.kwargs["settings"].init_timeout == (60 if timeout is None else timeout)
    run.finish.assert_called_once_with(exit_code=1)
    service.assert_not_called()


def test_terminal_stream_sdk_finish_timeout_never_reports_delivery(service, monkeypatch):
    run = SimpleNamespace(summary={}, finish=Mock(side_effect=TimeoutError("SDK upload timed out")))
    init = Mock(return_value=run)
    monkeypatch.setattr(wandb, "init", init)
    assert not monitor.finalize_stream(
        "run", project="project", entity="team", outcome="cancelled", mode="offline", init_timeout=2.5
    )
    settings = init.call_args.kwargs["settings"]
    assert settings.finish_timeout == 2.5 and settings.finish_timeout_raises is True
    service.assert_not_called()


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_terminal_stream_rejects_invalid_startup_budget_before_sdk(service, monkeypatch, timeout):
    init = Mock()
    monkeypatch.setattr(wandb, "init", init)
    with pytest.raises(ValueError, match="finite and positive"):
        monitor.finalize_stream("run", project="project", entity="team", outcome="cancelled", init_timeout=timeout)
    init.assert_not_called()
    service.assert_not_called()


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_actual_local_elastic_sdk_preserves_target_without_scratch_symlinks(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("WANDB_MODE", mode)
    monkeypatch.setenv("WANDB_ENTITY", "role-team")
    monkeypatch.setenv("WANDB_BASE_URL", "https://original.example")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("WANDB_ARGS", raising=False)
    monkeypatch.delenv("WANDB_SHARED_MODE", raising=False)
    output = tmp_path / "scratch/trainer/generation_0"
    output.mkdir(parents=True)
    context = {
        "run_uid": "run",
        "attempt_uid": "attempt",
        "role": "trainer",
        "wandb_run_id": "symlink-proof",
        "canonical_dir": str(tmp_path / "canonical"),
        "metric_state_dir": str(tmp_path / "metric-state/trainer"),
        "metric_axis": "policy_update",
        "incarnation": "trainer-instance",
    }
    from prime_rl.utils.elastic_execution.metrics import bounded_provider_call

    def open_monitor(binding):
        return bounded_provider_call(
            lambda: monitor.WandbMonitor(
                WandbConfig(project="elastic-offline-test", offline=False), output, elastic=binding
            ),
            context=binding,
            provider="WandbMonitor",
            phase="init",
            limit=120,
            late_result=lambda instance: instance.close(),
        )

    def close_monitor(instance, binding):
        bounded_provider_call(instance.close, context=binding, provider="WandbMonitor", phase="close", limit=30)

    instance = open_monitor(context)
    try:
        instance.log({"loss": 0.25}, step=1)
        assert instance.wandb.settings.symlink is False
        assert instance.wandb.settings.init_timeout == 90
        assert instance.wandb.settings.finish_timeout == 30
        assert instance.wandb.settings.finish_timeout_raises is True
        if mode == "offline":
            assert Path(instance.wandb.dir).is_relative_to(Path(context["metric_state_dir"]))
            assert Path(instance.wandb.dir).is_dir()
        assert not any(path.is_symlink() for path in output.rglob("*"))
        state = json.loads((Path(context["metric_state_dir"]) / "wandb-stream.json").read_text())
        assert state["mode"] == mode and state["attempt_uid"] == "attempt"
        assert state["entity"] is None
        assert state["confirmed_target"] == {
            "entity": "role-team",
            "project": "elastic-offline-test",
            "run_id": "symlink-proof",
            "base_url": "https://original.example",
        }
    finally:
        close_monitor(instance, context)
        wandb.teardown()
    monkeypatch.setenv("WANDB_ENTITY", "different-default-team")
    monkeypatch.setenv("WANDB_BASE_URL", "https://different.example")
    restarted_context = {**context, "incarnation": "trainer-next", "generation": 1}
    restarted = open_monitor(restarted_context)
    try:
        assert restarted.wandb.entity == "role-team"
        assert restarted.wandb.settings.base_url == "https://original.example"
        assert json.loads((Path(context["metric_state_dir"]) / "wandb-stream.json").read_text()) == state
    finally:
        close_monitor(restarted, restarted_context)
        wandb.teardown()
    assert monitor.finalize_stream(
        state["wandb_run_id"],
        project=state["confirmed_target"]["project"],
        entity=state["confirmed_target"]["entity"],
        base_url=state["confirmed_target"]["base_url"],
        outcome="cancelled",
        mode=state["mode"],
        directory=Path(context["metric_state_dir"]) / "finalization",
        init_timeout=10,
    )
    wandb.teardown()
