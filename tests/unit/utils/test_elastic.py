import asyncio
import socket
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from renderers import Qwen3VLRendererConfig
from verifiers.v1.configs.client import TrainClientConfig

from prime_rl.configs.shared import ClientConfig, ElasticConfig
from prime_rl.utils.elastic import (
    AdapterState,
    ElasticInferencePool,
    ServerState,
    check_server_model,
    discover_ready_servers,
    discover_server_ips,
)


@pytest.mark.parametrize("ips", [["10.0.0.3", "10.0.0.1", "10.0.0.2"], ["10.0.0.1"]])
def test_discover_server_ips_returns_sorted_ips(ips):
    with patch("socket.gethostbyname_ex", return_value=("hostname", [], ips)):
        assert discover_server_ips("hostname") == sorted(ips)


def test_discover_server_ips_on_dns_failure():
    with patch("socket.gethostbyname_ex", side_effect=socket.gaierror("lookup failed")):
        assert discover_server_ips("hostname") == []


@pytest.mark.parametrize(
    "models,status,expected",
    [
        (["model-a", "model-b"], 200, (True, True)),
        (["other-model"], 200, (False, True)),
        ([], 500, (False, False)),
    ],
)
def test_check_server_model(models, status, expected):
    def reply(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(status, json={"data": [{"id": name} for name in models]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    with patch("httpx.AsyncClient", return_value=client):
        assert asyncio.run(check_server_model("http://worker", "model-a")) == expected


def test_check_server_model_on_connection_error():
    def fail(request):
        raise httpx.ConnectError("Connection refused", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(fail))
    with patch("httpx.AsyncClient", return_value=client):
        assert asyncio.run(check_server_model("http://worker", "model-a")) == (False, False)


@pytest.mark.parametrize(
    "states,expected",
    [
        ([], []),
        ([(False, True), (False, True)], []),
        ([(True, True), (False, True), (False, True)], ["http://10.0.0.1:8000/v1"]),
    ],
    ids=["empty-dns", "healthy-without-model", "mixed"],
)
def test_discover_ready_servers(states, expected):
    ips = [f"10.0.0.{i}" for i in range(1, len(states) + 1)]
    with (
        patch("prime_rl.utils.elastic.discover_server_ips", return_value=ips),
        patch("prime_rl.utils.elastic.check_server_model", side_effect=states),
    ):
        assert asyncio.run(discover_ready_servers("hostname", 8000, "my-lora")) == expected


@pytest.fixture
def client_config():
    return ClientConfig(elastic=ElasticConfig(hostname="hostname"), api_key_var="PRIME_API_KEY")


@pytest.fixture
def pool(client_config):
    return ElasticInferencePool(client_config=client_config, model_name="base-model")


@pytest.mark.parametrize(
    "desired,loaded,matches",
    [
        (None, None, True),
        (None, AdapterState("x", Path("/x"), 0), True),
        (100, AdapterState("lora", Path("/weights/step_100"), 100), True),
        (100, AdapterState("lora", Path("/weights/step_50"), 50), False),
        (100, AdapterState("lora", Path("/other/path"), 100), True),
        (0, AdapterState("lora", Path("/other/path"), 0), False),
        (100, None, False),
    ],
    ids=["base", "base-with-adapter", "same-path", "different-step", "moved", "zero-step", "missing"],
)
def test_adapter_matches_desired(pool, desired, loaded, matches):
    if desired is not None:
        pool._desired.path = Path(f"/weights/step_{desired}")
        pool._desired.step = desired
    assert pool._adapter_matches_desired(loaded) is matches


@pytest.mark.parametrize(
    "name,root,expected_step",
    [("target", "/weights/step_42", 42), ("target", "/weights/step-99", 99), ("missing", "/weights/step_42", None)],
)
def test_loaded_adapter_is_selected_by_name_and_parses_step(pool, name, root, expected_step):
    pool._desired.name = name
    response = httpx.Response(
        200,
        request=httpx.Request("GET", "http://worker/v1/models"),
        json={
            "data": [
                {"id": "base-model", "parent": None, "root": "base-model"},
                {"id": "other", "parent": "base-model", "root": "/weights/step_48"},
                {"id": "target", "parent": "base-model", "root": root},
            ],
        },
    )
    pool._admin_clients["worker"] = client = AsyncMock()
    client.get.return_value = response
    loaded = asyncio.run(pool._get_loaded_adapter("worker"))
    client.get.assert_awaited_once_with("/v1/models")
    assert loaded == (None if expected_step is None else AdapterState(name, Path(root), expected_step))


def test_elastic_clients_preserve_renderer_model_name_when_model_name_updates(client_config):
    renderer = Qwen3VLRendererConfig()
    pool = ElasticInferencePool(
        client_config=client_config,
        model_name="Qwen/Qwen3-VL-4B-Instruct",
        train_client_type="renderer",
        renderer_config=renderer,
    )
    pool._servers = {"10.0.0.1": ServerState(ip="10.0.0.1", url="http://10.0.0.1:8000/v1", status="ready")}
    pool.update_model_name("r8-smoke")
    assert pool.train_clients == [
        TrainClientConfig(
            renderer=renderer,
            renderer_model_name="Qwen/Qwen3-VL-4B-Instruct",
            api_key_var="PRIME_API_KEY",
            base_url="http://10.0.0.1:8000/v1",
            headers={},
        )
    ]
