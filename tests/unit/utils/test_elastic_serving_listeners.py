"""Elastic serving units refuse resolved vLLM arguments that open an unfenceable listener."""

from argparse import Namespace

import pytest

from prime_rl.configs.inference import InferenceConfig
from prime_rl.utils.elastic_execution.serving import ServingFenceError, unit_listener_contract


def resolved(**config):
    inference = InferenceConfig(model={"name": "Qwen/Qwen3-0.6B"}, **config)
    return inference.to_vllm(inference.vllm_extra)


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"kv_cache_offload": {"type": "native", "cpu": {"num_bytes": 1 << 30}}},  # listener-free CPU offload
        {"vllm_extra": {"kv_events_config": {"enable_kv_cache_events": False}}},
        {"vllm_extra": {"kv_events_config": {"enable_kv_cache_events": True, "publisher": "null"}}},
        {"vllm_extra": {"distributed_executor_backend": "mp"}},
    ],
)
def test_single_node_local_units_are_allowed(config):
    unit_listener_contract(resolved(**config))


@pytest.mark.parametrize(
    "config, reason",
    [
        ({"parallel": {"dp": 2}}, "data parallelism"),
        ({"vllm_extra": {"enable_elastic_ep": True}}, "enable_elastic_ep"),
        ({"vllm_extra": {"data_parallel_hybrid_lb": True}}, "data_parallel_hybrid_lb"),
        ({"vllm_extra": {"nnodes": 2, "node_rank": 1}}, "multi-node"),
        ({"vllm_extra": {"distributed_executor_backend": "ray"}}, "distributed_executor_backend"),
        ({"vllm_extra": {"kv_events_config": {"enable_kv_cache_events": True}}}, "KV event publisher"),
        ({"kv_cache_offload": {"type": "mooncake", "cpu": {"num_bytes": 1 << 30}}}, "KV connector"),
        (
            {"kv_cache_offload": {"type": "native", "cpu": {"num_bytes": 1 << 30}, "disk": {"path": "/scratch/kv"}}},
            "disk-tier",
        ),
        ({"vllm_extra": {"kv_transfer_config": '{"kv_connector": "NixlConnector", "kv_role": "kv_both"}'}}, "KV"),
        (
            {
                "kv_cache_offload": {"type": "native", "cpu": {"num_bytes": 1 << 30}},
                "vllm_extra": {
                    "kv_transfer_config": {
                        "kv_connector": "MultiConnector",
                        "kv_connector_extra_config": {
                            "connectors": [
                                {"kv_connector": "OffloadingConnector"},
                                {"kv_connector": "LMCacheConnectorV1"},
                            ]
                        },
                    }
                },
            },
            "KV connector",
        ),
    ],
)
def test_listeners_outside_the_branch_table_are_refused_after_overrides(config, reason):
    with pytest.raises(ServingFenceError, match=reason):
        unit_listener_contract(resolved(**config))


def test_contract_reads_vllm_config_objects_as_well_as_dicts():
    events = Namespace(enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://*:5557")
    with pytest.raises(ServingFenceError, match="KV event publisher"):
        unit_listener_contract(Namespace(kv_events_config=events))
