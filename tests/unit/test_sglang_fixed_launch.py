import os
import signal
import subprocess
import sys
import threading
from contextlib import ExitStack
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.inference.sglang import launch
from prime_rl.inference.sglang.launch import native_args


def make(backend="sglang", broadcast="nccl", orchestrator=None, elastic_execution=False, **inference):
    return RLConfig.model_validate(
        {
            "elastic_execution": elastic_execution,
            "trainer": {},
            "orchestrator": orchestrator or {},
            "weight_broadcast": {"type": broadcast},
            "inference": {"backend": backend, **inference},
            "deployment": {"type": "single_node", "num_train_gpus": 1, "num_infer_gpus": 2},
        }
    )


def test_sglang_single_node_routes_dp_across_endpoints():
    config = make()
    client = config.orchestrator.model.client
    assert client.base_url == ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"]
    assert client.dp_rank_count == 1
    assert config.trainer.weight_broadcast.inference_world_size == 2
    assert config.trainer.weight_broadcast.model_dump()["receiver_backend"] == "sglang"
    with pytest.raises(ValueError, match="one SGLang TP group"):
        native_args(config.inference, 1234)  # each endpoint gets --parallel.dp 1 from the launcher


@pytest.mark.parametrize("bind,loopback", [("0.0.0.0", "127.0.0.1"), ("::", "[::1]")])
def test_historical_resolved_sglang_wildcard_routes(bind, loopback):
    saved = make(server={"host": bind, "port": 8105}).model_dump(mode="json")
    client = saved["orchestrator"]["model"]["client"]
    client["base_url"] = [f"http://{bind}:{port}/v1" for port in (8105, 8106)]
    config = RLConfig.model_validate(saved)
    assert config.orchestrator.model.client.base_url == [f"http://{loopback}:{port}/v1" for port in (8105, 8106)]
    client["base_url"].reverse()
    with pytest.raises(ValidationError, match="match or unset"):
        RLConfig.model_validate(saved)


def test_vllm_single_node_unchanged():
    config = make(backend="vllm")
    assert "receiver_backend" not in config.trainer.weight_broadcast.model_dump()
    client = config.orchestrator.model.client
    assert client.base_url == ["http://127.0.0.1:8000/v1"] and client.dp_rank_count == 2


@pytest.mark.parametrize(
    "bad", [{"enable_expert_parallel": True}, {"enable_dbo": True}, {"vllm_extra": {"max_num_seqs": 8}}]
)
def test_sglang_refuses_unsupported(bad):
    with pytest.raises(ValidationError):
        make(**bad)


def test_sglang_requires_nccl():
    with pytest.raises(ValidationError, match="NCCL"):
        make(broadcast="filesystem")


def test_elastic_policy_uses_certified_members_and_token_eval():
    teacher = {"name": "frozen", "base_url": ["http://127.0.0.1:8000/v1"]}
    evaluation = {"env": [{"env": {"taskset": {"id": "reverse-text"}}}]}
    config = make(
        broadcast="filesystem",
        elastic_execution=True,
        orchestrator={"eval": evaluation, "algo": {"type": "opd", "teacher": teacher}},
    )
    assert config.orchestrator.algo.teacher.base_url == teacher["base_url"]
    assert config.orchestrator.eval.env[0].use_train_client
    assert config.orchestrator.model.client.dp_rank_count == 1
    assert config.inference.weight_broadcast.type == "filesystem"
    reloaded = RLConfig.model_validate_json(config.model_dump_json())
    assert reloaded.orchestrator.eval.env[0].use_train_client
    with pytest.raises(ValidationError, match="renderer token client"):
        evaluation["env"][0]["use_train_client"] = False
        make(elastic_execution=True, orchestrator={"eval": evaluation})


def test_engine_specific_options_require_selected_backend():
    with pytest.raises(ValidationError, match="requires inference.backend"):
        InferenceConfig(sglang={})


def test_policy_scoring_and_independent_teacher():
    assert make(orchestrator={"algo": {"type": "opsd"}}).orchestrator.algo.type == "opsd"
    teacher = {"name": "frozen", "base_url": ["http://teacher:8100/v1"]}
    make(orchestrator={"algo": {"type": "opd", "teacher": teacher}})
    with pytest.raises(ValidationError, match="independent teacher"):
        make(orchestrator={"algo": {"type": "opd", "teacher": {**teacher, "base_url": ["http://127.0.0.1:8000/v1"]}}})


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_owned_ipv4_wildcard_claims_other_loopbacks(backend):
    model = make(backend=backend).orchestrator.model.name
    teacher = {"name": model, "base_url": ["http://127.0.0.2:8000/v1"]}
    orchestrator = {"algo": {"type": "opd", "teacher": teacher}}
    with pytest.raises(ValidationError, match="independent teacher|shares a mutable"):
        make(backend=backend, server={"host": "0.0.0.0"}, orchestrator=orchestrator)
    make(backend=backend, server={"host": "127.0.0.1"}, orchestrator=orchestrator)
    teacher["name"] = "distinct-model"
    make(backend="vllm", server={"host": "0.0.0.0"}, orchestrator=orchestrator)


@pytest.mark.parametrize("ipv6_only", [False, True])
def test_native_ipv6_wildcard_respects_server_socket_family(monkeypatch, ipv6_only):
    from unittest.mock import MagicMock

    bind_socket = MagicMock()
    bind_socket.return_value.__enter__.return_value.getsockopt.return_value = int(ipv6_only)
    monkeypatch.setattr("prime_rl.configs.inference_backend.socket.socket", bind_socket)
    model = make(backend="vllm").orchestrator.model.name
    teacher = {"name": model, "base_url": ["http://127.0.0.2:8000/v1"]}
    orchestrator = {"algo": {"type": "opd", "teacher": teacher}}
    if ipv6_only:
        make(backend="vllm", server={"host": "::"}, orchestrator=orchestrator)
    else:
        with pytest.raises(ValidationError, match="shares a mutable"):
            make(backend="vllm", server={"host": "::"}, orchestrator=orchestrator)
    # SGLang lets the asyncio server create its sockets; its IPv6 listener is IPv6-only.
    make(server={"host": "::"}, orchestrator=orchestrator)


def test_managed_policy_eval_uses_renderer_and_preserves_sampling():
    evaluation = {"env": [{"env": {"taskset": {"id": "reverse-text"}}}], "sampling": {"temperature": 0.42}}
    evaluated = make(orchestrator={"eval": evaluation}).orchestrator.eval.env[0]
    assert evaluated.use_train_client and evaluated.sampling.temperature == 0.42
    assert evaluated.sampling.max_completion_tokens is None
    assert not make(backend="vllm", orchestrator={"eval": evaluation}).orchestrator.eval.env[0].use_train_client
    evaluation["env"][0]["use_train_client"] = False
    with pytest.raises(ValidationError, match="renderer token client"):
        make(orchestrator={"eval": evaluation})


def test_seed_in_policy_train_config_is_checked_before_launch():
    train = {"env": [{"env": {"taskset": {"id": "reverse-text"}}}], "sampling": {"extra_body": {"seed": 3}}}
    assert make(orchestrator={"train": train}).orchestrator.train.env[0].sampling.extra_body["seed"] == 3
    train["sampling"]["extra_body"]["seed"] = 2**64
    with pytest.raises(ValidationError, match="64-bit"):
        make(orchestrator={"train": train})


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_sglang_uses_effective_seat_seed_on_managed_endpoints(mode):
    agent = {"sampling": {"seed": 42}}
    env = {"env": {"taskset": {"id": "reverse-text"}, "agent": agent}}
    group = {"env": [env], "sampling": {"extra_body": {"seed": 7}}}
    for seed in (2**64, -(2**63) - 1, -1.0, True):
        agent["sampling"]["seed"] = seed
        with pytest.raises(ValidationError, match="per-request seeds"):
            make(orchestrator={mode: group})
    for seed in (None, -1, 42, -(2**63), 2**64 - 1):
        agent["sampling"]["seed"] = seed
        make(orchestrator={mode: group})
    agent.update(sampling={"seed": 2**64}, client={"type": "train", "base_url": "http://external:8133/v1"})
    make(orchestrator={mode: group})


@pytest.mark.parametrize("consumer", ["eval_seed", "dns_eval_seed", "opd_teacher"])
def test_sglang_stock_slurm_uses_allocated_endpoints(consumer, tmp_path):
    from pydantic_config.cli import ConfigFileError

    from prime_rl.utils.config import cli

    def orchestrator(url):
        if consumer == "opd_teacher":
            return {"algo": {"type": "opd", "teacher": {"name": "teacher", "base_url": [url]}}}
        seat = {"sampling": {"seed": 2**64}}
        if url is not None:
            seat["client"] = {"type": "train", "base_url": url}
        env = {"env": {"taskset": {"id": "reverse-text"}, "agent": seat}}
        if consumer == "dns_eval_seed":
            env["use_train_client"] = False
            return {"model": {"client": {"elastic": {"hostname": "independent-pool"}}}, "eval": {"env": [env]}}
        return {"eval": {"env": [env]}}

    worker = "http://host1:8100/v1"
    endpoints = ["http://localhost:8000/v1", "http://127.0.0.2:8100/v1", worker]
    if consumer == "dns_eval_seed":
        endpoints.append(None)
    for url in endpoints:
        parent = RLConfig(
            trainer={},
            orchestrator=orchestrator(url),
            weight_broadcast={"type": "nccl"},
            inference={"backend": "sglang"},
            deployment={"type": "multi_node", "gpus_per_node": 8, "num_train_nodes": 1, "num_infer_nodes": 2},
            slurm={},
        )
        path = tmp_path / "orchestrator.json"
        path.write_text(parent.orchestrator.model_dump_json())
        for node in ("trainer0", "host1"):
            args = [
                "@",
                str(path),
                "--model.client.base-url",
                worker,
                "--model.client.admin-base-url",
                worker,
                "--fixed-policy-node",
                node,
                "--fixed-sglang",
            ]
            if url == worker or (node == "host1" and url == "http://127.0.0.2:8100/v1"):
                with pytest.raises(ConfigFileError, match="per-request seeds|independent teacher"):
                    cli(OrchestratorConfig, args=args)
            else:
                child = cli(OrchestratorConfig, args=args)
                assert child.fixed_policy_node == node
                if consumer == "dns_eval_seed":
                    assert child.model.client.is_elastic and not child.eval.env[0].use_train_client


def test_sglang_checks_explicit_sibling_of_frozen_source():
    from verifiers.v1.envs.user_sim.env import UserSimEnvConfig

    teacher = {"name": "teacher", "base_url": ["http://independent:8181/v1"]}
    for url in [teacher["base_url"][0], "http://localhost:8000/v1"]:
        seats = UserSimEnvConfig(
            id="user-sim",
            taskset={"id": "reverse-text"},
            assistant={"sampling": {"seed": 42}},
            user={"client": {"type": "train", "base_url": url}, "sampling": {"seed": 2**64}},
        )
        orchestrator = {"algo": {"type": "sft", "sampling": {"source": teacher}}, "train": {"env": [{"env": seats}]}}
        if url == teacher["base_url"][0]:
            make(orchestrator=orchestrator)
        else:
            with pytest.raises(ValidationError, match="per-request seeds"):
                make(orchestrator=orchestrator)


def test_sglang_benchmark_skips_discarded_eval_sampling():
    evaluation = {"env": [{"env": {"taskset": {"id": "reverse-text"}}}], "sampling": {"extra_body": {"seed": 42}}}
    config = RLConfig(
        bench=True,
        trainer={},
        orchestrator={"eval": evaluation},
        inference={"backend": "sglang"},
        weight_broadcast={"type": "nccl"},
    )
    assert OrchestratorConfig.model_validate_json(config.orchestrator.model_dump_json()).eval is None


def test_standalone_slurm_rejected_before_submission():
    from prime_rl.configs.shared import SlurmConfig
    from prime_rl.entrypoints.inference import inference

    config = InferenceConfig(backend="sglang", weight_broadcast={"type": "nccl"}, enable_fp32_lm_head=True)
    config.slurm = SlurmConfig.model_construct()
    with pytest.raises(ValueError, match="standalone inference SLURM"):
        inference(config)


@pytest.mark.parametrize("backend,tp", [("sglang", 1), ("sglang", 4), ("vllm", 4)])
def test_multi_node_endpoint_order(tmp_path, backend, tp):
    import subprocess

    from prime_rl.entrypoints.rl import write_slurm_script

    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {},
            "weight_broadcast": {"type": "nccl"},
            "inference": {"backend": backend, "parallel": {"tp": tp}},
            "deployment": {"type": "multi_node", "gpus_per_node": 8, "num_train_nodes": 1, "num_infer_nodes": 2},
            "slurm": {},
        }
    )
    script = tmp_path / "run.sbatch"
    write_slurm_script(config, tmp_path, script)
    subprocess.run(["bash", "-n", script], check=True)
    text = script.read_text()
    build_urls = text[text.index('INFER_URLS=""') : text.index("export INFER_URLS")]
    init = f"INFER_HOSTS=(host0 host1)\nNUM_INFER_REPLICAS=1\nNODES_PER_INFER_REPLICA=2\nINFERENCE_DP_LOCAL={8 // tp}\nBACKEND_PORT=8100\nROUTER_PORT=8000"
    data, admin = subprocess.check_output(
        ["bash", "-eu", "-c", init + "\n" + build_urls + '\necho "$INFER_URLS"; echo "$ADMIN_URLS"'], text=True
    ).splitlines()
    endpoints = [f"http://host{node}:{8100 + rank}/v1" for node in range(2) for rank in range(8 // tp)]
    assert admin.split() == endpoints
    assert data.split() == (endpoints if backend == "sglang" else ["http://host0:8000/v1"])
    assert ("launch_router regular" in text) == (backend == "vllm")
    assert config.trainer.weight_broadcast.inference_world_size == 16
    if backend == "sglang":
        assert config.orchestrator.weight_broadcast.endpoint_tp == tp
    assert ("--fixed-sglang)" in text) == (backend == "sglang")


@pytest.mark.parametrize("user_choice,expected", [(None, "-2"), ("0", "0"), ("1", "1")])
def test_sglang_preserves_trainer_nccl_memory_transport(monkeypatch, user_choice, expected):
    from prime_rl.inference.sglang import launch

    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    if user_choice is not None:
        monkeypatch.setenv("NCCL_CUMEM_ENABLE", user_choice)
    monkeypatch.setattr(launch, "disable_nccl_p2p_if_unavailable", lambda: None)
    launch.align_nccl_transports()
    assert launch.os.environ["NCCL_CUMEM_ENABLE"] == expected


def test_native_args_are_json_engine_fields_with_both_loaders_and_no_key():
    import json

    from prime_rl.inference.sglang import protocol

    config = InferenceConfig(backend="sglang", weight_broadcast={"type": "nccl"}, enable_fp32_lm_head=True)
    fields = native_args(config, 8003)
    # The launcher hands these to the worker as PV_SGL_ENGINE_ARGS, which becomes Engine(**fields).
    assert json.loads(json.dumps(fields)) == fields
    assert (fields["model_path"], fields["tp_size"]) == (config.model.name, config.parallel.tp)
    # The engine opens no listener; pinned ServerArgs reads the port only under DP attention. No key reaches it.
    assert (fields["host"], fields["port"]) == ("127.0.0.1", 8003)
    assert not any("key" in name for name in fields)
    assert fields["weight_version"] == protocol.INITIAL_WEIGHT_VERSION
    assert fields["custom_weight_loader"] == [protocol.INITIALIZE_LOADER, protocol.APPLY_LOADER]
    # Engine() silences native logs to "error" when the field is omitted; the CLI default was info.
    assert fields["log_level"] == "info"
    assert fields["schedule_policy"] == "fcfs"
    assert fields["enable_deterministic_inference"] is False and fields["sampling_backend"] == "pytorch"


@pytest.mark.parametrize("policy", ["fcfs", "lpm"])
def test_scheduler_round_trip_from_fixed_rl_to_single_replica(policy):
    config = make(sglang={"schedule_policy": policy})
    resolved = RLConfig.model_validate_json(config.model_dump_json())
    worker = resolved.inference.model_dump(mode="json")
    # The fixed launcher starts one DP=1 child per endpoint. Preserve historical default JSON.
    assert ("schedule_policy" in worker["sglang"]) == (policy != "fcfs")
    worker["parallel"]["dp"] = worker["api_server_count"] = 1
    assert native_args(InferenceConfig.model_validate(worker), 8001)["schedule_policy"] == policy


def test_scheduler_requires_cached_prefixes_for_lpm():
    with pytest.raises(ValidationError, match="lpm scheduling requires prefix caching"):
        make(sglang={"schedule_policy": "lpm"}, enable_prefix_caching=False)
    make(sglang={"schedule_policy": "fcfs"}, enable_prefix_caching=False)


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize(
    "limits,expected",
    [(None, "keep"), ({"max_running_requests": 32}, "keep"), ({"kv_on_update": "retract"}, "retract")],
)
def test_launcher_passes_resolved_kv_policy_to_fixed_and_elastic_worker(monkeypatch, elastic, limits, expected):
    from prime_rl.inference.sglang.server import Settings
    from prime_rl.utils.elastic_execution import context

    config = InferenceConfig(backend="sglang", weight_broadcast={"type": "nccl"}, sglang=limits)
    managed_context = None
    if elastic:
        parsed, resolved = launch.serving_metadata(config, native_args(config, config.server.port, elastic=True))
        managed_context = {"serving_config": parsed, "resolved_serving_config": resolved}
    monkeypatch.setattr(context, "load_context", lambda role: managed_context)
    monkeypatch.setattr(launch, "align_nccl_transports", lambda: None)
    monkeypatch.setattr(launch.subprocess, "check_output", lambda *args, **kwargs: launch.VERSION)
    monkeypatch.setenv("PV_SGL_KV_ON_UPDATE", "retract" if expected == "keep" else "keep")
    worker = Mock()
    worker.return_value.wait.return_value = 0
    monkeypatch.setattr(launch, "start_worker", worker)

    with pytest.raises(RuntimeError, match="worker stopped"):
        launch.run(config)
    _, environment, _ = worker.call_args.args
    assert environment["PV_SGL_KV_ON_UPDATE"] == expected
    assert Settings.from_env(environment).kv_on_update == expected


@pytest.mark.parametrize(
    "context,explicit,expected",
    [(None, None, 256), (8192, None, 256), (131072, None, 64), (262144, None, 64), (262144, 256, 256)],
)
def test_running_request_default_follows_context_and_explicit_values_win(context, explicit, expected):
    limits = None if explicit is None else {"max_running_requests": explicit}
    config = InferenceConfig(
        backend="sglang", weight_broadcast={"type": "nccl"}, model={"max_model_len": context}, sglang=limits
    )
    fields = native_args(config, 8000)
    assert (fields["max_running_requests"], fields["chunked_prefill_size"]) == (expected, 8192)
    # The model-aware ratio comes from checkpoint metadata in the serving process, not here.
    assert "mamba_full_memory_ratio" not in fields


def test_long_proof_ratios_use_the_engine_config_and_respect_overrides(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from prime_rl.inference.sglang import runtime

    text = SimpleNamespace(model_type="qwen3_5_text", hidden_size=2560, num_hidden_layers=32)
    config = SimpleNamespace(architectures=["Qwen3_5ForConditionalGeneration"], text_config=text)
    get_config = Mock(return_value=config)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.hf_transformers_utils", SimpleNamespace(get_config=get_config))
    monkeypatch.setattr(runtime, "on_full_h200s", lambda: True)
    fields = {"model_path": "/checkpoints/step_140", "tp_size": 1, "context_length": 262144, "max_running_requests": 64}
    for override in ({"mamba_full_memory_ratio": 0.3}, {"context_length": 8192}, {"max_running_requests": 256}):
        assert runtime.proof_ratio({**fields, **override}) is None
    get_config.assert_not_called()
    assert runtime.proof_ratio(fields) == 0.10
    assert runtime.proof_ratio({**fields, "tp_size": 2}) is None
    text.hidden_size, text.num_hidden_layers = 5120, 64
    assert runtime.proof_ratio({**fields, "tp_size": 2}) == 0.18
    monkeypatch.setattr(runtime, "on_full_h200s", lambda: False)
    assert runtime.proof_ratio({**fields, "tp_size": 2}) is None


def test_only_full_h200s_qualify_for_proof_cache_tuning(monkeypatch):
    from types import SimpleNamespace

    from prime_rl.inference.sglang import runtime

    h200 = "GPU 0: NVIDIA H200 (UUID: GPU-0a1b)"
    for listing, expected in (
        (h200, True),
        (h200 + "\nGPU 1: NVIDIA B200 (UUID: GPU-2c3d)", False),
        (h200 + "\n  MIG 3g.71gb Device 0: (UUID: MIG-4e5f)", False),
        ("", False),
    ):
        monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=listing))
        assert runtime.on_full_h200s() is expected


@pytest.mark.parametrize(
    "inherited,loopback,expected",
    [
        ({"PV_SGL_API_KEY": "EMPTY", "VLLM_API_KEY": "public"}, False, "public"),
        ({"PV_SGL_API_KEY": "public", "VLLM_API_KEY": "EMPTY"}, False, "public"),
        ({"VLLM_API_KEY": "public"}, True, "public"),
        ({"VLLM_API_KEY": "EMPTY"}, True, None),
        ({"PV_SGL_API_KEY": "", "VLLM_API_KEY": "EMPTY"}, True, None),
    ],
)
def test_api_key_sentinel_is_unbound_from_the_worker(inherited, loopback, expected):
    from prime_rl.inference.sglang.launch import resolve_public_key
    from prime_rl.inference.sglang.server import Settings

    env = dict(inherited, PATH="/bin")
    assert resolve_public_key(env, loopback=loopback) == expected
    assert env.get("PV_SGL_API_KEY") == expected
    assert "EMPTY" not in env.values() and "" not in env.values() and env["PATH"] == "/bin"
    # The worker reads the same variable the launcher normalized.
    worker = dict(env, PV_SGL_GROUP_FILE="/run/pv/group.json", PV_SGL_TP="1", PV_SGL_MODEL="policy")
    assert Settings.from_env(worker).api_key == expected


@pytest.mark.parametrize(
    "inherited", [{}, {"VLLM_API_KEY": "EMPTY"}, {"PV_SGL_API_KEY": "EMPTY"}, {"PV_SGL_API_KEY": ""}]
)
def test_public_bind_still_requires_a_real_key(inherited):
    from prime_rl.inference.sglang.launch import resolve_public_key

    with pytest.raises(ValueError, match="beyond loopback"):
        resolve_public_key(dict(inherited), loopback=False)


def worker_command(body: str) -> list:
    # Stands in for the runtime worker: `fd` is the inherited PV_SGL_READY_FD.
    return [sys.executable, "-c", "import os, time; fd = int(os.environ['PV_SGL_READY_FD']); " + body]


@pytest.fixture
def stopped(monkeypatch):
    workers, stop = [], launch.stop
    monkeypatch.setattr(launch, "stop", lambda worker: (workers.append(worker), stop(worker)))
    return workers


def test_worker_starts_in_its_own_group_and_drains_its_scheduler():
    command = worker_command("""
import signal, subprocess, sys
scheduler = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"], stdin=subprocess.PIPE)
def drain(*_):
    os.kill(os.getppid(), signal.SIGTERM)  # another TERM reaches the supervisor during its wait
    time.sleep(0.05)
    scheduler.stdin.close()
    sys.exit(scheduler.wait())
signal.signal(signal.SIGTERM, drain)
os.write(fd, b"1")
os.close(fd)
signal.pause()
""")
    previous = signal.signal(signal.SIGTERM, launch.exit_on_term)
    try:
        with ExitStack() as stack:
            worker = launch.start_worker(command, dict(os.environ), stack)
            assert os.getpgid(worker.pid) == worker.pid != os.getpgrp()
        assert signal.getsignal(signal.SIGTERM) == launch.exit_on_term
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert worker.returncode == 0


def test_rl_shutdown_closes_the_producer_before_waiting_for_inference_to_drain():
    from prime_rl.utils.process import cleanup_processes

    # The producer owns the connection. Inference can finish draining once its pipe reaches EOF.
    owner = """
import select, signal, sys
def drain(*_):
    ready, _, _ = select.select([sys.stdin], [], [], 3)
    sys.exit(0 if ready and not sys.stdin.buffer.read(1) else 1)
signal.signal(signal.SIGTERM, drain)
print("ready", flush=True)
signal.pause()
"""
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], stdout=subprocess.PIPE) as producer:
        with subprocess.Popen(
            [sys.executable, "-c", owner], stdin=producer.stdout, stdout=subprocess.PIPE
        ) as inference:
            assert inference.stdout.readline() == b"ready\n"
            cleanup_processes([inference, producer], supervisors={inference})
            assert inference.returncode == 0 and producer.returncode == -signal.SIGTERM


@pytest.mark.parametrize(
    "body, failure", [("time.sleep(60)", TimeoutError), ("os.close(fd); time.sleep(60)", RuntimeError)]
)
def test_hung_or_abandoned_engine_construction_fails(stopped, body, failure):
    with ExitStack() as stack, pytest.raises(failure):
        launch.start_worker(worker_command(body), dict(os.environ), stack, timeout=1.0)
    assert stopped[0].returncode == -signal.SIGTERM


def test_worker_exit_before_ready_is_a_startup_failure(stopped):
    # Reaching EOF needs the supervisor to hold no writer of its own; otherwise this times out.
    with ExitStack() as stack, pytest.raises(RuntimeError, match="closed its startup pipe"):
        launch.start_worker(worker_command("raise SystemExit(3)"), dict(os.environ), stack, timeout=60)
    assert stopped[0].returncode == 3


def test_sigterm_during_startup_stops_the_worker(stopped):
    previous = signal.signal(signal.SIGTERM, launch.exit_on_term)
    interrupt = threading.Timer(0.5, signal.pthread_kill, (threading.main_thread().ident, signal.SIGTERM))
    try:
        interrupt.start()
        with ExitStack() as stack, pytest.raises(SystemExit) as raised:
            launch.start_worker(worker_command("time.sleep(60)"), dict(os.environ), stack, timeout=60)
    finally:
        interrupt.cancel()
        signal.signal(signal.SIGTERM, previous)
    assert raised.value.code == 128 + signal.SIGTERM
    assert stopped[0].returncode == -signal.SIGTERM
