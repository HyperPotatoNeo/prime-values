import os
import shlex
import subprocess

import pytest

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.entrypoints import inference, rl
from prime_rl.utils.config import cli


@pytest.mark.parametrize("worker_ipv6_only", [True, False, None])
def test_single_node_slurm_rechecks_vllm_ipv6_socket_on_compute(monkeypatch, tmp_path, worker_ipv6_only):
    from unittest.mock import MagicMock

    from pydantic import ValidationError
    from pydantic_config.cli import ConfigFileError

    bind_socket = MagicMock()
    getsockopt = bind_socket.return_value.__enter__.return_value.getsockopt
    getsockopt.return_value = int(not worker_ipv6_only)
    monkeypatch.setattr("prime_rl.configs.inference_backend.socket.socket", bind_socket)
    teacher = {"name": "Qwen/Qwen3-0.6B", "base_url": ["http://127.0.0.2:8000/v1"]}
    settings = dict(
        model={"name": teacher["name"]},
        trainer={},
        orchestrator={"algo": {"type": "opd", "teacher": teacher}},
        inference={"backend": "vllm", "server": {"host": "::"}},
        deployment={"type": "single_node", "num_train_gpus": 1, "num_infer_gpus": 1},
        slurm={},
        output_dir=tmp_path,
        dry_run=True,
    )
    parent = RLConfig(**settings)
    assert parent.orchestrator.local_policy_wildcard_families == {8000: (6,)}
    rl.rl_slurm(parent)
    line = next(line for line in (tmp_path / rl.RL_SBATCH).read_text().splitlines() if line.startswith("uv run "))
    command = shlex.split(line)
    args = command[command.index("rl") + 1 :]
    assert args == ["@", str(tmp_path / "configs" / rl.RL_CONFIG)]
    teacher["base_url"] = ["http://[::1]:8000/v1"]
    with pytest.raises(ValidationError, match="shares a mutable"):
        RLConfig(**settings)
    getsockopt.assert_not_called()

    if worker_ipv6_only is None:
        getsockopt.side_effect = OSError("socket option unavailable")
    else:
        getsockopt.return_value = int(worker_ipv6_only)
    if worker_ipv6_only:
        worker = cli(RLConfig, args=args)
        assert worker.slurm is None
        assert worker.orchestrator.local_policy_wildcard_families == {8000: (6,)}
    else:
        with pytest.raises(ConfigFileError, match="shares a mutable"):
            cli(RLConfig, args=args)
    getsockopt.assert_called()


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, [8000, 8100]),
        ({"host": "192.0.2.10"}, [8000]),
        ({"port": 8150}, [8000, 8150]),
        ({"uds": "/tmp/backend.sock"}, [8000]),
    ],
)
def test_slurm_reports_effective_local_vllm_binds(tmp_path, overrides, expected):
    config = RLConfig(
        trainer={},
        orchestrator={},
        inference={"vllm_extra": overrides},
        deployment={
            "type": "multi_node",
            "gpus_per_node": 1,
            "num_train_nodes": 1,
            "num_infer_nodes": 1,
            "orchestrator_on_inference": True,
        },
        slurm={},
        weight_broadcast={"type": "filesystem"},
    )
    script = tmp_path / "job.sbatch"
    rl.write_slurm_script(config, tmp_path, script)
    (worker,) = shlex.split(script.read_text().split("srun --kill-on-bad-exit=1 bash -c ", 1)[1])
    start = worker.index("    ORCHESTRATOR_ARGS=(@")
    end = worker.index("    # Orchestrator env vars", start)
    env = dict(
        os.environ,
        CONFIG_DIR=str(tmp_path),
        HOSTNAMES_STR="host0 trainer0",
        ORCH_PROCID="0",
        INFER_URLS="http://host0:8000/v1",
        ADMIN_URLS="http://host0:8100/v1",
        stock_sampling_urls="http://host0:8000/v1",
    )
    (tmp_path / "orchestrator.json").write_text(config.orchestrator.model_dump_json())
    args = subprocess.check_output(
        ["bash", "-eu", "-c", worker[start:end] + 'printf "%s\\n" "${ORCHESTRATOR_ARGS[@]}"'], env=env, text=True
    ).splitlines()
    child = cli(OrchestratorConfig, args=args)
    assert child.native_policy_urls == ([] if overrides else [env["INFER_URLS"]])
    assert child.local_policy_ipv4_wildcard_ports == expected
    urls, _ = child.allocated_policy_listeners()
    assert ("http://192.0.2.10:8100/v1" in urls) == ("host" in overrides)
    assert ("http://host0:8100/v1" in urls) == (not overrides)
    assert ("http://host0:8150/v1" in urls) == ("port" in overrides)


@pytest.mark.parametrize(
    "dotenv,client_url,native",
    [
        (None, "http://host0:8000/v1", True),
        ("export INFER_URLS=http://external:9000/v1", "http://external:9000/v1", False),
        ("export ALL_ROUTER_ARGS=http://external:9000", "http://host0:8000/v1", False),
    ],
)
def test_stock_slurm_keeps_user_routes_without_attesting_custom_wiring(tmp_path, dotenv, client_url, native):
    config = RLConfig(
        trainer={},
        orchestrator={},
        inference={},
        deployment={"type": "multi_node", "gpus_per_node": 1, "num_train_nodes": 1, "num_infer_nodes": 1},
        slurm={"project_dir": tmp_path},
        weight_broadcast={"type": "filesystem"},
        output_dir=tmp_path,
    )
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/activate").touch()
    if dotenv is not None:
        (tmp_path / ".env").write_text(dotenv)
    script = tmp_path / "job.sbatch"
    rl.write_slurm_script(config, tmp_path, script)
    (tmp_path / "orchestrator.json").write_text(config.orchestrator.model_dump_json())
    marker = "srun --kill-on-bad-exit=1 bash -c "
    batch, command = script.read_text().split(marker, 1)
    (worker,) = shlex.split(command)
    # Keep the rendered batch, both activation steps and the real orchestrator argument builder.
    # Elide the GPU role launches and capture the arguments instead of starting a learner.
    worker = (
        worker[: worker.index("    # Higher ulimit")]
        + "ORCH_PROCID=1\n"
        + worker[worker.index("    ORCHESTRATOR_ARGS=(@") : worker.index("    # Orchestrator env vars")]
        + 'printf "%s\\n" "${ORCHESTRATOR_ARGS[@]}" > "$OUTPUT_DIR/args"\n'
    )
    shell = 'scontrol() { printf "%s\\n" host0 trainer0; }\nsrun() { shift; "$@"; }\n'
    subprocess.run(
        ["bash", "-ec", shell + batch + marker + shlex.quote(worker)],
        cwd=tmp_path,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv), "SLURM_JOB_ID": "1", "SLURM_JOB_NODELIST": "nodes"},
        check=True,
    )
    child = cli(OrchestratorConfig, args=(tmp_path / "args").read_text().splitlines())
    assert child.model.client.base_url == [client_url]
    assert child.native_policy_urls == ([client_url] if native else [])


@pytest.mark.parametrize(
    "slurm,inference",
    [
        ({"shared_fs": False}, {}),
        ({"pre_run_command": "export ALL_ROUTER_ARGS=custom"}, {}),
        ({}, {"env_vars": {"CONFIG_DIR": "/custom"}}),
        ({}, {"deployment": {"type": "disaggregated", "prefill_vllm_overrides": {"port": 9443}}}),
        ({}, {"deployment": {"type": "disaggregated", "decode_env_vars": {"PORT": "9443"}}}),
    ],
)
def test_stock_slurm_withholds_native_marker_for_unverified_backend_wiring(tmp_path, slurm, inference):
    config = RLConfig(
        trainer={},
        orchestrator={},
        inference=inference,
        deployment={"type": "multi_node", "gpus_per_node": 1, "num_train_nodes": 1, "num_infer_nodes": 2},
        slurm=slurm,
        weight_broadcast={"type": "filesystem"},
    )
    script = tmp_path / "job.sbatch"
    rl.write_slurm_script(config, tmp_path, script)
    assert "--native-policy-urls" not in script.read_text()


def test_llmd_decode_sidecar_listeners_follow_decode_ranks():
    from prime_rl.configs.inference_backend import resolve_allocated_policy_urls

    config = RLConfig(
        trainer={},
        orchestrator={},
        slurm={},
        weight_broadcast={"type": "filesystem"},
        deployment={"type": "multi_node", "gpus_per_node": 4, "num_train_nodes": 1, "num_infer_nodes": 2},
        inference={"parallel": {"tp": 2}, "deployment": {"type": "disaggregated", "router": {"type": "llm-d"}}},
    )
    # Reach multiple decode DP ranks, alongside a separate prefill node on the same ports.
    cfg = OrchestratorConfig(
        fixed_policy_node="192.0.2.2",
        fixed_worker_binds=rl._slurm_worker_bind_overrides(config),
        model={
            "client": {
                "base_url": ["http://192.0.2.1:8000/v1"],
                "admin_base_url": [
                    "http://192.0.2.1:8100/v1",
                    "http://192.0.2.1:8101/v1",
                    "http://192.0.2.2:8200/v1",
                    "http://192.0.2.2:8201/v1",
                ],
            }
        },
    )
    listeners, local_ports = cfg.allocated_policy_listeners()
    assert local_ports[8300] == local_ports[8301] == (4, 6)
    urls = resolve_allocated_policy_urls(listeners)
    for port in (8300, 8301):
        assert f"http://192.0.2.2:{port}/v1" in urls and f"http://[::1]:{port}/v1" in urls
        assert f"http://192.0.2.1:{port}/v1" not in urls


@pytest.mark.parametrize(
    "host,expected", [(None, "127.0.0.1"), ("0.0.0.0", "127.0.0.1"), ("::", "[::1]"), ("2001:db8::7", "[2001:db8::7]")]
)
@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_local_policy_urls_follow_listener(host, expected, backend):
    config = RLConfig(
        trainer={},
        orchestrator={},
        weight_broadcast={"type": "nccl"},
        inference={"backend": backend, "server": {"host": host, "port": 8105}},
        deployment={"type": "single_node", "num_train_gpus": 1, "num_infer_gpus": 2},
    )
    ports = [8105, 8106] if backend == "sglang" else [8105]
    urls = [f"http://{expected}:{port}/v1" for port in ports]
    assert config.orchestrator.model.client.base_url == urls
    assert RLConfig.model_validate_json(config.model_dump_json()).orchestrator.model.client.base_url == urls


@pytest.mark.parametrize(
    "url",
    ["http://policy.example:8105/v1", "http://localhost:8105/v1", "https://worker.test:8443/v1"],
)
def test_explicit_vllm_client_route_preserved(url):
    urls = [url]
    config = RLConfig(
        trainer={},
        orchestrator={"model": {"client": {"base_url": urls}}},
        inference={
            "server": {"host": None, "port": 8105},
            "vllm_extra": {"port": 8443, "ssl_keyfile": "key", "ssl_certfile": "cert"},
        },
    )
    assert config.orchestrator.model.client.base_url == urls
    assert RLConfig.model_validate_json(config.model_dump_json()).orchestrator.model.client.base_url == urls


def test_effective_vllm_route_matches_worker_and_reserves_port(tmp_path):
    extra = {"host": "::", "port": 8443, "ssl_keyfile": "key.pem", "ssl_certfile": "cert.pem"}
    config = RLConfig(trainer={}, orchestrator={}, inference={"vllm_extra": extra})
    worker = config.inference.to_vllm(config.inference.vllm_extra)
    assert (worker.host, worker.port, worker.ssl_keyfile, worker.ssl_certfile) == ("::", 8443, "key.pem", "cert.pem")
    rl.write_subconfigs(config, tmp_path)
    child = OrchestratorConfig.model_validate_json((tmp_path / "orchestrator.json").read_text())
    assert child.model.client.base_url == ["https://[::1]:8443/v1"]
    assert worker.port in rl._configured_ports(config)


@pytest.mark.parametrize(
    "extra", [{"uds": "/run/worker.sock"}, {"api_server_count": 0}, {"ssl_keyfile": "key"}, {"root_path": "/proxy"}]
)
def test_custom_vllm_access_needs_an_explicit_client(extra):
    with pytest.raises(ValueError, match="base_url explicitly"):
        RLConfig(trainer={}, orchestrator={}, inference={"vllm_extra": extra})
    client = {"base_url": ["https://policy.example:9443/proxy/v1"]}
    config = RLConfig(trainer={}, orchestrator={"model": {"client": client}}, inference={"vllm_extra": extra})
    assert config.orchestrator.model.client.base_url == client["base_url"]
    listener = config.inference.local_listener
    assert listener is None or listener.scheme is None


@pytest.mark.parametrize("kind", ["inference", "rl"])
def test_slurm_rejects_an_infeasible_stock_group(tmp_path, kind):
    with pytest.raises(ValueError, match="inference.parallel.tp exceeds"):
        if kind == "inference":
            config = InferenceConfig(slurm={}, parallel={"tp": 9}, deployment={"type": "multi_node"})
            inference.write_slurm_script(config, tmp_path / "config.json", tmp_path / "job")
        else:
            RLConfig(
                trainer={},
                orchestrator={},
                slurm={},
                inference={"parallel": {"tp": 9}},
                deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
            )


@pytest.mark.parametrize("ep", [False, True])
def test_one_node_external_balancer_starts_full_requested_tp_groups(tmp_path, ep):
    config = InferenceConfig(
        slurm={},
        parallel={"tp": 3},
        enable_expert_parallel=ep,
        deployment={"type": "multi_node", "num_nodes": 1, "gpus_per_node": 8},
    )
    path = tmp_path / "standalone.sbatch"
    inference.write_slurm_script(config, tmp_path / "inference.json", path)
    text = path.read_text()
    (worker,) = shlex.split(text.split("srun --kill-on-bad-exit=1 bash -c ", 1)[1])
    dispatch = worker[worker.index("    DP_PER_NODE=") : worker.index("# Wait for the first background job")]
    # Execute the generated rank loop with a recording launcher. Unused GPUs 6 and 7 stay idle.
    stubs = """
    launch_router() { :; }
    rank_log() { :; }
    launch_inference_rank() { echo "$1 $2 $3"; }
    """
    env = dict(
        os.environ,
        GPUS_PER_NODE="8",
        INFER_NODE_RANK="0",
        BACKEND_PORT="8100",
        RPC_PORT="13345",
        LOCAL_IP="127.0.0.1",
        OUTPUT_DIR=str(tmp_path),
    )
    calls = subprocess.check_output(["bash", "-c", stubs + dispatch], env=env, text=True).splitlines()
    expected_dp = 2 if ep else 1
    assert calls == [f"8100 0,1,2 {expected_dp}", f"8101 3,4,5 {expected_dp}"]


@pytest.mark.parametrize("kind", ["inference", "rl"])
def test_disaggregated_roles_keep_network_selection_and_scope_teardown(tmp_path, kind):
    shape = {"type": "disaggregated", "gpus_per_node": 8, "decode_env_vars": {"UCX_NET_DEVICES": "decode:2"}}
    settings = {"deployment": shape, "slurm": {}, "parallel": {"tp": 3}, "env_vars": {"UCX_NET_DEVICES": "fabric:3"}}
    path = tmp_path / "job.sbatch"
    if kind == "inference":
        inference.write_slurm_script(InferenceConfig(**settings), tmp_path / "inference.json", path)
    else:
        config = RLConfig(
            trainer={},
            orchestrator={},
            inference=settings,
            slurm={},
            deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
        )
        rl.write_slurm_script(config, tmp_path, path)
    text = path.read_text()
    assert "pkill" not in text and "/tmp/torch-*" not in text
    assert "srun --kill-on-bad-exit=1" in text
    (worker,) = shlex.split(text.split("srun --kill-on-bad-exit=1 bash -c ", 1)[1])
    subprocess.run(["bash", "-n"], input=worker, text=True, check=True)
    if kind == "inference":
        assert "/tmp/deepep_build" not in worker
        loader = worker[worker.index('    if [ -d "$OUTPUT_DIR/nvshmem/lib" ]') :].split("    fi", 1)[0] + "    fi"
        for job in ["first run", "second run"]:
            lib = tmp_path / job / "nvshmem/lib"
            lib.mkdir(parents=True)
            env = dict(os.environ, LD_LIBRARY_PATH="/configured", OUTPUT_DIR=str(tmp_path / job))
            path = subprocess.check_output(["bash", "-c", loader + '\necho "$LD_LIBRARY_PATH"'], env=env, text=True)
            assert path.strip() == f"/configured:{lib}"
    role = worker[worker.index('    if [ "$RANK_IN_REPLICA" -lt "$NUM_PREFILL_NODES"') :]
    role = role[: role.index('    echo "ROLE=' if kind == "rl" else '    echo "NODE_RANK=')]
    init = (
        worker.split('cd "$PROJECT_DIR"', 1)[0]
        + '\nip() { echo "1: compute0 inet 192.0.2.1"; }\nHOSTNAMES=(host0 host1)\n'
        + next(line for line in worker.splitlines() if "export UCX_NET_DEVICES=fabric:3" in line)
        + "\n"
    )
    env = dict(
        os.environ,
        GLOO_SOCKET_IFNAME="login-only",
        UCX_NET_DEVICES="login-only:1",
        SLURM_PROCID="0",
        NUM_INFER_NODES="2",
        LOCAL_IP="192.0.2.1",
        NUM_PREFILL_NODES="1",
        NODES_PER_PREFILL_REPLICA="1",
        NODES_PER_DECODE_REPLICA="1",
        INFERENCE_DP_LOCAL="2",
        DP_PER_NODE="2",
        REPLICA_BASE="0",
    )
    for node, expected in [(0, "fabric:3"), (1, "decode:2")]:
        got = subprocess.check_output(
            ["bash", "-c", init + role + 'echo "$GLOO_SOCKET_IFNAME $UCX_NET_DEVICES"'],
            env=dict(env, RANK_IN_REPLICA=str(node)),
            text=True,
        )
        assert got.strip() == f"compute0 {expected}"
