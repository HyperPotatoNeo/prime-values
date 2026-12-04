import os
import shlex
import socket
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.entrypoints import rl as launcher


def request(kind, width, ema_width, coefficient=0.1):
    single = kind == "single_node"
    units = "gpus" if single else "nodes"
    return {
        "trainer": {"loss": {"type": "default", "ema_kl": {"coefficient": coefficient}}},
        "orchestrator": {},
        "inference": {},
        "deployment": {"type": kind, f"num_train_{units}": width, f"num_ema_{units}": ema_width},
        **({} if single else {"slurm": {}}),
    }


@pytest.mark.parametrize(("kind", "units"), [("single_node", "gpus"), ("multi_node", "nodes")])
def test_placement_resolves_and_round_trips(kind, units, tmp_path):
    raw = request(kind, 2, 0)
    colocated = RLConfig.model_validate(raw).model_dump(mode="json")
    assert f"num_ema_{units}" not in colocated["deployment"]
    assert "dedicated_ema" not in colocated["trainer"]
    del raw["deployment"][f"num_ema_{units}"]
    assert RLConfig.model_validate(raw).model_dump(mode="json") == colocated

    config = RLConfig.model_validate(request(kind, 2, 2))
    resolved = config.model_dump(mode="json")
    assert resolved["deployment"][f"num_ema_{units}"] == 2
    if kind == "single_node":
        assert RLConfig.model_validate(resolved).model_dump(mode="json") == resolved
    launcher.write_subconfigs(config, tmp_path)
    with (tmp_path / "trainer.toml").open("rb") as source:
        assert TrainerConfig.model_validate(tomllib.load(source)).dedicated_ema

    for bad, message in [(request(kind, 2, 1), "same GPU or node count"), (request(kind, 1, 1, 0), "active")]:
        with pytest.raises(ValueError, match=message):
            RLConfig.model_validate(bad)
    raw["trainer"]["dedicated_ema"] = True
    with pytest.raises(ValueError, match="positive deployment EMA allocation"):
        RLConfig.model_validate(raw)


@pytest.mark.parametrize("ema_width", [0, 2])
def test_shared_quantized_weight_publication_rejected_with_ema(ema_width):
    raw = request("single_node", 2, ema_width)
    raw["trainer"]["model"] = {"impl": "custom"}
    raw["weight_broadcast"] = {"type": "nccl", "quantize_in_weight_transfer": True}
    with pytest.raises(ValueError, match="EMA KL requires unquantized"):
        RLConfig.model_validate(raw)


def test_local_capacity_includes_scorer_and_default_value_roles():
    raw = request("single_node", 2, 2)
    raw["deployment"]["gpus_per_node"] = 6
    raw["value_function"] = {}
    with pytest.raises(ValueError, match="Total GPU count"):
        RLConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        ("4,3,3", "distinct physical GPUs"),
        ("4,3,-1,2", "Requested 3 GPUs.*only 2"),
        ("0,99,2", "Requested 3 GPUs.*only 1"),
        ("GPU-abcd", "full GPU UUIDs"),
    ],
)
def test_local_gpu_masks_cannot_assign_unavailable_or_duplicate_devices(tmp_path, monkeypatch, mask, message):
    raw = request("single_node", 1, 1)
    raw["output_dir"] = tmp_path
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1 if "99" in mask else 2)
    with pytest.raises(ValueError, match=message):
        launcher.rl_local(RLConfig.model_validate(raw))


def test_local_ema_rejects_inconsistent_gpu_ordinal_order(tmp_path, monkeypatch):
    raw = request("single_node", 1, 1)
    raw["output_dir"] = tmp_path
    raw["inference"]["env_vars"] = {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    monkeypatch.setattr("torch.cuda.device_count", lambda: 3)
    with pytest.raises(ValueError, match="same CUDA_DEVICE_ORDER"):
        launcher.rl_local(RLConfig.model_validate(raw))


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, ["http://127.0.0.1:8000/v1", "http://192.0.2.7:8000/v1"]),
        ({"host": "192.0.2.7"}, ["http://192.0.2.7:8000/v1"]),
        ({"host": "::"}, ["http://[::1]:8000/v1"]),
        ({"port": 8001}, ["http://127.0.0.1:8001/v1"]),
        ({"ssl_keyfile": "key.pem", "ssl_certfile": "cert.pem"}, ["https://127.0.0.1:8000/v1"]),
        ({"ssl_keyfile": "key.pem"}, []),
        ({"headless": True}, []),
        ({"api_server_count": 0}, []),
        ({"uds": "/tmp/vllm.sock"}, []),
    ],
)
def test_local_vllm_route_marker_only_covers_its_effective_listener(monkeypatch, overrides, expected):
    monkeypatch.setattr(
        launcher.psutil,
        "net_if_addrs",
        lambda: {"eth0": [SimpleNamespace(family=socket.AF_INET, address="192.0.2.7")]},
    )
    raw = request("single_node", 1, 1)
    raw["inference"]["vllm_extra"] = overrides
    raw["orchestrator"] = {
        "model": {
            "client": {
                "base_url": [
                    "http://127.0.0.1:8000/v1",
                    "http://192.0.2.7:8000/v1",
                    "http://192.0.2.8:8000/v1",
                    "http://remote.example:8000/v1",
                    "http://127.0.0.1:8000/custom",
                    "http://127.0.0.1:8001/v1",
                    "http://[::1]:8000/v1",
                    "https://127.0.0.1:8000/v1",
                ]
            }
        }
    }
    config = RLConfig.model_validate(raw)
    assert launcher._local_native_vllm_urls(config).split() == expected
    assert launcher._local_native_vllm_urls(config.model_copy(update={"inference": None})) == ""


def test_native_default_client_uses_effective_listener():
    raw = request("single_node", 1, 1)
    raw["inference"]["vllm_extra"] = {
        "host": "::",
        "port": 8443,
        "ssl_keyfile": "key.pem",
        "ssl_certfile": "cert.pem",
    }
    config = RLConfig.model_validate(raw)
    assert config.orchestrator.model.client.base_url == ["https://[::1]:8443/v1"]
    assert launcher._local_native_vllm_urls(config) == "https://[::1]:8443/v1"
    assert 8443 in launcher._configured_ports(config)


def test_ambiguous_localhost_does_not_attest_a_single_family_listener(monkeypatch):
    monkeypatch.setattr(
        launcher.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [
            (socket.AF_INET, 0, 0, "", ("127.0.0.1", 0)),
            (socket.AF_INET6, 0, 0, "", ("::1", 0, 0, 0)),
        ],
    )
    raw = request("single_node", 1, 1)
    raw["orchestrator"]["model"] = {"client": {"base_url": ["http://localhost:8000/v1"]}}
    assert launcher._local_native_vllm_urls(RLConfig.model_validate(raw)) == ""


@pytest.mark.parametrize(("outcome", "use_uuid"), [("drain", True), ("crash", False), ("timeout", False)])
def test_local_ema_role_lifecycle(tmp_path, monkeypatch, outcome, use_uuid):
    raw = request("single_node", 2, 2)
    raw.update(output_dir=tmp_path, value_function={})
    raw["trainer"]["dist_timeout_seconds"] = 1 if outcome == "timeout" else 5
    raw["trainer"]["metrics_server"] = {"port": 40101}
    config = RLConfig.model_validate(raw)
    ids = [f"GPU-{uuid.UUID(int=i)}" if use_uuid else str(i) for i in range(7)]
    mask = ",".join(reversed(ids))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask if use_uuid else f"{mask},-1,0")
    monkeypatch.setattr("torch.cuda.device_count", lambda: len(ids))
    ports = iter([40101, 40102, 40103, 40102, 40104, 40105])
    monkeypatch.setattr("prime_rl.utils.utils.get_free_port", lambda: next(ports))
    children = {}

    def spawn(cmd, **kwargs):
        env = kwargs.get("env", {})
        role = env.get("WANDB_SHARED_LABEL", cmd[0])
        body = "pass"
        if role == "ema":
            body = {
                "drain": "import time; time.sleep(1.2)",
                "crash": "raise SystemExit(14)",
                "timeout": "import time; time.sleep(60)",
            }[outcome]
        if role == "trainer" and outcome == "crash":
            body = "import time; time.sleep(60)"
        process = subprocess.Popen([sys.executable, "-c", body], **kwargs)
        children[role] = (process, cmd, env)
        return process

    monkeypatch.setattr(launcher, "Popen", spawn)
    if outcome == "crash":
        with pytest.raises(SystemExit) as raised:
            launcher.rl_local(config)
        assert raised.value.code == 1
        assert children["trainer"][0].returncode != 0
    elif outcome == "timeout":
        with pytest.raises(RuntimeError, match="EMA scorer timed out"):
            launcher.rl_local(config)
    else:
        launcher.rl_local(config)
        assert children["ema"][0].returncode == 0
    assert all(proc.poll() is not None for proc, _, _ in children.values())

    devices = {
        "inference": ids[6],
        "trainer": ",".join([ids[5], ids[4]]),
        "value-trainer": ids[3],
        "value-evaluator-0": ids[2],
        "ema": ",".join([ids[1], ids[0]]),
    }
    assert {role: children[role][2]["CUDA_VISIBLE_DEVICES"] for role in devices} == devices
    _, trainer_cmd, trainer_env = children["trainer"]
    _, worker_cmd, worker_env = children["ema"]
    assert trainer_cmd[-2:] == worker_cmd[-2:]
    assert tomllib.loads(Path(worker_cmd[-1]).read_text())["dedicated_ema"]
    assert worker_cmd[-3] == "prime_rl.trainer.rl.ema_worker"
    assert "--nproc-per-node=2" in trainer_cmd and "--nproc-per-node=2" in worker_cmd
    for name in ("PRIME_RL_EMA_ENDPOINT", "PRIME_RL_EMA_SESSION"):
        assert trainer_env[name] == worker_env[name]
        assert name not in children["value-trainer"][2]
    assert trainer_env["PRIME_RL_EMA_ENDPOINT"] == "127.0.0.1:40103"
    assert children["orchestrator"][2]["PRIME_RL_NATIVE_VLLM_URLS"] == "http://127.0.0.1:8000/v1"
    assert "--rdzv-endpoint=localhost:40102" in children["value-trainer"][1]
    assert "--rdzv-endpoint=localhost:40104" in trainer_cmd
    assert "--rdzv-endpoint=localhost:40105" in worker_cmd


def test_single_node_slurm_reloads_the_local_dedicated_ema_config(tmp_path):
    raw = request("single_node", 2, 2)
    raw.update(slurm={}, dry_run=True, output_dir=tmp_path)
    launcher.rl_slurm(RLConfig.model_validate(raw))
    config_path = tmp_path / "configs/rl.toml"
    child = RLConfig.model_validate(tomllib.loads(config_path.read_text()))
    assert child.slurm is None
    assert child.trainer.dedicated_ema and child.deployment.num_ema_gpus == 2
    script = tmp_path / "rl.sbatch"
    assert f"uv run rl @ {config_path}" in script.read_text()
    subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.parametrize(("inference_mode", "nodes"), [("disaggregated", 6), ("none", 4)])
def test_slurm_inference_layouts_keep_ema_nodes(inference_mode, nodes, tmp_path):
    raw = request("multi_node", 2, 2)
    if inference_mode == "disaggregated":
        raw["inference"]["deployment"] = {"type": "disaggregated"}
        raw["weight_broadcast"] = {"type": "nccl"}
    else:
        del raw["inference"]
        raw["trainer"]["data"] = {"fake": {}}
    script_path = tmp_path / "rl.sbatch"
    launcher.write_slurm_script(RLConfig.model_validate(raw), tmp_path, script_path)
    script = script_path.read_text()
    assert f"#SBATCH --nodes={nodes}" in script and "--role=ema" in script
    worker, *_ = shlex.split(script.split("srun --kill-on-bad-exit=1 bash -c ", 1)[1])
    subprocess.run(["bash", "-n", str(script_path)], check=True)
    subprocess.run(["bash", "-n"], input=worker, text=True, check=True)


@pytest.mark.parametrize("override", ["global", "prefill", "decode", "env", "config_dir", "router", "pre_run"])
def test_slurm_unverified_backend_wiring_disables_native_marker(override, tmp_path):
    raw = request("multi_node", 2, 2)
    raw["weight_broadcast"] = {"type": "nccl"}
    raw["inference"]["deployment"] = {"type": "disaggregated"}
    if override == "global":
        raw["inference"]["vllm_extra"] = {"port": 9001}
    elif override == "prefill":
        raw["inference"]["deployment"]["prefill_vllm_overrides"] = {"uds": "/tmp/prefill.sock"}
    elif override == "decode":
        raw["inference"]["deployment"]["decode_vllm_overrides"] = {"ssl_keyfile": "key", "ssl_certfile": "cert"}
    elif override == "env":
        raw["inference"]["deployment"]["decode_env_vars"] = {"PORT": "9001"}
    elif override == "config_dir":
        raw["inference"]["env_vars"] = {"CONFIG_DIR": "/custom-inference"}
    elif override == "router":
        raw["inference"]["deployment"]["router"] = {"type": "llm-d"}
    else:
        raw["slurm"]["pre_run_command"] = "export ALL_ROUTER_ARGS=custom"
    script = tmp_path / "rl.sbatch"
    launcher.write_slurm_script(RLConfig.model_validate(raw), tmp_path, script)
    assert 'readonly NATIVE_VLLM_URLS=""' in script.read_text()
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_slurm_dedicated_ema_route_and_completion(tmp_path):
    raw = request("multi_node", 2, 2)
    raw.update(value_function={}, output_dir=tmp_path)
    raw["deployment"]["num_infer_nodes"] = 2
    raw["weight_broadcast"] = {"type": "nccl", "port": 29520}
    raw["trainer"]["dist_timeout_seconds"] = 1
    script_path = tmp_path / "rl.sbatch"
    launcher.write_slurm_script(RLConfig.model_validate(raw), tmp_path, script_path)
    script = script_path.read_text()
    assert "#SBATCH --nodes=8" in script
    assert 'readonly NATIVE_VLLM_URLS="$INFER_URLS"' in script
    assert 'PRIME_RL_NATIVE_VLLM_URLS="$NATIVE_VLLM_URLS" WANDB_SHARED_LABEL=orchestrator' in script
    subprocess.run(["bash", "-n", str(script_path)], check=True)
    worker, shell_name, *arguments = shlex.split(script.split("srun --kill-on-bad-exit=1 bash -c ", 1)[1])
    assert arguments == ["$EMA_ENDPOINT", "$EMA_SESSION", "$EMA_MASTER", "$EMA_OFFSET", "$NATIVE_VLLM_URLS"]
    subprocess.run(["bash", "-n"], input=worker, text=True, check=True)

    # Run the generated worker shell with harmless local commands and no Slurm setup.
    activation = tmp_path / ".venv/bin/activate"
    activation.parent.mkdir(parents=True)
    activation.touch()
    (tmp_path / ".env").write_text("export PRIME_RL_EMA_ENDPOINT=wrong PRIME_RL_EMA_SESSION=wrong\n")
    (tmp_path / "logs/trainer").mkdir(parents=True)
    for marker in ("trainer_done", "run_done"):
        (tmp_path / marker).touch()
    setup = script[script.index("# Configs\n") : script.index("# Paths\n")]
    network = script[script.index("TRAIN_HOSTS=(") : script.index("# Setup environment")]
    wiring = script[script.index("EMA_OFFSET=") : script.index("# --kill-on-bad-exit=1")]
    stub = """
uv() {
    printf '%s\\n' "$PRIME_RL_EMA_ENDPOINT" "$PRIME_RL_EMA_SESSION" "$@" > "$CAPTURE"
    if [ -n "$MOCK_HANG" ]; then
        exec sleep 30
    fi
    return "${MOCK_EXIT_CODE:-0}"
}
export -f uv
HOSTNAMES=(n0 n1 n2 n3 n4 n5 n6 n7)
"""
    env = dict(
        os.environ,
        OUTPUT_DIR=str(tmp_path),
        CONFIG_DIR=str(tmp_path),
        PROJECT_DIR=str(tmp_path),
        TRAINER_DONE_FILE=str(tmp_path / "trainer_done"),
        RUN_DONE_FILE=str(tmp_path / "run_done"),
        SLURM_JOB_ID="123",
    )
    # No inference or orchestrator should run on this nonzero trainer rank.
    trainer_dispatch = worker[
        worker.index('if [ "$SLURM_PROCID" -lt "$VALUE_TRAIN_OFFSET" ]; then') : worker.index(
            'elif [ "$SLURM_PROCID" -lt "$VALUE_EVAL_OFFSET" ]; then'
        )
    ]
    trainer_dispatch = "set -o pipefail\nTRAIN_NODE_RANK=$((SLURM_PROCID - NUM_INFER_NODES))\n" + trainer_dispatch
    trainer_dispatch += 'fi\nwait "$!"\n'
    simulate = f"""
for SLURM_PROCID in "$@"; do
    body="$WORKER"
    if [ "$SLURM_PROCID" -eq 3 ]; then body="$TRAINER"; fi
    SLURM_PROCID="$SLURM_PROCID" CAPTURE="$OUTPUT_DIR/node-$SLURM_PROCID" \\
        bash -c "$body" {shell_name} "$EMA_ENDPOINT" "$EMA_SESSION" "$EMA_MASTER" "$EMA_OFFSET" "$NATIVE_VLLM_URLS" || exit $?
done
"""

    def run_ranks(*ranks, **kwargs):
        return subprocess.run(
            ["bash", "-c", setup + stub + network + wiring + simulate, "bash", *map(str, ranks)],
            env=dict(env, WORKER=worker, TRAINER=trainer_dispatch, **kwargs),
            capture_output=True,
            timeout=8,
            text=True,
        )

    sessions = set()
    run = run_ranks(3, 6, 7)
    assert run.returncode == 0, run.stderr
    for node, role, rank in [(3, "trainer", 1), (6, "ema", 0), (7, "ema", 1)]:
        endpoint, session, *cmd = (tmp_path / f"node-{node}").read_text().splitlines()
        assert endpoint == "n2:29522"
        uuid.UUID(hex=session)
        sessions.add(session)
        assert f"--role={role}" in cmd and f"--node-rank={rank}" in cmd
        assert "--nproc-per-node=8" in cmd and "--nnodes=2" in cmd
        assert f"--rdzv-endpoint={'n6:29521' if role == 'ema' else 'n2:29500'}" in cmd
        assert cmd[-1] == str(tmp_path / "trainer.toml")
    assert len(sessions) == 1

    failure = run_ranks(6, MOCK_EXIT_CODE="17")
    assert failure.returncode == 17, failure.stderr
    assert (tmp_path / "node-6").read_text().splitlines()[1] not in sessions
    timeout = run_ranks(6, MOCK_HANG="1")
    assert timeout.returncode == 1 and "EMA scorer timed out" in timeout.stderr


@pytest.mark.parametrize("selector", [3, -1])
def test_completed_ema_resume_is_rejected_before_cleanup(tmp_path, selector):
    from prime_rl.utils.pathing import get_ckpt_dir

    raw = request("single_node", 1, 1)
    raw.update(output_dir=tmp_path, ckpt={"resume_step": selector}, max_steps=3)
    config = RLConfig.model_validate(raw)
    (get_ckpt_dir(tmp_path) / "step_3").mkdir(parents=True)
    with pytest.raises(ValueError, match="Checkpoint step 3 already reaches max_steps=3"):
        launcher.rl(config)
