import json
import os
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.entrypoints import rl as launcher


def request(kind, width, ema_width, coefficient=0.1):
    single = kind == "single_node"
    units = "gpus" if single else "nodes"
    return {
        "trainer": {"loss": {"ema_kl": {"coefficient": coefficient}}},
        "orchestrator": {},
        "inference": {},
        "deployment": {"type": kind, f"num_train_{units}": width, f"num_ema_{units}": ema_width},
        **({} if single else {"slurm": {}}),
    }


@pytest.mark.parametrize("kind,units", [("single_node", "gpus"), ("multi_node", "nodes")])
def test_placement_resolves_and_round_trips(kind, units, tmp_path):
    raw = request(kind, 2, 0)
    colocated = RLConfig.model_validate(raw).model_dump(mode="json")
    assert f"num_ema_{units}" not in colocated["deployment"]
    assert "dedicated_ema" not in colocated["trainer"]
    del raw["deployment"][f"num_ema_{units}"]
    assert RLConfig.model_validate(raw).model_dump(mode="json") == colocated

    config = RLConfig.model_validate(request(kind, 2, 2))
    assert config.trainer.ema_parallel is None
    resolved = config.model_dump(mode="json")
    assert resolved["deployment"][f"num_ema_{units}"] == 2
    assert TrainerConfig.model_validate(resolved["trainer"]).dedicated_ema
    if kind == "single_node":
        assert RLConfig.model_validate(resolved).model_dump(mode="json") == resolved
    launcher.write_subconfigs(config, tmp_path)
    assert TrainerConfig.model_validate_json((tmp_path / "trainer.json").read_text()).dedicated_ema

    with pytest.raises(ValueError, match="active"):
        RLConfig.model_validate(request(kind, 1, 1, 0))
    raw_flag = request(kind, 2, 0)
    raw_flag["trainer"]["dedicated_ema"] = True
    with pytest.raises(ValueError, match="positive deployment EMA allocation"):
        RLConfig.model_validate(raw_flag)
    raw_parallel = request(kind, 2, 0)
    raw_parallel["trainer"]["ema_parallel"] = {"dp_replicate": 1, "ep": 1}
    with pytest.raises(ValueError, match="positive deployment EMA allocation"):
        RLConfig.model_validate(raw_parallel)
    with pytest.raises(ValueError, match="active"):
        TrainerConfig(dedicated_ema=True)


@pytest.mark.parametrize(
    "kind,train_width,ema_width,model_parallel",
    [
        ("single_node", 4, 2, {"dp_replicate": 2, "cp": 2, "ep": 2}),
        ("single_node", 2, 4, {"dp_replicate": 1, "cp": 2, "ep": 2}),
        ("multi_node", 2, 1, {"dp_replicate": 2, "cp": 2, "ep": 4}),
        ("multi_node", 1, 2, {"dp_replicate": 2, "cp": 2, "ep": 4}),
    ],
)
def test_unequal_width_defaults_single_island_torch_auto_ep_and_cp1(
    kind, train_width, ema_width, model_parallel, tmp_path
):
    raw = request(kind, train_width, ema_width)
    raw["trainer"]["model"] = dict(model_parallel)
    config = RLConfig.model_validate(raw)
    assert config.trainer.dedicated_ema is True
    assert config.trainer.ema_parallel is not None
    assert config.trainer.ema_parallel.dp_replicate == 1
    assert config.trainer.ema_parallel.cp == 1
    assert config.trainer.ema_parallel.ep == "auto"
    assert config.trainer.ema_parallel.ep_comm_backend == "torch"

    scorer = config.trainer.ema_model_config()
    assert (scorer.dp_replicate, scorer.cp, scorer.ep, scorer.ep_comm_backend) == (1, 1, "auto", "torch")
    assert (config.trainer.model.dp_replicate, config.trainer.model.cp, config.trainer.model.ep) == (
        model_parallel["dp_replicate"],
        model_parallel["cp"],
        model_parallel["ep"],
    )

    launcher.write_subconfigs(config, tmp_path)
    loaded = TrainerConfig.model_validate_json((tmp_path / "trainer.json").read_text())
    assert loaded.dedicated_ema is True
    assert loaded.ema_parallel == config.trainer.ema_parallel


@pytest.mark.parametrize("kind,units", [("single_node", "gpus"), ("multi_node", "nodes")])
def test_explicit_ema_parallel_overrides_both_matched_and_unequal_widths(kind, units):
    single = kind == "single_node"

    matched = request(kind, 2, 2)
    if single:
        matched["trainer"]["model"] = {"dp_replicate": 2, "cp": 1, "ep": 1}
        matched["trainer"]["ema_parallel"] = {"dp_replicate": 1, "ep": 2}
        expected_matched = (1, 1, 2)
    else:
        matched["trainer"]["model"] = {"dp_replicate": 2, "cp": 2, "ep": 4}
        matched["trainer"]["ema_parallel"] = {"dp_replicate": 1, "ep": 2}
        expected_matched = (1, 2, 2)
    matched_cfg = RLConfig.model_validate(matched)
    matched_scorer = matched_cfg.trainer.ema_model_config()
    assert (matched_scorer.dp_replicate, matched_scorer.cp, matched_scorer.ep) == expected_matched

    unequal = request(kind, 4, 2)
    if single:
        unequal["trainer"]["model"] = {"dp_replicate": 2, "cp": 2, "ep": 2}
        unequal["trainer"]["ema_parallel"] = {"cp": 2, "ep": 2}
        expected_unequal = (1, 2, 2)
        invalid_ep = {"cp": 2, "ep": 4}
    else:
        unequal["trainer"]["model"] = {"dp_replicate": 2, "cp": 2, "ep": 8}
        unequal["trainer"]["ema_parallel"] = {"cp": 2, "ep": 4}
        expected_unequal = (1, 2, 4)
        invalid_ep = {"dp_replicate": 2, "cp": 2, "ep": 16}
    unequal_cfg = RLConfig.model_validate(unequal)
    unequal_scorer = unequal_cfg.trainer.ema_model_config()
    assert (unequal_scorer.dp_replicate, unequal_scorer.cp, unequal_scorer.ep) == expected_unequal
    assert unequal_scorer.ep_comm_backend == "torch"

    bad_ep = request(kind, 4, 2)
    bad_ep["trainer"]["model"] = dict(unequal["trainer"]["model"])
    bad_ep["trainer"]["ema_parallel"] = invalid_ep
    with pytest.raises(ValueError, match="Dedicated EMA EP"):
        RLConfig.model_validate(bad_ep)


def test_local_capacity_enforces_total_gpus_for_unequal_ema_width():
    raw = request("single_node", 4, 2)
    raw["deployment"]["num_infer_gpus"] = 2
    raw["deployment"]["gpus_per_node"] = 8
    assert RLConfig.model_validate(raw).deployment.num_ema_gpus == 2

    raw["deployment"]["gpus_per_node"] = 7
    with pytest.raises(ValueError, match="Total GPU count"):
        RLConfig.model_validate(raw)


def test_local_capacity_includes_scorer_and_default_value_roles():
    raw = request("single_node", 2, 2)
    raw["deployment"]["gpus_per_node"] = 6
    raw["value_function"] = {}
    with pytest.raises(ValueError, match="Total GPU count"):
        RLConfig.model_validate(raw)


@pytest.mark.parametrize("use_uuid", [False, True])
def test_local_ema_rejects_overlapping_physical_devices(tmp_path, monkeypatch, use_uuid):
    raw = request("single_node", 1, 1)
    raw["output_dir"] = tmp_path
    ids = [f"GPU-{uuid.UUID(int=i)}" if use_uuid else str(i) for i in (4, 3, 3)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(ids))
    with pytest.raises(ValueError, match="distinct physical GPUs"):
        launcher.rl_local(RLConfig.model_validate(raw))


@pytest.mark.parametrize(
    ("mask", "available"),
    [
        (f"GPU-{uuid.UUID(int=1)}", 1),
        (",".join(f"GPU-{uuid.UUID(int=i)}" for i in (2, 99, 1)), 1),
        ("0,2,-1,1", 2),
        ("2,99,1", 1),
        ("-1,0", 0),
    ],
)
def test_mask_with_too_few_gpus_fails_before_child_startup(tmp_path, monkeypatch, mask, available):
    raw = request("single_node", 1, 1)
    raw["output_dir"] = tmp_path
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr("torch.cuda.device_count", lambda: available)
    with pytest.raises(ValueError, match=rf"Requested 3 GPUs.*only {available}"):
        launcher.rl_local(RLConfig.model_validate(raw))


@pytest.mark.parametrize(("scorer_failure", "use_uuid"), [(False, False), (True, False), (False, True)])
def test_cpu_local_role_lifecycle(tmp_path, monkeypatch, scorer_failure, use_uuid):
    raw = request("single_node", 2, 2)
    raw.update(output_dir=tmp_path, value_function={})
    config = RLConfig.model_validate(raw)
    ids = [f"GPU-{uuid.UUID(int=i)}" if use_uuid else str(i) for i in range(7)]
    mask = ",".join(reversed(ids))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask if use_uuid else f"{mask},-1,0")
    monkeypatch.setattr("torch.cuda.device_count", lambda: len(ids))
    children = {}

    def spawn(cmd, **kwargs):
        env = kwargs.get("env", {})
        role = env.get("WANDB_SHARED_LABEL", cmd[0])
        if role == "ema":
            # Successful scorer shutdown may occur after the trainer has already exited.
            body = (
                "import time; time.sleep(1.2); raise SystemExit(14)"
                if scorer_failure
                else "import time; time.sleep(1.2)"
            )
        elif role == "trainer" and scorer_failure:
            body = "import time; time.sleep(60)"
        else:
            body = "pass"
        proc = subprocess.Popen([sys.executable, "-c", body], **kwargs)
        children[role] = (proc, cmd, env)
        return proc

    monkeypatch.setattr(launcher, "Popen", spawn)
    if scorer_failure:
        with pytest.raises(SystemExit) as raised:
            launcher.rl_local(config)
        assert raised.value.code == 1
        assert children["trainer"][0].returncode != 0
    else:
        launcher.rl_local(config)
        assert children["ema"][0].returncode == 0
    assert all(proc.poll() is not None for proc, _, _ in children.values())
    assert {
        role: children[role][2]["CUDA_VISIBLE_DEVICES"]
        for role in ("inference", "trainer", "value-trainer", "value-evaluator-0", "ema")
    } == {
        "inference": ids[6],
        "trainer": ",".join([ids[5], ids[4]]),
        "value-trainer": ids[3],
        "value-evaluator-0": ids[2],
        "ema": ",".join([ids[1], ids[0]]),
    }
    _, trainer_cmd, trainer_env = children["trainer"]
    _, worker_cmd, worker_env = children["ema"]
    assert trainer_cmd[-2:] == worker_cmd[-2:]
    assert json.loads(Path(worker_cmd[-1]).read_text())["dedicated_ema"]
    assert worker_cmd[-3] == "prime_rl.trainer.rl.ema_worker"
    assert "--nproc-per-node=2" in trainer_cmd and "--nproc-per-node=2" in worker_cmd
    for name in ("PROXIMAX_EMA_ENDPOINT", "PROXIMAX_EMA_SESSION"):
        assert trainer_env[name] == worker_env[name]
    port = trainer_env["PROXIMAX_EMA_ENDPOINT"].split(":")[1]
    stores = [
        next(arg for arg in cmd if arg.startswith("--rdzv-endpoint=")).split(":")[1]
        for _, cmd, _ in (children["trainer"], children["value-trainer"], children["ema"])
    ]
    assert len({port, *stores}) == 4


@pytest.mark.parametrize("mismatch", [False, True])
def test_sglang_uuid_groups_verify_cuda_identity_before_launch(tmp_path, monkeypatch, mismatch):
    ids = [f"GPU-{uuid.UUID(int=i)}" for i in range(5)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(reversed(ids)))
    monkeypatch.setattr("torch.cuda.device_count", lambda: len(ids))
    raw = request("single_node", 1, 0)
    raw.update(
        output_dir=tmp_path, weight_broadcast={"type": "nccl"}, inference={"backend": "sglang", "parallel": {"tp": 2}}
    )
    raw["deployment"]["num_infer_gpus"] = 4
    config = RLConfig.model_validate(raw)
    monkeypatch.setattr(launcher.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(launcher.pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(launcher.pynvml, "nvmlDeviceGetHandleByUUID", ids.index)
    monkeypatch.setattr(launcher.pynvml, "nvmlDeviceGetIndex", lambda handle: handle)

    def probe(cmd, *, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "4,3,2,1" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        observed = ids[1:5] if mismatch else ids[4:0:-1]
        return subprocess.CompletedProcess(cmd, 0, json.dumps([token[4:] for token in observed]))

    monkeypatch.setattr(launcher.subprocess, "run", probe)
    children = []

    def spawn(cmd, **kwargs):
        if cmd[0] == "inference":
            children.append((kwargs["env"]["CUDA_VISIBLE_DEVICES"], cmd[cmd.index("--server.port") + 1]))
        return subprocess.Popen([sys.executable, "-c", "pass"], **kwargs)

    monkeypatch.setattr(launcher, "Popen", spawn)
    if mismatch:
        with pytest.raises(ValueError, match="CUDA ordinals do not match"):
            launcher.rl_local(config)
        assert not children
    else:
        launcher.rl_local(config)
        assert children == [("4,3", "8000"), ("2,1", "8001")]


@pytest.mark.parametrize("mask", ["GPU-abcd", "MIG-123", "1,GPU-00000000-0000-0000-0000-000000000001", "1,,2"])
def test_fixed_visible_devices_rejects_unsupported_selectors(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        launcher.get_physical_gpu_ids()


def test_slurm_routes_dedicated_nodes_around_value_roles(tmp_path):
    raw = request("multi_node", 2, 2)
    raw.update(value_function={}, output_dir=tmp_path)
    raw["deployment"]["num_infer_nodes"] = 2
    # Custom policy port conflicts with the first transfer-port candidate.
    raw["weight_broadcast"] = {"type": "nccl", "port": 29520}
    config = RLConfig.model_validate(raw)
    script = tmp_path / "rl.sbatch"
    launcher.write_slurm_script(config, tmp_path, script)
    subprocess.run(["bash", "-n", script], check=True)
    text = script.read_text()
    assert "#SBATCH --nodes=8" in text
    (worker_script,) = shlex.split(text.split("srun --kill-on-bad-exit=1 bash -c ", 1)[1])
    subprocess.run(["bash", "-n"], input=worker_script, text=True, check=True)
    # Execute the rendered role dispatch on a simulated cluster. Never run the job setup or node cleanup.
    network = text[text.index("TRAIN_HOSTS=(") : text.index("# Use the prepared environment")]
    dispatch = worker_script[
        worker_script.index('if [ "$SLURM_PROCID" -lt "$NUM_INFER_NODES" ]') : worker_script.index(
            "# Launch the orchestrator"
        )
    ]
    stub = """
set -o pipefail
uv() {
    printf '%s\\n' "$PROXIMAX_EMA_ENDPOINT" "$PROXIMAX_EMA_SESSION" "$@" > "$CAPTURE"
    return "${MOCK_EXIT_CODE:-0}"
}
HOSTNAMES=(n0 n1 n2 n3 n4 n5 n6 n7)
"""
    (tmp_path / "logs/trainer").mkdir(parents=True)
    (tmp_path / "done").touch()
    env = dict(
        os.environ,
        OUTPUT_DIR=str(tmp_path),
        CONFIG_DIR=str(tmp_path),
        NUM_INFER_NODES="2",
        NUM_TRAIN_NODES="2",
        NUM_VALUE_TRAIN_NODES="1",
        NUM_VALUE_EVAL_NODES="1",
        NUM_INFER_REPLICAS="1",
        NODES_PER_INFER_REPLICA="2",
        INFERENCE_DP_LOCAL="8",
        GPUS_PER_NODE="8",
        RUN_DONE_FILE=str(tmp_path / "done"),
    )
    simulate = (
        stub
        + network
        + '\nfor SLURM_PROCID in 3 6 7; do (CAPTURE="$OUTPUT_DIR/node-$SLURM_PROCID"\n'
        + dispatch
        + "\nwait); done"
    )
    subprocess.run(["bash", "-c", simulate], env=env, capture_output=True, check=True)
    sessions = set()
    for node, role, rank in [(3, "trainer", 1), (6, "ema", 0), (7, "ema", 1)]:
        endpoint, session, *cmd = (tmp_path / f"node-{node}").read_text().splitlines()
        assert endpoint == "n2:29522"
        assert session
        sessions.add(session)
        assert f"--role={role}" in cmd and f"--node-rank={rank}" in cmd
        assert "--nproc-per-node=8" in cmd and "--nnodes=2" in cmd
        assert f"--rdzv-endpoint={'n6:29521' if role == 'ema' else 'n2:29500'}" in cmd
        assert cmd[-1] == str(tmp_path / "trainer.json")
    assert len(sessions) == 1
    failed = subprocess.run(
        ["bash", "-c", stub + network + dispatch + '\nwait "$!"'],
        env=dict(env, SLURM_PROCID="6", CAPTURE=str(tmp_path / "failed"), MOCK_EXIT_CODE="17"),
        capture_output=True,
    )
    assert failed.returncode == 17


@pytest.mark.parametrize(
    "kind,deploy",
    [
        ("single_node", {"type": "single_node", "num_train_gpus": 4}),
        ("multi_node", {"type": "multi_node", "num_train_nodes": 1, "gpus_per_node": 4}),
    ],
)
def test_write_subconfigs_emits_deployment_only_for_cp(kind, deploy, tmp_path):
    base = {
        "orchestrator": {},
        "inference": {},
        "deployment": deploy,
        **({} if kind == "single_node" else {"slurm": {}}),
    }
    for cp in (1, 2):
        out = tmp_path / f"cp{cp}"
        out.mkdir()
        cfg = RLConfig.model_validate({**base, "trainer": {"model": {"cp": cp}}})
        launcher.write_subconfigs(cfg, out)
        dep = out / "deployment.json"
        assert dep.is_file() is (cp > 1)
        if cp > 1:
            assert json.loads(dep.read_text()) == cfg.deployment.model_dump(mode="json")
