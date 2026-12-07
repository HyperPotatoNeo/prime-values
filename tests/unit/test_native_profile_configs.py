"""Authored launch contracts; no model download, worker allocation, or GPU execution."""

from pathlib import Path

import pytest
import verifiers.v1 as vf
from pydantic_config import ConfigFileError

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.configs.value import ValueFunctionConfig
from prime_rl.entrypoints.rl import write_subconfigs
from prime_rl.utils.config import cli

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((ROOT / "configs/native").glob("*.toml"))


@pytest.mark.parametrize("method", ["ordinary", "score_centering", "sampler_replay"])
def test_sampler_objective_resolves_the_actual_role_configs(method, tmp_path):
    import tomllib

    from prime_rl.trainer.resources import trainer_resource_requirements

    raw = tomllib.loads((ROOT / "configs/native/rg_mix_policy.toml").read_text())
    raw["output_dir"] = str(tmp_path)
    if method == "sampler_replay":
        raw["trainer"]["loss"] = {"type": "sampler_replay"}
    elif method == "score_centering":
        raw["trainer"]["loss"] = {"type": "reinforce", "score_centering": {}}
    config = RLConfig.model_validate(raw)
    write_subconfigs(config, tmp_path)
    learner = cli(TrainerConfig, args=["@", str(tmp_path / "trainer.json")])
    env = cli(OrchestratorConfig, args=["@", str(tmp_path / "orchestrator.json")])
    inference = cli(InferenceConfig, args=["@", str(tmp_path / "inference.json")])
    args = inference.to_vllm(inference.vllm_extra)
    flags = env.train.env[0].sampling.extra_body.get("extra_args", {})
    requirements = trainer_resource_requirements(learner)
    assert requirements["unverified_stateful_owners"] == []
    assert learner.weight_broadcast.type == "nccl"
    if method == "sampler_replay":
        assert flags == {"sampler_replay": True}
        assert learner.loss.directory == env.sampler_replay_directory == tmp_path / "sampler-replay"
        assert args.additional_config["sampler_replay_dir"] == str(learner.loss.directory)
        assert learner.loss.atw_threshold == 0.001
        assert requirements["component_declarations"][0]["workspace"] == {"type": "sampler_replay"}
    elif method == "score_centering":
        assert flags == {"score_centering_top_k": 128}
        assert args.max_logprobs == learner.loss.score_centering.top_k == 128
        assert requirements["component_declarations"][0]["workspace"] == {"type": method, "top_k": 128}
    else:
        assert not flags and not requirements["component_declarations"]
        assert not hasattr(args, "max_logprobs") and "sampler_replay_dir" not in args.additional_config


def test_sampler_objective_rejects_filtered_agent_or_unrecordable_generation():
    import tomllib

    raw = tomllib.loads((ROOT / "configs/native/rg_mix_policy.toml").read_text())
    raw["trainer"]["loss"] = {"type": "reinforce", "score_centering": {}}
    seat = raw["orchestrator"]["train"]["env"][0]["env"]["agent"]
    seat["sampling"] = {"logit_bias": {"10": 4}}
    with pytest.raises(ValueError, match="logit_bias"):
        RLConfig.model_validate(raw)
    del seat["sampling"]
    raw["trainer"]["loss"] = {"type": "sampler_replay"}
    raw["inference"]["model"]["dtype"] = "float16"
    with pytest.raises(ValueError, match="BF16 inference"):
        RLConfig.model_validate(raw)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_native_launch_contract_and_actual_child_cli_roundtrip(path, tmp_path):
    config = cli(RLConfig, args=["@", str(path)])
    value_enabled = path.stem.endswith("_value")
    is_rg = path.stem.startswith("rg_mix")
    fixed_moe = path.stem == "reverse_text_moe_slurm"
    assert config.max_steps == 3
    assert config.seq_len == (2048 if is_rg else 512)
    assert config.orchestrator.group_size == config.orchestrator.batch_size == 8
    assert config.orchestrator.algo.baseline.type == ("value" if value_enabled else "mean")
    assert (config.value_function is not None) == value_enabled
    if fixed_moe:
        assert config.slurm is not None
        assert config.deployment.type == "multi_node"
        assert config.deployment.gpus_per_node == 8
        assert config.deployment.num_train_nodes == config.deployment.total_infer_nodes == 1
        assert config.trainer.model.impl == "custom" and config.trainer.model.ep == 8
        assert (config.inference.parallel.tp, config.inference.parallel.dp) == (4, 2)
        assert not config.inference.enable_expert_parallel
    else:
        assert config.deployment.type == "single_node"
        assert config.deployment.gpus_per_node == (4 if value_enabled else 2)
        assert config.deployment.num_train_gpus == config.deployment.num_infer_gpus == 1
        assert config.deployment.num_value_train_gpus == config.deployment.num_value_eval_gpus == int(value_enabled)
    # Policy and value profiles both default the policy link to NCCL; the critic keeps its own link.
    assert config.weight_broadcast is not None and config.weight_broadcast.type == "nccl"
    assert config.trainer.weight_broadcast.type == config.orchestrator.weight_broadcast.type == "nccl"
    assert config.inference.weight_broadcast.type == "nccl"
    assert config.trainer.weight_broadcast.inference_world_size == (8 if fixed_moe else 1)
    assert config.trainer.model.optimization_dtype == config.trainer.model.reduce_dtype == "float32"
    assert config.trainer.wandb.offline and config.orchestrator.wandb.offline
    sampling = config.orchestrator.train.sampling.to_sampling_args()
    assert sampling["temperature"] == sampling["top_p"] == 1.0
    assert sampling["max_completion_tokens"] == (128 if is_rg else 64)
    assert sampling["extra_body"] == {
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    env = config.orchestrator.train.env[0]
    assert env.training_projection is None
    assert env.env.agent.runtime.type == "subprocess" and env.env.agent.harness.id == "null"
    taskset = vf.load_taskset(env.env.taskset)
    assert type(taskset).__name__ == ("RGMixTaskset" if is_rg else "ReverseTextTaskset")
    if is_rg:
        # Registry/factory construction must not require this host to mount the cache.
        assert env.env.taskset.dataset_path == Path("/data/rg-dataset")
        assert env.env.taskset.split == "train"
        assert env.env.taskset.num_train_examples == 10000
        assert env.env.taskset.num_eval_examples == 256
    if value_enabled:
        value = config.value_function
        assert value.warmup_updates == 2 and value.batch_size == 8
        assert value.replay.max_updates_per_rollout == 1
        assert value.evaluator.placement == "dedicated"
        assert value.model.optimization_dtype == value.model.reduce_dtype == "float32"

    write_subconfigs(config, tmp_path)
    children = [
        ("trainer", TrainerConfig, config.trainer),
        ("orchestrator", OrchestratorConfig, config.orchestrator),
        ("inference", InferenceConfig, config.inference),
    ]
    if value_enabled:
        children.append(("value", ValueFunctionConfig, config.value_function))
    for name, cls, expected in children:
        child = cli(cls, args=["@", str(tmp_path / f"{name}.json")])
        exclude = {"deployment", "slurm", "output_dir", "dry_run"} if name == "inference" else set()
        assert child.model_dump(mode="json", exclude=exclude) == expected.model_dump(mode="json", exclude=exclude), name


@pytest.mark.parametrize("disable_optional", [False, True], ids=["defaults", "explicit_nulls"])
def test_resolved_json_preserves_all_role_options_and_slurm_reload(tmp_path, disable_optional):
    import json
    import tomllib

    from prime_rl.entrypoints.rl import write_config, write_slurm_script

    raw = tomllib.loads((ROOT / "configs/native/reverse_text_value.toml").read_text())
    if disable_optional:
        raw["ckpt"] = None
        for role in ["trainer", "value_function"]:
            raw[role].setdefault("model", {}).update(compile=None, ac=None, ac_offloading=None)
            raw[role]["ckpt"] = None
        raw["orchestrator"]["ckpt"] = None
        raw["inference"]["kv_cache_offload"] = None
    config = RLConfig.model_validate(raw)
    write_subconfigs(config, tmp_path)
    for role, expected in [
        ("trainer", config.trainer),
        ("orchestrator", config.orchestrator),
        ("inference", config.inference),
        ("value", config.value_function),
    ]:
        path = tmp_path / f"{role}.json"
        actual = cli(type(expected), args=["@", str(path)])
        exclude = {"deployment", "slurm", "output_dir", "dry_run"} if role == "inference" else set()
        assert actual.model_dump(exclude=exclude) == expected.model_dump(exclude=exclude), role
        if role in {"trainer", "value"}:
            assert actual.model.optimization_dtype == actual.model.reduce_dtype == "float32"
            if disable_optional:
                assert json.loads(path.read_text())["model"]["ac_offloading"] is None
                assert actual.model.compile is actual.model.ac is actual.model.ac_offloading is None

    # A single-node SLURM launch reparses the full resolved config first.
    write_config(config, tmp_path, exclude={"slurm", "dry_run", "clean_output_dir"})
    actual = cli(RLConfig, args=["@", str(tmp_path / "rl.json")])
    excluded = {"slurm", "dry_run", "clean_output_dir"}
    assert actual.model_dump(exclude=excluded) == config.model_dump(exclude=excluded)
    from prime_rl.configs.shared import SlurmConfig

    config.slurm = SlurmConfig(template_path=ROOT / "src/prime_rl/templates/single_node_rl.sbatch.j2")
    script = tmp_path / "single.sbatch"
    write_slurm_script(config, tmp_path, script)
    assert f'uv run --project "$PROJECT_DIR" rl @ {tmp_path / "rl.json"}' in script.read_text()


def test_multinode_slurm_uses_generated_json_children(tmp_path):
    import json
    import tomllib

    from prime_rl.entrypoints.rl import write_slurm_script

    raw = tomllib.loads((ROOT / "configs/native/reverse_text_value.toml").read_text())
    raw["deployment"] = {
        "type": "multi_node",
        "gpus_per_node": 1,
        "num_train_nodes": 1,
        "num_infer_nodes": 1,
        "num_value_train_nodes": 1,
        "num_value_eval_nodes": 1,
    }
    raw["slurm"] = {"job_name": "json-contract"}
    request = tmp_path / "requested.json"
    request.write_text(json.dumps(raw))
    config = cli(RLConfig, args=["@", str(request)])
    write_subconfigs(config, tmp_path)
    script = tmp_path / "multi.sbatch"
    write_slurm_script(config, tmp_path, script)
    text = script.read_text()
    for role in ["trainer", "orchestrator", "inference", "value"]:
        assert (tmp_path / f"{role}.json").is_file()
        assert f"$CONFIG_DIR/{role}.json" in text
        assert f"$CONFIG_DIR/{role}.toml" not in text


def _reverse_text_policy():
    import tomllib

    return tomllib.loads((ROOT / "configs/native/reverse_text_policy.toml").read_text())


@pytest.mark.parametrize(
    ("kind", "slurm"),
    [("rl", False), ("rl", True), ("sft", False), ("sft", True), ("inference", True)],
)
def test_fixed_dry_run_renders_fresh_output_and_preserves_occupied_output(tmp_path, kind, slurm):
    from prime_rl.configs.sft import SFTConfig
    from prime_rl.entrypoints.inference import inference
    from prime_rl.entrypoints.rl import rl
    from prime_rl.entrypoints.sft import sft

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    raw = _reverse_text_policy() if kind == "rl" else {}
    raw.update(output_dir=output_dir, dry_run=True)
    if kind != "inference":
        raw["clean_output_dir"] = True
    if kind == "rl":
        ckpt_dir = tmp_path / "existing-checkpoints"
        shared_checkpoint = ckpt_dir / "checkpoints" / "step_1" / "STABLE"
        shared_checkpoint.parent.mkdir(parents=True)
        shared_checkpoint.touch()
        raw["ckpt"] = {"output_dir": ckpt_dir}
    if slurm:
        template_path = tmp_path / "custom.sbatch.j2"
        template_path.write_text("#!/bin/bash\n#SBATCH --nodes=1\necho {{ output_dir }} {{ config_path }}\n")
        raw["slurm"] = {"job_name": "dry-run", "template_path": template_path}

    model, launch = {"rl": (RLConfig, rl), "sft": (SFTConfig, sft), "inference": (InferenceConfig, inference)}[kind]
    config = model.model_validate(raw)
    launch(config)
    if kind == "rl":
        assert shared_checkpoint.is_file()
    config_dir = output_dir / "configs"
    assert list(config_dir.iterdir())
    if slurm:
        assert str(config_dir) in (output_dir / f"{kind}.sbatch").read_text()

    rollout = output_dir / "rollouts" / "step_5" / "rollout.msgpack"
    rollout.parent.mkdir(parents=True)
    rollout.write_bytes(b"live rollout")
    before = {p.relative_to(output_dir): p.read_bytes() for p in output_dir.rglob("*") if p.is_file()}
    launch(config)
    assert {p.relative_to(output_dir): p.read_bytes() for p in output_dir.rglob("*") if p.is_file()} == before
    (preview_dir,) = tmp_path.glob("proximax-dry-run-*")
    for config_path in config_dir.iterdir():
        assert (preview_dir / "configs" / config_path.name).read_bytes() == config_path.read_bytes()
    if slurm:
        script = (preview_dir / f"{kind}.sbatch").read_text()
        assert f"echo {output_dir} {preview_dir / 'configs'}" in script
    if kind == "rl":
        assert shared_checkpoint.is_file()


@pytest.mark.parametrize(("kind", "separate_checkpoints"), [("rl", False), ("rl", True), ("sft", False)])
def test_training_dry_run_reports_the_real_checkpoint_collision(tmp_path, monkeypatch, kind, separate_checkpoints):
    from types import SimpleNamespace

    from prime_rl.configs.sft import SFTConfig
    from prime_rl.entrypoints.rl import rl
    from prime_rl.entrypoints.sft import sft
    from prime_rl.utils import pathing

    warnings = []
    monkeypatch.setattr(pathing, "get_logger", lambda: SimpleNamespace(warning=warnings.append, info=lambda _: None))
    output_dir = tmp_path / "run"
    checkpoint_root = tmp_path / "independent" if separate_checkpoints else output_dir
    checkpoint = checkpoint_root / "checkpoints" / "step_1" / "STABLE"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("existing checkpoint")

    raw = _reverse_text_policy() if kind == "rl" else {}
    raw["output_dir"] = output_dir
    if separate_checkpoints:
        raw["ckpt"] = {"output_dir": checkpoint_root}
    model, launch = (RLConfig, rl) if kind == "rl" else (SFTConfig, sft)
    with pytest.raises(FileExistsError) as collision:
        launch(model.model_validate(raw))
    launch(model.model_validate({**raw, "dry_run": True}))

    assert warnings == [f"A training launch with this configuration would stop. {collision.value}"]
    assert checkpoint.read_text() == "existing checkpoint"
    if separate_checkpoints:
        preview_dir = output_dir
    else:
        (preview_dir,) = tmp_path.glob("proximax-dry-run-*")
    assert list((preview_dir / "configs").glob("*.json"))


def _two_plus_two(raw):
    raw["deployment"].update(gpus_per_node=4, num_train_gpus=2, num_infer_gpus=2)


NCCL_BY_DEFAULT = {
    "auto_impl": (lambda raw: raw["trainer"]["model"].update(impl="auto"), 1, 1),
    "hf_impl": (lambda raw: raw["trainer"]["model"].update(impl="hf"), 1, 1),
    "custom_composite": (
        lambda raw: raw["trainer"]["model"].update(
            impl="custom",
            optimization_dtype="bfloat16",
            reduce_dtype="bfloat16",
            vlm={"vision_encoder_attr": "model.visual", "language_model_attr": "model.language_model"},
        ),
        1,
        1,
    ),
    # case: (mutation, inference DP ranks, NCCL receiver ranks)
    "profile": (lambda raw: None, 1, 1),
    "two_plus_two_without_dp": (_two_plus_two, 2, 2),
    "tp2_two_infer_gpus": (lambda raw: (_two_plus_two(raw), raw["inference"].update(parallel={"tp": 2})), 1, 2),
    "null_ema_kl": (lambda raw: raw["trainer"].update(loss={"type": "reinforce", "ema_kl": None}), 1, 1),
    "zero_ema_kl": (
        lambda raw: raw["trainer"].update(loss={"type": "reinforce", "ema_kl": {"coefficient": 0.0}}),
        1,
        1,
    ),
    "active_ema_kl": (
        lambda raw: raw["trainer"].update(loss={"type": "reinforce", "ema_kl": {"coefficient": 0.1}}),
        1,
        1,
    ),
    "empty_vllm_extra": (lambda raw: raw["inference"].update(vllm_extra={}), 1, 1),
    "innocuous_vllm_extra": (lambda raw: raw["inference"].update(vllm_extra={"max_num_seqs": 8}), 1, 1),
    "scheduler_vllm_extra": (
        lambda raw: raw["inference"].update(vllm_extra={"max_num_seqs": 8, "max-num-batched-tokens": 4096}),
        1,
        1,
    ),
    "qwen_serving_options": (
        lambda raw: raw["inference"].update(
            vllm_extra={"gdn_prefill_backend": "triton", "limit_mm_per_prompt": {"image": 0, "video": 0}}
        ),
        1,
        1,
    ),
    "matching_dp_local": (
        lambda raw: (_two_plus_two(raw), raw["inference"].update(data_parallel_size_local=2)),
        2,
        2,
    ),
}


@pytest.mark.parametrize("loss_type", ["default", "reinforce"])
def test_ema_uses_resolved_weight_transfer_in_parent_and_child(tmp_path, loss_type):
    profile = ROOT / "configs/native/reverse_text_policy.toml"
    shared = ["@", str(profile), "--trainer.loss.type", loss_type, "--weight-broadcast.type", "nccl"]
    active = ["--trainer.loss.ema-kl.coefficient", "0.01"]
    quantized = ["--weight-broadcast.quantize-in-weight-transfer"]

    enabled = cli(RLConfig, args=shared + active)
    write_subconfigs(enabled, tmp_path)
    trainer = cli(TrainerConfig, args=["@", str(tmp_path / "trainer.json")])
    assert trainer.loss.resident_reference().coefficient == 0.01
    assert not trainer.weight_broadcast.quantize_in_weight_transfer

    error = "EMA KL requires unquantized"
    with pytest.raises(ConfigFileError, match=error):
        cli(TrainerConfig, args=["@", str(tmp_path / "trainer.json"), *quantized])
    with pytest.raises(ConfigFileError, match=error):
        cli(RLConfig, args=shared + active + quantized)

    disabled = cli(RLConfig, args=shared + quantized + ["--trainer.loss.ema-kl.coefficient", "0"])
    write_subconfigs(disabled, tmp_path)
    trainer = cli(TrainerConfig, args=["@", str(tmp_path / "trainer.json")])
    assert trainer.loss.resident_reference() is None
    assert trainer.weight_broadcast.quantize_in_weight_transfer


@pytest.mark.parametrize("case", NCCL_BY_DEFAULT)
def test_unset_transport_defaults_to_nccl_on_local_full_weight_profile(case, tmp_path):
    mutate, dp, world_size = NCCL_BY_DEFAULT[case]
    raw = _reverse_text_policy()
    assert "parallel" not in raw["inference"]
    mutate(raw)
    config = RLConfig.model_validate(raw)
    assert config.weight_broadcast.type == "nccl" and "weight_broadcast" in config.model_fields_set
    assert config.trainer.weight_broadcast.type == config.orchestrator.weight_broadcast.type == "nccl"
    assert config.inference.weight_broadcast.type == "nccl"
    assert config.inference.parallel.dp == config.orchestrator.model.client.dp_rank_count == dp
    assert dp * config.inference.parallel.tp == world_size
    assert config.trainer.weight_broadcast.inference_world_size == world_size
    assert config.orchestrator.weight_broadcast.inference_world_size == world_size

    write_subconfigs(config, tmp_path)
    trainer = cli(TrainerConfig, args=["@", str(tmp_path / "trainer.json")])
    assert trainer.weight_broadcast.type == "nccl"
    assert trainer.weight_broadcast.inference_world_size == world_size

    from prime_rl.entrypoints.rl import write_config

    excluded = {"slurm", "dry_run", "clean_output_dir"}
    write_config(config, tmp_path, exclude=excluded)
    reloaded = cli(RLConfig, args=["@", str(tmp_path / "rl.json")])
    assert reloaded.weight_broadcast == config.weight_broadcast
    assert reloaded.model_dump(exclude=excluded) == config.model_dump(exclude=excluded)


KEEPS_FILESYSTEM = {
    "explicit_filesystem": lambda raw: raw.update(weight_broadcast={"type": "filesystem"}),
    "empty_table": lambda raw: raw.update(weight_broadcast={}),
    "explicit_null": lambda raw: raw.update(weight_broadcast=None),
    "trainer_transport": lambda raw: raw["trainer"].update(weight_broadcast={"type": "filesystem"}),
    "inference_transport": lambda raw: raw["inference"].update(weight_broadcast={"type": "filesystem"}),
    "explicit_base_url": lambda raw: raw["orchestrator"].update(
        model={"client": {"base_url": ["http://localhost:8000/v1"]}}
    ),
    "router_url": lambda raw: raw["orchestrator"].update(model={"client": {"router_url": "http://localhost:8001"}}),
    "truncated_debug_model": lambda raw: raw["trainer"]["model"].update(debug={"num_layers": 1}),
    "trainer_lora": lambda raw: raw["trainer"]["model"].update(lora={}),
    "inference_lora": lambda raw: raw["inference"].update(enable_lora=True),
    "top_level_bench": lambda raw: raw.update(bench=True),
    "expert_parallel": lambda raw: (_two_plus_two(raw), raw["inference"].update(enable_expert_parallel=True)),
    "vllm_extra_overrides_tp": lambda raw: raw["inference"].update(vllm_extra={"tensor_parallel_size": 2}),
    "vllm_extra_dashed_tp": lambda raw: raw["inference"].update(vllm_extra={"tensor-parallel-size": 2}),
    "vllm_extra_quantization": lambda raw: raw["inference"].update(vllm_extra={"quantization": "fp8"}),
    "vllm_extra_worker_extension": lambda raw: raw["inference"].update(vllm_extra={"worker_extension_cls": "x.Y"}),
    # Only the listed scheduler limits keep the default; unlisted entries, even plausible ones, do not.
    "vllm_extra_unlisted": lambda raw: raw["inference"].update(vllm_extra={"enable_chunked_prefill": True}),
    "vllm_extra_listed_plus_unlisted": lambda raw: raw["inference"].update(
        vllm_extra={"max_num_seqs": 8, "pipeline_parallel_size": 2}
    ),
    "dp_local_subset": lambda raw: (_two_plus_two(raw), raw["inference"].update(data_parallel_size_local=1)),
}


def _assert_filesystem(config):
    assert config.trainer.weight_broadcast.type == config.orchestrator.weight_broadcast.type == "filesystem"
    assert config.inference.weight_broadcast.type == "filesystem"
    assert config.weight_broadcast is None or config.weight_broadcast.type == "filesystem"


@pytest.mark.parametrize("case", KEEPS_FILESYSTEM)
def test_authored_or_incompatible_setups_keep_filesystem(case):
    raw = _reverse_text_policy()
    KEEPS_FILESYSTEM[case](raw)
    _assert_filesystem(RLConfig.model_validate(raw))


def test_default_follows_policy_sampling_not_the_algorithm_name():
    raw = _reverse_text_policy()
    raw["orchestrator"].update(algo={"type": "echo"})
    config = RLConfig.model_validate(raw)
    expected = "nccl" if config.orchestrator.any_policy_sourced else "filesystem"
    assert config.trainer.weight_broadcast.type == config.orchestrator.weight_broadcast.type == expected
    assert config.inference.weight_broadcast.type == expected


@pytest.mark.parametrize("placement", ["dedicated", "trainer"])
def test_value_function_keeps_its_own_link_beside_default_policy_nccl(placement):
    raw = _reverse_text_policy()
    # The policy profile authors zero value GPUs, so give the critic its roles explicitly.
    raw["deployment"].update(
        gpus_per_node=4,
        num_value_train_gpus=1,
        num_value_eval_gpus=1 if placement == "dedicated" else 0,
    )
    raw["value_function"] = {"evaluator": {"placement": placement}}
    config = RLConfig.model_validate(raw)
    assert config.weight_broadcast is not None and config.weight_broadcast.type == "nccl"
    assert config.trainer.weight_broadcast.type == config.orchestrator.weight_broadcast.type == "nccl"
    assert config.inference.weight_broadcast.type == "nccl"
    # Only policy inference GPUs are receivers on the policy link.
    assert config.trainer.weight_broadcast.inference_world_size == config.deployment.num_infer_gpus == 1
    value = config.value_function
    assert config.deployment.num_value_eval_gpus == (1 if placement == "dedicated" else 0)
    critic_ports = {value.transport.port}
    if placement == "trainer":
        critic_ports.add(value.evaluator.port)
    else:
        critic_ports.update((value.weight_broadcast.port, value.weight_broadcast.control_port))
    assert config.weight_broadcast.port not in critic_ports
    assert config.trainer.weight_broadcast.port == config.weight_broadcast.port


def test_value_service_on_the_default_policy_port_keeps_filesystem():
    raw = _reverse_text_policy()
    # The policy profile authors zero value GPUs, so give the critic its roles explicitly.
    raw["deployment"].update(gpus_per_node=4, num_value_train_gpus=1, num_value_eval_gpus=1)
    raw["value_function"] = {"transport": {"port": 29501}}
    _assert_filesystem(RLConfig.model_validate(raw))


def _multi_node(raw, **deployment):
    raw["deployment"] = {
        "type": "multi_node",
        "gpus_per_node": 2,
        "num_train_nodes": 1,
        "num_infer_nodes": 2,
        **deployment,
    }
    raw["slurm"] = {"job_name": "nccl-default"}


def test_managed_multi_node_defaults_to_nccl_with_launcher_host_and_world(tmp_path):
    import subprocess

    from prime_rl.entrypoints.rl import write_slurm_script

    raw = _reverse_text_policy()
    _multi_node(raw)
    config = RLConfig.model_validate(raw)
    assert config.weight_broadcast is not None and config.weight_broadcast.type == "nccl"
    assert config.trainer.weight_broadcast.type == config.orchestrator.weight_broadcast.type == "nccl"
    assert config.inference.weight_broadcast.type == "nccl"
    # Same resolution as an authored [weight_broadcast] type = "nccl" on Slurm.
    assert config.trainer.weight_broadcast.host == "0.0.0.0"
    assert config.trainer.weight_broadcast.inference_world_size == 4
    assert config.orchestrator.weight_broadcast.inference_world_size == 4

    write_subconfigs(config, tmp_path)
    script = tmp_path / "multi.sbatch"
    write_slurm_script(config, tmp_path, script)
    subprocess.run(["bash", "-n", str(script)], check=True)
    # The orchestrator is pointed at trainer rank 0, which hosts the policy group.
    assert '--weight_broadcast.host "$MASTER_ADDR"' in script.read_text()


MULTI_NODE_KEEPS_FILESYSTEM = {
    "indivisible_tp": lambda raw: (_multi_node(raw, gpus_per_node=3), raw["inference"].update(parallel={"tp": 2})),
    "dp_local_subset": lambda raw: (_multi_node(raw), raw["inference"].update(data_parallel_size_local=1)),
    "trainer_transport": lambda raw: (
        _multi_node(raw),
        raw["trainer"].update(weight_broadcast={"type": "filesystem"}),
    ),
}


@pytest.mark.parametrize("case", MULTI_NODE_KEEPS_FILESYSTEM)
def test_multi_node_shapes_without_a_full_receiver_group_keep_filesystem(case):
    raw = _reverse_text_policy()
    MULTI_NODE_KEEPS_FILESYSTEM[case](raw)
    _assert_filesystem(RLConfig.model_validate(raw))


@pytest.mark.parametrize(
    ("inference_deployment", "template", "expected_workers"),
    [
        ("single_node", "default", 8),
        ("disaggregated", "default", 8),
        ("single_node", "explicit_builtin", 8),
        ("single_node", "custom", 12),
    ],
)
def test_explicit_multi_node_nccl_counts_only_launched_workers(
    tmp_path, inference_deployment, template, expected_workers
):
    raw = _reverse_text_policy()
    _multi_node(raw, gpus_per_node=3, num_infer_replicas=2)
    raw["inference"].update(parallel={"tp": 2}, deployment={"type": inference_deployment, "gpus_per_node": 3})
    raw["weight_broadcast"] = {"type": "nccl"}
    if template == "explicit_builtin":
        raw["slurm"]["template_path"] = str(ROOT / "src/prime_rl/templates/multi_node_rl.sbatch.j2")
    elif template == "custom":
        template_path = tmp_path / "custom.sbatch.j2"
        template_path.touch()
        raw["slurm"]["template_path"] = str(template_path)

    config = RLConfig.model_validate(raw)
    write_subconfigs(config, tmp_path)
    trainer = cli(TrainerConfig, args=["@", str(tmp_path / "trainer.json")])
    orchestrator = cli(OrchestratorConfig, args=["@", str(tmp_path / "orchestrator.json")])
    assert trainer.weight_broadcast.inference_world_size == expected_workers
    assert orchestrator.weight_broadcast.inference_world_size == expected_workers


def test_multi_node_value_keeps_critic_world_beside_policy_nccl(tmp_path):
    import subprocess
    import tomllib

    from prime_rl.configs.rl import VALUE_TRAIN_RDZV_PORT
    from prime_rl.entrypoints.rl import write_slurm_script

    raw = tomllib.loads((ROOT / "configs/native/reverse_text_value.toml").read_text())
    raw["deployment"] = {
        "type": "multi_node",
        "gpus_per_node": 2,
        "num_train_nodes": 1,
        "num_infer_nodes": 1,
        "num_value_train_nodes": 1,
        "num_value_eval_nodes": 1,
    }
    raw["slurm"] = {"job_name": "value-nccl-default"}
    config = RLConfig.model_validate(raw)
    assert config.weight_broadcast is not None and config.weight_broadcast.type == "nccl"
    # Policy receivers are every inference-node GPU; critic evaluators are counted on their own link.
    assert config.trainer.weight_broadcast.inference_world_size == 2
    assert config.orchestrator.weight_broadcast.inference_world_size == 2
    value = config.value_function
    assert value.weight_broadcast.evaluator_world_size == config.deployment.num_value_eval_nodes == 1
    critic_ports = {value.transport.port, value.weight_broadcast.port, value.weight_broadcast.control_port}
    # 29500 is the trainer torchrun rendezvous on the same host as the policy group.
    assert config.weight_broadcast.port not in critic_ports | {29500, VALUE_TRAIN_RDZV_PORT}

    write_subconfigs(config, tmp_path)
    script = tmp_path / "multi.sbatch"
    write_slurm_script(config, tmp_path, script)
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text()
    assert '--weight_broadcast.host "$MASTER_ADDR"' in text
    assert "--weight-broadcast.host $VALUE_TRAIN_MASTER" in text


def test_slurm_checkout_and_config_paths_round_trip_as_arguments(tmp_path, monkeypatch):
    import json
    import os
    import subprocess

    from prime_rl.entrypoints.rl import write_config, write_slurm_script

    project = tmp_path / "site's shared checkout"
    env_dir = project / "prepared env"
    (env_dir / "bin").mkdir(parents=True)
    (env_dir / "bin/activate").write_text('export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"\n')
    (project / ".env").write_text('UV_PROJECT_ENVIRONMENT="$PROJECT_DIR/prepared env"\n')
    stub = env_dir / "bin/uv"
    stub.write_text(
        '#!/bin/sh\n[ "$UV_NO_SYNC" = 1 ] && [ "$PWD" = "$RUN_WORKDIR" ] || exit 1\nprintf "%s\\n" "$@" > "$RECEIPT"\n'
    )
    stub.chmod(0o755)
    submission = tmp_path / "submission dir"
    submission.mkdir()
    monkeypatch.chdir(submission)
    run = Path('run with "quotes" and 10%')
    receipt = tmp_path / "args"
    config = RLConfig.model_validate({**_reverse_text_policy(), "output_dir": run, "slurm": {"project_dir": project}})
    run.mkdir()
    write_config(config, run, exclude={"slurm", "dry_run", "clean_output_dir"})
    script = run / "rl.sbatch"
    write_slurm_script(config, run, script)
    subprocess.run(
        ["bash", str(script.resolve())], check=True, cwd=tmp_path, env={**os.environ, "RECEIPT": str(receipt)}
    )
    assert receipt.read_text().splitlines() == ["run", "--project", str(project), "rl", "@", str(run / "rl.json")]
    assert json.loads((run / "rl.json").read_text())["output_dir"] == str(run)
    assert '10%%/job_%j.log"' in script.read_text()


@pytest.mark.parametrize("prepared_chat, mask", [(False, "reordered"), (True, "uuid"), (False, "unset")])
def test_native_moe_slurm_runs_two_node_role_commands(tmp_path, monkeypatch, prepared_chat, mask):
    import json
    import os
    import subprocess
    import sys

    from prime_rl.entrypoints.rl import write_slurm_script

    version = subprocess.check_output(["bash", "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'], text=True)
    if tuple(map(int, version.split())) < (4, 3):
        pytest.skip("The stock multi-node script uses Bash wait -n (requires Bash 4.3+)")

    project = tmp_path / "shared checkout"
    env_bin = project / ".venv" / "bin"
    env_bin.mkdir(parents=True)
    slurm_bin = tmp_path / "slurm-bin"
    slurm_bin.mkdir()
    (env_bin / "activate").write_text('export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"\n')
    captures = tmp_path / "captures"
    captures.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    chat_root = tmp_path / "prepared chat runtime"
    config = cli(
        RLConfig,
        args=[
            "@",
            str(ROOT / "configs/native/reverse_text_moe_slurm.toml"),
            "--output-dir",
            str(output),
            "--slurm.project-dir",
            str(project),
        ],
    )
    write_subconfigs(config, output / "configs")
    script = output / "rl.sbatch"
    write_slurm_script(config, output / "configs", script)

    # Real Bash and generated configs, with only the Slurm and role processes doubled.
    commands = {
        "scontrol": '#!/bin/sh\nprintf "%s\\n" serve-a train-b\n',
        "hostname": "#!/bin/sh\necho 192.0.2.10\n",
        "srun": """#!/usr/bin/env bash
[ "$1" = --kill-on-bad-exit=1 ] || exit 91
shift
(
    if [[ -v SERVING_GPUS ]]; then export CUDA_VISIBLE_DEVICES="$SERVING_GPUS"; else unset CUDA_VISIBLE_DEVICES; fi
    SLURM_PROCID=0 "$@"
) &
infer_node=$!
SLURM_PROCID=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$@" &
train_node=$!
wait "$train_node" || { kill "$infer_node"; exit 92; }
wait "$infer_node"
""",
        "mkdir": """#!/bin/sh
case "$1" in /tmp/vllm-rpc-*) exit 0;; esac
exec /bin/mkdir "$@"
""",
    }
    record_role = f"""#!{sys.executable}
import json
import os
import sys
import time
from pathlib import Path

args = sys.argv[1:]
command = Path(sys.argv[0]).name
role = args[3] if command == "uv" else command
if role == "inference":
    role += "-" + args[args.index("--server.port") + 1]
captures = Path(os.environ["CAPTURES"])
(captures / role).write_text(json.dumps({{
    "args": args,
    "procid": os.environ["SLURM_PROCID"],
    "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "uv_no_sync": os.environ.get("UV_NO_SYNC"),
}}))
if role == "torchrun":
    deadline = time.monotonic() + 5
    serving = ("vllm-router", "inference-8100", "inference-8101")
    while not all((captures / peer).is_file() for peer in serving):
        if time.monotonic() >= deadline:
            raise SystemExit("Serving peers did not start")
        time.sleep(0.05)
if role in ("vllm-router", "inference-8100", "inference-8101"):
    while not Path(os.environ["RUN_DONE_FILE"]).is_file():
        time.sleep(0.05)
"""
    role_commands = dict.fromkeys(("uv", "python", "vllm-router"), record_role)
    for command_dir, stubs in ((slurm_bin, commands), (env_bin, role_commands)):
        for name, source in stubs.items():
            path = command_dir / name
            path.write_text(source)
            path.chmod(0o755)

    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    monkeypatch.delenv("PROXIMAX_SLURM_CHAT_ROOT", raising=False)
    selectors = list("01234567")
    if mask == "uuid":
        selectors = [f"GPU-00000000-0000-0000-0000-{i:012d}" for i in range(8)]
    elif mask == "reordered":
        selectors = list("70162345")
    monkeypatch.delenv("SERVING_GPUS", raising=False)
    env = {
        **os.environ,
        "PATH": f"{slurm_bin}{os.pathsep}{os.environ['PATH']}",
        "CAPTURES": str(captures),
        "SLURM_JOB_ID": "100",
        "SLURM_JOB_NODELIST": "serve-a,train-b",
    }
    if mask != "unset":
        env["SERVING_GPUS"] = ",".join(selectors)
    if prepared_chat:
        env["PROXIMAX_SLURM_CHAT_ROOT"] = str(chat_root)
    subprocess.run(["bash", str(script)], env=env, check=True, timeout=15)

    records = {path.name: json.loads(path.read_text()) for path in captures.iterdir()}
    assert set(records) == {
        "vllm-router",
        "inference-8100",
        "inference-8101",
        "torchrun",
        "python" if prepared_chat else "orchestrator",
    }
    trainer = records["torchrun"]
    assert trainer["procid"] == "1"
    assert "--rdzv-endpoint=train-b:29500" in trainer["args"]
    assert "--nproc-per-node=8" in trainer["args"]
    router = records["vllm-router"]
    assert router["procid"] == "0"
    assert router["args"][-2:] == ["http://serve-a:8100", "http://serve-a:8101"]
    for rank, port in enumerate((8100, 8101)):
        worker = records[f"inference-{port}"]
        assert worker["procid"] == "0"
        assert worker["gpus"] == ",".join(selectors[rank * 4 : (rank + 1) * 4])
        assert worker["args"][-6:] == [
            "--parallel.dp",
            "1",
            "--data-parallel-size-local",
            "1",
            "--api-server-count",
            "1",
        ]

    orchestrator = records["python" if prepared_chat else "orchestrator"]
    assert orchestrator["procid"] == "1"
    args = orchestrator["args"]
    if prepared_chat:
        python = str(env_bin / "python")
        assert args[:13] == [
            "-B",
            str(project / "scripts/check_certificate_trust.py"),
            "--",
            python,
            "-B",
            str(project / "internal/chat_runtime/prepare.py"),
            "launch",
            "--root",
            str(chat_root),
            "--",
            python,
            "-m",
            "prime_rl.entrypoints.orchestrator",
        ]
    else:
        assert args[:4] == ["run", "--project", str(project), "orchestrator"]
    orch = cli(OrchestratorConfig, args=args[args.index("@") :])
    assert orch.model.client.base_url == ["http://serve-a:8000/v1"]
    assert orch.model.client.admin_base_url == ["http://serve-a:8100/v1", "http://serve-a:8101/v1"]
    assert orch.weight_broadcast.type == "nccl"
    assert (orch.weight_broadcast.host, orch.weight_broadcast.port, orch.weight_broadcast.inference_world_size) == (
        "train-b",
        29501,
        8,
    )
    assert all(record["uv_no_sync"] == "1" for record in records.values())
