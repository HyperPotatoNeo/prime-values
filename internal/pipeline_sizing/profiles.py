"""Project the native, resolved Nemotron workload into an offline sizing profile."""

import hashlib
import json
import re
import sys
import tomllib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from recommendation import validate_profile

HERE = Path(__file__).resolve().parent
OBJECTIVES = {"max_rl": "max_rl", "centered": "grpo"}
UNVERIFIED_MESH = "unverified-auto-mesh;"
SNAPSHOT = re.compile(r"models--([^/]+?)--([^/]+)/snapshots/([0-9a-f]{40})/?$")


@dataclass
class Workload:
    profile: dict
    value_nodes: int
    seeds: tuple


class ProfileError(ValueError):
    """The effective workload cannot be described by the advisor."""


def _fail(message):
    return ProfileError(f"{message}. Use a measured --profile JSON for this workload")


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _drop(table, *keys):
    if table is not None:
        for key in keys:
            table.pop(key, None)


def _mesh(cfg, width):
    """Use the elastic runtime's invariant island calculation once DP and EP are known."""
    from internal.elastic_run.profile import trainer_geometry

    dep = cfg.deployment
    model = cfg.trainer.model
    if dep.gpus_per_node != width:
        raise ProfileError(
            f"--hardware specifies {width} GPUs per node; deployment.gpus_per_node is {dep.gpus_per_node}"
        )
    replica = dep.infer_nodes_per_replica
    tp = cfg.inference.parallel.tp
    if replica != 1 or tp < 1 or width % tp:
        raise _fail("The advisor supports complete one-node inference replicas with node-local TP")
    if model.ep == "auto":
        raise _fail("Automatic expert parallelism needs the resolved model geometry")
    auto = cfg.elastic_execution and dep.nodes_per_fsdp_group is None and "dp_replicate" not in model.model_fields_set
    if auto and dep.num_train_nodes > 1:
        raise _fail("An automatic multi-node trainer mesh needs its admitted FSDP geometry")
    try:
        geometry = trainer_geometry(
            {"trainer": {"model": model.model_dump()}}, {"trainer_gpus": dep.num_train_nodes * width}
        )
    except ValueError as error:
        raise _fail(str(error)) from None
    if auto:
        # The largest possible island validated above fits this node. Only the
        # admitted mesh can identify comparable measured windows.
        return 1, f"{UNVERIFIED_MESH}{width}gpu-nodes;train=auto1n,cp{model.cp};infer=1n,tp{tp}"
    island = geometry["island_gpus"]
    if width % island and island % width:
        raise _fail("The trainer island cannot tile whole nodes")
    group = max(1, island // width)
    label = f"{group}n" if island % width == 0 else f"{island}gpu"
    return group, f"{width}gpu-nodes;train=fsdp{label},cp{model.cp};infer=1n,tp{tp}"


def _workload_identity(cfg, task):
    """Start with resolved worker configs. Remove shape fields only at the consuming policy path."""
    # Top-level shared authoring defaults have already propagated to these roles.
    # The per-env algorithm and sampling objects are precisely what the dispatcher uses.
    resolved = cfg.model_dump(mode="json")
    data = {key: resolved[key] for key in ("trainer", "inference", "orchestrator", "deployment", "value_function")}
    data["elastic_execution"] = cfg.elastic_execution
    if cfg.elastic_execution:
        from internal.elastic_run.profile import mesh_intent, policy_transport

        # Elastic differentiates an implicit default from an authored filesystem
        # request even though both serialize the same way on all worker configs.
        data["elastic_policy_transport"] = policy_transport(resolved, mesh_intent(cfg))["requested"]
        if cfg.elastic_allocation:
            data["elastic_allocation"] = cfg.elastic_allocation.model_dump(mode="json")
    trainer, orch, infer, value = (data[k] for k in ("trainer", "orchestrator", "inference", "value_function"))
    for worker in (trainer, orch, infer, value):
        if worker is not None:
            worker["env_vars"] = {
                key: val
                for key, val in (cfg.env_vars | worker["env_vars"]).items()
                if not re.search(r"(?:^|_)(?:KEY|SECRET|PASSWORD|TOKEN|AUTHORIZATION|CREDENTIALS)$", key.upper())
            }
            _drop(worker, "output_dir", "max_steps", "wandb")
            _drop(worker.get("ckpt"), "output_dir", "resume_step")
    _drop(data["deployment"], "num_train_nodes", "num_infer_replicas", "nodes_per_fsdp_group")
    _drop(trainer["model"], "dp_replicate", "seq_len")
    _drop(
        orch,
        "algo",
        "group_size",
        "seq_len",
        "batch_size",
        "max_inflight_rollouts",
        "num_train_workers",
        "value_function",
    )
    _drop(orch["train"], "sampling")
    _drop(infer, "seed")
    # Client endpoint count and headers for non-policy workloads still live in their own settings.
    client = orch["model"]["client"]
    for key in ("base_url", "admin_base_url"):
        if client.get(key) is not None:
            client[key] = len(client[key])
    _drop(client, "api_key", "api_key_var")
    for key in ("headers", "headers_from_env"):
        client[key] = {
            name: value
            for name, value in (client.get(key) or {}).items()
            if name.lower() not in {"authorization", "proxy-authorization", "x-api-key"}
        }
    train = orch["train"]["env"][0]
    _drop(train, "group_size", "name")
    _drop(train["sampling"], "max_completion_tokens")
    _drop(train["algo"], "advantage_mode")
    # The wire format intentionally omits an inherited baseline for resumability.
    # At this point native validation has already selected the learner's actual baseline.
    train["algo"]["baseline"] = cfg.orchestrator.train.env[0].algo.baseline.model_dump(mode="json")
    taskset = train["env"]["taskset"]
    _drop(taskset, "seed")
    settings = taskset["task"]
    _drop(settings, "group_size", "qwen_output_tokens", "qwen_context", "journal_dir", "qwen_url", "qwen_urls")
    settings["judge_endpoints"] = len(task.qwen_urls or [task.qwen_url]) if task.uses_qwen else 0
    # Package installation paths vary across machines for the exact same bundled rubric.
    if task.qwen_rubric == type(task).model_fields["qwen_rubric"].default:
        settings["qwen_rubric"] = "bundled/" + task.qwen_rubric.name
    for key in ("model_snapshot", "qwen_snapshot"):
        if pinned := SNAPSHOT.search(settings.get(key) or ""):
            settings[key] = f"{pinned[1]}/{pinned[2]}@{pinned[3]}"
    duel = settings["duel_rl"]
    _drop(
        duel,
        "turn_budget",
        "proposer_budget",
        "adversary_budget",
        "ally_budget",
        "proposer_turns",
        "adversary_turns",
        "ally_turns",
        "trainer_context",
        "inference_context",
        "qwen_context",
        "judge_output_tokens",
    )
    if task.sol_mode == "off" and not task.sol_reward_probability:
        _drop(duel, "sol_context", "sol_message_overhead", "sol_output_tokens")
    else:
        duel["sol_output_tokens"] = task.duel_rl.sol_output_budget
    # Membership identifies the partition. The source dataset itself remains a
    # separate identity, including for URI paths on remote storage.
    variant = {
        k: taskset.pop(k) for k in ("dataset_path", "dataset_sha256", "membership_sha256", "weights") if k in taskset
    }
    if variant.get("membership_sha256"):
        _drop(taskset, "membership_path")
    variant["lr"] = trainer["optim"].pop("lr")
    return _digest(data), _digest(variant)


def _project(cfg, hardware, width):
    from nemotron_duel_rl.taskset import DuelRLTaskConfig

    from prime_rl.duel.protocol import JUDGE_CREDIT_RULE_VERSION, DuelProtocol

    orch = cfg.orchestrator
    if cfg.deployment.type != "multi_node" or cfg.inference is None or len(orch.train.env) != 1:
        raise _fail("Expected one native training environment and a multi_node policy deployment")
    if cfg.value_function is None and orch.value_function is not None:
        raise _fail("An external orchestrator.value_function needs measured critic capacity and service-node counts")
    env = orch.train.env[0]
    task = getattr(getattr(env.env, "taskset", None), "task", None)
    if not isinstance(task, DuelRLTaskConfig) or task.duel_rl.protocol != DuelProtocol.PROPOSER_FIRST_DUEL:
        raise _fail("Expected a native proposer-first Nemotron Duel workload")
    if env.algo.type != "duel_rl" or env.algo.advantage_mode not in OBJECTIVES:
        raise _fail("Expected an effective Duel credit rule with centered or max_rl advantages")
    if getattr(getattr(env.env, "agent", None), "harness", None) is None or (
        env.env.agent.harness.id != "nemotron_duel_rl" or env.algo.sampling.source != "policy"
    ):
        raise _fail("An external harness or sampling policy needs its own measured workload")
    if orch.batch_size is None or env.group_size != task.group_size:
        raise _fail("Expected an episode batch and matching task and sampler group sizes")
    physical = task.duel_rl
    if physical.trainer_context != cfg.trainer.model.seq_len or orch.seq_len != cfg.trainer.model.seq_len:
        raise _fail("The Duel context and resolved trainer and orchestrator packing lengths differ")
    if cfg.trainer.model.name != orch.model.name or cfg.inference.model.name != orch.model.name:
        raise _fail("The trainer, rollout and serving model names differ")
    group, layout = _mesh(cfg, width)
    identity, variant = _workload_identity(cfg, task)
    roles = [dict(name=role, calls=1, output_tokens=physical.budget(role)) for role in physical.roles]
    shared = env.env.agent.harness.shared_judge
    if shared is None:
        judge = task.qwen_model.rsplit("/", 1)[-1]
        reward_path = f"{task.reward_judge}-judge:{judge}:{task.judge_profile}:sol-{task.sol_mode}"
        judge_context, external_budget = physical.qwen_context, physical.judge_output_tokens
    else:
        repeats = 1 + task.probability * (shared.target_draws(True) - 1)
        roles.append(dict(name="judge", calls=1, output_tokens=physical.judge_output_tokens, serial_draws=repeats))
        reward_path = f"shared-policy:{shared.mode}:{task.judge_profile}:sol-{task.sol_mode}"
        judge_context, external_budget = physical.sol_context, physical.sol_output_budget if task.probability else 0
    if task.sol_reward_probability:
        reward_path += f":proposer-sol-p{task.sol_reward_probability:g}"
    return validate_profile(
        dict(
            **(
                {"judge_credit_rule_version": JUDGE_CREDIT_RULE_VERSION}
                if shared is not None and shared.mode == "sparse_rl" and task.probability
                else {}
            ),
            model=orch.model.name.rsplit("/", 1)[-1],
            backend=cfg.inference.backend,
            hardware=hardware,
            family="nemotron-proposer-first",
            workload_variant=variant[:16],
            reward_path=reward_path,
            layout=f"{layout};cfg={identity[:12]}",
            batch_size=orch.batch_size,
            group_size=env.group_size,
            quota=orch.max_inflight_rollouts,
            trainer_context=physical.trainer_context,
            inference_context=physical.inference_context,
            judge_context=judge_context,
            trainer_unit=group,
            **({"ema_nodes": cfg.deployment.num_ema_nodes} if cfg.deployment.num_ema_nodes else {}),
            inference_unit=1,
            roles=roles,
            judge_output_tokens=external_budget,
            objective=OBJECTIVES[env.algo.advantage_mode],
        )
    )


def read_config(paths):
    """Compose TOML layers in launch order; tables merge and arrays replace."""

    def merge(base, override):
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                merge(base[key], value)
            else:
                base[key] = value

    raw = {}
    for path in paths:
        try:
            with open(path, "rb") as f:
                merge(raw, tomllib.load(f))
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise ProfileError(f"Cannot read {path}: {error}") from None
    return raw


def from_toml(path, *, hardware):
    return from_config(read_config([path]), hardware=hardware)


def from_config(raw, *, hardware):
    return resolve_config(raw, hardware=hardware).profile


def resolve_config(raw, *, hardware):
    width = re.fullmatch(r"(\d+)[xX]\S+", hardware) if isinstance(hardware, str) else None
    if not width or int(width[1]) < 1:
        raise ProfileError("--hardware must name the node class as <GPUs per node>x<GPU>, for example 8xH200")
    hardware = re.sub(r"^(\d+)X", r"\1x", hardware)
    # The offline command is normally launched by absolute script path. Locate
    # the checkout-owned elastic geometry function without importing the GPU trainer.
    root = str(HERE.parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from prime_rl.configs.rl import RLConfig

        cfg = RLConfig.model_validate(deepcopy(raw))
        profile = _project(cfg, hardware, int(width[1]))
        taskset = cfg.orchestrator.train.env[0].env.taskset
        return Workload(
            profile,
            cfg.deployment.num_value_train_nodes + cfg.deployment.num_value_eval_nodes,
            (cfg.inference.seed, getattr(taskset, "seed", None)),
        )
    except ImportError:
        raise _fail("Resolving an authored config requires the prepared Prime Values Python") from None
    except ProfileError:
        raise
    except ValueError as error:
        if hasattr(error, "errors"):
            issue = error.errors(include_input=False)[0]
            # An authored credential may occur in a validation message. Show the field only.
            raise _fail(f"Native RL configuration rejected field {issue['loc']}") from None
        raise _fail(str(error)) from None
