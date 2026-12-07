"""Geometry, asset bindings and scientific identity for offline layout and checkpoint tools."""

from pathlib import Path

from prime_rl.entrypoints.elastic_planner import PlanError, trainer_island_gpus

from .planner import EMA_PARALLEL_LEAVES, EMA_PLACEMENT_LEAVES

EXECUTION_LEAVES = tuple(
    tuple(path.split("."))
    for path in (
        "elastic_execution",
        "dry_run",
        "execution_time_limit_seconds",
        "output_dir",
        "ckpt.resume_step",
        "ckpt.output_dir",
        "trainer.ckpt.resume_step",
        "trainer.ckpt.output_dir",
        "orchestrator.ckpt.resume_step",
        "value_function.ckpt.resume_step",
        "orchestrator.value_function.ckpt.resume_step",
        "trainer.output_dir",
        "orchestrator.output_dir",
        "inference.output_dir",
        "value_function.output_dir",
        "orchestrator.value_function.output_dir",
        "trainer.model.dp_replicate",
        "deployment.type",
        "deployment.gpus_per_node",
        "deployment.num_train_gpus",
        "deployment.num_infer_gpus",
        "deployment.num_train_nodes",
        "deployment.num_infer_nodes",
        "deployment.num_infer_replicas",
        "deployment.nodes_per_fsdp_group",
        "deployment.orchestrator_on_inference",
        "deployment.num_value_train_gpus",
        "deployment.num_value_eval_gpus",
        "deployment.num_value_train_nodes",
        "deployment.num_value_eval_nodes",
        "orchestrator.num_train_workers",
        "inference.parallel.dp",
        "inference.deployment.type",
        "inference.deployment.num_nodes",
        "inference.deployment.gpus_per_node",
        "inference.api_server_count",
        "inference.data_parallel_size_local",
        "inference.data_parallel_rpc_port",
        "inference.server.host",
        "inference.server.port",
        "orchestrator.model.client.base_url.*",
        "orchestrator.model.client.admin_base_url.*",
        "orchestrator.model.client.dp_rank_count",
        "value_function.transport.host",
        "value_function.transport.bind_host",
        "value_function.weight_broadcast.host",
        "value_function.evaluator.base_url.*",
        "orchestrator.value_function.transport.host",
        "orchestrator.value_function.transport.bind_host",
        "orchestrator.value_function.weight_broadcast.host",
        "orchestrator.value_function.evaluator.base_url.*",
    )
)


SERVED_LOAD_FORMATS = frozenset({"auto", "hf", "safetensors", "fastsafetensors", "instanttensor"})
_SAFETENSORS_ONLY_LOAD_FORMATS = frozenset({"safetensors", "fastsafetensors", "instanttensor"})


def execution_leaves(data):
    if any(field in (data.get(owner) or {}) for owner, field in EMA_PLACEMENT_LEAVES):
        parallel = EMA_PARALLEL_LEAVES if "ema_parallel" in (data.get("trainer") or {}) else ()
        return EXECUTION_LEAVES + EMA_PLACEMENT_LEAVES + parallel
    return EXECUTION_LEAVES


class ProfileError(ValueError):
    pass


def require_served_policy_equivalence(model, *, starts_from_base):
    """Refuse trained-policy settings the serving publication cannot reproduce.

    Shared by native admission and ordinary import. ``model`` is the encoded
    policy trainer model config; ``starts_from_base`` is whether the first served
    artifact is the pinned base rather than a restored checkpoint.
    """
    lora, debug = model.get("lora"), model.get("debug") or {}
    if (lora or {}).get("modules_to_save"):
        # FileSystemWeightBroadcast publishes Runs.get_state_dict_for_run, which
        # iterates registered adapter modules, never other trainable parameters.
        raise ProfileError(
            "LoRA modules_to_save trains base modules the adapter-only serving publication does not export"
        )
    if debug.get("random_init") and (lora is not None or starts_from_base):
        # LoRA serves the pinned base under every adapter; full policy serves it
        # until the first update. A random trainer base is neither.
        raise ProfileError("debug.random_init trains from a random base, but serving starts from the pinned base")
    if debug.get("force_balanced_routing"):
        raise ProfileError(
            "debug.force_balanced_routing routes by packed token position while serving uses the model router"
        )
    if debug.get("num_layers") is not None:
        raise ProfileError("A truncated debug trainer model cannot match the complete served policy")


def policy_transport(data, intent=None, serving_dtype=None):
    """Resolve the policy publication transport without touching the protected request.

    Every role config keeps the filesystem exporter (startup, durable snapshots, recovery).
    "nccl" means stable live publications additionally use the elastic transfer channel.
    An unset transport goes live only with native authorship provenance (mesh_intent); an
    authored shared or per-role filesystem choice, and any launch without that provenance,
    stays on file. An explicit shared NCCL request that cannot go live is refused.
    """
    from prime_rl.utils.elastic_execution.transfer import SERVING_DTYPES

    shared = data.get("weight_broadcast") or {}
    roles = [data[owner]["weight_broadcast"] for owner in ("trainer", "orchestrator", "inference")]
    types = {role["type"] for role in roles}
    unauthored = (
        isinstance(intent, dict)
        and intent.get("provenance") == "native_fields_set"
        and intent.get("weight_transfer") == {"authored": False}
    )
    if types == {"nccl"} and shared.get("type") == "nccl":
        requested = "nccl"
    elif types == {"filesystem"} and shared.get("type") in (None, "filesystem"):
        requested = "default" if not shared and unauthored else "filesystem"
    else:
        raise ProfileError(
            "Enabled policy weight_broadcast must be filesystem on every role, or the shared "
            "weight_broadcast.type='nccl' on all of them; no silent transport switch"
        )
    model = data["trainer"]["model"]
    blockers = []
    if (
        model.get("lora") is not None
        or (data["orchestrator"].get("model") or {}).get("lora") is not None
        or data["inference"].get("enable_lora")
    ):
        blockers.append("LoRA adapters publish through the filesystem exporter")
    if model.get("fp8") or any(owner.get("quantize_in_weight_transfer") for owner in (shared, *roles)):
        blockers.append("quantized (fp8 or quantize_in_weight_transfer) weights are not transferred live")
    if serving_dtype is not None and serving_dtype not in SERVING_DTYPES:
        blockers.append(f"serving dtype {serving_dtype!r} is not one of {list(SERVING_DTYPES)}")
    if requested == "nccl" and blockers:
        raise ProfileError(f"Explicit weight_broadcast.type='nccl' cannot run as elastic live transfer: {blockers[0]}")
    live = requested != "filesystem" and not blockers
    if requested == "filesystem":
        reason = "authored filesystem transport, or a launch without transport authorship provenance"
    elif blockers:
        reason = blockers[0]
    else:
        reason = "explicit shared NCCL" if requested == "nccl" else "default for an eligible full-weight policy"
    return {
        "schema_version": 1,
        "requested": requested,
        "transport": "nccl" if live else "filesystem",
        "durable": "filesystem",
        "reason": reason,
        "dtype": serving_dtype if live else None,
        "port": shared.get("port") if live and requested == "nccl" else None,
    }


def orchestrator_tokenizers(orch):
    """Local token-ID consumers only. A frozen model's name is its remote API route."""
    if learner := orch.get("learner_tokenizer_name"):
        yield ("learner_tokenizer_name",), orch, learner
    algorithms = [
        (("train", "env", index, "algo"), env.get("algo"))
        for index, env in enumerate((orch.get("train") or {}).get("env", []))
    ]
    # The dispatcher opens only effective per-environment teachers. Retain the
    # shared alias on export when an environment actually inherited that config.
    shared = orch.get("algo")
    if shared and any(algo == shared for _, algo in algorithms):
        algorithms.insert(0, (("algo",), shared))
    for prefix, algo in algorithms:
        if not isinstance(algo, dict):
            continue
        if algo.get("type") == "opd":
            path, frozen = ("teacher",), algo.get("teacher")
        elif algo.get("type") == "sft":
            path, frozen = ("sampling", "source"), (algo.get("sampling") or {}).get("source")
        else:
            continue
        if isinstance(frozen, dict):
            yield (*prefix, *path, "tokenizer_name"), frozen, frozen.get("tokenizer_name") or frozen["name"]


def asset_bindings(data, site):
    """Only native typed model/tokenizer/template leaves, never task args."""
    from prime_rl.utils.elastic_execution.storage import sha256_file

    result = []
    owners = [((), data)] + [
        ((name,), data.get(name) or {}) for name in ("trainer", "orchestrator", "inference", "value_function")
    ]
    value = (data.get("orchestrator") or {}).get("value_function")
    if value:
        owners.append((("orchestrator", "value_function"), value))
    for prefix, owner in owners:
        tokenizers = [(("tokenizer_name",), owner["tokenizer_name"])] if owner.get("tokenizer_name") else []
        if prefix == ("orchestrator",):
            tokenizers.extend((path, name) for path, _, name in orchestrator_tokenizers(owner))
        for path, name in tokenizers:
            mapped = site.get("model_paths", {}).get(name)
            digest = site.get("model_identities", {}).get(name)
            if not isinstance(mapped, str) or not Path(mapped).is_absolute() or not digest:
                raise ProfileError(f"Unbound native tokenizer at {'.'.join(map(str, (*prefix, *path)))}")
            result.append(
                {
                    "config_path": [*prefix, *path],
                    "kind": "tokenizer",
                    "configured": name,
                    "mapped": mapped,
                    "content_identity": digest,
                    **({"ref": site["model_artifacts"][name]} if name in site.get("model_artifacts", {}) else {}),
                }
            )
        for key in ("model", "tokenizer"):
            config = owner.get(key)
            if not isinstance(config, dict):
                continue
            name = config.get("name")
            if name:
                mapped = site.get("model_paths", {}).get(name)
                digest = site.get("model_identities", {}).get(name)
                if not isinstance(mapped, str) or not Path(mapped).is_absolute() or not digest:
                    raise ProfileError(
                        f"Unbound native model/tokenizer asset at {'.'.join((*prefix, key, 'name'))}: {name}"
                    )
                result.append(
                    {
                        "config_path": [*prefix, key, "name"],
                        "kind": key,
                        "configured": name,
                        "mapped": mapped,
                        "content_identity": digest,
                        **({"ref": site["model_artifacts"][name]} if name in site.get("model_artifacts", {}) else {}),
                    }
                )
            template = config.get("chat_template")
            if (
                not isinstance(template, str)
                or not template
                or "{{" in template
                or "{%" in template
                or "\n" in template
            ):
                continue
            explicit_file = (
                template in site.get("asset_paths", {})
                or template.startswith(("/", "./", "../", "~/"))
                or Path(template).suffix.lower() in {".jinja", ".jinja2", ".j2", ".tmpl", ".txt"}
            )
            if not explicit_file:
                continue  # A literal inline template remains a scientific value.
            mapped = site.get("asset_paths", {}).get(template)
            digest = site.get("asset_identities", {}).get(template)
            path = None if not isinstance(mapped, str) else Path(mapped)
            if (
                path is None
                or not path.is_absolute()
                or path.is_symlink()
                or not path.is_file()
                or not isinstance(digest, str)
                or sha256_file(path) != digest
            ):
                raise ProfileError(
                    f"Unbound or unverified chat-template file at {'.'.join((*prefix, key, 'chat_template'))}"
                )
            result.append(
                {
                    "config_path": [*prefix, key, "chat_template"],
                    "kind": "file",
                    "configured": template,
                    "mapped": mapped,
                    "content_identity": digest,
                    **(
                        {"ref": site["asset_artifacts"][template]}
                        if template in site.get("asset_artifacts", {})
                        else {}
                    ),
                }
            )
    return result


def _positive(value, field):
    if type(value) is not int or value < 1:
        raise ProfileError(f"{field} must be a positive integer")
    return value


def resolve_renderer(config):
    """Resolve ordinary AUTO against the original ID before physical relocation."""
    from types import SimpleNamespace

    orch = config.orchestrator
    renderer = getattr(orch, "renderer", None)
    if renderer is None or renderer.name != "auto":
        return
    from renderers.base import MODEL_RENDERER_MAP, _resolve_auto_config

    name = orch.tokenizer.name or orch.model.name
    if name not in MODEL_RENDERER_MAP:
        raise ProfileError("Native AUTO renderer has no exact original tokenizer/model mapping")
    orch.renderer = _resolve_auto_config(SimpleNamespace(name_or_path=name), renderer)


def trainer_geometry(data, counts):
    """The invariant shard/CP/EP island, using already normally resolved EP."""
    model = data["trainer"]["model"]
    replication = _positive(model["dp_replicate"], "trainer replication")
    cp, ep = _positive(model["cp"], "policy CP"), _positive(model["ep"], "resolved policy EP")
    try:
        island = trainer_island_gpus(counts["trainer_gpus"], replication, cp, ep)
    except PlanError as error:
        raise ProfileError(str(error)) from error
    return {
        "island_gpus": island,
        "dp_shard": island // cp,
        "cp": cp,
        "ep": ep,
        "cp_style": model["cp_style"],
        "ep_comm_backend": model["ep_comm_backend"],
    }


def mesh_intent(config):
    """Capture native author intent before a resolved dump turns defaults explicit."""
    model, deployment = config.trainer.model, getattr(config, "deployment", None)
    model_fields = getattr(model, "model_fields_set", None)
    deployment_fields = getattr(deployment, "model_fields_set", None)
    known = isinstance(model_fields, (set, frozenset)) and isinstance(deployment_fields, (set, frozenset))
    fields = {}
    for name, owner, authored in (
        ("dp_replicate", model, model_fields),
        ("ep", model, model_fields),
        ("nodes_per_fsdp_group", deployment, deployment_fields),
    ):
        fields[name] = {"authored": name in authored if known else None, "value": getattr(owner, name, None)}
    intent = {"schema_version": 1, "provenance": "native_fields_set" if known else "unknown", "fields": fields}
    # Execution-only: present exactly when no role authored a policy weight transport. A resolved
    # dump makes the default explicit, so a reparsed or legacy request never carries it (file-only).
    owners = (config, config.trainer, getattr(config, "orchestrator", None), getattr(config, "inference", None))
    authored = [getattr(owner, "model_fields_set", None) for owner in owners]
    if (
        known
        and all(isinstance(names, (set, frozenset)) for names in authored)
        and not any("weight_broadcast" in names for names in authored)
    ):
        intent["weight_transfer"] = {"authored": False}
    return intent
