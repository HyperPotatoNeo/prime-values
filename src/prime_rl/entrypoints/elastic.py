"""Preview an elastic RL request or submit it through an installed operator adapter."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

from prime_rl.entrypoints.elastic_planner import PlanError, plan_layouts, trainer_island_gpus

if TYPE_CHECKING:
    from prime_rl.configs.rl import RLConfig


@dataclass(frozen=True)
class ElasticRequest:
    """The validated native request and its capacity plan. The provider owns admission."""

    config: RLConfig
    plan: dict
    operation_id: str | None


class ElasticProvider(Protocol):
    def submit(self, request: ElasticRequest) -> str:
        """Return a receipt ID after accepting the request. Repeated operation IDs must be idempotent."""
        ...


class LaunchResult(TypedDict, total=False):
    schema_version: int
    status: Literal["UNVERIFIED_PREVIEW", "PROVIDER_REQUIRED", "SUBMITTED"]
    submitted: bool
    plan: dict
    receipt: str
    reason: str
    operation_id: str


def operation_key(value: str) -> str:
    if len(value) > 253 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", value):
        raise ValueError(
            "An operation ID must be 1–253 lowercase letters, digits, dots or dashes, with alphanumeric ends"
        )
    return value


def preview(config: RLConfig) -> dict:
    """Calculate GPU counts from the resolved request without contacting a scheduler."""
    deployment = config.deployment
    node = deployment.gpus_per_node
    if node < 1 or config.inference is None:
        raise PlanError("Planning requires a positive node size and a policy inference configuration")
    if config.inference.deployment.type == "disaggregated":
        raise PlanError("Disaggregated serving requires a planner for its individual roles")
    tp = config.inference.parallel.tp
    extra = config.inference.vllm_extra
    if any(key in extra for key in ("tensor_parallel_size", "data_parallel_size", "data_parallel_size_local")):
        raise PlanError("Specify the serving mesh with inference.parallel so the planner and worker use the same sizes")
    if config.inference.enable_expert_parallel or extra.get("enable_expert_parallel"):
        raise PlanError("Expert-parallel inference requires a planner that honors cross-unit expert groups")
    for key in ("pipeline_parallel_size", "prefill_context_parallel_size"):
        if key in extra and (type(extra[key]) is not int or extra[key] != 1):
            raise PlanError("The layout planner models tensor-parallel serving units")
    decode_cp = extra.get("decode_context_parallel_size", 1)
    if type(decode_cp) is not int or decode_cp < 1 or tp % decode_cp:
        raise PlanError("Decode context parallelism must divide the serving tensor-parallel size")
    single = deployment.type == "single_node"
    if single:
        trainer, serving = deployment.num_train_gpus, deployment.num_infer_gpus
        value_train, value_eval, ema = (
            deployment.num_value_train_gpus,
            deployment.num_value_eval_gpus,
            deployment.num_ema_gpus,
        )
    else:
        trainer, serving = deployment.num_train_nodes * node, deployment.total_infer_nodes * node
        value_train, value_eval, ema = (
            deployment.num_value_train_nodes * node,
            deployment.num_value_eval_nodes * node,
            deployment.num_ema_nodes * node,
        )
    model = config.trainer.model
    replicas = model.dp_replicate
    island = trainer_island_gpus(trainer, replicas, model.cp, model.ep)
    if ema:
        scorer = config.trainer.ema_model_config()
        trainer_island_gpus(ema, scorer.dp_replicate, scorer.cp, scorer.ep)
    if tp <= 0 or serving <= 0 or serving % tp:
        raise PlanError("Inference GPUs must divide into whole tensor-parallel groups")
    retained = []
    if value_train:
        retained.append({"role": "value_trainer", "gpus": value_train, "count": 1})
    if value_eval:
        width = 1 if single else node
        retained.append({"role": "value_evaluator", "gpus": width, "count": value_eval // width})
    if ema:
        retained.append({"role": "ema", "gpus": ema, "count": 1})
    total = trainer + serving + value_train + value_eval + ema
    if single:
        if total > node:
            raise PlanError("The requested roles do not fit on one node")
        roles = {"trainer": trainer, "inference": serving}
        roles.update({r["role"]: r["count"] * r["gpus"] for r in retained})
        rung = {
            "node_count": 1,
            "nodes": [roles],
            "trainer": {"world_gpus": trainer, "island_gpus": island, "replication": replicas},
            "inference": {"gpus": serving, "unit_gpus": tp, "units": serving // tp},
            "retained": retained,
        }
        return {"node_gpus": node, "max_nodes": 1, "colocation_validated": False, "core": rung, "ladder": [rung]}
    return plan_layouts(
        {
            "node_gpus": node,
            "max_nodes": total // node,
            "trainer_gpus": trainer,
            "trainer_island_gpus": island,
            "inference_gpus": serving,
            "inference_unit_gpus": tp,
            "retained_units": retained,
        }
    )


def launch(
    config: RLConfig, *, provider: ElasticProvider | None = None, operation_id: str | None = None
) -> LaunchResult:
    """Print a machine-readable result. Dry runs never load a provider."""
    if not config.elastic_execution:
        raise ValueError("Elastic launch requires elastic_execution")
    key = operation_id if operation_id is not None else os.environ.get("PRIME_RL_ELASTIC_OPERATION_ID")
    if key is not None:
        key = operation_key(key)
    layout = preview(config)
    result: LaunchResult = {"schema_version": 1, "submitted": False}
    if key is not None:
        result["operation_id"] = key
    if config.dry_run:
        result.update(status="UNVERIFIED_PREVIEW", plan=layout)
    else:
        if provider is None and (name := os.environ.get("PRIME_RL_ELASTIC_PROVIDER")):
            registrations = tuple(entry_points(group="prime_rl.elastic_providers", name=name))
            if len(registrations) != 1:
                raise ValueError(f"Expected one installed prime_rl.elastic_providers entry point named {name!r}")
            provider = registrations[0].load()()
        if provider is None:
            result.update(status="PROVIDER_REQUIRED", reason="Set PRIME_RL_ELASTIC_PROVIDER to an installed provider")
        else:
            from prime_rl.orchestrator.grading import require_grading_models

            require_grading_models(config.orchestrator)
            receipt = provider.submit(ElasticRequest(config, layout, key))
            if not isinstance(receipt, str) or not receipt.strip():
                raise ValueError("The provider returned an invalid submission receipt")
            result.update(status="SUBMITTED", submitted=True, receipt=receipt)
    print(json.dumps(result, sort_keys=True))
    return result


def result_exit_code(result: LaunchResult) -> int:
    return 0 if result["status"] in ("UNVERIFIED_PREVIEW", "SUBMITTED") else 2


def main():
    from prime_rl.configs.rl import RLConfig
    from prime_rl.utils.config import cli

    config = cli(RLConfig)
    return result_exit_code(launch(config))


if __name__ == "__main__":
    raise SystemExit(main())
