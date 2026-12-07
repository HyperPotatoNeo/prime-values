"""Resolve configuration only. Never launches training or allocates resources."""

import argparse
import json
from pathlib import Path

from .dataset import SHA256
from .judges import SOL_DEFAULT_EFFORT, SOL_EFFORTS, strong_judge_model
from .qwen_verdict import DEFAULT_CONTEXT
from .rubrics import JudgeProfile, fresh_profile


def add_judge_arguments(parser):
    parser.add_argument(
        "--sol-reasoning-effort", choices=SOL_EFFORTS, help=f"Sol grading effort (default: {SOL_DEFAULT_EFFORT})"
    )
    parser.add_argument(
        "--qwen-context", type=int, default=DEFAULT_CONTEXT, help="Serving context of the frozen Qwen judge"
    )
    parser.add_argument(
        "--judge-profile",
        choices=list(JudgeProfile),
        type=JudgeProfile,
        help=(
            "Nemotron grading rubric and judge input layout. Default: proof_review, except legacy for "
            "proposer_adversary_duel. proof_validity_v2 reproduces the preceding layout without "
            "debate turn dividers; legacy reproduces the original rubric"
        ),
    )


def reward_route_fields(probability, *, sol_mode=None, sol_model=None):
    """Settings for an explicitly authored per-rollout reward route."""
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise ValueError("sol_reward_probability must lie between 0 and 1")
    if probability:
        expected = "sync" if probability == 1 else "batch_only"
        if sol_mode is not None and sol_mode != expected:
            raise ValueError(f"sol_reward_probability={probability} requires sol_mode={expected}")
        sol_mode = expected
        sol_model = strong_judge_model(sol_model)
    return {
        "sol_reward_probability": probability,
        **({"sol_mode": str(sol_mode)} if sol_mode else {}),
        **({"sol_model": sol_model} if sol_model else {}),
    }


def candidate(
    snapshot,
    dataset,
    journal,
    output,
    *,
    dataset_sha256=SHA256,
    judge_profile=None,
    qwen_context=DEFAULT_CONTEXT,
    qwen_verdict_followup=True,
    sol_reward_probability=None,
    sol_reasoning_effort=None,
    sol_model=None,
    sol_mode=None,
):
    judge_profile = fresh_profile(judge_profile)
    task = dict(model_snapshot=str(snapshot), journal_dir=str(journal), qwen_verdict_followup=qwen_verdict_followup)
    if sol_model is not None:
        task["sol_model"] = sol_model
    if sol_mode is not None:
        task["sol_mode"] = sol_mode
    if sol_reasoning_effort is not None:
        if sol_reasoning_effort not in SOL_EFFORTS:
            raise ValueError(f"Unsupported Sol reasoning effort: {sol_reasoning_effort!r}")
        task["sol_reasoning_effort"] = sol_reasoning_effort
    if sol_reward_probability is not None:
        task.update(reward_route_fields(sol_reward_probability, sol_mode=sol_mode, sol_model=sol_model))
    if qwen_context != DEFAULT_CONTEXT:
        task["qwen_context"] = qwen_context
    if judge_profile != JudgeProfile.LEGACY:
        task["judge_profile"] = judge_profile.value
    return dict(
        seq_len=131072,
        output_dir=str(output),
        ckpt=dict(interval=5, keep_last=3, keep_interval=20),
        slurm={},  # Schema-only multi-node resolution; no Slurm launch artifact is emitted.
        model=dict(name=str(snapshot)),
        trainer=dict(
            model=dict(
                impl="hf",
                # Resolved at model load: FA3 on SM90 dense Qwen3.5, HF FA4 with
                # stable packing (Duel), otherwise FA2. Resume keeps saved kernels.
                attn="auto",
                compile=None,
                ac_offloading=None,
                optim_cpu_offload=False,
                dp_replicate=2,
                optimization_dtype="float32",
                reduce_dtype="float32",
            ),
            optim=dict(lr=1e-6),
            wandb=dict(project="prime-values", name="nemotron-grpo-policy", offline=False),
        ),
        inference=dict(
            model=dict(max_model_len=262144),
            seed=20261109,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=True,
            vllm_extra=dict(
                gdn_prefill_backend="triton", generation_config="vllm", max_num_seqs=64, max_num_batched_tokens=8192
            ),
        ),
        orchestrator=dict(
            batch_size=512,
            group_size=8,
            max_inflight_rollouts=512,
            renderer=dict(name="qwen3.5", enable_thinking=True),
            wandb=dict(project="prime-values", name="nemotron-grpo-orchestrator", offline=False),
            train=dict(
                sampling=dict(
                    temperature=1,
                    max_completion_tokens=65536,
                    extra_body=dict(
                        top_p=1, top_k=-1, min_p=0, repetition_penalty=1, presence_penalty=0, frequency_penalty=0
                    ),
                ),
                env=[
                    dict(
                        name="nemotron",
                        algo=dict(
                            type="grpo", baseline=dict(type="mean"), require_resolved_reward=qwen_verdict_followup
                        ),
                        pool=dict(type="static", num_workers=8),
                        env=dict(
                            taskset=dict(
                                id="nemotron_rl",
                                dataset_path=str(dataset),
                                dataset_sha256=dataset_sha256,
                                task=task,
                            ),
                            agent=dict(harness=dict(id="null"), runtime=dict(type="subprocess")),
                        ),
                    )
                ],
            ),
        ),
        deployment=dict(
            type="multi_node",
            num_train_nodes=2,
            num_infer_nodes=1,
            num_infer_replicas=3,
            gpus_per_node=8,
            nodes_per_fsdp_group=1,
        ),
    )


def main():
    from prime_rl.configs.rl import RLConfig
    from prime_rl.orchestrator.grading import require_grading_models

    p = argparse.ArgumentParser()
    add_judge_arguments(p)
    p.add_argument("--sol-reward-probability", type=float, help="Probability a proof trains on online Sol")
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument(
        "--dataset-sha256", default=SHA256, help="Expected SHA-256 (defaults to the public NVIDIA train split)"
    )
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sol-model", help="Responses judge model (or set NEMOTRON_SOL_MODEL)")
    p.add_argument("--sol-mode", choices=("off", "sync", "batch", "batch_only"))
    p.add_argument("--qwen-url", help="Frozen Qwen judge endpoint, including /v1")
    a = p.parse_args()
    request = candidate(
        a.snapshot,
        a.dataset,
        a.output / "judges",
        a.output / "run",
        judge_profile=a.judge_profile,
        dataset_sha256=a.dataset_sha256,
        sol_reward_probability=a.sol_reward_probability,
        sol_reasoning_effort=a.sol_reasoning_effort,
        qwen_context=a.qwen_context,
        sol_model=a.sol_model,
        sol_mode=a.sol_mode,
    )
    if a.qwen_url:
        request["orchestrator"]["train"]["env"][0]["env"]["taskset"]["task"]["qwen_url"] = a.qwen_url
    config = RLConfig.model_validate(request)
    require_grading_models(config.orchestrator)
    a.output.mkdir(parents=True, exist_ok=True)
    for role in ("trainer", "orchestrator", "inference"):
        (a.output / f"{role}.json").write_text(getattr(config, role).model_dump_json(indent=2))
    (a.output / "topology.json").write_text(
        json.dumps(
            dict(
                status="resolved multi-node config layout",
                schema_layout=dict(trainer_nodes=2, policy_gpus=24),
                note="Serve the frozen judge separately at the endpoint in the task config.",
            ),
            indent=2,
        )
    )
    print(f"Wrote validated trainer, inference and orchestrator configs to {a.output}")


if __name__ == "__main__":
    main()
