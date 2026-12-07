"""Wait for a frozen Qwen judge when configured, then start the orchestrator."""

import asyncio
import hashlib
import json
import os
import runpy
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CONTROL_IDENTITY = "oracle-access-control"
CONTROL_PROBLEM = "Prove that 1+1=2 in the integers."
CONTROL_PROOF = "By the definition of addition, adding one to the integer one gives its successor, two. Thus 1+1=2."


def oracle_settings(task):
    """The reward's Sol judge settings and whether to replay a historical control."""
    from .judges import SOL_LEGACY_EFFORT
    from .rubrics import JudgeProfile
    from .taskset import ProofConfig, sol_settings

    if isinstance(task, ProofConfig):
        config = task
    elif "duel_rl" in task:
        from nemotron_duel_rl.taskset import DuelRLTaskConfig

        config = DuelRLTaskConfig.model_validate(task)
    else:
        config = ProofConfig.model_validate(task)
    if not config.probability:
        raise ValueError("Oracle preflight requires online Sol rewards")
    settings = sol_settings(config, oracle=True)
    # The identity recorded by earlier standard launches, when every input matches it.
    historical = (
        config.sol_reward_probability is None
        and JudgeProfile(config.judge_profile) == JudgeProfile.LEGACY
        and config.sol_reasoning_effort == SOL_LEGACY_EFFORT
        and not {"model", "output_budget"} & settings.keys()
    )
    return Path(config.journal_dir), historical, settings


async def oracle_preflight(task):
    """Fail before policy rollouts on unusable oracle access, with durable evidence.

    The control uses the reward's own resolved model, rubric, payload format, output
    cap and policy: completed provider responses only, API failures unresolved.
    """
    from openai import AsyncOpenAI

    from .judges import SOL_LEGACY_EFFORT, SOL_ORACLE_TIMEOUT_SECONDS, Judge
    from .sol_batch_worker import cache_write_tokens

    journal_dir, historical, settings = oracle_settings(task)
    async with AsyncOpenAI(
        api_key=os.environ["OPENAI_API_KEY"], max_retries=0, timeout=SOL_ORACLE_TIMEOUT_SECONDS
    ) as client:
        judge = Judge(role="sol", client=client, root=journal_dir / "startup-preflight", **settings)
        payload = judge.render_payload(CONTROL_PROBLEM, CONTROL_PROOF)
        # Historical high controls used these four inputs before effort was selectable.
        inputs = [judge.model, judge.rubric, payload, judge.output_budget]
        if judge.reasoning_effort != SOL_LEGACY_EFFORT:
            inputs.append(judge.reasoning_effort)
        digest = hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest()
        identity = CONTROL_IDENTITY if historical else f"{CONTROL_IDENTITY}-{digest[:16]}"
        # Check current credential access even if a completed control is replayed.
        await client.models.retrieve(judge.model)
        result = await judge.judge(identity, CONTROL_PROBLEM, CONTROL_PROOF)
        control = judge.root / hashlib.sha256(identity.encode()).hexdigest() / "sol"
        for path in control.glob("sample-*-outcome.json"):
            raw = json.loads(path.read_text()).get("raw")
            if cache_write_tokens({"response": {"body": raw}}):
                raise RuntimeError("Sol startup control reports prompt-cache writes")
        if result["status"] != "resolved" or result["score"] != 1:
            raise RuntimeError("Sol startup control did not resolve correctly; inspect startup-preflight journal")
    print(
        json.dumps(
            {
                "oracle_preflight": "resolved",
                "model": judge.model,
                "judge_profile": str(judge.judge_profile),
                "rubric_sha256": hashlib.sha256(judge.rubric.encode()).hexdigest(),
                "output_budget": judge.output_budget,
                "reasoning_effort": judge.reasoning_effort,
                "completed_only": judge.completed_only,
                "api_failure_unresolved": judge.api_failure_unresolved,
                "control_identity": identity,
            }
        ),
        flush=True,
    )


def proof_tasks(raw):
    """Read effective grading routes after each native harness binds its own task."""
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.orchestrator.grading import bind_fixed_grading, require_grading_models

    from .taskset import ProofConfig

    # Keep the standalone wrapper's old untagged one-task input. Native children
    # identify their plugins and go through the same validation as the worker.
    entries = (raw.get("train") or {}).get("env", [])
    if len(entries) == 1 and not raw.get("eval"):
        env = entries[0].get("env") or {}
        taskset = env.get("taskset") or {}
        task = taskset.get("task") or {}
        if not (env.get("id") or taskset.get("id")) and {"reward_judge", "qwen_url", "qwen_urls"} & task.keys():
            proof_task = ProofConfig.model_validate(task)
            proof_task.require_grading_model()
            return [proof_task]

    config = OrchestratorConfig.model_validate(raw)
    tasks = [
        task
        for group in (config.train, config.eval)
        if group is not None
        for entry in group.env
        if isinstance(task := getattr(entry.env.taskset, "task", None), ProofConfig)
    ]
    if config.ckpt is not None and any(task.probability for task in tasks):
        bind_fixed_grading(config, config.ckpt.resume_step)
    require_grading_models(config)
    return tasks


def main():
    config_path = Path(sys.argv[1])
    tasks = proof_tasks(json.loads(config_path.read_text()))
    controls = set()
    health_urls = {}
    for task in tasks:
        if task.probability:
            # Routed native tasks certify the frozen replicas they need in Env.start.
            journal, historical, settings = oracle_settings(task)
            control = journal, historical, tuple(settings.items())
            if control not in controls:
                asyncio.run(oracle_preflight(task))
                controls.add(control)
        elif task.needs_inline_qwen:
            for url in task.qwen_urls or [task.qwen_url]:
                health_urls[url.removesuffix("/v1") + "/health"] = None
    urls = list(health_urls)
    deadline = time.monotonic() + 1800
    while urls:
        try:
            with urllib.request.urlopen(urls[0], timeout=10) as response:
                if response.status == 200:
                    urls.pop(0)
                    continue
        except (urllib.error.URLError, TimeoutError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("Frozen Qwen judge did not become healthy")
        time.sleep(5)
    sys.argv = ["orchestrator", "@", str(config_path)]
    runpy.run_module("prime_rl.entrypoints.orchestrator", run_name="__main__")


if __name__ == "__main__":
    main()
