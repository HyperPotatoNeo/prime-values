"""Native full-dataset one-turn environment with frozen reward and observer judges."""

import asyncio
import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import verifiers.v1 as vf
from openai import AsyncOpenAI
from pydantic import Field, field_validator, model_validator
from verifiers.v1.task import TaskTimeout

from .dataset import SHA256, load_full_dataset
from .judges import (
    QWEN_MODEL,
    QWEN_REVISION,
    SOL_DEFAULT_EFFORT,
    SOL_EFFORTS,
    SOL_LEGACY_EFFORT,
    SOL_ORACLE_TIMEOUT_SECONDS,
    Judge,
    qwen_tokenizer_source,
    saved_sol_task,
    strong_judge_model,
)
from .protocol import visible_ids
from .qwen_verdict import DEFAULT_CONTEXT
from .rubrics import JudgeProfile, payload_renderer, system_prompt

logger = logging.getLogger(__name__)


def _endpoint_identity(url):
    parts = urlsplit(url)
    host = parts.hostname
    if host in {"127.0.0.1", "::1", "localhost"}:
        host = "localhost"
    port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme, host, port, parts.path.rstrip("/").removesuffix("/v1")


class ProofData(vf.TaskData):
    problem: str
    problem_uuid: str
    difficulty_bucket: str | None = None
    # A producer opts into a stable dispatch-slot ID by supplying an empty sentinel.
    proof_attempt_id: str | None = Field(None, exclude_if=lambda value: value is None)


class ProofConfig(vf.TaskConfig):
    reward_judge: Literal["qwen", "sol"] = "qwen"
    # None preserves the saved reward_judge contract, including historical Oracle children.
    sol_reward_probability: float | None = Field(
        None, ge=0, le=1, strict=True, allow_inf_nan=False, exclude_if=lambda p: p is None
    )
    qwen_url: str = "http://127.0.0.1:8100/v1"
    qwen_urls: list[str] = Field(default_factory=list)
    sol_api_failure_zero: bool = False
    sol_mode: Literal["sync", "batch", "batch_only", "off"] = "sync"
    qwen_model: str = QWEN_MODEL
    model_snapshot: str = QWEN_MODEL
    model_revision: str = QWEN_REVISION
    journal_dir: Path = Path("outputs/nemotron-judge-journal")
    qwen_rubric: Path = Path(__file__).with_name("qwen-judge-system-prompt.txt")
    # Wire default: saved configs that omit the field predate profiles and stay legacy.
    # Fresh runs get proof_review from the config builders (rubrics.fresh_profile).
    judge_profile: JudgeProfile = Field(JudgeProfile.LEGACY, exclude_if=lambda p: p == JudgeProfile.LEGACY)
    qwen_context: int = Field(DEFAULT_CONTEXT, ge=1, exclude_if=lambda n: n == DEFAULT_CONTEXT)
    # The two Qwen editions differ both in verdict recovery and in how an ungraded
    # proof enters standard training. Fresh config builders explicitly select the new edition.
    qwen_verdict_followup: bool = True
    qwen_output_tokens: int = 65536
    group_size: int = Field(8, ge=1)
    judge_concurrency: int = Field(16, ge=1)
    sol_concurrency: int = Field(16, ge=1)
    # Optional Sol selection. Unset fields are omitted from saved configs, so existing
    # children keep their exact signature and the Judge's historical model and 65536 cap.
    sol_model: str | None = Field(None, min_length=1, validate_default=True, exclude_if=lambda m: m is None)
    sol_output_tokens: int | None = Field(None, ge=1, exclude_if=lambda n: n is None)
    # Persist the effective effort for every enabled grader so a later default cannot change the run.
    sol_reasoning_effort: Literal["low", "medium", "high"] | None = Field(
        None, validate_default=True, exclude_if=lambda effort: effort is None
    )
    # Independent Qwen evaluation of an Oracle-trained proof. A local enqueue hands the
    # same transcript and journal key to an asynchronous worker; it never sets reward.
    secondary_judge: Literal["qwen"] | None = Field(None, exclude_if=lambda j: j is None)
    # Frozen Qwen judge tokenizer, when it differs from the policy snapshot.
    qwen_snapshot: str | None = Field(None, min_length=1, exclude_if=lambda s: s is None)

    qwen_revision: str | None = Field(None, min_length=1, exclude_if=lambda revision: revision is None)
    """Immutable Hub commit for a separate frozen judge tokenizer."""

    @field_validator("sol_model", mode="before")
    @classmethod
    def bind_api_model(cls, value, info):
        if info.data.get("sol_mode") == "off":
            if value is not None:
                raise ValueError("A disabled API evaluator cannot select a model")
            return None
        # An ordinary checkpoint can supply its saved model after the outer config is parsed.
        return strong_judge_model(value) if value is not None or os.environ.get("NEMOTRON_SOL_MODEL") else None

    def require_grading_model(self):
        """Seal an active API model on the actual task before saving or dispatch."""
        if self.sol_mode != "off" and self.sol_model is None:
            self.sol_model = strong_judge_model()

    @field_validator("sol_reasoning_effort", mode="before")
    @classmethod
    def resolve_sol_effort(cls, value, info):
        if info.data.get("sol_mode") == "off":
            if value not in (None, SOL_LEGACY_EFFORT):
                raise ValueError("A disabled Sol evaluator cannot select a reasoning effort")
            return None
        return SOL_DEFAULT_EFFORT if value is None else value

    def inherit_saved_grading(self, saved_task: dict | None) -> dict | None:
        """Restore the effective setting and return the equivalent archived task for comparison."""
        if self.sol_reasoning_effort is None or (saved_task is not None and saved_task.get("sol_mode") == "off"):
            return saved_task
        model_explicit = "sol_model" in self.model_fields_set
        if saved_task is not None:
            prior_model = saved_task.get("sol_model")
            if prior_model is None:
                if not model_explicit:
                    raise ValueError("Set sol_model explicitly to restore a checkpoint without a recorded API model")
                prior_model = self.sol_model
            if model_explicit and self.sol_model != prior_model:
                raise ValueError("Recovery must preserve the API judge model")
            self.sol_model = prior_model
            saved_task = {**saved_task, "sol_model": prior_model}
        elif not model_explicit:
            raise ValueError("Set sol_model explicitly or supply the saved orchestrator config")
        explicit = "sol_reasoning_effort" in self.model_fields_set
        if saved_task is None:
            if not explicit:
                raise ValueError("Set sol_reasoning_effort explicitly or supply the run's saved orchestrator config")
            return saved_task
        saved_task = saved_sol_task(saved_task)
        saved = saved_task["sol_reasoning_effort"]
        if saved not in SOL_EFFORTS or (explicit and self.sol_reasoning_effort != saved):
            raise ValueError("Recovery must preserve the Sol reasoning effort")
        self.sol_reasoning_effort = saved
        return saved_task

    @model_validator(mode="before")
    @classmethod
    def read_saved_standard_edition(cls, data):
        if isinstance(data, dict) and isinstance(probability := data.get("sol_reward_probability"), (int, float)):
            if isinstance(probability, bool):
                raise ValueError("sol_reward_probability must be a probability")
            if probability > 0:
                data = dict(data)
                data.setdefault("qwen_verdict_followup", True)
                data.setdefault("sol_mode", "sync" if probability == 1 else "batch_only")
        # Generated standard children always specify the model and owned journal. Before
        # the edition field, Proof Review and custom judge context were follow-up-only.
        if (
            cls is ProofConfig
            and isinstance(data, dict)
            and "model_snapshot" in data
            and "journal_dir" in data
            and "qwen_verdict_followup" not in data
        ):
            followup = data.get("judge_profile") == JudgeProfile.PROOF_REVIEW or "qwen_context" in data
            return {**data, "qwen_verdict_followup": followup}
        return data

    @model_validator(mode="after")
    def oracle_requires_sync(self):
        probability = self.sol_reward_probability
        if self.sol_mode == "off" and (self.sol_model is not None or self.reward_judge == "sol" or probability):
            raise ValueError("A disabled API evaluator cannot select a model or supply a reward")
        if probability is not None:
            if self.reward_judge == "sol" and probability != 1:
                raise ValueError("reward_judge=sol requires sol_reward_probability=1")
            if probability > 0 and (self.sol_api_failure_zero or not self.qwen_verdict_followup):
                raise ValueError("Mixed rewards require resolved-only scoring and Qwen verdict follow-ups")
            if 0 < probability < 1 and self.sol_mode != "batch_only":
                raise ValueError("Partial Sol rewards require sol_mode=batch_only for unselected rollouts")
        if self.all_sol_rewards and (self.sol_mode != "sync" or self.sol_api_failure_zero):
            raise ValueError("Oracle training requires synchronous Sol and unresolved API failures")
        return self

    @model_validator(mode="after")
    def unambiguous_judges(self):
        if self.secondary_judge is not None and not self.probability:
            raise ValueError("secondary_judge evaluates Oracle-trained proofs; a Qwen reward already judges with Qwen")
        if self.qwen_snapshot is not None and not self.uses_qwen:
            raise ValueError("qwen_snapshot selects a Qwen judge tokenizer; no Qwen reward or secondary judge is set")
        if self.uses_qwen:
            qwen_tokenizer_source(self)
        elif self.qwen_revision is not None:
            raise ValueError("qwen_revision requires a configured Qwen judge")
        return self

    @property
    def slot_metrics(self) -> dict[str, float]:
        """Every dispatched proof slot enters coverage, even if generation never starts."""
        return {"proof_group_size": self.group_size}

    def validate_rollout_context(self, *, group_size: int, policy_urls: list[str]):
        """Proof measurements and frozen judges must agree with the actual rollout configuration."""
        if self.group_size != group_size:
            raise ValueError("Nemotron task group_size must match the environment group_size")
        if self.uses_qwen:
            live = {_endpoint_identity(url) for url in policy_urls}
            if any(_endpoint_identity(url) in live for url in (self.qwen_urls or [self.qwen_url])):
                raise ValueError("Nemotron proof grading requires a separate frozen Qwen judge endpoint")

    @property
    def probability(self):
        if self.sol_reward_probability is None:
            return float(self.reward_judge == "sol")
        return self.sol_reward_probability

    @property
    def all_sol_rewards(self):
        return self.probability == 1

    @property
    def needs_inline_qwen(self):
        return not self.all_sol_rewards

    async def wait_for_reward_judges(self):
        """Native parent startup, once before it admits episodes to the worker pool."""
        if self.sol_reward_probability and self.needs_inline_qwen:
            from .replicas import wait_for_inline_qwen

            await wait_for_inline_qwen(self.qwen_urls or [self.qwen_url], self.qwen_model)

    def inline_qwen_recovery(self):
        from .replicas import qwen_recovery

        return qwen_recovery(tuple(self.qwen_urls or [self.qwen_url]), self.qwen_model)

    @property
    def sol_budget(self):
        return self.sol_output_tokens

    @property
    def uses_qwen(self):
        return not self.all_sol_rewards or self.secondary_judge == "qwen"


@lru_cache(maxsize=8)
def judges(config_json):
    from transformers import AutoTokenizer

    config = ProofConfig.model_validate_json(config_json)
    # Each worker balances requests across separate, addressable frozen replicas.
    # Select once per judgment, rather than depending on sticky Service connections.
    from .replicas import ReplicaClient

    tokenizer = AutoTokenizer.from_pretrained(config.model_snapshot, revision=config.model_revision)
    render_payload = payload_renderer(config.judge_profile)
    qwen = None
    if not config.all_sol_rewards:
        source = qwen_tokenizer_source(config)
        qwen = Judge(
            role="qwen",
            client=ReplicaClient(config.qwen_urls or [config.qwen_url]),
            root=config.journal_dir,
            rubric=system_prompt(config.judge_profile, "qwen", config.qwen_rubric),
            render_payload=render_payload,
            judge_profile=config.judge_profile,
            tokenizer=tokenizer
            if source == (config.model_snapshot, config.model_revision)
            else AutoTokenizer.from_pretrained(source[0], revision=source[1]),
            tokenizer_source=source,
            model=config.qwen_model,
            output_budget=config.qwen_output_tokens,
            qwen_context=config.qwen_context,
            qwen_verdict_followup=config.qwen_verdict_followup,
            verdict_format="tag",
            concurrency=config.judge_concurrency,
        )
    sol = None if config.sol_mode == "off" else make_sol_judge(config, oracle=config.all_sol_rewards)
    return tokenizer, qwen, sol


def make_sol_judge(config, *, oracle):
    from .sol_batch import SolBatchJudge

    batch = not oracle and config.sol_mode in ("batch", "batch_only")
    keyless = batch and config.sol_mode == "batch_only"
    return (SolBatchJudge if batch else Judge)(
        role="sol",
        client=None
        if keyless
        else AsyncOpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            max_retries=0,
            timeout=SOL_ORACLE_TIMEOUT_SECONDS if oracle else 7200,
        ),
        root=config.journal_dir,
        concurrency=config.sol_concurrency,
        **({"batch_only": True} if keyless else {}),
        **({"single_attempt": True} if getattr(config, "shared_policy_judge", False) else {}),
        **sol_settings(config, oracle=oracle),
    )


@lru_cache(maxsize=8)
def online_reward_judge(config_type, config_json):
    return make_sol_judge(config_type.model_validate_json(config_json), oracle=True)


# The Oracle reward's Sol policy: API failures and unusable responses stay unresolved.
ORACLE_POLICY = {"api_failure_unresolved": True, "completed_only": True}


def sol_effort(config):
    """Judge arguments for an enabled Sol evaluator."""
    return {"reasoning_effort": config.sol_reasoning_effort} if config.sol_reasoning_effort is not None else {}


def sol_settings(config, *, oracle=None):
    """Grading settings shared by the task's Sol reward and its startup preflight."""
    if oracle is None:
        oracle = config.all_sol_rewards
    routed_batch = config.sol_mode == "batch_only" and config.sol_reward_probability is not None
    return dict(
        rubric=system_prompt(config.judge_profile, "sol", config.qwen_rubric),
        render_payload=payload_renderer(config.judge_profile),
        judge_profile=config.judge_profile,
        api_failure_zero=config.sol_api_failure_zero,
        **({"model": config.sol_model} if config.sol_model else {}),
        **({"output_budget": config.sol_budget} if config.sol_budget else {}),
        **sol_effort(config),
        **(ORACLE_POLICY if oracle else {"completed_only": True} if routed_batch else {}),
    )


async def enqueue_secondary_safely(trace, config, identity, problem, final, *, debate_instructions=None):
    """Publish one secondary ticket for the primary's journal key and exact proof text.

    Called before the primary verdict is awaited: the worker waits for the primary's
    recorded input. The local fsync write runs off the event loop. A queue failure is
    logged and recorded on the trace; it never alters the primary reward.
    """
    if config.secondary_judge is None:
        return
    if config.secondary_judge != "qwen":
        raise ValueError(f"Unsupported secondary judge: {config.secondary_judge}")
    record = {"judge": config.secondary_judge, "journal_id": identity, "status": "enqueued"}
    try:
        from .secondary_judge import enqueue_secondary

        await asyncio.to_thread(
            enqueue_secondary, config, identity, problem, final, debate_instructions=debate_instructions
        )
    except Exception as error:
        record.update(status="enqueue_failed", error=type(error).__name__)
        logger.error(
            "Secondary %s judge enqueue failed for journal %s; primary reward kept",
            config.secondary_judge,
            identity,
            exc_info=True,
        )
    trace.info["proof_secondary_judge"] = record
    trace.record_metric("proof_secondary_enqueue_failed", float(record["status"] != "enqueued"))


def reward_source(config, identity):
    """Independent, replayable Bernoulli draw for one native rollout, before either verdict."""
    p = config.probability
    if 0 < p < 1:
        bits = hashlib.sha256(f"proof-reward-v1/{identity}".encode()).digest()
        numerator, denominator = p.as_integer_ratio()
        return "sol" if int.from_bytes(bits, "big") * denominator < (numerator << 256) else "qwen"
    return "sol" if p == 1 else "qwen"


class ProofTask(vf.Task[ProofData, vf.State, ProofConfig]):
    def _mark_reward(self, trace, *, resolved):
        judge = reward_source(self.config, self.data.proof_attempt_id or trace.id)
        if judge == "qwen" and not self.config.qwen_verdict_followup:
            return
        trace.info["prime_rl_reward"] = {"resolved": resolved, "judge": judge}
        trace.record_metric("proof_reward_resolved", float(resolved))
        if self.config.sol_reward_probability is not None:
            trace.record_metric("proof_group_size", self.config.group_size)
            trace.record_metric("proof_sol_reward_selected", float(judge == "sol"))
            trace.info["proof_journal_id"] = self.data.proof_attempt_id or trace.id

    async def setup(self, trace, runtime):
        # A native deadline may expire before the reward hook even starts.
        self._mark_reward(trace, resolved=False)
        if self.config.sol_reward_probability and self.config.needs_inline_qwen:
            await self.config.inline_qwen_recovery().wait()

    @vf.stop
    async def single_turn(self, trace: vf.Trace):
        return trace.num_turns >= 1

    @vf.reward(weight=1)
    async def qwen_reward(self, trace: vf.Trace):
        if len(trace.branches) != 1 or trace.num_turns != 1:
            raise ValueError("Nemotron standard RL requires one unbranched model turn")
        # A scoring deadline can return a stopped trace. Until the reward judge
        # supplies a verdict, exclude this proof from the group's training losses.
        identity = self.data.proof_attempt_id or trace.id
        reward_judge = reward_source(self.config, identity)
        self._mark_reward(trace, resolved=False)
        # Keep failed measurements in the all-answer denominator, even if a
        # permanent API failure interrupts scoring before either result arrives.
        trace.record_metric("proof_group_size", self.config.group_size)
        if self.data.difficulty_bucket is not None:
            trace.info["difficulty_bucket"] = self.data.difficulty_bucket
            trace.record_metric(f"proof_bucket_{self.data.difficulty_bucket.replace('/', '_')}", 1)
        for name in ("qwen", "sol", "rl"):
            trace.metrics[f"proof_{name}_score"] = None
        tokenizer, qwen, sol = judges(self.config.model_dump_json())
        branch = trace.branches[0]
        if not branch.token_ids or not any(branch.sampled_mask):
            raise ValueError(
                "Nemotron scoring needs the renderer/token client, including use_train_client=true for eval"
            )
        sampled = [t for t, m in zip(branch.token_ids, branch.sampled_mask, strict=True) if m]
        ids, closed, _ = visible_ids(
            sampled,
            tokenizer.convert_tokens_to_ids("</think>"),
            {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")},
        )
        final = tokenizer.decode(ids, skip_special_tokens=False)
        partial = 0 < self.config.probability < 1
        if reward_judge == "sol":
            # Keep the identity even if the Oracle request is interrupted.
            trace.info["proof_journal_id"] = identity
            if partial:
                from .sol_batch import mark_online

                sol = online_reward_judge(type(self.config), self.config.model_dump_json())
                await mark_online(trace, sol, identity, self.data.problem, final)
            await enqueue_secondary_safely(trace, self.config, identity, self.data.problem, final)
            s = await sol.judge(identity, self.data.problem, final)
            results = [("sol", s)]
        elif sol is None:
            q = await qwen.judge(identity, self.data.problem, final)
            results = [("qwen", q)]
        else:
            if self.config.sol_mode in ("batch", "batch_only"):
                await sol.capture(trace, identity, self.data.problem, final)
            q, s = await asyncio.gather(
                qwen.judge(identity, self.data.problem, final), sol.judge(identity, self.data.problem, final)
            )
            results = [("qwen", q), ("sol", s)]
        for name, result in results:
            trace.metrics[f"proof_{name}_score"] = result["score"]
            if result.get("verdict"):
                trace.record_metric(f"proof_{name}_uncertain", float(result["verdict"] == "uncertain"))
            trace.record_metric(f"proof_{name}_attempted_samples", result["samples"])
            for phase in ("queue_seconds", "service_seconds"):
                if phase in result:
                    trace.record_metric(f"proof_{name}_{phase}", result[phase])
            if "elapsed_seconds" in result:
                trace.record_metric(f"proof_{name}_seconds", result["elapsed_seconds"])
            record_judge_status(
                trace, name, result, valid=result["status"] == "resolved", routed=self.config.sol_reward_probability
            )
        trace.record_metric("proof_final_present", float(closed and bool(final)))
        if reward_judge == "qwen":
            # Legacy BoN preflight reads the marker as "recorded inputs exist": only once judged.
            trace.info["proof_journal_id"] = identity
            record_qwen_attempts(trace, q)
            if q["status"] == "transport_exhausted":
                if partial:
                    self.config.inline_qwen_recovery().failed = True
                raise RuntimeError("Qwen infrastructure failure; no training reward assigned")
        result = q if reward_judge == "qwen" else s
        if result["status"] != "resolved":
            if reward_judge == "qwen" and not self.config.qwen_verdict_followup:
                trace.record_metric("proof_rl_score", 0.0)
            return 0.0  # The verifier requires a scalar. Its unresolved marker excludes it.
        if result["score"] not in (0, 1):
            raise ValueError("Resolved proof reward must be binary")
        self._mark_reward(trace, resolved=True)
        trace.record_metric("proof_rl_score", result["score"])
        return float(result["score"])


def record_judge_status(trace, name, result, *, valid, routed):
    status = result["status"]
    pending = bool(routed and name == "sol" and status == "pending")
    if routed and name == "sol":
        trace.record_metric("proof_sol_pending", float(pending))
    # Archived observer modes counted pending as unresolved. Routed experiments track it separately.
    trace.record_metric(f"proof_{name}_unresolved", float(not valid and not pending))
    trace.record_metric(f"proof_{name}_api_failure", float(status == "transport_exhausted"))


def record_qwen_attempts(trace, result):
    trace.record_metric("proof_qwen_resampled", float(result["samples"] > 1))
    trace.record_metric("proof_qwen_resamples", result["samples"] - 1)
    trace.record_metric("proof_qwen_verdict_followups", result.get("followups", 0))
    trace.record_metric("proof_qwen_format_exhausted", float(result["status"] == "unresolved_verdict"))


class ProofDatasetConfig(vf.TasksetConfig):
    dataset_path: Path
    dataset_sha256: str = Field(default=SHA256, pattern=r"^[0-9a-f]{64}$")

    def validate_saved_dataset(self, record: dict | None) -> str:
        saved = (record or {}).get("dataset_sha256", SHA256)
        if self.dataset_sha256 != saved:
            raise ValueError("Recovery must preserve the proof dataset SHA-256")
        return saved


class ProofTasksetConfig(ProofDatasetConfig):
    task: ProofConfig = Field(default_factory=ProofConfig)


class NemotronTaskset(vf.Taskset[ProofTask, ProofTasksetConfig]):
    def load(self):
        return [
            ProofTask(
                ProofData(
                    idx=i,
                    proof_attempt_id="" if self.config.task.sol_reward_probability else None,
                    id=r["problem_uuid"],
                    timeout=TaskTimeout(agent=7200, scoring=7200),
                    problem=r["problem"],
                    problem_uuid=r["problem_uuid"],
                    prompt=r["prompt"],
                ),
                self.config.task,
            )
            for i, r in enumerate(load_full_dataset(self.config.dataset_path, self.config.dataset_sha256))
        ]
