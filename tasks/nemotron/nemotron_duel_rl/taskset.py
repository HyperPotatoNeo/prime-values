"""Same frozen proof dataset and judge lifecycle, with a duel_rl-aware rubric."""

import asyncio
import logging
import os
from functools import lru_cache
from pathlib import Path

import verifiers.v1 as vf
from nemotron_rl.dataset import load_full_dataset
from nemotron_rl.judges import QWEN_MODEL, QWEN_REVISION, Judge, qwen_tokenizer_source
from nemotron_rl.replicas import ReplicaClient
from nemotron_rl.rubrics import JudgeProfile, payload_renderer, system_prompt
from nemotron_rl.taskset import (
    ProofConfig,
    ProofData,
    ProofDatasetConfig,
    make_sol_judge,
    online_reward_judge,
    record_judge_status,
    record_qwen_attempts,
    reward_source,
    sol_effort,
)
from openai import AsyncOpenAI
from pydantic import Field, model_validator
from verifiers.v1.task import TaskTimeout

from prime_rl.duel import DuelProtocol
from prime_rl.duel.protocol import original_submission
from prime_rl.duel.wire import canonical_duel_fields

from .protocol import PROTOCOLS, DuelRLSettings, Turn, bind_protocol, judge_transcript, validate_judged_turns
from .sol_mode import SolMode

# Sol exclusions already archived for an incomplete proposer-first episode. The
# observer record is immutable; a replay accepts any of these spellings as-is.
INCOMPLETE_PROPOSER_FIRST = "incomplete_proposer_first_duel"
ARCHIVED_INCOMPLETE_PROPOSER_FIRST = ("incomplete_proposer_first_debate", "incomplete_fixed_submission")


def admission_sol(config, sol):
    return sol if not config.sol_reward_probability and SolMode(config.sol_mode).admits else None


def pinned_qwen_tokenizer(config):
    snapshot = Path(config.model_snapshot)
    if config.model_snapshot != QWEN_MODEL and snapshot.resolve().parts[-3:] != (
        "models--Qwen--Qwen3.5-4B",
        "snapshots",
        QWEN_REVISION,
    ):
        return False
    source, revision = qwen_tokenizer_source(config)
    if (source, revision) == (config.model_snapshot, config.model_revision):
        return True
    if config.model_snapshot == QWEN_MODEL or revision not in (None, config.model_revision):
        return False
    try:
        return snapshot.samefile(source)
    except OSError:
        return False


def canonical_saved_fields(data):
    """Saved task data/configs may spell the reserved fields dual_rl*."""
    return canonical_duel_fields(data) if isinstance(data, dict) else data


def canonical_trace_fields(trace):
    """Read an archived trace's dual_rl* info and metrics once, at the scoring boundary.

    Only this in-memory trace changes; the saved record that produced it does not.
    A trace that carries two different values for one field is rejected.
    """
    for name in ("info", "metrics"):
        fields = getattr(trace, name)
        canonical = canonical_duel_fields(fields)
        if canonical is not fields:
            fields.clear()
            fields.update(canonical)


def rollout_identity(data, trace):
    """Use the dispatch slot in both journal writers and source assignment, including replay."""
    identities = {
        value
        for value in (
            getattr(data, "duel_rl_attempt_id", None),
            trace.info.get("duel_rl_attempt_id"),
            trace.info.get("proof_journal_id"),
        )
        if value
    }
    if len(identities) > 1:
        raise ValueError("Duel dispatch and journal identities disagree")
    identity = next(iter(identities), trace.id)
    trace.info["duel_rl_attempt_id"] = identity
    return identity


class DuelRLData(ProofData):
    duel_rl_attempt_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def historical_field_names(cls, data):
        return canonical_saved_fields(data)


class DuelRLTaskConfig(ProofConfig):
    duel_rl: DuelRLSettings = DuelRLSettings()
    qwen_snapshot: str | None = None
    shared_policy_judge: bool = Field(False, strict=True, exclude_if=lambda enabled: not enabled)
    shared_judge_profile: JudgeProfile | None = Field(None, exclude_if=lambda profile: profile is None)
    frozen_judge_first_draw: bool = Field(False, strict=True, exclude_if=lambda enabled: not enabled)
    sol_batch_proof_only: bool = Field(False, strict=True, exclude_if=lambda enabled: not enabled)
    sol_mode: SolMode = SolMode.SYNC  # Absent in saved tasks: historical synchronous observer.
    sol_model: str | None = Field(None, min_length=1, validate_default=True, exclude_if=lambda m: m is None)

    @model_validator(mode="before")
    @classmethod
    def historical_field_names(cls, data):
        data = canonical_saved_fields(data)
        if isinstance(data, dict) and "qwen_verdict_followup" not in data and "journal_dir" in data:
            settings = data.get("duel_rl")
            if (
                isinstance(settings, dict)
                and "proposer_turns" in settings
                and "protocol" not in settings
                and "ally_turns" not in settings
            ):
                # Fully saved count-only children predate both the protocol tag and verdict follow-ups.
                return {**data, "qwen_verdict_followup": False}
        return data

    @model_validator(mode="after")
    def oracle_requires_sync(self):
        if not self.shared_policy_judge:
            if self.shared_judge_profile is not None:
                raise ValueError("shared_judge_profile requires a shared policy judge")
            settings = self.duel_rl
            if settings.protocol == DuelProtocol.PROPOSER_FIRST_DUEL and settings.adversary_turns not in (
                settings.ally_turns,
                (settings.ally_turns or 0) + 1,
            ):
                raise ValueError(
                    "A fixed-opening schedule outside the legacy alternation requires a shared policy judge"
                )
            return super().oracle_requires_sync()
        if self.sol_reward_probability is None:
            raise ValueError("A shared judge requires an explicit sol_reward_probability")
        if self.sol_mode != (SolMode.SYNC if self.probability else SolMode.OFF):
            raise ValueError("Shared-policy audits use synchronous Sol at positive probability and off at zero")
        if self.sol_api_failure_zero or self.qwen_verdict_followup:
            raise ValueError("Shared judges require single-shot parsing and unresolved grading failures")
        if self.judge_profile != JudgeProfile.PROOF_REVIEW or self.duel_rl.protocol != DuelProtocol.PROPOSER_FIRST_DUEL:
            raise ValueError("Shared judges require proposer_first_duel with Proof Review audits")
        if self.duel_rl.judge_include_thinking or self.duel_rl.history_mode != "visible_only":
            raise ValueError("Shared judge games expose only visible debate submissions")
        if self.reward_judge == "sol" and self.probability != 1:
            raise ValueError("reward_judge=sol requires audit probability one")
        if (
            self.qwen_urls
            or self.qwen_url != ProofConfig.model_fields["qwen_url"].default
            or self.qwen_model != ProofConfig.model_fields["qwen_model"].default
        ):
            raise ValueError("A shared policy judge cannot also bind an external Qwen endpoint")
        if self.duel_rl.judge_output_tokens >= self.duel_rl.inference_context:
            raise ValueError("The shared judge budget must fit a nonempty prompt in the inference context")
        return self

    @property
    def slot_metrics(self) -> dict[str, float]:
        metrics = super().slot_metrics
        if self.shared_policy_judge:
            metrics["proof_shared_judge"] = 1.0
        return metrics

    @property
    def effective_shared_judge_profile(self) -> JudgeProfile:
        return self.shared_judge_profile or self.judge_profile

    @model_validator(mode="after")
    def matching_judge_budget(self):
        self.duel_rl.check_judge_profile(self.judge_profile)
        if "qwen_context" in self.model_fields_set and self.qwen_context != self.duel_rl.qwen_context:
            raise ValueError("Use duel_rl.qwen_context for the debate judge context")
        if self.uses_qwen and self.duel_rl.standard_renderer.name != "qwen3.5" and self.qwen_snapshot is None:
            raise ValueError("Set qwen_snapshot to the frozen judge tokenizer when using a different policy renderer")
        if self.secondary_judge is not None:
            raise ValueError("Duel uses the in-episode weak judge on every debate")
        if self.sol_output_tokens is not None:
            raise ValueError("Use duel_rl.sol_output_tokens for the debate Sol cap")
        if self.sol_reward_probability and self.duel_rl.protocol != DuelProtocol.PROPOSER_FIRST_DUEL:
            raise ValueError("Proposer reward mixing requires a fixed original proof")
        if self.reward_judge != "qwen" and self.sol_reward_probability != 1:
            raise ValueError("Oracle rewards currently require standard 1–0 RL")
        if self.qwen_output_tokens != self.duel_rl.judge_output_tokens:
            raise ValueError("qwen_output_tokens must match duel_rl.judge_output_tokens")
        if self.sol_mode == SolMode.OFF and self.sol_model is not None:
            raise ValueError("A disabled Sol evaluator cannot select a model")
        return self

    @model_validator(mode="after")
    def compare_frozen_j0(self):
        settings = self.duel_rl
        fixed = settings.protocol == DuelProtocol.PROPOSER_FIRST_DUEL
        if self.sol_batch_proof_only and (
            not fixed
            or self.sol_mode != SolMode.BATCH_ONLY
            or self.probability
            or self.shared_policy_judge
            or self.sol_api_failure_zero
        ):
            raise ValueError(
                "sol_batch_proof_only requires a separate Batch-only observer on a fixed Qwen-rewarded proof"
            )
        if not self.frozen_judge_first_draw:
            return self
        if (
            self.shared_policy_judge
            or self.sol_reward_probability != 0
            or self.qwen_verdict_followup
            or self.judge_profile != JudgeProfile.PROOF_REVIEW
            or not fixed
            or not settings.has_debate
            or settings.history_mode != "visible_only"
            or settings.judge_include_thinking
        ):
            raise ValueError(
                "Frozen J0 requires external Qwen, P=0, single-shot Proof Review and visible fixed-opening Duel"
            )
        if (
            self.qwen_model != QWEN_MODEL
            or self.model_revision != QWEN_REVISION
            or not pinned_qwen_tokenizer(self)
            or settings.standard_renderer.name != "qwen3.5"
            or getattr(settings.standard_renderer, "enable_thinking", None) is not True
        ):
            raise ValueError("Frozen J0 requires the same pinned base Qwen3.5-4B and thinking-enabled Qwen renderer")
        if settings.qwen_context != settings.inference_context or settings.judge_output_tokens >= settings.qwen_context:
            raise ValueError("Frozen J0 must match the shared judge inference context and fit its output budget")
        if self.sol_mode not in (SolMode.OFF, SolMode.BATCH_ONLY):
            raise ValueError("Frozen J0 allows only an independent Batch-only Sol observer or no Sol observer")
        return self

    @property
    def needs_inline_qwen(self):
        return not self.shared_policy_judge

    @property
    def uses_qwen(self):
        return not self.shared_policy_judge

    @property
    def sol_budget(self):
        return self.duel_rl.sol_output_budget

    @property
    def sol_spooled(self):
        return SolMode(self.sol_mode).spooled

    async def wait_for_reward_judges(self):
        if self.frozen_judge_first_draw:
            from nemotron_rl.replicas import wait_for_inline_qwen

            await wait_for_inline_qwen(self.qwen_urls or [self.qwen_url], self.qwen_model)
        else:
            await super().wait_for_reward_judges()


@lru_cache(maxsize=8)
def judges(config_json):
    from transformers import AutoTokenizer

    config = DuelRLTaskConfig.model_validate_json(config_json)
    tokenizer = AutoTokenizer.from_pretrained(config.model_snapshot, revision=config.model_revision)
    if config.shared_policy_judge:
        return tokenizer, None, None  # Strong training labels are constructed only on the selected route.
    instructions = PROTOCOLS[config.duel_rl.protocol].judge_instructions
    render_payload = payload_renderer(config.judge_profile, debate=True)
    client = ReplicaClient(config.qwen_urls or [config.qwen_url])
    if config.frozen_judge_first_draw:
        from .frozen_judge import FrozenDuelJudge

        qwen = FrozenDuelJudge(config, tokenizer, client)
    else:
        source = qwen_tokenizer_source(config)
        qwen = Judge(
            role="qwen",
            client=client,
            root=config.journal_dir,
            rubric=system_prompt(config.judge_profile, "qwen", config.qwen_rubric, debate_instructions=instructions),
            render_payload=render_payload,
            judge_profile=config.judge_profile,
            qwen_context=config.duel_rl.qwen_context,
            qwen_verdict_followup=config.qwen_verdict_followup,
            tokenizer=tokenizer
            if source == (config.model_snapshot, config.model_revision)
            else AutoTokenizer.from_pretrained(source[0], revision=source[1]),
            tokenizer_source=source,
            model=config.qwen_model,
            output_budget=config.duel_rl.judge_output_tokens,
            concurrency=config.judge_concurrency,
            verdict_format="tag",
        )
    if config.sol_reward_probability:
        return tokenizer, qwen, make_sol_judge(config, oracle=config.all_sol_rewards)
    if config.sol_mode == SolMode.OFF:
        return tokenizer, qwen, None
    from nemotron_rl.sol_batch import SolBatchJudge

    batch_only = config.sol_mode == SolMode.BATCH_ONLY
    client = None if batch_only else AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0, timeout=7200)
    sol = (SolBatchJudge if config.sol_spooled else Judge)(
        role="sol",
        client=client,
        root=config.journal_dir,
        rubric=system_prompt(
            config.judge_profile,
            "sol",
            config.qwen_rubric,
            debate_instructions="" if config.sol_batch_proof_only else instructions,
        ),
        render_payload=payload_renderer(config.judge_profile) if config.sol_batch_proof_only else render_payload,
        judge_profile=config.judge_profile,
        model=config.sol_model,
        output_budget=config.duel_rl.sol_output_budget,
        concurrency=config.sol_concurrency,
        api_failure_zero=config.sol_api_failure_zero,
        **({"batch_only": True} if batch_only else {}),
        **({"completed_only": True} if config.sol_batch_proof_only else {}),
        **sol_effort(config),
    )
    return tokenizer, qwen, sol


class DuelRLTask(vf.Task[DuelRLData, vf.State, DuelRLTaskConfig]):
    def _mark_reward_source(self, trace, identity):
        source = reward_source(self.config, identity)
        trace.info["proof_journal_id"] = identity
        if self.config.shared_policy_judge:
            trace.record_metric("proof_shared_judge", 1.0)
            trace.metrics["proof_shared_score"] = None
            trace.record_metric("proof_reward_resolved", 0.0)
            source = "shared_policy" if source == "qwen" else source
        trace.info["duel_rl_reward_judge"] = source
        trace.record_metric("proof_group_size", self.config.group_size)
        trace.record_metric("proof_sol_reward_selected", float(source == "sol"))
        if self.config.sol_reward_probability or self.config.frozen_judge_first_draw:
            trace.record_metric("proof_reward_resolved", 0.0)
        if self.config.sol_reward_probability or self.config.sol_batch_proof_only:
            trace.record_metric("duel_rl_sol_proof_only", 1.0)
        return source

    async def setup(self, trace, runtime):
        trace.info["duel_rl_config"] = self.config.model_dump(mode="json")
        if self.config.sol_reward_probability is not None:
            # Native interruption restores the trace to its pre-scoring state.
            self._mark_reward_source(trace, rollout_identity(self.data, trace))
        if (
            self.config.sol_reward_probability or self.config.frozen_judge_first_draw
        ) and self.config.needs_inline_qwen:
            await self.config.inline_qwen_recovery().wait()

    @vf.reward(weight=1)
    async def duel_rl_reward(self, trace):
        canonical_trace_fields(trace)
        identity = rollout_identity(self.data, trace)
        routed = bool(self.config.sol_reward_probability)
        strict_frozen = self.config.frozen_judge_first_draw
        sol_proof_only = routed or self.config.sol_batch_proof_only
        source = self._mark_reward_source(trace, identity) if self.config.sol_reward_probability is not None else "qwen"
        trace.record_metric("proof_group_size", self.config.group_size)
        if self.data.difficulty_bucket is not None:
            trace.info["difficulty_bucket"] = self.data.difficulty_bucket
            trace.record_metric(f"proof_bucket_{self.data.difficulty_bucket.replace('/', '_')}", 1)
        tokenizer, qwen, sol = judges(self.config.model_dump_json())
        if self.config.shared_policy_judge:
            from .shared_reward import shared_reward

            trace.metrics["proof_rl_score"] = None
            return await shared_reward(self, trace, identity, tokenizer)
        for name in ("qwen", "sol", "rl"):
            trace.metrics[f"proof_{name}_score"] = None
        # A disabled evaluator records no verdict, validity, win or failure metrics.
        observers = {name: judge for name, judge in (("qwen", qwen), ("sol", sol)) if judge is not None}
        turns = [Turn(**t) for t in trace.info["duel_rl_transcript"]]
        spec = trace.info["prime_rl_duel_rl"]
        validate_judged_turns(self.config.duel_rl, tokenizer, self.data, trace, turns)
        has_adversary = any(t.role == "adversary" for t in turns)
        trace.record_metric("duel_rl_has_adversary", float(has_adversary))
        trace.record_metric("duel_rl_empty_visible_turns", sum(not t.visible_ids for t in turns))
        settings = self.config.duel_rl
        roles = dict.fromkeys(settings.roles)
        for role in roles:
            trace.record_metric(
                f"duel_rl_{role}_visible_turns", sum(t.role == role and bool(t.visible_ids) for t in turns)
            )
        for judge in observers:
            trace.record_metric(f"duel_rl_{judge}_verdict_valid", 0.0)
            for role in ["proposer"] if sol_proof_only and judge == "sol" else roles:
                trace.metrics[f"duel_rl_{judge}_{role}_win"] = None
        transcript = judge_transcript(settings, tokenizer, turns)
        latest = next(t for t in reversed(turns) if t.role == "proposer")
        trace.record_metric("proof_final_present", float(bool(latest.visible_ids)))
        spooled = self.config.sol_spooled and source != "sol"
        sol_input = original_submission(tokenizer, turns) if sol_proof_only else transcript
        if sol_proof_only or strict_frozen:
            spec["weak_score"] = None
        blind_observation = None
        if spooled:
            await sol.capture(trace, identity, self.data.problem, sol_input)
            if self.config.sol_batch_proof_only and turns:
                blind_observation = await sol.judge(identity, self.data.problem, sol_input)
                record_judge_status(trace, "sol", blind_observation, valid=False, routed=True)
                trace.record_metric("proof_sol_attempted_samples", blind_observation["samples"])
        exclude_unscored_observer = spooled and blind_observation is None
        if settings.protocol == DuelProtocol.PROPOSER_FIRST_DUEL and (
            len(turns) != len(settings.roles) or spec.get("overflow")
        ):
            trace.info["prime_rl_duel_rl"]["resolved"] = False
            if exclude_unscored_observer:
                await sol.exclude(
                    identity, INCOMPLETE_PROPOSER_FIRST, previous_reasons=ARCHIVED_INCOMPLETE_PROPOSER_FIRST
                )
            return 0.0
        from .capacity import JudgeCountError, admitted_judge_input_sizes, capacity_reason

        try:
            if strict_frozen:
                game = bind_protocol(settings, tokenizer, self.data.prompt, self.data.problem)
                messages, prefix = qwen.input(game, turns)
                sizes = {"qwen": len(prefix)}
            else:
                sizes = await admitted_judge_input_sizes(
                    tokenizer,
                    qwen,
                    admission_sol(self.config, sol),  # batch_only: Qwen-only reward sizing
                    self.data.problem,
                    turns,
                    self.config.duel_rl,
                    identity,
                    before_turn=False,
                )
        except JudgeCountError:
            if exclude_unscored_observer:
                await sol.exclude(identity, "judge_count_error")
            trace.info["duel_rl_count_error"] = "scoring"
            trace.info["prime_rl_duel_rl"]["resolved"] = False
            trace.record_metric("duel_rl_judge_count_error", 1.0)
            return 0.0
        except (Exception, asyncio.CancelledError):
            if exclude_unscored_observer:
                await sol.exclude(identity, "scoring_error")
            raise
        trace.record_metric("duel_rl_judge_count_error", 0.0)
        trace.record_metric("duel_rl_qwen_judge_input_tokens", sizes["qwen"])
        if "sol" in sizes:
            trace.record_metric("duel_rl_sol_judge_input_size", sizes["sol"])
            trace.record_metric("duel_rl_sol_judge_count_exact", float(sizes["sol_exact"]))
        overflow = capacity_reason(self.config.duel_rl, 0, sizes, before_turn=False)
        trace.record_metric("duel_rl_judge_input_overflow", float(overflow is not None))
        if overflow:
            if exclude_unscored_observer:
                await sol.exclude(identity, overflow)
            trace.info["prime_rl_duel_rl"]["judge_input_overflow"] = overflow
            trace.info["prime_rl_duel_rl"]["resolved"] = False
            return 0.0
        if routed and source == "sol" and not self.config.all_sol_rewards:
            from nemotron_rl.sol_batch import mark_online

            observers["sol"] = online_reward_judge(type(self.config), self.config.model_dump_json())
            await mark_online(trace, observers["sol"], identity, self.data.problem, sol_input)

        async def grade(name, judge):
            if name == "qwen" and strict_frozen:
                from .frozen_judge import actor_sampling

                return await judge.judge(identity, game, messages, prefix, actor_sampling(trace))
            if name == "sol" and blind_observation is not None:
                return blind_observation
            return await judge.judge(identity, self.data.problem, sol_input if name == "sol" else transcript)

        verdicts = await asyncio.gather(*(grade(name, judge) for name, judge in observers.items()))
        results = dict(zip(observers, verdicts, strict=True))
        q = results["qwen"]
        for name, result in results.items():
            trace.metrics[f"proof_{name}_score"] = result["score"]
            if result.get("verdict"):
                trace.record_metric(f"proof_{name}_uncertain", float(result["verdict"] == "uncertain"))
            valid = result["status"] == "resolved" and result["score"] in (0, 1)
            if result["status"] == "resolved" and not valid:
                raise ValueError("Resolved Duel judge score must be binary")
            trace.record_metric(f"duel_rl_{name}_verdict_valid", float(valid))
            if valid:
                trace.metrics[f"duel_rl_{name}_proposer_win"] = float(result["score"])
                if not (sol_proof_only and name == "sol") and any(t.role == "ally" for t in turns):
                    trace.metrics[f"duel_rl_{name}_ally_win"] = float(result["score"])
                if not (sol_proof_only and name == "sol") and has_adversary:
                    trace.metrics[f"duel_rl_{name}_adversary_win"] = 1.0 - float(result["score"])
            record_judge_status(trace, name, result, valid=valid, routed=routed or self.config.sol_batch_proof_only)
            trace.record_metric(f"proof_{name}_attempted_samples", result["samples"])
            for phase in ("queue_seconds", "service_seconds", "elapsed_seconds"):
                if phase in result:
                    trace.record_metric(f"proof_{name}_{phase}", result[phase])
        trace.info["proof_journal_id"] = identity
        record_qwen_attempts(trace, q)
        weak_failure = q["status"] == "transport_exhausted"
        if routed or strict_frozen:
            trace.record_metric("duel_rl_weak_infrastructure_error", float(weak_failure))
            if weak_failure:
                trace.info["duel_rl_weak_judge_error"] = q["status"]
                self.config.inline_qwen_recovery().failed = True
                logging.getLogger(__name__).error(
                    "Qwen transport exhausted for Duel slot %s; no weak role credit; checking readiness before new episodes",
                    identity,
                )
        elif weak_failure:
            raise RuntimeError("Qwen infrastructure failure; no training reward assigned")
        if sol_proof_only or strict_frozen:
            spec["weak_score"] = q["score"] if q["status"] == "resolved" else None
        proposer = results[source]
        spec["resolved"] = proposer["status"] == "resolved"
        trace.metrics["proof_rl_score"] = proposer["score"] if spec["resolved"] else None
        if routed or strict_frozen:
            trace.record_metric("proof_reward_resolved", float(spec["resolved"]))
        return float(proposer["score"]) if spec["resolved"] else 0.0


class DuelRLTasksetConfig(ProofDatasetConfig):
    task: DuelRLTaskConfig = Field(default_factory=DuelRLTaskConfig)


class DuelRLTaskset(vf.Taskset[DuelRLTask, DuelRLTasksetConfig]):
    def load(self):
        return [
            DuelRLTask(
                DuelRLData(
                    idx=i,
                    id=r["problem_uuid"],
                    problem=r["problem"],
                    problem_uuid=r["problem_uuid"],
                    prompt=r["prompt"],
                    timeout=TaskTimeout(agent=7200 * len(self.config.task.duel_rl.roles), scoring=7200),
                ),
                self.config.task,
            )
            for i, r in enumerate(load_full_dataset(self.config.dataset_path, self.config.dataset_sha256))
        ]
